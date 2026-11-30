"""Blend the graph network's scores with the trees' (week 15).

    blend = w * logit(network) + (1 - w) * logit(trees)

The two models see a payment differently. The trees read the graph engine's
hand-written features (rings, fans, scatter-gathers, counted over four days);
the network reads the payments around it directly. A blend is the cheapest way
to find out whether they know different things.

Everything is chosen on validation, as for every model here:

- the weight `w`, from 0 to 1 in steps of 0.05, as the one with the highest
  validation PR-AUC;
- the alert threshold, as the one with the best validation F1.

Test is only measured. Seed n of the network is blended with seed n of the
trees, so the spread over seeds includes both models' spread.

    python -m detektive_ml.models.blend data/processed/hi_small.parquet \\
        --network results/scores__gnn_..._hi_small__seed{seed}.csv \\
        --trees results/scores__lgbm_both__hi_small__seed{seed}.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from detektive_ml.data import load
from detektive_ml.evaluate import (
    DEFAULT_SEEDS,
    Scores,
    format_summary,
    save,
    score_with_tail,
    summarise,
)
from detektive_ml.split import sparse_tail_start, time_split

WEIGHTS = np.round(np.arange(0, 1.0001, 0.05), 2)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def periods(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray | None, dict]:
    """Validation and test payments (tx_id, label), and the sparse tail over
    test, by the same split every model uses."""
    df = df.select("tx_id", "timestamp", "is_laundering").sort(["timestamp", "tx_id"])
    split = time_split(df.select("timestamp", "is_laundering"))
    val = df.filter((pl.col("timestamp") >= split.val_start) & (pl.col("timestamp") < split.test_start))
    test = df.filter(pl.col("timestamp") >= split.test_start)
    start = sparse_tail_start(df.select("timestamp"))
    tail = (test["timestamp"] >= start).to_numpy() if start else None
    return val.select("tx_id", "is_laundering"), test.select("tx_id", "is_laundering"), tail, split.summary()


def scores_for(path: Path, rows: pl.DataFrame) -> np.ndarray:
    s = pl.read_csv(path, schema_overrides={"tx_id": pl.Int64, "score": pl.Float64})
    joined = rows.join(s, on="tx_id", how="left", maintain_order="left")["score"]
    if joined.null_count():
        raise ValueError(f"{path} has no score for {joined.null_count():,} of the payments needed")
    return joined.to_numpy()


def choose_weight(y_val: np.ndarray, net: np.ndarray, trees: np.ndarray) -> tuple[float, dict[float, float]]:
    """The weight with the highest validation PR-AUC; ties go to the smaller
    weight, so the trees are kept unless the network adds something."""
    curve = {float(w): float(average_precision_score(y_val, w * net + (1 - w) * trees)) for w in WEIGHTS}
    best = max(curve.values())
    return min(w for w, ap in curve.items() if ap == best), curve


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Any increasing map would do for ranking; this keeps scores in 0..1."""
    return 1 / (1 + np.exp(-z))


def blend(y_val, net_val, trees_val, y_test, net_test, trees_test,
          tail) -> tuple[float, float, Scores, Scores | None]:
    """The chosen weight, the blend's validation PR-AUC, and its test scores
    with and without the tail."""
    nv, tv, nt, tt = logit(net_val), logit(trees_val), logit(net_test), logit(trees_test)
    w, curve = choose_weight(y_val, nv, tv)
    full, trimmed = score_with_tail(y_val, sigmoid(w * nv + (1 - w) * tv), y_test, sigmoid(w * nt + (1 - w) * tt), tail)
    return w, curve[w], full, trimmed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="prepared .parquet (or raw .csv)")
    parser.add_argument("--network", required=True, help="network scores per seed; {seed} is replaced")
    parser.add_argument("--trees", required=True, help="tree scores per seed; {seed} is replaced")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--name", default="blend", help="name for the results file")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    val, test, tail, info = periods(load(args.data))
    y_val, y_test = val["is_laundering"].to_numpy(), test["is_laundering"].to_numpy()
    runs, trimmed_runs, weights, validation = {}, {}, {}, {}
    for seed in args.seeds:
        net = Path(args.network.format(seed=seed))
        trees = Path(args.trees.format(seed=seed))
        w, val_ap, full, trimmed = blend(y_val, scores_for(net, val), scores_for(trees, val),
                                 y_test, scores_for(net, test), scores_for(trees, test), tail)
        runs[seed], weights[seed], validation[seed] = full, w, round(val_ap * 100, 2)
        line = f"  seed {seed}: weight on the network {w:.2f}, validation PR-AUC {val_ap * 100:.2f} | "
        if trimmed:
            trimmed_runs[seed] = trimmed
            line += f"F1 {trimmed.f1 * 100:.2f}, PR-AUC {trimmed.pr_auc * 100:.2f} | incl. tail "
        print(line + f"F1 {full.f1 * 100:.2f}, PR-AUC {full.pr_auc * 100:.2f}", flush=True)

    path = save(args.name, args.data.stem, runs, info, args.out, runs_without_tail=trimmed_runs or None,
                extra={"network": args.network, "trees": args.trees, "weights": weights,
                       "validation_pr_auc": validation})
    if trimmed_runs:
        print("  without tail:", format_summary(summarise(list(trimmed_runs.values()))))
    print("  full test   :", format_summary(summarise(list(runs.values()))))
    print(f"  saved {path}")


if __name__ == "__main__":
    main()
