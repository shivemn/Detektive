"""The Elliptic data set: real Bitcoin transactions, labelled by Elliptic.

This is the only real data in Detektive's validation, and it is not bank
payments: each node is a Bitcoin transaction, each edge a flow of coins from
one transaction to another, and 2% of the 46,564 labelled transactions are
illicit (scams, ransomware, dark markets). There are no accounts, no
amounts as such and no clock finer than 49 time steps about two weeks apart,
so Detektive's graph engine (rings, fan-in, scatter-gather between accounts
over a 4-day window) has nothing to run on. What carries over is the method:
gradient-boosted trees on each transaction's own features plus features of
its neighbourhood, chosen and scored by the same protocol.

    python -m detektive_ml.elliptic ../data/raw

The split is the one the data set's paper used (Weber et al., 2019): time
steps 1 to 34 for training, 35 to 49 for test, illicit F1 on labelled test
transactions. Detektive's protocol adds what that paper did not have: the
threshold is chosen on validation (time steps 29 to 34, held out of
training), not left at 0.5, and every number is a mean over three seeds.

Feature sets, as in the paper:

  LF       the 94 local features of the transaction itself (time step included)
  AF       LF plus Elliptic's 72 features aggregated over one-hop neighbours
  LF+G     LF plus neighbourhood features computed here from the edges:
           in and out degree, two-hop reach, and the mean of each local
           feature over the transactions paying in and paid out to
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from detektive_ml.evaluate import DEFAULT_SEEDS, score

TRAIN_END = 34  # last training time step, as in Weber et al.
VAL_START = 29  # Detektive's validation: the last six training steps
LOCAL = 94  # time step + 93 local features
PUBLISHED = {
    # Weber et al. 2019, Table 1, illicit class, threshold not tuned
    "RF on LF": 69.4,
    "RF on AF": 78.8,
    "RF on AF + GCN embeddings": 79.6,
    "GCN": 62.8,
    "EvolveGCN": 72.0,
}


def load(raw: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    names = ["tx", "step"] + [f"local_{i}" for i in range(1, LOCAL)] + [
        f"agg_{i}" for i in range(1, 73)
    ]
    feats = pl.read_csv(raw / "elliptic_txs_features.csv", has_header=False, new_columns=names)
    classes = pl.read_csv(raw / "elliptic_txs_classes.csv", schema_overrides={"class": pl.Utf8})
    feats = feats.join(classes.rename({"txId": "tx"}), on="tx", how="left")
    edges = pl.read_csv(raw / "elliptic_txs_edgelist.csv").rename({"txId1": "src", "txId2": "dst"})
    return feats, edges


def neighbourhood(feats: pl.DataFrame, edges: pl.DataFrame) -> pl.DataFrame:
    """Features of each transaction's neighbours, from the edges alone.
    Edges only join transactions in the same time step, so nothing here
    reaches into another step, let alone the future."""
    local = [c for c in feats.columns if c.startswith("local_")]
    out_deg = edges.group_by("src").len().rename({"src": "tx", "len": "out_degree"})
    in_deg = edges.group_by("dst").len().rename({"dst": "tx", "len": "in_degree"})
    two_out = (
        edges.join(edges, left_on="dst", right_on="src", suffix="_2")
        .group_by("src")
        .agg(pl.col("dst_2").n_unique().alias("out_reach_2"))
        .rename({"src": "tx"})
    )
    two_in = (
        edges.join(edges, left_on="src", right_on="dst", suffix="_2")
        .group_by("dst")
        .agg(pl.col("src_2").n_unique().alias("in_reach_2"))
        .rename({"dst": "tx"})
    )
    x = feats.select("tx", *local)
    paid_to = (
        edges.join(x, left_on="dst", right_on="tx")
        .group_by("src")
        .agg([pl.col(c).mean().alias(f"out_mean_{c}") for c in local])
        .rename({"src": "tx"})
    )
    paid_by = (
        edges.join(x, left_on="src", right_on="tx")
        .group_by("dst")
        .agg([pl.col(c).mean().alias(f"in_mean_{c}") for c in local])
        .rename({"dst": "tx"})
    )
    g = feats.select("tx")
    for part in (out_deg, in_deg, two_out, two_in, paid_to, paid_by):
        g = g.join(part, on="tx", how="left")
    counts = ["out_degree", "in_degree", "out_reach_2", "in_reach_2"]
    return g.with_columns(pl.col(counts).fill_null(0))


def train(X, y, val_X, val_y, seed: int, rounds: int = 1000) -> lgb.Booster:
    # the HI-Small trees' settings (models/graph_boost.py), with a smaller
    # minimum leaf and a faster learning rate: this data set is about a
    # hundred times smaller
    params = {
        "objective": "binary",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "min_child_samples": 20,
        "lambda_l2": 10,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "metric": "average_precision",
        "seed": seed,
        "verbose": -1,
    }
    return lgb.train(
        params,
        lgb.Dataset(X, y),
        num_boost_round=rounds,
        valid_sets=[lgb.Dataset(val_X, val_y)],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def run(raw: Path, seeds=DEFAULT_SEEDS, out: Path | None = None, rounds: int = 1000) -> dict:
    started = time.time()
    feats, edges = load(raw)
    g = neighbourhood(feats, edges)
    data = feats.join(g, on="tx").filter(pl.col("class") != "unknown")
    y = (data["class"] == "1").to_numpy().astype(int)
    step = data["step"].to_numpy()
    fit = step < VAL_START
    val = (step >= VAL_START) & (step <= TRAIN_END)
    test = step > TRAIN_END
    local = ["step", *[c for c in data.columns if c.startswith("local_")]]
    sets = {
        "LF": local,
        "AF": local + [c for c in data.columns if c.startswith("agg_")],
        "LF+G": local + [c for c in g.columns if c != "tx"],
    }
    result = {
        "rows": {"train": int(fit.sum()), "val": int(val.sum()), "test": int(test.sum())},
        "illicit": {"train": int(y[fit].sum()), "val": int(y[val].sum()), "test": int(y[test].sum())},
        "published_f1": PUBLISHED,
        "sets": {},
    }
    for name, cols in sets.items():
        X = data.select(cols).to_numpy().astype(np.float32)
        runs, per_step, at_half = [], [], []
        for seed in seeds:
            booster = train(X[fit], y[fit], X[val], y[val], seed, rounds)
            p_val = booster.predict(X[val], num_iteration=booster.best_iteration)
            p_test = booster.predict(X[test], num_iteration=booster.best_iteration)
            s = score(y[val], p_val, y[test], p_test)
            runs.append(s)
            at_half.append(f1_at(y[test], p_test, 0.5))
            # recall by test step: the paper's dark-market shutdown at step 43
            pred = p_test >= s.threshold
            per_step.append(
                {
                    int(t): float(pred[(step[test] == t) & (y[test] == 1)].mean())
                    for t in np.unique(step[test])
                    if ((step[test] == t) & (y[test] == 1)).any()
                }
            )
        f1 = np.array([r.f1 for r in runs]) * 100
        result["sets"][name] = {
            "features": len(cols),
            "f1": {"mean": round(float(f1.mean()), 2), "std": round(float(f1.std()), 2)},
            "precision": round(float(np.mean([r.precision for r in runs])) * 100, 1),
            "recall": round(float(np.mean([r.recall for r in runs])) * 100, 1),
            "pr_auc": round(float(np.mean([r.pr_auc for r in runs])) * 100, 1),
            "threshold": [round(r.threshold, 4) for r in runs],
            # the paper's models kept the default threshold; this is the same model at 0.5
            "f1_at_0.5": round(float(np.mean(at_half)) * 100, 1),
            "recall_by_step": {
                t: round(float(np.mean([r[t] for r in per_step])), 3) for t in per_step[0]
            },
        }
        print(
            f"{name:<6} {len(cols):>4} features  F1 {f1.mean():.1f} ± {f1.std():.1f}  "
            f"precision {result['sets'][name]['precision']}  recall {result['sets'][name]['recall']}"
        )
    result["seconds"] = round(time.time() - started)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = out / f"elliptic__trees__{stamp}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"saved {path}")
    return result


def f1_at(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    if tp == 0:
        return 0.0
    precision, recall = tp / pred.sum(), tp / (y == 1).sum()
    return 2 * precision * recall / (precision + recall)


def main() -> None:
    p = argparse.ArgumentParser(description="Detektive's tree method on the Elliptic data set.")
    p.add_argument("raw", type=Path, help="folder holding the three elliptic_txs_*.csv files")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    run(a.raw, tuple(a.seeds), a.out)


if __name__ == "__main__":
    main()
