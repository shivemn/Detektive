"""Drift: is the stream still like the data the model was checked on?

The reference is the validation period: the payments the alert threshold was
chosen on. For each of the model's features, and for its score, the
reference keeps decile bin edges and the share of validation payments in
each bin. Live data is then compared with it in two ways:

- **PSI** (population stability index), per feature and for the score:
  `sum((live - ref) * ln(live / ref))` over the bins. The usual reading: under
  0.1 stable, 0.1 to 0.25 worth a look, over 0.25 a real shift. Shares are
  floored at 1e-4 so an empty bin does not make it infinite.
- **KS** for the score: the largest gap between the live and the reference
  cumulative distribution, read at the score's percentiles (99 edges).

Scores are binned at six decimals (see `SCORE_DECIMALS`). The hour and the
weekday are marked seasonal: a window shorter than a week always differs from
the reference in them, so they are reported but never count as drift.

Bins are right-closed: bin i holds `edges[i-1] < x <= edges[i]`, the first
everything up to `edges[0]`, the last everything above the last edge. The
edges are values that occur in the data (lower quantiles), so a float32
feature lands in the same bin in Python and in Rust (`score/src/drift.rs`),
which reads `drift.json` and keeps the same numbers over a rolling window in
the consumer.

    # a reference for an exported model (export writes one too)
    python -m detektive_ml.models.drift reference ../data/processed/hi_small.parquet ../graph.csv ../models
    # day by day over validation and test, against that reference
    python -m detektive_ml.models.drift report ../data/processed/hi_small.parquet ../graph.csv ../models
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

FORMAT = "detektive-drift/1"
# Scores are binned at six decimals. A tree model gives many payments exactly
# the same score, so a bin edge is often shared by a crowd of payments; the
# ONNX scorer agrees with LightGBM to about 1e-7, and without rounding that
# crowd could fall on the other side of the edge.
SCORE_DECIMALS = 6
# Features that follow the clock. A window shorter than a week always sees
# only some weekdays and some hours, so these move by design: they are
# reported, but marked and left out of "what drifted most" and of alerts.
SEASONAL = {"hour", "weekday"}
FLOOR = 1e-4
DECILES = np.arange(1, 10) / 10
PERCENTILES = np.arange(1, 100) / 100


def edges_of(values: np.ndarray, levels: np.ndarray = DECILES) -> np.ndarray:
    """Bin edges at these quantiles, taken from the values themselves, with
    repeats removed (a feature with few distinct values gets few bins)."""
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.array([])
    return np.unique(np.quantile(values, levels, method="lower"))


def assign(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The bin of each value: the number of edges strictly below it (NaN
    sorts after every edge, so it lands in the last bin)."""
    return np.searchsorted(edges, values, side="left")


def shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of values in each bin. A missing value (NaN) goes in the last
    bin, as in Rust, and as LightGBM sends it right at a split."""
    counts = np.bincount(assign(values, edges), minlength=len(edges) + 1)
    return counts / max(1, counts.sum())


def psi(reference: np.ndarray, live: np.ndarray) -> float:
    r = np.maximum(np.asarray(reference, dtype=np.float64), FLOOR)
    lv = np.maximum(np.asarray(live, dtype=np.float64), FLOOR)
    return float(np.sum((lv - r) * np.log(lv / r)))


def cdf_at(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of values at or below each edge."""
    s = shares(values, edges)
    return np.cumsum(s)[: len(edges)]


def ks(reference_cdf: np.ndarray, live_cdf: np.ndarray) -> float:
    if len(reference_cdf) == 0:
        return 0.0
    return float(np.max(np.abs(np.asarray(reference_cdf) - np.asarray(live_cdf))))


def rounded(scores: np.ndarray) -> np.ndarray:
    """Scores at six decimals, rounding halves to even as Rust's
    `round_ties_even` does."""
    return np.rint(np.asarray(scores, dtype=np.float64) * 10**SCORE_DECIMALS) / 10**SCORE_DECIMALS


def reference(X: np.ndarray, names: list[str], scores: np.ndarray, period: str) -> dict:
    """The reference for `drift.json`: X holds the model's inputs in its
    feature order (float32, as the trees see them), scores its probabilities."""
    features = []
    for j, name in enumerate(names):
        col = X[:, j].astype(np.float64)
        e = edges_of(col)
        features.append({"name": name, "edges": e.tolist(), "reference": shares(col, e).tolist(),
                         "seasonal": name in SEASONAL})
    scores = rounded(scores)
    e = edges_of(scores)
    pe = edges_of(scores, PERCENTILES)
    return {
        "format": FORMAT,
        "period": period,
        "payments": len(scores),
        "features": features,
        "score": {
            "edges": e.tolist(),
            "reference": shares(scores, e).tolist(),
            "cdf_edges": pe.tolist(),
            "cdf": cdf_at(scores, pe).tolist(),
        },
    }


def compare(ref: dict, X: np.ndarray, scores: np.ndarray) -> dict:
    """PSI per feature, PSI and KS of the score, for these payments."""
    out = {"payments": len(scores), "features": {}}
    for j, f in enumerate(ref["features"]):
        out["features"][f["name"]] = psi(f["reference"], shares(X[:, j].astype(np.float64), np.array(f["edges"])))
    s = ref["score"]
    scores = rounded(scores)
    out["score_psi"] = psi(s["reference"], shares(scores, np.array(s["edges"])))
    out["score_ks"] = ks(s["cdf"], cdf_at(scores, np.array(s["cdf_edges"])))
    return out


def _matrix(data: Path, graph: Path, model_dir: Path):
    import lightgbm as lgb

    from detektive_ml.data import load
    from detektive_ml.models.graph_boost import build, join_graph

    card = json.loads((model_dir / "model.json").read_text())
    df, graph_names = join_graph(load(data), graph)
    ts = df["timestamp"].to_numpy()
    m = build(df, graph_names, "both")
    del df
    if m.names != card["features"]:
        raise SystemExit("the matrix's features are not the model's, in its order")
    booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
    return m, ts, booster


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["reference", "report"])
    parser.add_argument("data", type=Path, help="prepared .parquet (or raw .csv)")
    parser.add_argument("graph", type=Path, help="features file written by detektive-graph --features")
    parser.add_argument("model", type=Path, help="directory with model.json and model.txt")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    m, ts, booster = _matrix(args.data, args.graph, args.model)
    if args.what == "reference":
        ref = reference(m.X[m.val], m.names, booster.predict(m.X[m.val]), "validation")
        (args.model / "drift.json").write_text(json.dumps(ref))
        print(f"wrote {args.model / 'drift.json'} from {ref['payments']:,} validation payments")
        return

    ref = json.loads((args.model / "drift.json").read_text())
    days = (ts.astype("datetime64[s]").astype("datetime64[D]")).astype(np.int64)
    rows = []
    for part, sl in (("validation", m.val), ("test", m.test)):
        idx = np.arange(sl.start, sl.stop)
        p = booster.predict(m.X[idx])
        for d in np.unique(days[idx]):
            sel = days[idx] == d
            c = compare(ref, m.X[idx[sel]], p[sel])
            steady = {k: v for k, v in c["features"].items() if k not in SEASONAL}
            top = sorted(steady.items(), key=lambda kv: -kv[1])[:3]
            rows.append({
                "day": str(np.datetime64(int(d), "D")), "period": part, "payments": c["payments"],
                "score_psi": round(c["score_psi"], 4), "score_ks": round(c["score_ks"], 4),
                "features_over_0.25": sum(v > 0.25 for v in steady.values()),
                "top": ", ".join(f"{k} {v:.2f}" for k, v in top),
                "all": c["features"],
            })
    table = pl.DataFrame([{k: v for k, v in r.items() if k != "all"} for r in rows])
    with pl.Config(tbl_rows=-1, tbl_width_chars=200, fmt_str_lengths=80):
        print(table)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = args.out / f"drift__{args.data.stem}__{stamp}.json"
    path.write_text(json.dumps({"reference": ref["period"], "days": rows}, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
