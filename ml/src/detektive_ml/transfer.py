"""A model trained on one dataset, scoring another.

The deployed models were trained on HI-Small. Run unchanged on another
dataset's file (`detektive-score ... --scores`), their scores are measured
here under that dataset's own protocol: its time split, its test period, with
and without its sparse tail (the headline is without, as everywhere else).
Three numbers for each model:

  as shipped     F1 at the threshold on the model card, chosen on HI-Small
  recalibrated   F1 at a threshold chosen on the other dataset's validation
                 period, which a bank could do with a few weeks of labels
                 and no retraining
  PR-AUC         how well the scores rank payments, at any threshold

    python -m detektive_ml.transfer ../data/processed/li_small.parquet ../models \\
        --trees scores.csv --network network_scores.csv --name li_small
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from detektive_ml.data import load
from detektive_ml.evaluate import score
from detektive_ml.split import sparse_tail_start, time_split


def f1_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    precision = tp / max(int(pred.sum()), 1)
    recall = tp / max(int(y.sum()), 1)
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"f1": f1, "precision": precision, "recall": recall, "alerts": int(pred.sum())}


def evaluate(data: Path, models: Path, scores: dict[str, Path]) -> dict:
    df = load(data).select("tx_id", "timestamp", "is_laundering")
    split = time_split(df)
    tail_start = sparse_tail_start(df)
    thresholds = {
        "trees": json.loads((models / "model.json").read_text())["threshold"],
        "network": json.loads((models / "network" / "network.json").read_text())["threshold"],
    }
    out = {"split": split.summary(), "sparse_tail_start": str(tail_start) if tail_start else None}
    for name, path in scores.items():
        s = pl.read_csv(path).rename({"score": "p"})
        val = split.val.join(s, on="tx_id")
        full = split.test.join(s, on="tx_id")
        y_val, p_val = val["is_laundering"].to_numpy(), val["p"].to_numpy()
        parts = {"full": full}
        if tail_start:
            parts["without_tail"] = full.filter(pl.col("timestamp") < tail_start)
        out[name] = {}
        for part, test in parts.items():
            y, p = test["is_laundering"].to_numpy(), test["p"].to_numpy()
            recal = score(y_val, p_val, y, p)
            out[name][part] = {
                "test_rows": int(len(y)),
                "test_laundering": int(y.sum()),
                "as_shipped": {"threshold": thresholds[name], **f1_at(y, p, thresholds[name])},
                "recalibrated": {
                    "threshold": recal.threshold,
                    "f1": recal.f1,
                    "precision": recal.precision,
                    "recall": recal.recall,
                },
                "pr_auc": float(average_precision_score(y, p)),
                "base_rate": float(y.mean()),
            }
        # the headline, as for every other result: without the tail if there is one
        out[name].update(out[name].get("without_tail", out[name]["full"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Score a model trained elsewhere under this dataset's protocol.")
    p.add_argument("data", type=Path, help="the dataset, prepared (.parquet) or raw (.csv)")
    p.add_argument("models", type=Path, help="the model directory the scores came from")
    p.add_argument("--trees", type=Path, required=True, help="detektive-score --scores output")
    p.add_argument("--network", type=Path, help="detektive-score --network-scores output")
    p.add_argument("--name", required=True, help="dataset name for the results file")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    scores = {"trees": a.trees}
    if a.network:
        scores["network"] = a.network
    result = evaluate(a.data, a.models, scores)
    for name in scores:
        r = result[name]
        print(
            f"{name:<8} as shipped F1 {r['as_shipped']['f1']:.1%} "
            f"(P {r['as_shipped']['precision']:.1%}, R {r['as_shipped']['recall']:.1%}, "
            f"{r['as_shipped']['alerts']} alerts) | recalibrated F1 {r['recalibrated']['f1']:.1%} | "
            f"PR-AUC {r['pr_auc']:.1%} | base rate {r['base_rate']:.3%}"
        )
        if "without_tail" in r:
            f = r["full"]
            print(
                f"{'':<8} incl. tail: as shipped F1 {f['as_shipped']['f1']:.1%} | "
                f"recalibrated F1 {f['recalibrated']['f1']:.1%} | PR-AUC {f['pr_auc']:.1%}"
            )
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = a.out / f"transfer__hi_small_to_{a.name}__{stamp}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
