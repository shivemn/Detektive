"""Produce independent LightGBM predictions for the Rust shadow integration test."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from detektive_ml.data import load
from detektive_ml.models.graph_boost import build, join_graph
from detektive_ml.models.history import history_features
from detektive_ml.models.history_experiment import digest


def generate(sample, graph, history, specialist, bundle, output):
    manifest = json.loads((bundle / "shadow.json").read_text())
    df = load(sample).sort("timestamp", "tx_id")
    activity = history_features(df)
    joined, graph_names = join_graph(df, graph)
    if not joined["tx_id"].equals(df["tx_id"]):
        raise ValueError("graph join changed replay order")
    base = build(joined, graph_names, "both")
    features = dict(zip(base.names, base.X.T))
    for name, codes in manifest["categories"].items():
        original = features[name]
        mapped = np.full_like(original, -1)
        for value, code in base.categories[name].items():
            mapped[original == code] = codes.get(value, -1)
        features[name] = mapped
    features.update({k: activity[k].to_numpy() for k in activity.columns})
    rows = {int(tx): {} for tx in df["tx_id"]}
    for role, folder in (("history", history), ("specialist", specialist)):
        spec = manifest[role]
        path = folder / (spec["name"] + ".txt")
        if digest(path) != spec["source_sha256"]:
            raise ValueError(f"wrong weights: {path}")
        booster = lgb.Booster(model_file=str(path))
        x = np.column_stack([features[name] for name in booster.feature_name()])
        scores = booster.predict(x, num_threads=2)
        for tx, score, fmt in zip(rows, scores, features["payment_format"]):
            if role == "history" or fmt > 0:
                rows[tx][role] = dict(score=float(score), over_threshold=bool(score >= spec["threshold"]))
    output.write_text(json.dumps(rows, allow_nan=False))
    print(len(rows), "payments,", sum("specialist" in r for r in rows.values()), "non-ACH")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sample", "graph", "history", "specialist", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    generate(**vars(parser.parse_args()))
