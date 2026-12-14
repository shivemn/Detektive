"""Method-blind temporal AML experiments, separate from the alerting models.

Run after the Rust signals example. Source models select their thresholds
on validation only. Transfer never trains on the destination labels.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from detektive_ml.evaluate import best_threshold
from detektive_ml.models.history_experiment import digest, performance

PARAMS = dict(objective="binary", num_leaves=23, learning_rate=0.07,
              min_data_in_leaf=80, lambda_l2=5.0, max_bin=63,
              deterministic=True, force_col_wise=True, num_threads=4, seed=42, verbosity=-1)
ROUNDS = 120
NEGATIVES = 0.2


def read(folder):
    meta = json.loads((folder / "features.json").read_text())
    names = meta["behaviour"] + meta["temporal"]
    if meta["version"] != 1 or len(names) != len(set(names)) or len(names) != 26:
        raise ValueError("unexpected feature schema")
    dtype = np.dtype([("ts", "<i8"), ("tx", "<u4"), ("src", "<u4"), ("dst", "<u4"),
                      ("y", "u1"), ("ach", "u1"), ("x", "<f4", (len(names),))])
    rows = np.memmap(folder / "events.bin", mode="r", dtype=dtype)
    if len(rows) != meta["rows"] or rows["y"].max() > 1 or rows["ach"].max() > 1:
        raise ValueError("invalid binary matrix")
    return rows, meta


def split(rows):
    ts, tx = rows["ts"], rows["tx"]
    if np.any(ts[1:] < ts[:-1]) or np.any((ts[1:] == ts[:-1]) & (tx[1:] <= tx[:-1])):
        raise ValueError("invalid replay order")
    a, b = (int(np.searchsorted(ts, ts[int(len(rows) * f)])) for f in (0.6, 0.8))
    # Same trailing sparse-day exclusion as detektive_ml.split.
    days, sizes = np.unique(ts // 86400, return_counts=True)
    last = days[sizes >= np.median(sizes) * 0.01][-1]
    c = int(np.searchsorted(ts, (last + 1) * 86400))
    if not 0 < a < b < c:
        raise ValueError("empty train, validation or test interval")
    return a, b, c


def fit(rows, names, a, b, destination):
    y = rows["y"]
    if not (0 < y[:a].sum() < a and 0 < y[a:b].sum() < b-a):
        raise ValueError("both train and validation need both classes")
    sample = np.flatnonzero((y[:a] == 1) | (np.random.default_rng(42).random(a) < NEGATIVES))
    x = rows["x"][:, :len(names)]
    dataset = lgb.Dataset(x[sample], y[sample], feature_name=names)
    model = lgb.train(PARAMS, dataset, num_boost_round=ROUNDS)
    threshold, val = best_threshold(y[a:b], model.predict(x[a:b], num_threads=4))
    model.save_model(str(destination))
    return dict(features=names, train_rows=len(sample), threshold=threshold,
                validation_f1=val, sha256=digest(destination))


def evaluate(test, model, threshold, output):
    scores = model.predict(test["x"][:, :model.num_feature()], num_threads=4)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite scores")
    np.save(output, scores)
    y = test["y"]
    stats = performance(y, scores, threshold)
    other = test["ach"] == 0
    if other.any():
        stats["non_ach"] = performance(y[other], scores[other], threshold)
    return stats


def experiment(root, out, source, target):
    rows, meta = read(root / target)
    a, b, c = split(rows)
    source_dir = out / source
    if source == target:
        source_dir.mkdir(parents=True, exist_ok=False)
        lock = dict(source=source, matrix=digest(root / source / "events.bin"),
                    params=PARAMS, rounds=ROUNDS, negative_fraction=NEGATIVES,
                    versions=dict(lightgbm=lgb.__version__, numpy=np.__version__), models={})
        for key, names in (("behaviour", meta["behaviour"]),
                           ("temporal", meta["behaviour"] + meta["temporal"])):
            print("Training", source, key, flush=True)
            lock["models"][key] = fit(rows, names, a, b, source_dir / (key + ".txt"))
        (source_dir / "locked.json").write_text(json.dumps(lock, indent=2, allow_nan=False))
    else:
        lock = json.loads((source_dir / "locked.json").read_text())
        if lock["source"] != source:
            raise ValueError("source lock mismatch")
    test = rows[b:c]
    report = dict(source=source, target=target, rows=len(rows), train_end=a, validation_end=b,
                  test_rows=len(test), excluded_tail=len(rows)-c, positives=int(test["y"].sum()),
                  non_ach_positives=int(test["y"][test["ach"] == 0].sum()),
                  matrix=digest(root / target / "events.bin"), peak_retained=meta["peak_window_rows"],
                  models={})
    if source != target and lock["matrix"] == report["matrix"]:
        raise ValueError("transfer requires a distinct target")
    for key, spec in lock["models"].items():
        path = source_dir / (key + ".txt")
        names = meta["behaviour"] + (meta["temporal"] if key == "temporal" else [])
        if digest(path) != spec["sha256"] or names != spec["features"]:
            raise ValueError("incompatible feature order or weights")
        model = lgb.Booster(model_file=str(path))
        if model.feature_name() != names:
            raise ValueError("inconsistent feature names")
        stats = evaluate(test, model, spec["threshold"], source_dir / f"{target}-{key}.npy")
        report["models"][key] = stats
        print(source, target, key, stats["tp"], stats["fp"], stats["f1"], flush=True)
    (source_dir / f"{target}.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", choices=["hi", "saml"])
    parser.add_argument("target", choices=["hi", "li", "saml"])
    experiment(**vars(parser.parse_args()))
