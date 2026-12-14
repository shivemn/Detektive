"""Research-only specialist. Fit on HI-Small and transfer unchanged to LI-Small.

Use caches produced by history_experiment.prepare. Payment method only
routes to the cohort. Exclude explicit and derived method inputs.
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from detektive_ml.evaluate import best_threshold
from detektive_ml.models.history_experiment import SEEDS, daily_picks, digest, performance

PARAMS = dict(
    objective="binary", num_leaves=12, learning_rate=0.045, min_data_in_leaf=100,
    lambda_l2=6.0, feature_fraction=0.8, bagging_fraction=0.9, bagging_freq=1,
    max_bin=63, deterministic=True, force_col_wise=True, num_threads=2, verbosity=-1,
)
ROUNDS = 140


def feature_indices(names):
    return [i for i, name in enumerate(names)
            if name not in {"payment_format", "ring_one_format"}
            and not name.endswith("_same_method")]


def cohort(cache, meta, start, end, columns):
    x = np.load(cache / "x.npy", mmap_mode="r")[start:end]
    with np.load(cache / "index.npz") as index:
        ids, y, days = (index[k][start:end] for k in ("ids", "y", "days"))
    fmt = x[:, meta["features"].index("payment_format")]
    # The frozen HI-Small reference card maps ACH to 0. Unknowns (-1) are skipped.
    rows = np.flatnonzero(fmt > 0)
    return (x[np.ix_(rows, columns)], y[rows], ids[rows], days[rows], fmt[rows])


def report(data, p, threshold):
    _, y, ids, days, fmt = data
    metrics = performance(y, p, threshold)
    metrics["payments"] = len(y)
    metrics["positives"] = int(y.sum())
    metrics["by_format_code"] = {
        str(int(code)): dict(
            positives=int(y[fmt == code].sum()),
            hits=int(y[(fmt == code) & (p >= threshold)].sum()),
            reviews=int(((fmt == code) & (p >= threshold)).sum()),
        ) for code in np.unique(fmt)
    }
    metrics["budget"] = {}
    for k in (5, 10, 25):
        indices = daily_picks(days, ids, p, k)
        metrics["budget"][str(k)] = dict(reviews=len(indices), hits=int(y[indices].sum()))
    return metrics


def run(hi: Path, li: Path, out: Path):
    source, target = (json.loads((cache / "matrix.json").read_text()) for cache in (hi, li))
    names = source["features"]
    if source["transfer"] or not target["transfer"] or names != target["features"]:
        raise ValueError("expected training and transfer caches with identical schemas")
    if source["raw_sha256"] == target["raw_sha256"]:
        raise ValueError("transfer requires an independent file")
    columns = feature_indices(names)
    inputs = [names[i] for i in columns]
    a = source["split"]["train"]["rows"]
    b = a + source["split"]["val"]["rows"]
    train = cohort(hi, source, 0, a, columns)
    val = cohort(hi, source, a, b, columns)
    out.mkdir(parents=True, exist_ok=False)
    locked = dict(inputs=inputs, rounds=ROUNDS, params=PARAMS, source=source, runs={})
    for seed in SEEDS:
        sample = np.flatnonzero((train[1] == 1) | (np.random.default_rng(seed).random(len(train[1])) < 0.25))
        dataset = lgb.Dataset(train[0][sample], train[1][sample], feature_name=inputs)
        booster = lgb.train(dict(PARAMS, seed=seed), dataset, num_boost_round=ROUNDS)
        path = out / f"specialist_{seed}.txt"
        booster.save_model(str(path))
        pred = booster.predict(val[0], num_threads=2)
        threshold, _ = best_threshold(val[1], pred)
        locked["runs"][str(seed)] = dict(
            threshold=threshold, validation=report(val, pred, threshold), sha256=digest(path),
        )
        print("validation", seed, locked["runs"][str(seed)]["validation"]["f1"], flush=True)
    locked["selected"] = max(locked["runs"], key=lambda k: locked["runs"][k]["validation"]["f1"])
    (out / "locked.json").write_text(json.dumps(locked, indent=2, allow_nan=False))
    del train, val
    evaluation = dict(target=target, runs={})
    for label, cache, meta, start in (("HI", hi, source, b), ("LI", li, target, 0)):
        with np.load(cache / "index.npz") as index:
            tail = index["tail"]
        if np.any(tail[:-1] & ~tail[1:]):
            raise ValueError("sparse tail must be a suffix")
        test = cohort(cache, meta, start, start + int((~tail).sum()), columns)
        evaluation["runs"][label] = {}
        for seed, config in locked["runs"].items():
            booster = lgb.Booster(model_file=str(out / f"specialist_{seed}.txt"))
            pred = booster.predict(test[0], num_threads=2)
            stats = report(test, pred, config["threshold"])
            evaluation["runs"][label][seed] = stats
            print(label, seed, stats["tp"], stats["fp"], stats["budget"], flush=True)
    (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hi", "li", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
