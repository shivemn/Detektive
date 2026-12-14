"""Paired ablation against frozen history seed 2. Use only its original HI and LI caches."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from detektive_ml.evaluate import best_threshold
from detektive_ml.models.history_experiment import PARAMS, ROUNDS, digest, performance, training_sample
from detektive_ml.models.signals import read, split

SEED = 2


def joined(root, cache, target, lock):
    rows, features = read(root / target)
    a, b, c = split(rows)
    folder = cache / target
    meta = json.loads((folder / "matrix.json").read_text())
    if target == "hi" and meta != lock["matrix"]:
        raise ValueError("unexpected training data")
    if meta["features"] != lock["matrix"]["features"] or meta["transfer"] != (target == "li"):
        raise ValueError("incompatible cache")
    base = np.load(folder / "x.npy", mmap_mode="r")
    start = b if target == "li" else 0
    with np.load(folder / "index.npz") as index:
        if (len(base) != len(rows)-start or not np.array_equal(index["ids"], rows["tx"][start:])
                or not np.array_equal(index["y"], rows["y"][start:])
                or not np.array_equal(index["tail"], np.arange(b, len(rows)) >= c)):
            raise ValueError("unmatched transactions, labels or tail")
    # The original row features already include these two flags.
    signals = features["behaviour"] + features["temporal"]
    extra = [j for j, name in enumerate(signals) if name not in {"self_transfer", "cross_currency"}]
    names = meta["features"] + [signals[j] for j in extra]
    if len(names) != len(set(names)):
        raise ValueError("duplicate feature name")
    return rows, base, names, a, b, c, start, extra


def predict(model, base, new, extra):
    result = []
    for i in range(0, len(base), 100000):
        x = base[i:i+100000]
        if new is not None:
            x = np.column_stack([x, new[i:i+100000, extra]])
        result.append(model.predict(x, num_threads=4))
    return np.concatenate(result)


def run(root, cache, history, results, target):
    old = json.loads((history / "locked.json").read_text())
    rows, base, names, a, b, c, start, extra = joined(root, cache, target, old)
    path = results / "augmented.txt"
    manifest = results / "locked.json"
    if target == "hi":
        results.mkdir(exist_ok=False, parents=True)
        if PARAMS != old["params"] or ROUNDS != old["rounds"]:
            raise ValueError("training parameters changed")
        ids = training_sample(rows["y"][:a], SEED)
        x = np.column_stack([base[ids], rows["x"][np.ix_(ids, extra)]])
        print("Fitting matched history + signals", x.shape, flush=True)
        booster = lgb.train(dict(PARAMS, seed=SEED), lgb.Dataset(x, rows["y"][ids], feature_name=names),
                            num_boost_round=ROUNDS)
        del x
        val = predict(booster, base[a:b], rows["x"][a:b], extra)
        threshold, f1 = best_threshold(rows["y"][a:b], val)
        booster.save_model(str(path))
        spec = old["runs"][f"history_{SEED}"]
        models = dict(history=dict(threshold=spec["threshold"], sha256=spec["model_sha256"]),
                      augmented=dict(threshold=threshold, validation_f1=f1, sha256=digest(path)))
        manifest.write_text(json.dumps(dict(seed=SEED, features=names, models=models,
                                           original=digest(history / "locked.json")), indent=2))
    lock = json.loads(manifest.read_text())
    if names != lock["features"] or digest(history / "locked.json") != lock["original"]:
        raise ValueError("training manifest changed")
    test = rows[b:c]
    report = dict(matrix=digest(root / target / "events.bin"), test_rows=len(test), models={})
    for role, config in lock["models"].items():
        file = path if role == "augmented" else history / f"history_{SEED}.txt"
        if digest(file) != config["sha256"]:
            raise ValueError("weights do not match lock")
        model = lgb.Booster(model_file=str(file))
        if model.feature_name() != names[:model.num_feature()]:
            raise ValueError("model schema differs")
        p = predict(model, base[b-start:c-start], test["x"] if role == "augmented" else None, extra)
        np.save(results / f"{target}-{role}.npy", p)
        stats = performance(test["y"], p, config["threshold"])
        other = test["ach"] == 0
        stats["non_ach"] = performance(test["y"][other], p[other], config["threshold"])
        report["models"][role] = stats
        print(target, role, stats["tp"], stats["fp"], stats["f1"], flush=True)
    (results / f"{target}.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "history", "results"):
        parser.add_argument(name, type=Path)
    parser.add_argument("target", choices=["hi", "li"])
    run(**vars(parser.parse_args()))
