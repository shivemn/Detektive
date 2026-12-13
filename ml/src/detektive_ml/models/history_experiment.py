"""Evaluate an offline tree challenger against a frozen Detektive model.

Usage and limits: docs/history-experiment.md. Only aggregate metrics and
hashes go into the report. Output models are research artifacts.
"""

import argparse
import gc
import hashlib
import json
import platform
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import sklearn
from sklearn.metrics import average_precision_score

from detektive_ml import patterns
from detektive_ml.data import load
from detektive_ml.evaluate import best_threshold
from detektive_ml.models.graph_boost import build, in_time_order, join_graph
from detektive_ml.models.history import history_features
from detektive_ml.transfer import f1_at

SEEDS = (0, 1, 2)
ROUNDS = 240
NEGATIVE_RATE = 0.15
PARAMS = dict(
    objective="binary", num_leaves=31, learning_rate=0.055, min_data_in_leaf=60,
    lambda_l2=5.0, feature_fraction=0.8, bagging_fraction=0.85,
    bagging_freq=1, max_bin=127, deterministic=True, force_col_wise=True,
    num_threads=6, verbosity=-1,
)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def prepare(raw, graph, card, cache, transfer=False):
    print(f"Reading {raw.name}", flush=True)
    df = load(raw)
    if not in_time_order(df):
        df = df.sort("timestamp", "tx_id")
    ids = df["tx_id"].to_numpy()
    days = df["timestamp"].dt.date().to_physical().to_numpy()
    if not np.array_equal(np.sort(ids), np.arange(len(df))):
        raise ValueError("expected unique zero-based row IDs")
    print("Building prior account activity", flush=True)
    activity = history_features(df)
    print("Checking alignment with Rust replay", flush=True)
    df, graph_names = join_graph(df, graph)
    if not np.array_equal(df["tx_id"].to_numpy(), ids):
        raise ValueError("history alignment changed")
    # Require exactly one graph row for each payment, in the same replay order.
    if not np.array_equal(pl.read_csv(graph, columns=["tx_id"])["tx_id"].to_numpy(), ids):
        raise ValueError("graph must be generated from this exact ordered replay")
    base = build(df, graph_names, "both")
    del df
    if not transfer and base.info != card["split"]:
        raise ValueError("training split differs from the model card")
    # Align codes to the frozen model even if a target category is missing.
    for name, mapping in card["categories"].items():
        j = base.names.index(name)
        codes = base.X[:, j].copy()
        base.X[:, j] = -1
        for value, code in base.categories[name].items():
            base.X[codes == code, j] = mapping.get(value, -1)
    names = card["features"] + activity.columns
    start = base.test.start if transfer else 0
    cache.mkdir(parents=True, exist_ok=True)
    x = np.lib.format.open_memmap(
        cache / "x.npy", mode="w+", dtype="float32", shape=(len(ids) - start, len(names))
    )
    for j, name in enumerate(card["features"]):
        x[:, j] = base.X[start:, base.names.index(name)]
    for j, name in enumerate(activity.columns, len(card["features"])):
        x[:, j] = activity[name].to_numpy()[start:]
    x.flush()
    tail = base.tail if base.tail is not None else np.zeros(len(ids) - base.test.start, bool)
    np.savez(cache / "index.npz", y=base.y[start:], ids=ids[start:], days=days[start:], tail=tail)
    meta = dict(features=names, split=base.info, transfer=transfer,
                raw_sha256=digest(raw), graph_sha256=digest(graph))
    (cache / "matrix.json").write_text(json.dumps(meta, indent=2))
    print("Matrix ready", x.shape, flush=True)


def training_sample(y, seed):
    # Only train rows are sampled. Validation and test retain natural prevalence.
    rng = np.random.default_rng(seed)
    return np.flatnonzero((y == 1) | (rng.random(len(y)) < NEGATIVE_RATE))


def fit(cache, model_dir, out):
    meta = json.loads((cache / "matrix.json").read_text())
    if meta["transfer"]:
        raise ValueError("cannot fit on the transfer set")
    card = json.loads((model_dir / "model.json").read_text())
    if meta["split"] != card["split"]:
        raise ValueError("baseline and candidate periods must match")
    a = meta["split"]["train"]["rows"]
    b = a + meta["split"]["val"]["rows"]
    x = np.load(cache / "x.npy", mmap_mode="r")
    y = np.load(cache / "index.npz")["y"]
    out.mkdir(parents=True, exist_ok=True)
    specification = dict(
        matrix=meta, tree_sha256=digest(model_dir / "model.txt"),
        card_sha256=digest(model_dir / "model.json"), rounds=ROUNDS,
        params=PARAMS, negative_rate=NEGATIVE_RATE, seeds=SEEDS,
        versions=dict(python=platform.python_version(), lightgbm=lgb.__version__,
                      numpy=np.__version__, polars=pl.__version__, sklearn=sklearn.__version__),
        runs={},
    )
    for seed in SEEDS:
        sample = training_sample(y[:a], seed)
        for variant, width in (("history", x.shape[1]), ("control", len(card["features"]))):
            key = f"{variant}_{seed}"
            print(f"Fitting {key} on {len(sample)} train rows", flush=True)
            train = lgb.Dataset(x[sample, :width], y[sample], feature_name=meta["features"][:width])
            booster = lgb.train(dict(PARAMS, seed=seed), train, num_boost_round=ROUNDS)
            path = out / (key + ".txt")
            booster.save_model(str(path))
            predictions = booster.predict(x[a:b, :width], num_threads=6)
            threshold, val_f1 = best_threshold(y[a:b], predictions)
            specification["runs"][key] = dict(
                model_sha256=digest(path), threshold=threshold,
                validation_f1=val_f1, train_rows=len(sample),
            )
            print(key, "validation F1", round(val_f1, 5), flush=True)
            del train, booster
            gc.collect()
    (out / "locked.json").write_text(json.dumps(specification, indent=2) + "\n")


def attempt_ids(raw, pattern_path, ids):
    """Attach attempt IDs only after fitting. Stream raw rows to bound memory."""
    matches = {}
    for index, attempt in enumerate(patterns.parse(pattern_path), 1):
        for row in attempt.rows:
            if row in matches:
                raise ValueError("ambiguous attempt membership")
            matches[row] = index
    by_id = {}
    with raw.open(encoding="utf-8") as f:
        next(f)
        for tx_id, row in enumerate(f):
            attempt = matches.pop(row.strip(), None)
            if attempt is not None:
                by_id[tx_id] = attempt
    if matches:
        raise ValueError("pattern rows missing from source")
    return np.fromiter((by_id.get(int(i), 0) for i in ids), dtype=np.int32)


def daily_picks(days, ids, scores, k):
    """Retrospective equal-capacity comparison. Ties break on tx_id."""
    selected = []
    for day in np.unique(days):
        group = np.flatnonzero(days == day)
        order = np.lexsort((ids[group], -scores[group]))
        selected.append(group[order[:k]])
    return np.concatenate(selected)


def performance(y, scores, threshold):
    summary = f1_at(y, scores, threshold)
    alerts = scores >= threshold
    tp = int(y[alerts].sum())
    return dict(summary, tp=tp, fp=int(alerts.sum()) - tp, fn=int(y.sum()) - tp,
                pr_auc=float(average_precision_score(y, scores)))


def measure(index, scores, threshold, attempts, reference):
    if not np.isfinite(scores).all() or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("invalid predictions")
    trimmed = ~index["tail"]
    y = index["y"][trimmed]
    p = scores[trimmed]
    ids = index["ids"][trimmed]
    days = index["days"][trimmed]
    groups = attempts[trimmed]
    if np.any((groups > 0) & (y != 1)):
        raise ValueError("pattern rows must be positive")
    positive = y == 1
    unlisted = positive & (groups == 0)
    hit = (p >= threshold) & positive
    baseline_hit = reference[trimmed] & positive

    def touched(rows):
        return int(len(np.unique(groups[rows][groups[rows] > 0])))

    budgets = {}
    for k in (50, 100, 250):
        reviewed = daily_picks(days, ids, p, k)
        tp = int(y[reviewed].sum())
        budgets[str(k)] = dict(
            reviewed=len(reviewed), tp=tp, precision=tp / len(reviewed),
            recall=tp / int(positive.sum()), unlisted_hits=int(unlisted[reviewed].sum()),
            attempts=touched(reviewed),
        )
    return dict(
        threshold=threshold, without_tail=performance(y, p, threshold),
        including_tail=performance(index["y"], scores, threshold),
        unlisted=int(unlisted.sum()), unlisted_hits=int((hit & unlisted).sum()),
        attempts=touched(positive), attempts_hit=touched(hit), budget=budgets,
        positives_gained=int((hit & ~baseline_hit).sum()),
        positives_lost=int((baseline_hit & ~hit).sum()),
    )


def evaluate(cache, raw, pattern_path, model_dir, out):
    meta = json.loads((cache / "matrix.json").read_text())
    spec = json.loads((out / "locked.json").read_text())
    if digest(raw) != meta["raw_sha256"] or spec["matrix"]["features"] != meta["features"]:
        raise ValueError("source or feature mismatch")
    if not meta["transfer"] and meta != spec["matrix"]:
        raise ValueError("test data differs from fitted experiment")
    if spec["tree_sha256"] != digest(model_dir / "model.txt") or spec["card_sha256"] != digest(model_dir / "model.json"):
        raise ValueError("baseline bundle changed")
    card = json.loads((model_dir / "model.json").read_text())
    n = meta["split"]["test"]["rows"]
    x = np.load(cache / "x.npy", mmap_mode="r")[-n:]
    with np.load(cache / "index.npz") as data:
        index = {name: data[name][-n:] for name in data.files}
    labels = attempt_ids(raw, pattern_path, index["ids"])
    print("Scoring frozen trees", raw.name, flush=True)
    baseline = lgb.Booster(model_file=str(model_dir / "model.txt"))
    if baseline.feature_name() != card["features"]:
        raise ValueError("unexpected baseline feature order")
    p = baseline.predict(x[:, :len(card["features"])], num_threads=6)
    pred = p >= card["threshold"]
    if not meta["transfer"]:
        saved = pl.read_csv(model_dir / "scores.csv").sort("tx_id")
        if not np.array_equal(saved["tx_id"].to_numpy(), np.arange(meta["split"]["train"]["rows"] +
                              meta["split"]["val"]["rows"] + n)):
            raise ValueError("invalid saved score IDs")
        frozen = saved["score"].to_numpy()[index["ids"]]
        if not np.allclose(p, frozen, atol=1e-6, rtol=0) or not np.array_equal(pred, frozen >= card["threshold"]):
            raise ValueError("baseline predictions do not match archived scores")
    # Summarise misses by method only after scoring. No labels or attempt
    # memberships enter the training matrix or influence the thresholds.
    codes = x[:, meta["features"].index("payment_format")]
    methods = dict(card["categories"]["payment_format"], unknown=-1)

    def describe(scores, threshold):
        metrics = measure(index, scores, threshold, labels, pred)
        breakdown = {}
        for method, code in methods.items():
            selected = (codes == code) & ~index["tail"]
            positives = selected & (index["y"] == 1)
            unlisted = positives & (labels == 0)
            hits = scores >= threshold
            if selected.any():
                breakdown[method] = dict(
                    positives=int(positives.sum()), tp=int((hits & positives).sum()),
                    alerts=int((hits & selected).sum()), unlisted=int(unlisted.sum()),
                    unlisted_hits=int((hits & unlisted).sum()),
                )
        return dict(metrics, by_method=breakdown)

    reports = {"baseline": describe(p, card["threshold"])}
    for key, run in spec["runs"].items():
        path = out / (key + ".txt")
        if digest(path) != run["model_sha256"]:
            raise ValueError(f"model changed after validation: {key}")
        booster = lgb.Booster(model_file=str(path))
        width = booster.num_feature()
        if booster.feature_name() != meta["features"][:width]:
            raise ValueError("unexpected challenger feature order")
        scores = booster.predict(x[:, :width], num_threads=6)
        reports[key] = describe(scores, run["threshold"])
        print(key, reports[key]["without_tail"], flush=True)
    averages = {}
    for model in ("control", "history"):
        seeds = [v for k, v in reports.items() if k.startswith(model + "_")]
        averages[model] = {}
        for metric in ("precision", "recall", "f1", "pr_auc", "alerts", "tp", "fp"):
            values = [s["without_tail"][metric] for s in seeds]
            averages[model][metric] = dict(mean=float(np.mean(values)), std=float(np.std(values)))
    return dict(dataset=raw.stem, matrix=meta, patterns_sha256=digest(pattern_path),
                locked_sha256=digest(out / "locked.json"), runs=reports, summary=averages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "fit", "evaluate"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="reference model directory")
    parser.add_argument("--raw", type=Path, help="IBM transactions CSV")
    parser.add_argument("--graph", type=Path, help="Rust graph feature CSV")
    parser.add_argument("--patterns", type=Path, help="IBM attempt list for evaluation only")
    parser.add_argument("--out", type=Path, help="separate research model directory")
    parser.add_argument("--transfer", action="store_true", help="prepare test rows only")
    args = parser.parse_args()
    if args.step == "prepare":
        if not args.raw or not args.graph:
            parser.error("prepare needs --raw and --graph")
        card = json.loads((args.models / "model.json").read_text())
        prepare(args.raw, args.graph, card, args.cache, args.transfer)
        return
    if not args.out or args.models.resolve() == args.out.resolve():
        parser.error("use --out with a separate research directory")
    if args.step == "fit":
        if (args.out / "locked.json").exists():
            parser.error("a locked experiment exists here, use a fresh --out directory")
        fit(args.cache, args.models, args.out)
    else:
        if not args.raw or not args.patterns:
            parser.error("evaluate needs --raw and --patterns")
        report = evaluate(args.cache, args.raw, args.patterns, args.models, args.out)
        target = args.out / (args.raw.stem + ".json")
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Saved", target)


if __name__ == "__main__":
    main()
