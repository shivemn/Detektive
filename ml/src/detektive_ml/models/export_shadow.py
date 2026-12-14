"""Export two validation-selected challengers for the ordered shadow consumer."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from detektive_ml.models.export import _ensemble, match_nodes, onnx_scores, round_thresholds_down, to_onnx
from detektive_ml.models.history_experiment import digest
from detektive_ml.models.non_ach import feature_indices


def convert(path, sha, features, x, threshold, out):
    if digest(path) != sha:
        raise ValueError(f"weights differ from lock: {path}")
    model = lgb.Booster(model_file=str(path))
    if model.feature_name() != features:
        raise ValueError("feature order differs from fitted model")
    onnx = to_onnx(model, len(features))
    round_thresholds_down(onnx, model)
    # Preserve the trained NaN branch on every split. No zero-as-missing models.
    missing = _ensemble(onnx)["nodes_missing_value_tracks_true"].ints
    for i, node in match_nodes(onnx, model):
        if "split_feature" in node:
            if node["missing_type"] == "Zero":
                raise ValueError("unsupported zero-as-missing split")
            missing[i] = int(node["default_left"] if node["missing_type"] == "NaN"
                             else 0 <= node["threshold"])
    expected = model.predict(x, num_threads=2)
    actual = onnx_scores(onnx, x)
    error = float(np.abs(expected - actual).max())
    if not error <= 1e-5 or np.any((actual >= threshold) != (expected >= threshold)):
        raise ValueError(f"ONNX validation failed for {path}, max error {error}")
    out.write_bytes(onnx.SerializeToString())
    return dict(features=features, threshold=threshold, sha256=digest(out),
                source_sha256=sha, checked=len(x), max_error=error)


def export(reference, history, specialist, hi, out):
    hist = json.loads((history / "locked.json").read_text())
    spec = json.loads((specialist / "locked.json").read_text())
    card = json.loads((reference / "model.json").read_text())
    meta = hist["matrix"]
    if digest(reference / "model.json") != hist["card_sha256"]:
        raise ValueError("reference card differs from training")
    if meta != spec["source"] or meta != json.loads((hi / "matrix.json").read_text()):
        raise ValueError("inconsistent training manifests")
    names = meta["features"]
    cols = feature_indices(names)
    if names[:30] != card["features"] or [names[j] for j in cols] != spec["inputs"]:
        raise ValueError("model schemas do not match")
    a = meta["split"]["train"]["rows"]
    b = a + meta["split"]["val"]["rows"]
    x = np.load(hi / "x.npy", mmap_mode="r")[a:b]
    # Sample validation only, including every positive and both ends of the interval.
    with np.load(hi / "index.npz") as index:
        y = index["y"][a:b]
    sample = np.unique(np.r_[np.arange(0, len(x), 32), len(x) - 1, np.flatnonzero(y)])
    x = x[sample]
    non_ach = x[x[:, names.index("payment_format")] > 0][:, cols]
    winner = max((k for k in hist["runs"] if k.startswith("history_")),
                 key=lambda k: hist["runs"][k]["validation_f1"])
    selected = spec["selected"]
    h, s = hist["runs"][winner], spec["runs"][selected]
    out.mkdir(parents=True, exist_ok=False)
    bundle = dict(version=1, categories=card["categories"], reference_sha256=hist["card_sha256"])
    bundle["history"] = dict(name=winner, **convert(
        history / f"{winner}.txt", h["model_sha256"], names, x, h["threshold"], out / "history.onnx"))
    bundle["specialist"] = dict(name=f"specialist_{selected}", **convert(
        specialist / f"specialist_{selected}.txt", s["sha256"], spec["inputs"],
        non_ach, s["threshold"], out / "specialist.onnx"))
    (out / "shadow.json").write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")
    for role in ("history", "specialist"):
        m = bundle[role]
        print(m["name"], m["checked"], m["max_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "history", "specialist", "hi", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    export(**vars(parser.parse_args()))
