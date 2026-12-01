"""Rebuild the drift fixtures the Rust drift monitor is checked against.

    python scripts/make_drift_fixture.py

Reads the scorer's test sample and its LightGBM scores
(crates/score/tests/fixtures/sample.csv and scores.csv), and writes beside
them:

- drift.json: the reference, from the sample's validation period, exactly as
  `detektive_ml.models.drift` makes one for a real model;
- drift_expected.json: PSI per feature, and PSI and KS of the score, for the
  whole sample against that reference, as Python computes them.

The Rust test runs the sample through the graph engine, the model and the
drift monitor, and must land on drift_expected.json. Rerun this only when the
sample, the model or the drift arithmetic change.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from detektive_ml.data import read_raw_csv
from detektive_ml.models.drift import compare, reference
from detektive_ml.models.graph_boost import build, join_graph

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "crates/score/tests/fixtures"


def main() -> None:
    sample = FIXTURES / "sample.csv"
    with tempfile.TemporaryDirectory() as tmp:
        graph = Path(tmp) / "graph.csv"
        subprocess.run(
            ["cargo", "run", "--quiet", "--release", "-p", "detektive-graph", "--",
             str(sample), "--features", str(graph)],
            cwd=ROOT, check=True,
        )
        df, names = join_graph(read_raw_csv(sample), graph)
    tx_ids = df["tx_id"].to_numpy()
    m = build(df, names, "both")
    # the fixture model predates the last graph features: keep its own, in its order
    card = json.loads((FIXTURES / "model.json").read_text())
    X = m.X[:, [m.names.index(f) for f in card["features"]]]

    by_id = dict(pl.read_csv(FIXTURES / "scores.csv").iter_rows())
    scores = np.array([by_id[t] for t in tx_ids])
    ref = reference(X[m.val], card["features"], scores[m.val], "validation")
    (FIXTURES / "drift.json").write_text(json.dumps(ref) + "\n")
    expected = compare(ref, X, scores)
    (FIXTURES / "drift_expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    seasonal = {f["name"] for f in ref["features"] if f["seasonal"]}
    worst = max(((k, v) for k, v in expected["features"].items() if k not in seasonal), key=lambda kv: kv[1])
    print(f"wrote {FIXTURES}/drift*.json: {expected['payments']} payments, "
          f"score PSI {expected['score_psi']:.4f}, KS {expected['score_ks']:.4f}, worst {worst[0]} {worst[1]:.4f}")


if __name__ == "__main__":
    main()
