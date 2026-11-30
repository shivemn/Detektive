"""Rebuild the small graph network the Rust scorer's network tests run against.

    python scripts/make_network_fixture.py

Reads crates/score/tests/fixtures/sample.csv (the same fake transactions
the tree model's tests use) and writes into
crates/score/tests/fixtures/network/:

- network.safetensors and network.json: a network with every option on
  (ports, in/out weights, edge updates, the graph engine's features for every
  payment), trained briefly on the sample and kept small (16 wide) so the
  files stay small;
- scores.csv: PyTorch's own score for every payment.

The Rust test runs the sample through the graph engine and the network one
payment at a time, and must land on scores.csv. Rerun this only when the
network or its export change, and commit the result.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import torch

from detektive_ml.data import read_raw_csv
from detektive_ml.evaluate import best_threshold
from detektive_ml.gnn.data import build_stream
from detektive_ml.gnn.export import export, load
from detektive_ml.gnn.model import Options
from detektive_ml.gnn.sampler import Sampler
from detektive_ml.gnn.train import WINDOW, fit, predict

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "crates/score/tests/fixtures"
OUT = FIXTURES / "network"


def main() -> None:
    sample = FIXTURES / "sample.csv"
    with tempfile.TemporaryDirectory() as tmp:
        graph = Path(tmp) / "graph.csv"
        subprocess.run(
            ["cargo", "run", "--quiet", "--release", "-p", "detektive-graph", "--",
             str(sample), "--features", str(graph)],
            cwd=ROOT, check=True,
        )
        s = build_stream(read_raw_csv(sample), graph=pl.read_csv(graph))

    torch.manual_seed(0)
    options = Options(ports=True, directional=True, edge_update=True, graph="all")
    sampler = Sampler(s, WINDOW)
    model, _ = fit(s, sampler, seed=0, options=options, epochs=3, dim=16, batch=256, log=lambda m: None)
    everything = np.arange(s.n)
    scores = predict(model, s, sampler, everything)
    val = np.arange(s.val.start, s.val.stop)
    threshold, _ = best_threshold(s.y[val], scores[val])

    OUT.mkdir(parents=True, exist_ok=True)
    export(model, s, WINDOW, float(threshold), OUT, {"data": "fixture sample.csv"})
    again = predict(load(OUT, s.cardinality), s, sampler, everything)
    assert np.array_equal(scores, again), "the saved network scores differently"
    order = np.argsort(s.tx_ids)
    pl.DataFrame({"tx_id": s.tx_ids[order], "score": scores[order]}).write_csv(OUT / "scores.csv")
    alerts = int((scores >= threshold).sum())
    print(f"wrote {OUT}: {s.n} payments, threshold {threshold:.4f}, {alerts} at or above it")


if __name__ == "__main__":
    main()
