"""The tree method on Elliptic-shaped files."""

import numpy as np
import polars as pl

from detektive_ml.elliptic import neighbourhood, run


def elliptic_files(tmp_path, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(1, 50, n))
    illicit = rng.random(n) < 0.1
    local = rng.normal(size=(n, 93)) + illicit[:, None] * 0.8
    agg = rng.normal(size=(n, 72))
    tx = np.arange(1000, 1000 + n)
    feats = np.column_stack([tx, step, local, agg])
    np.savetxt(tmp_path / "elliptic_txs_features.csv", feats, delimiter=",", fmt="%.6g")
    cls = np.where(illicit, "1", np.where(rng.random(n) < 0.5, "2", "unknown"))
    pl.DataFrame({"txId": tx, "class": cls}).write_csv(tmp_path / "elliptic_txs_classes.csv")
    # edges only inside a time step, as in the real data
    src, dst = [], []
    for t in np.unique(step):
        ids = tx[step == t]
        for _ in range(len(ids)):
            a, b = rng.choice(ids, 2)
            if a != b:
                src.append(a)
                dst.append(b)
    pl.DataFrame({"txId1": src, "txId2": dst}).write_csv(tmp_path / "elliptic_txs_edgelist.csv")


def test_elliptic_neighbourhood_counts(tmp_path):
    feats = pl.DataFrame({"tx": [1, 2, 3], "local_1": [1.0, 2.0, 4.0]})
    edges = pl.DataFrame({"src": [1, 1, 2], "dst": [2, 3, 3]})
    g = neighbourhood(feats, edges).sort("tx")
    assert g["out_degree"].to_list() == [2, 1, 0]
    assert g["in_degree"].to_list() == [0, 1, 2]
    assert g["out_reach_2"].to_list() == [1, 0, 0]
    assert g["out_mean_local_1"].to_list()[0] == 3.0
    assert g["in_mean_local_1"].to_list()[2] == 1.5


def test_elliptic_runs_end_to_end(tmp_path):
    elliptic_files(tmp_path)
    r = run(tmp_path, seeds=(0,), out=tmp_path / "results", rounds=60)
    assert set(r["sets"]) == {"LF", "AF", "LF+G"}
    # the planted signal is easy to find
    assert r["sets"]["LF"]["f1"]["mean"] > 50
    assert list((tmp_path / "results").glob("elliptic__trees__*.json"))
