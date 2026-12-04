"""Scoring a model trained on one dataset under another's protocol."""

import json
import random

import numpy as np
import polars as pl
import pytest

from detektive_ml.adapters import HEADER
from detektive_ml.transfer import evaluate, f1_at


def test_f1_at_a_fixed_threshold():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.0])
    r = f1_at(y, p, 0.5)
    assert r == {"f1": 0.5, "precision": 0.5, "recall": 0.5, "alerts": 2}


def test_transfer_scores_under_the_target_split(tmp_path):
    rng = random.Random(0)
    header = HEADER
    rows = []
    for i in range(2000):
        minute = i * 7
        y = int(rng.random() < 0.05)
        rows.append(
            f"2022/09/{1 + minute // 1440:02d} {minute % 1440 // 60:02d}:{minute % 60:02d},"
            f"001,{i % 50:04X},002,{(i * 7) % 50:04X},5.00,US Dollar,5.00,US Dollar,ACH,{y}"
        )
    data = tmp_path / "x_Trans.csv"
    data.write_text(header + "\n" + "\n".join(rows) + "\n")
    labels = [int(r[-1]) for r in rows]
    # a perfect score file and a useless one
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    pl.DataFrame({"tx_id": range(2000), "score": [0.9 if y else 0.1 for y in labels]}).write_csv(good)
    pl.DataFrame({"tx_id": range(2000), "score": [0.5] * 2000}).write_csv(bad)
    models = tmp_path / "models"
    (models / "network").mkdir(parents=True)
    (models / "model.json").write_text(json.dumps({"threshold": 0.5}))
    (models / "network" / "network.json").write_text(json.dumps({"threshold": 0.95}))
    r = evaluate(data, models, {"trees": good, "network": bad})
    assert r["trees"]["as_shipped"]["f1"] == 1.0
    assert r["trees"]["pr_auc"] == 1.0
    # the network's 0.95 threshold flags nothing; recalibrating cannot rank a constant
    assert r["network"]["as_shipped"]["alerts"] == 0
    assert r["network"]["pr_auc"] == pytest.approx(r["network"]["base_rate"])
