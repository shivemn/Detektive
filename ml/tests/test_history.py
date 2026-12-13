from datetime import datetime, timedelta

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
import pytest

from detektive_ml.models.history import history_features
from detektive_ml.models.history_experiment import daily_picks, measure, training_sample


def stream():
    return pl.DataFrame({
        "tx_id": [0, 1, 2, 3, 4, 5],
        "timestamp": [datetime(2022, 1, 1) + timedelta(minutes=m) for m in (0, 0, 60, 61, 1440, 1441)],
        "src": ["A", "B", "A", "Z", "A", "A"],
        "dst": ["B", "C", "B", "Z", "X", "X"],
        "payment_currency": ["USD", "EUR", "EUR", "USD", "EUR", "USD"],
        "receiving_currency": ["EUR", "EUR", "EUR", "USD", "EUR", "USD"],
        "amount_paid": [5., 7., 6., 1., 6., 9.],
        "amount_received": [6., 7., 6., 1., 6., 9.],
        "payment_format": ["ACH", "wire", "ACH", "wire", "ACH", "ACH"],
        "is_laundering": [1, 1, 0, 0, 0, 1],
    })


def test_prefix_invariance_and_labels():
    df = stream()
    x = history_features(df)
    for k in range(1, len(df)):
        assert_frame_equal(x.head(k), history_features(df.head(k).drop("is_laundering")))
    assert x.width == 24
    assert all(dtype == pl.Float32 for dtype in x.dtypes)


def test_transfer_matches_received_currency_and_only_past_events():
    x = history_features(stream())
    assert x["src_in_minutes"][1] == 0
    assert x["src_in_same_method"][1] == 0
    assert x["src_in_log_amount_delta"][1] == pytest.approx(np.log(8 / 7))
    assert np.isnan(x["src_out_log_amount_delta"][2])  # different currencies
    assert x["src_out_same_peer"][2] == 1
    assert x["dst_in_same_peer"][2] == 1
    assert x["dst_out_minutes"][2] == 60
    for prefix in ("src_out", "src_in", "dst_in", "dst_out"):
        assert x[prefix + "_count_1h"][3] == 0  # first self-transfer
        assert np.isnan(x[prefix + "_minutes"][3])


def test_window_boundaries():
    x = history_features(stream())
    assert x["src_out_count_1h"][2] == 1
    assert x["src_out_count_24h"][4] == 2
    assert x["src_out_count_24h"][5] == 2  # event at minute zero expired


def test_reject_wrong_tie_order_and_missing_keys():
    with pytest.raises(ValueError, match="order"):
        history_features(stream()[[1, 0, 2]])
    with pytest.raises(ValueError, match="missing"):
        history_features(stream().with_columns(pl.lit(None).alias("src")))


def test_sampling_keeps_every_positive_and_is_repeatable():
    labels = np.arange(1000) % 10 == 0
    rows = training_sample(labels, 0)
    np.testing.assert_array_equal(rows, training_sample(labels, 0))
    assert labels[rows].sum() == labels.sum()
    assert len(rows) < len(labels)


def test_budget_ties_break_by_file_id_each_day():
    ids = np.array([9, 2, 1, 3])
    days = np.array([5, 5, 6, 6])
    selected = daily_picks(days, ids, np.array([0.9, 0.9, 0.1, 0.2]), 1)
    np.testing.assert_array_equal(ids[selected], [2, 3])


def test_frozen_threshold_tail_and_attempts_are_evaluation_only():
    index = {
        "ids": np.arange(5), "days": np.arange(5), "tail": np.arange(5) == 4,
        "y": np.array([0, 1, 0, 1, 1]),
    }
    scores = np.array([0.1, 0.3, 0.4, 0.6, 0.9])
    baseline = np.array([False, True, False, False, True])
    report = measure(index, scores, 0.5, np.array([0, 1, 0, 0, 2]), baseline)
    assert report["without_tail"]["tp"] == 1
    assert report["including_tail"]["tp"] == 2
    assert report["unlisted_hits"] == 1
    assert report["attempts_hit"] == 0
    assert report["positives_lost"] == report["positives_gained"] == 1
    assert report["budget"]["50"]["reviewed"] == 4
    with pytest.raises(ValueError, match="invalid predictions"):
        measure(index, scores * np.nan, 0.5, np.zeros(5), baseline)
