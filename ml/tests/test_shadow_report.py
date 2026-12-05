from datetime import datetime

import polars as pl
import pytest

from detektive_ml.shadow_report import compare, markdown, read_alerts, same_budget, wilson


def period() -> pl.DataFrame:
    # two days of six payments; tx 0-5 on the 1st, 6-11 on the 2nd
    n = 12
    return pl.DataFrame({
        "tx_id": pl.Series(range(n), dtype=pl.UInt32),
        "timestamp": [datetime(2022, 9, 1 + i // 6, 10, i) for i in range(n)],
        "src": [f"a{i}" for i in range(n)],
        "dst": [f"b{i}" for i in range(n)],
        "amount_paid": [100.0 + i for i in range(n)],
        "payment_currency": ["Rupee"] * n,
        "payment_format": ["ACH"] * n,
        "score": [0.9, 0.8, 0.7, 0.1, 0.05, 0.0, 0.6, 0.5, 0.5, 0.2, 0.1, 0.0],
        "is_laundering": [1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    }).with_columns(pl.col("timestamp").dt.date().alias("day"))


def rules() -> pl.DataFrame:
    # three alerts on day 1 (one shared with Detektive), one on day 2
    return pl.DataFrame({
        "tx_id": pl.Series([0, 3, 4, 10], dtype=pl.UInt32),
        "rule": ["large", "cash", "large", "many payees"],
        "outcome": ["confirmed", "dismissed", "confirmed", None],
    })


def test_detektive_raises_as_many_as_the_rules_each_day():
    ours = same_budget(period(), rules())
    # day 1: three alerts, its three best; day 2: one, and 0.5 ties go to the earlier payment
    assert ours.sort("tx_id")["tx_id"].to_list() == [0, 1, 2, 6]


def test_overlap_outcomes_and_truth():
    rec, review, daily = compare(period(), rules(), None, True, sample=10, seed=0)
    assert rec["alerts"] == {"rules": 4, "detektive": 4, "both": 1, "rules_only": 3, "detektive_only": 3}
    assert rec["rules_outcomes"] == {"confirmed": 2, "dismissed": 1, "open": 1}
    assert rec["both_confirmed"] == 1 and rec["rules_only_confirmed"] == 1
    # truth: laundering is 0, 2, 4, 7, 10; rules caught 0, 4, 10; Detektive 0, 2
    t = rec["truth"]
    assert t["laundering"] == 5
    assert t["caught"] == {"rules": 3, "detektive": 2, "either": 4, "both": 1}
    assert t["detektive_only_laundering"] == 1
    # only alerts the rules did not raise go up for review, with nothing filled in
    assert sorted(review["tx_id"].to_list()) == [1, 2, 6]
    assert review["outcome"].null_count() == 3
    assert daily["rules"].to_list() == [3, 1] and daily["both"].to_list() == [1, 0]
    by_rule = {r["rule"]: r for r in rec["per_rule"]}
    assert by_rule["large"]["alerts"] == 2 and by_rule["large"]["confirmed_and_raised"] == 1
    assert "Against the truth" in markdown({**rec, "from": "a", "until": "b", "model": "m", "alerts_file": "f"}, daily)


def test_a_reviewed_sample_becomes_an_estimate():
    reviewed = pl.DataFrame({"tx_id": ["1", "2", "6", "0"],
                             "outcome": ["Dismissed", "confirmed", " confirmed", "confirmed"]})
    rec, _, _ = compare(period(), rules(), reviewed, False, sample=10, seed=0)
    v = rec["detektive_only_review"]
    # tx 0 was raised by both, so it is not part of the sample's estimate
    assert (v["reviewed"], v["confirmed"]) == (3, 2)
    assert v["estimated_confirmed"] == pytest.approx(2.0)
    assert v["estimated_confirmed_95"][0] < 2.0 < v["estimated_confirmed_95"][1]


def test_wilson_interval():
    lo, hi = wilson(29, 100)
    assert lo == pytest.approx(0.2101, abs=1e-4) and hi == pytest.approx(0.3853, abs=1e-4)
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    assert wilson(0, 0) == (0.0, 1.0)


def test_alerts_by_reference_and_one_per_payment(tmp_path):
    alerts = tmp_path / "alerts.csv"
    alerts.write_text("reference,rule,outcome\nT1,large,dismissed\nT1,cash,Confirmed\nT2,large,\n")
    refs = tmp_path / "out_Trans.references.csv"
    refs.write_text("tx_id,reference\n0,T2\n1,T1\n")
    got = read_alerts(alerts, refs).sort("tx_id")
    assert got.to_dicts() == [
        {"tx_id": 0, "rule": "large", "outcome": None},
        {"tx_id": 1, "rule": "cash;large", "outcome": "confirmed"},
    ]
    with pytest.raises(SystemExit, match="--references"):
        read_alerts(alerts, None)
    alerts.write_text("reference,rule,outcome\nT9,large,\n")
    with pytest.raises(SystemExit, match="T9"):
        read_alerts(alerts, refs)


def test_outcomes_outside_the_three_stop_the_run(tmp_path):
    alerts = tmp_path / "alerts.csv"
    alerts.write_text("tx_id,rule,outcome\n1,large,escalated\n")
    with pytest.raises(SystemExit, match="escalated"):
        read_alerts(alerts, None)
