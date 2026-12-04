import json
import random
from datetime import datetime, timedelta

import polars as pl

from detektive_ml.inject import (
    SHAPES,
    VARIANTS,
    Payment,
    from_row,
    onto,
    plant,
    settle,
    shape,
    span,
    transform,
)

ROW = "2022/09/02 10:15,010,A1,020,B1,100.00,US Dollar,100.00,US Dollar,ACH,1"


def attempt():
    t = datetime(2022, 9, 2, 10, 15)
    a, b, c = ("010", "A1"), ("020", "B1"), ("030", "C1")
    return [
        Payment(t, a, b, 100.0, "US Dollar", 100.0, "US Dollar", "ACH"),
        Payment(t + timedelta(hours=5), b, c, 95.0, "US Dollar", 95.0, "US Dollar", "ACH"),
        Payment(t + timedelta(hours=9), c, a, 90.0, "US Dollar", 90.0, "US Dollar", "ACH"),
    ]


def test_rows_round_trip():
    assert from_row(ROW).row() == ROW


def test_slower_doubles_every_gap_and_keeps_the_start():
    ps = transform("slower", attempt())
    assert ps[0].ts == datetime(2022, 9, 2, 10, 15)
    assert span(ps) == timedelta(hours=18)


def test_smaller_and_cheque_change_only_what_they_say():
    small = transform("smaller", attempt())
    assert [p.paid for p in small] == [10.0, 9.5, 9.0]
    assert [p.format for p in small] == ["ACH"] * 3
    cheque = transform("cheque", attempt())
    assert {p.format for p in cheque} == {"Cheque"}
    assert [p.paid for p in cheque] == [100.0, 95.0, 90.0]


def test_onto_maps_accounts_one_for_one():
    ps = onto(attempt(), [("1", "x"), ("2", "y"), ("3", "z")])
    # A -> B -> C -> A stays a cycle on the new accounts
    assert [(p.src, p.dst) for p in ps] == [
        (("1", "x"), ("2", "y")),
        (("2", "y"), ("3", "z")),
        (("3", "z"), ("1", "x")),
    ]


def test_settle_keeps_time_of_day_and_gaps():
    ps = settle(attempt(), datetime(2022, 9, 8))
    assert ps[0].ts == datetime(2022, 9, 8, 10, 15)
    assert span(ps) == timedelta(hours=9)


def test_new_shapes_have_their_structure():
    rng = random.Random(1)
    template = from_row(ROW)
    accounts = [("9", f"n{i}") for i in range(16)]
    chain = shape("chain", rng, template, accounts)
    assert all(a.dst == b.src for a, b in zip(chain, chain[1:]))
    assert all(b.paid < a.paid for a, b in zip(chain, chain[1:]))
    tree = shape("tree", rng, template, accounts)
    assert len(tree) == 12 and len({p.src for p in tree}) == 4
    clique = shape("clique", rng, template, accounts)
    assert len(clique) == 20 and len({(p.src, p.dst) for p in clique}) == 20


def test_plant_appends_after_the_original_rows(tmp_path):
    header = (
        "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
        "Amount Paid,Payment Currency,Payment Format,Is Laundering"
    )
    rows, rng = [], random.Random(0)
    start = datetime(2022, 9, 1)
    for i in range(3000):
        t = start + timedelta(minutes=5 * i)
        a, b = rng.randrange(200), rng.randrange(200)
        rows.append(
            f"{t:%Y/%m/%d %H:%M},001,{a:04X},002,{b:04X},5.00,US Dollar,5.00,US Dollar,Wire,0"
        )
    trans = tmp_path / "t_Trans.csv"
    trans.write_text(header + "\n" + "\n".join(rows) + "\n")
    patterns = tmp_path / "t_Patterns.txt"
    patterns.write_text(
        "BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops\n"
        "2022/09/02 10:15,010,L1,020,L2,100.00,US Dollar,100.00,US Dollar,ACH,1\n"
        "2022/09/02 15:15,020,L2,030,L3,95.00,US Dollar,95.00,US Dollar,ACH,1\n"
        "2022/09/02 19:15,030,L3,010,L1,90.00,US Dollar,90.00,US Dollar,ACH,1\n"
        "END LAUNDERING ATTEMPT - CYCLE\n"
    )
    models = tmp_path / "models"
    models.mkdir()
    (models / "model.json").write_text(
        json.dumps(
            {"split": {"val_start": "2022-09-05 00:00:00", "sparse_tail_start": "2022-09-11 00:00:00"}}
        )
    )
    out = tmp_path / "out"
    summary = plant(trans, patterns, out, models, per_variant=3)

    lines = (out / "HI-Small-planted_Trans.csv").read_text().splitlines()
    assert lines[: len(rows) + 1] == [header, *rows]
    log = pl.read_csv(out / "planted.csv")
    assert log["tx_id"].to_list() == list(range(3000, 3000 + summary["planted_payments"]))
    assert set(log["variant"]) == set(VARIANTS)
    planted = [from_row(r) for r in lines[len(rows) + 1 :]]
    assert all(datetime(2022, 9, 6) <= p.ts < datetime(2022, 9, 11) for p in planted)
    # planted on ordinary accounts that were busy in the period, never reused
    accounts = {a for p in planted for a in (p.src, p.dst)}
    assert all(a[0] in {"001", "002"} for a in accounts)
    per_attempt = {}
    for (v, i), p in zip(zip(log["variant"], log["attempt"]), planted):
        per_attempt.setdefault((v, i), set()).update([p.src, p.dst])
    groups = list(per_attempt.values())
    assert sum(len(g) for g in groups) == len(set().union(*groups))
    assert set(SHAPES) <= set(log["kind"])
