from datetime import datetime

import polars as pl

from detektive_ml.rules import alerts, fire, lines, with_rupees


def payments(rows) -> pl.DataFrame:
    """(minute, src, dst, amount, format, paid currency, received currency, label)"""
    return with_rupees(pl.DataFrame(
        [(i, datetime(2022, 9, 2, 9, m), s, d, a, a, f, pc, rc, lab)
         for i, (m, s, d, a, f, pc, rc, lab) in enumerate(rows)],
        schema=["tx_id", "timestamp", "src", "dst", "amount_paid", "amount_received", "payment_format",
                "payment_currency", "receiving_currency", "is_laundering"],
        orient="row",
    ))


LINES = {"large": 1000.0, "cash": 500.0, "pass_through_inflow": 300.0}


def rules_of(df) -> dict[int, set[str]]:
    out: dict[int, set[str]] = {}
    for tx, rule in fire(df, LINES).iter_rows():
        out.setdefault(tx, set()).add(rule)
    return out


def test_each_rule_fires_on_what_it_describes():
    rows = [
        (0, "big", "x", 1500, "ACH", "Rupee", "Rupee", 0),     # large
        (1, "c", "x", 600, "Cash", "Rupee", "Rupee", 0),        # cash
        (2, "s", "x", 850, "ACH", "Rupee", "Rupee", 1),         # structuring, 1st near the line
        (3, "s", "y", 900, "ACH", "Rupee", "Rupee", 1),         # 2nd
        (4, "s", "z", 950, "ACH", "Rupee", "Rupee", 1),         # 3rd: fires
        (5, "in", "p", 400, "ACH", "Rupee", "Rupee", 0),        # p receives 400...
        (6, "p", "q", 200, "ACH", "Rupee", "Rupee", 0),         # ...and pays out 200
        (7, "p", "r", 190, "ACH", "Rupee", "Rupee", 0),         # and 190: 97.5%, alert on the larger
        (8, "fx", "x", 1, "ACH", "US Dollar", "Euro", 0),       # cross-currency, 80 rupees: under 100
        (9, "fx", "y", 2, "ACH", "US Dollar", "Euro", 0),       # 160 rupees: over a tenth of large
    ]
    got = rules_of(payments(rows))
    assert got[0] == {"large"}
    assert got[1] == {"cash"}
    assert got[4] == {"structuring"} and 2 not in got and 3 not in got
    assert got[6] == {"pass-through"} and 7 not in got
    assert got[9] == {"cross-currency"} and 8 not in got


def test_many_payees_fires_once_on_the_tenth():
    rows = [(m, "fan", f"r{m % 12}", 10, "ACH", "Rupee", "Rupee", 0) for m in range(14)]
    rows.insert(3, (3, "fan", "r0", 10, "ACH", "Rupee", "Rupee", 0))  # a repeat payee does not count
    got = rules_of(payments(rows))
    fired = [tx for tx, r in got.items() if "many payees" in r]
    assert len(fired) == 1
    df = payments(rows)
    assert df.filter(pl.col("tx_id") == fired[0])["dst"][0] == "r9"


def test_lines_come_from_amounts_and_outcomes_from_labels():
    rows = [(m, f"a{m}", f"b{m}", 10 + m, "Cash" if m % 2 else "ACH", "Rupee", "Rupee", int(m % 3 == 0))
            for m in range(50)]
    df = payments(rows)
    line = lines(df)
    assert 50 < line["large"] <= 59 and line["cash"] <= 59
    out = alerts(df, {"large": 55.0, "cash": 1e9, "pass_through_inflow": 1e9}, outcomes_from_labels=True)
    assert out["tx_id"].to_list() == [45, 46, 47, 48, 49]
    assert out["outcome"].to_list() == ["confirmed", "dismissed", "dismissed", "confirmed", "dismissed"]
    assert alerts(df, line, outcomes_from_labels=False)["outcome"].null_count() > 0
