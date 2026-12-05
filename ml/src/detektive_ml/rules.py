"""A stand-in for a bank's own monitoring rules, for trying the shadow
comparison when there is no bank.

    python -m detektive_ml.rules data/raw/HI-Small_Trans.csv rule_alerts.csv \\
        --calibrate-until "2022-09-06 13:36" --from "2022-09-08 16:12" --outcomes-from-labels

In a pilot, the rule alerts come from the bank: its monitoring system's alerts
for the pilot period, each with the payment it was raised on and, once
investigated, what the investigation found. This module writes the same file
from rules of the kind most monitoring systems have. None of them looks at the
payment graph; they look at one payment, or at one account over one day:

- large: a payment above the large-payment line;
- cash: a cash payment above the cash line;
- structuring: an account's third or later payment in a day sitting just under
  the large-payment line (80-100% of it);
- pass-through: an account that pays out at least 90% of what it received the
  same day, with the day's inflow above the pass-through line. One alert per
  account and day, on its largest outgoing payment;
- many payees: an account paying 10 or more different accounts in a day. One
  alert per account and day, on the payment that reaches the tenth payee;
- cross-currency: a payment received in another currency, above the large-
  payment line's tenth.

Banks set such lines from volumes, not from outcomes, so that the team can
review what fires. The lines here are set the same way: as quantiles of the
amounts in a calibration period before the one being compared, and without
looking at any label. Amounts are compared in rupees, at the fixed rates the
replayer uses for its Indian view (crates/replay/src/india.rs). Those rates
are illustrative, not real ones.

With --outcomes-from-labels, every alert gets the outcome an investigation
would reach if it always found the truth: "confirmed" for laundering,
"dismissed" otherwise. That is only possible on synthetic data, and real
investigations are not that good. Without it, the outcome column is empty.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import polars as pl

from detektive_ml.data import load

# rupees per unit, as in crates/replay/src/india.rs (illustrative, fixed)
INR_PER_UNIT = {
    "Rupee": 1.0, "US Dollar": 80.0, "Euro": 80.0, "UK Pound": 92.0, "Swiss Franc": 82.0,
    "Yuan": 11.5, "Yen": 0.56, "Ruble": 1.3, "Canadian Dollar": 61.0, "Australian Dollar": 54.0,
    "Saudi Riyal": 21.3, "Shekel": 23.0, "Mexican Peso": 4.0, "Brazil Real": 15.4, "Bitcoin": 1_600_000.0,
}

# quantiles of the calibration period's amounts that set the lines
LARGE_Q = 0.9995
CASH_Q = 0.995
PASS_THROUGH_Q = 0.99
STRUCTURING_BAND = 0.8
STRUCTURING_COUNT = 3
PASS_THROUGH_SHARE = 0.9
MANY_PAYEES = 10

RULES = ("large", "cash", "structuring", "pass-through", "many payees", "cross-currency")


def with_rupees(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        (pl.col("amount_paid") * pl.col("payment_currency").replace_strict(INR_PER_UNIT)).alias("inr"),
        pl.col("timestamp").dt.date().alias("day"),
    )


def lines(calibration: pl.DataFrame) -> dict[str, float]:
    """The rules' amount lines, from a period before the one being compared."""
    if calibration.is_empty():
        raise ValueError("the calibration period is empty")
    inflow = calibration.group_by("dst", "day").agg(pl.col("inr").sum())["inr"]
    cash = calibration.filter(pl.col("payment_format") == "Cash")["inr"]
    return {
        "large": float(calibration["inr"].quantile(LARGE_Q)),
        "cash": float(cash.quantile(CASH_Q)) if cash.len() else float("inf"),
        "pass_through_inflow": float(inflow.quantile(PASS_THROUGH_Q)),
    }


def fire(df: pl.DataFrame, line: dict[str, float]) -> pl.DataFrame:
    """tx_id and rule for every alert the rules raise on `df`, one row per
    (payment, rule). A payment can be raised by more than one rule."""
    large, cash = line["large"], line["cash"]
    out = []

    out.append(df.filter(pl.col("inr") >= large).select("tx_id", pl.lit("large").alias("rule")))
    out.append(df.filter((pl.col("payment_format") == "Cash") & (pl.col("inr") >= cash))
               .select("tx_id", pl.lit("cash").alias("rule")))

    near = (
        df.filter((pl.col("inr") >= STRUCTURING_BAND * large) & (pl.col("inr") < large))
        .sort("timestamp", "tx_id")
        .with_columns(pl.int_range(1, pl.len() + 1).over("src", "day").alias("nth"))
    )
    out.append(near.filter(pl.col("nth") >= STRUCTURING_COUNT).select("tx_id", pl.lit("structuring").alias("rule")))

    inflow = df.group_by(pl.col("dst").alias("account"), "day").agg(pl.col("inr").sum().alias("in"))
    outgoing = df.join(inflow, left_on=["src", "day"], right_on=["account", "day"], how="inner")
    passing = (
        outgoing.with_columns(pl.col("inr").sum().over("src", "day").alias("out"))
        .filter((pl.col("in") >= line["pass_through_inflow"])
                & (pl.col("out") >= PASS_THROUGH_SHARE * pl.col("in")))
        .sort("inr", "tx_id", descending=[True, False])
        .unique(["src", "day"], keep="first")
    )
    out.append(passing.select("tx_id", pl.lit("pass-through").alias("rule")))

    payees = (
        df.sort("timestamp", "tx_id")
        .with_columns(pl.col("dst").is_first_distinct().over("src", "day").alias("new_payee"))
        .with_columns(pl.col("new_payee").cum_sum().over("src", "day").alias("payees"))
        .filter(pl.col("new_payee") & (pl.col("payees") == MANY_PAYEES))
    )
    out.append(payees.select("tx_id", pl.lit("many payees").alias("rule")))

    out.append(df.filter((pl.col("payment_currency") != pl.col("receiving_currency"))
                         & (pl.col("inr") >= large / 10))
               .select("tx_id", pl.lit("cross-currency").alias("rule")))

    return pl.concat(out).with_columns(pl.col("tx_id").cast(pl.UInt32)).sort("tx_id", "rule")


def alerts(df: pl.DataFrame, line: dict[str, float], outcomes_from_labels: bool) -> pl.DataFrame:
    """One alert per payment, naming every rule that raised it ("large;cash"),
    with an outcome column."""
    fired = fire(df, line).group_by("tx_id").agg(pl.col("rule").sort().str.join(";")).sort("tx_id")
    if outcomes_from_labels:
        labels = df.select(pl.col("tx_id").cast(pl.UInt32), "is_laundering")
        fired = fired.join(labels, on="tx_id").with_columns(
            pl.when(pl.col("is_laundering") == 1).then(pl.lit("confirmed")).otherwise(pl.lit("dismissed"))
            .alias("outcome")).drop("is_laundering")
    else:
        fired = fired.with_columns(pl.lit(None, pl.String).alias("outcome"))
    return fired


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("transactions", type=Path, help="an IBM-format *_Trans.csv, or the prepared Parquet")
    parser.add_argument("out", type=Path, help="where to write the alerts CSV")
    parser.add_argument("--calibrate-until", required=True,
                        help="the lines are set from the payments before this time (YYYY-MM-DD HH:MM)")
    parser.add_argument("--from", dest="start", help="raise alerts from this time on (default: --calibrate-until)")
    parser.add_argument("--until", help="and before this time (default: the end of the data)")
    parser.add_argument("--outcomes-from-labels", action="store_true",
                        help="fill each alert's outcome from the data's label (synthetic data only)")
    args = parser.parse_args()

    def when(s: str) -> datetime:
        return datetime.strptime(s, "%Y-%m-%d %H:%M")

    df = with_rupees(load(args.transactions))
    cut = when(args.calibrate_until)
    start = when(args.start) if args.start else cut
    if start < cut:
        raise SystemExit("--from is before --calibrate-until: the rules would be tuned on the period they are judged on")
    line = lines(df.filter(pl.col("timestamp") < cut))
    period = df.filter(pl.col("timestamp") >= start)
    if args.until:
        period = period.filter(pl.col("timestamp") < when(args.until))

    out = alerts(period, line, args.outcomes_from_labels)
    out.write_csv(args.out)
    days = period["day"].n_unique()
    per_rule = fire(period, line).group_by("rule").len().sort("rule")
    print(f"lines (rupees): {json.dumps({k: round(v) for k, v in line.items()})}")
    print(f"{out.height:,} alerts over {days} days ({out.height / max(days, 1):,.0f} a day) -> {args.out}")
    for rule, n in per_rule.iter_rows():
        print(f"  {rule}: {n:,}")


if __name__ == "__main__":
    main()
