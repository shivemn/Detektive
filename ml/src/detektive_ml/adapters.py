"""Other datasets, rewritten in IBM's transaction format.

Everything in Detektive reads IBM's eleven-column CSV: the graph engine, the
scorer, the training code. To run it on another dataset, the dataset is
rewritten into that format once, here, and the rest runs unchanged.

SAML-D (Oztas et al., 2023) is a second anti-money-laundering simulator,
built with specialists and independent of IBM's generator: 9.5 million
payments over about ten months, 0.1% laundering in 17 typologies.

    python -m detektive_ml.adapters saml-d ../data/raw/SAML-D.csv ../data/raw/SAML-D_Trans.csv

What changes on the way:

- **Time** keeps the date, hour and minute; IBM's format has no seconds, so
  payments in the same minute keep their original order.
- **Banks** become the bank's country (SAML-D gives a location, not a bank),
  so "same bank" means "same country".
- **Payment types and currencies** map onto IBM's names where one means the
  same thing. The rest take IBM names SAML-D does not use, one for one, so
  that every value stays distinct. The engine and the models treat these as
  labels, never as meanings (no exchange rates are applied anywhere), so the
  borrowed names change nothing in training on SAML-D. They do matter when a
  model trained on IBM data scores SAML-D, and the docs say so.
- **Amounts**: SAML-D gives one amount per payment, so it is both the amount
  paid and the amount received.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import polars as pl

HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)

SAML_FORMATS = {
    "ACH": "ACH",
    "Cheque": "Cheque",
    "Credit card": "Credit Card",
    "Cross-border": "Wire",
    "Cash Deposit": "Cash",
    # no IBM equivalent: borrowed names, kept distinct
    "Cash Withdrawal": "Reinvestment",
    "Debit card": "Bitcoin",
}

SAML_CURRENCIES = {
    "UK pounds": "UK Pound",
    "Euro": "Euro",
    "US dollar": "US Dollar",
    "Yen": "Yen",
    "Swiss franc": "Swiss Franc",
    "Indian rupee": "Rupee",
    "Mexican Peso": "Mexican Peso",
    # no IBM equivalent: borrowed names, kept distinct
    "Dirham": "Saudi Riyal",
    "Turkish lira": "Ruble",
    "Pakistani rupee": "Yuan",
    "Naira": "Brazil Real",
    "Moroccan dirham": "Shekel",
    "Albanian lek": "Canadian Dollar",
}


def saml_d(src: Path, out: Path) -> dict:
    lf = pl.scan_csv(
        src,
        schema_overrides={"Sender_account": pl.Utf8, "Receiver_account": pl.Utf8, "Amount": pl.Float64},
    )
    for column, mapping in [
        ("Payment_type", SAML_FORMATS),
        ("Payment_currency", SAML_CURRENCIES),
        ("Received_currency", SAML_CURRENCIES),
    ]:
        seen = lf.select(pl.col(column).unique()).collect()[column].to_list()
        unknown = set(seen) - set(mapping)
        if unknown:
            raise SystemExit(f"{column} has values this adapter does not know: {sorted(unknown)}")
    amount = pl.col("Amount").round(2).cast(pl.Utf8)
    rows = (
        lf.with_row_index("order")
        .with_columns(
            (pl.col("Date").str.replace_all("-", "/") + " " + pl.col("Time").str.slice(0, 5)).alias("ts")
        )
        # stable: payments in the same minute keep their order in the file
        .sort(["ts", "order"])
        .select(
            pl.col("ts").alias("Timestamp"),
            pl.col("Sender_bank_location").alias("From Bank"),
            pl.col("Sender_account").alias("Account"),
            pl.col("Receiver_bank_location").alias("To Bank"),
            pl.col("Receiver_account").alias("Account_1"),
            amount.alias("Amount Received"),
            pl.col("Received_currency").replace_strict(SAML_CURRENCIES).alias("Receiving Currency"),
            amount.alias("Amount Paid"),
            pl.col("Payment_currency").replace_strict(SAML_CURRENCIES).alias("Payment Currency"),
            pl.col("Payment_type").replace_strict(SAML_FORMATS).alias("Payment Format"),
            pl.col("Is_laundering").cast(pl.Utf8).alias("Is Laundering"),
        )
    )
    # IBM's header names both account columns "Account", which a data frame
    # cannot, so the header is written by hand and the rows after it
    body = out.with_suffix(".body")
    rows.sink_csv(body, include_header=False)
    with open(out, "wb") as f, open(body, "rb") as b:
        f.write((HEADER + "\n").encode())
        shutil.copyfileobj(b, f, 1 << 24)
    body.unlink()
    stats = (
        pl.scan_csv(out, infer_schema_length=0)
        .select(
            pl.len().alias("rows"),
            (pl.col("Is Laundering") == "1").sum().alias("laundering"),
            pl.col("Timestamp").first().alias("from"),
            pl.col("Timestamp").last().alias("to"),
        )
        .collect()
    )
    return stats.row(0, named=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Rewrite other datasets in IBM's transaction format.")
    sub = p.add_subparsers(dest="dataset", required=True)
    s = sub.add_parser("saml-d", help="SAML-D.csv from Kaggle")
    s.add_argument("src", type=Path)
    s.add_argument("out", type=Path)
    args = p.parse_args()
    print(saml_d(args.src, args.out))


if __name__ == "__main__":
    main()
