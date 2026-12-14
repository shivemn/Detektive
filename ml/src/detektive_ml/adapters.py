"""Other datasets, rewritten in IBM's transaction format.

Everything in Detektive reads IBM's eleven-column CSV: the graph engine, the
scorer, the training code. To run it on another dataset, the dataset is
rewritten into that format once, here, and the rest runs unchanged.

A bank's own export goes through `mapped`, with a small TOML file naming its
columns and translating its values (adapters/example-bank.toml is a worked
example, and docs/pilot.md walks through one):

    python -m detektive_ml.adapters mapped export.csv adapters/my-bank.toml out_Trans.csv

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
import hashlib
import hmac
import json
import os
import shutil
import tomllib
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


IBM_FORMATS = {"ACH", "Cheque", "Credit Card", "Cash", "Wire", "Bitcoin", "Reinvestment"}
IBM_CURRENCIES = {
    "US Dollar", "Euro", "UK Pound", "Yen", "Swiss Franc", "Rupee", "Yuan", "Ruble",
    "Canadian Dollar", "Australian Dollar", "Brazil Real", "Mexican Peso", "Shekel",
    "Saudi Riyal", "Bitcoin",
}  # fmt: skip


def pseudonyms(values: list[str], salt: bytes) -> dict[str, str]:
    """Account numbers replaced by keyed hashes: the same account always gets
    the same name, and without the salt nobody can go back."""
    return {v: hmac.new(salt, v.encode(), hashlib.sha256).hexdigest()[:16] for v in values}


def mapped(src: Path, mapping: Path, out: Path) -> dict:
    """Any payment export, rewritten by a mapping file (see
    adapters/example-bank.toml). Refuses, rather than guesses, when a value
    has no mapping."""
    m = tomllib.loads(mapping.read_text(encoding="utf-8"))
    cols, defaults = m["columns"], m.get("defaults", {})
    for need in ("timestamp", "sender", "receiver", "amount"):
        if need not in cols:
            raise SystemExit(f"{mapping}: [columns] needs '{need}'")
    df = pl.read_csv(src, infer_schema_length=0)
    missing = sorted({c for k, c in cols.items() if k != "timestamp_format"} - set(df.columns))
    if missing:
        raise SystemExit(f"{src} has no column(s) {missing}; it has {df.columns}")

    def column(key: str, default: str) -> pl.Expr:
        return pl.col(cols[key]) if key in cols else pl.lit(defaults.get(key, default))

    def mapped_values(key: str, table: str, allowed: set[str], default: str) -> pl.Expr:
        expr = column(key, default).str.strip_chars()
        mapping_table = m.get(table, {})
        values = set(df.select(expr.alias("v"))["v"].drop_nulls().unique().to_list())
        unknown = sorted(v for v in values if v not in mapping_table and v not in allowed)
        if unknown:
            raise SystemExit(f"{src}: {key} values with no entry in [{table}]: {unknown[:20]}")
        bad = sorted(set(mapping_table.values()) - allowed)
        if bad:
            raise SystemExit(f"{mapping}: [{table}] maps to names Detektive does not know: {bad}")
        return expr.replace(mapping_table)

    fmt = cols.get("timestamp_format", "%Y-%m-%d %H:%M:%S")
    raw_ts = pl.col(cols["timestamp"]).str.strip_chars()
    if fmt == "epoch":
        ts = pl.from_epoch(raw_ts.cast(pl.Int64), time_unit="s")
    elif fmt == "epoch_ms":
        ts = pl.from_epoch(raw_ts.cast(pl.Int64), time_unit="ms")
    else:
        ts = raw_ts.str.strptime(pl.Datetime, fmt, strict=False)

    rows = df.with_row_index("order").select(
        "order",
        ts.alias("ts"),
        column("sender_bank", "0").alias("src_bank"),
        pl.col(cols["sender"]).str.strip_chars().alias("src"),
        column("receiver_bank", "0").alias("dst_bank"),
        pl.col(cols["receiver"]).str.strip_chars().alias("dst"),
        pl.col(cols["amount"]).str.replace_all(",", "").cast(pl.Float64, strict=False).alias("amount"),
        mapped_values("currency", "currencies", IBM_CURRENCIES, "Rupee").alias("currency"),
        mapped_values("method", "methods", IBM_FORMATS, "ACH").alias("method"),
        (
            column("label", "0")
            .str.strip_chars()
            .replace({k: str(v) for k, v in m.get("labels", {}).items()})
            .cast(pl.Int8, strict=False)
            if "label" in cols
            else pl.lit(0, dtype=pl.Int8)
        ).alias("label"),
        (pl.col(cols["reference"]).str.strip_chars() if "reference" in cols else pl.lit(None, pl.String))
        .alias("reference"),
    )
    dropped = {
        "unreadable time": rows["ts"].null_count(),
        "no sender or receiver": rows.filter(
            pl.col("src").is_null() | pl.col("dst").is_null() | (pl.col("src") == "") | (pl.col("dst") == "")
        ).height,
        "unreadable amount": rows.filter(pl.col("amount").is_null() | (pl.col("amount") < 0)).height,
        "unreadable label": rows["label"].null_count(),
    }
    rows = rows.drop_nulls(["ts", "src", "dst", "amount", "label"]).filter(
        (pl.col("src") != "") & (pl.col("dst") != "") & (pl.col("amount") >= 0)
    )
    if m.get("privacy", {}).get("hash_accounts", False):
        salt = os.environ.get("DETEKTIVE_SALT", "").encode()
        if len(salt) < 16:
            raise SystemExit("hash_accounts needs a secret of 16 or more characters in DETEKTIVE_SALT")
        names = pseudonyms(
            pl.concat([rows["src"], rows["dst"]]).unique().to_list(),
            salt,
        )
        rows = rows.with_columns(pl.col("src").replace_strict(names), pl.col("dst").replace_strict(names))
    rows = rows.sort(["ts", "order"])
    references = None
    if "reference" in cols:
        # the bank's own id for each payment, against the tx_id the replayer
        # will give it (its row number), so the bank's alerts can be matched
        repeated = rows.filter(pl.col("reference").is_duplicated())["reference"].unique().sort()
        if repeated.len():
            raise SystemExit(f"{src}: references used more than once: {repeated.head(20).to_list()}")
        references = out.with_name(out.stem + ".references.csv")
        rows.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("tx_id"), "reference").write_csv(references)
    amount = pl.col("amount").round(2).cast(pl.Utf8)
    out_rows = rows.select(
        pl.col("ts").dt.strftime("%Y/%m/%d %H:%M"),
        "src_bank",
        "src",
        "dst_bank",
        "dst",
        amount.alias("received"),
        pl.col("currency").alias("received_currency"),
        amount.alias("paid"),
        "currency",
        "method",
        pl.col("label").cast(pl.Utf8),
    )
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(HEADER + "\n")
        out_rows.write_csv(f, include_header=False)
    return {
        "read": df.height,
        "written": out_rows.height,
        "dropped": {k: v for k, v in dropped.items() if v},
        "labelled": int(rows["label"].sum()),
        "hashed": bool(m.get("privacy", {}).get("hash_accounts", False)),
        "references": str(references) if references else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Rewrite other datasets in IBM's transaction format.")
    sub = p.add_subparsers(dest="dataset", required=True)
    s = sub.add_parser("saml-d", help="SAML-D.csv from Kaggle")
    s.add_argument("src", type=Path)
    s.add_argument("out", type=Path)
    b = sub.add_parser("mapped", help="any CSV export, with a mapping file")
    b.add_argument("src", type=Path)
    b.add_argument("mapping", type=Path, help="a TOML mapping, like adapters/example-bank.toml")
    b.add_argument("out", type=Path)
    args = p.parse_args()
    if args.dataset == "saml-d":
        print(saml_d(args.src, args.out))
    else:
        print(json.dumps(mapped(args.src, args.mapping, args.out), indent=2))


if __name__ == "__main__":
    main()
