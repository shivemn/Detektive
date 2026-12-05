"""Shadow scores against a bank's own rule alerts, at the same daily volume.

    python -m detektive_ml.shadow_report data/raw/HI-Small_Trans.csv rule_alerts.csv \\
        --clickhouse http://localhost:8123 --from "2022-09-08 16:12" --out results/shadow

A team can only investigate so many alerts a day, and the bank's rules already
fill that day. So the question a pilot answers is not "is the model good" but:
if the same team had worked Detektive's alerts instead of the rules', the same
number each day, what would it have found?

For every day of the period, the rules raised some number of alerts. Detektive
raises the same number that day: the payments it scored highest. The report
then sets out what the two lists share and where they differ.

What is known about each list is not the same, and the report keeps the two
apart:

- The rules' alerts were investigated, so the bank knows how many were
  confirmed. That is the outcome column of the alerts file.
- Detektive's alerts that the rules also raised share those outcomes.
- Detektive's other alerts were never investigated: in shadow mode nobody saw
  them. Their worth is the unknown the pilot is for. The report writes a
  random sample of them to review.csv. Once analysts have filled in its
  outcome column, `--reviewed review.csv` turns the sample into an estimate,
  with a 95% interval, of how many confirmed cases the whole of them hold.

On synthetic data the truth is known for every payment, and `--truth` adds it,
so the estimate can be checked against what it estimates.

Outcomes are "confirmed" (the investigation found it suspicious, whatever the
next step was), "dismissed", or empty while still open. The alerts file has a
tx_id column, or a reference column matched through the references file the
export adapter writes (adapters.py), and a rule column.
"""

import argparse
import json
import math
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import polars as pl

from detektive_ml.data import load

OUTCOMES = ("confirmed", "dismissed")
SAMPLE = 100


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion seen as k of n (Wilson's, which behaves
    at 0 and at n, where the textbook one does not)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def scores_from_clickhouse(url: str, model: str | None, user: str, password: str) -> tuple[pl.DataFrame, str]:
    """Every payment's score for one model, from the store's scores table.
    A payment scored twice (a restart) keeps its latest score."""
    def query(sql: str, params: dict[str, str], fmt: str) -> bytes:
        q = {"query": f"{sql} FORMAT {fmt}", **{f"param_{k}": v for k, v in params.items()}}
        req = urllib.request.Request(f"{url.rstrip('/')}/?{urllib.parse.urlencode(q)}",
                                     headers={"X-ClickHouse-User": user, "X-ClickHouse-Key": password})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    models = query("SELECT model, count() FROM detektive.scores GROUP BY model ORDER BY model", {}, "JSONCompact")
    found = {m: int(n) for m, n in json.loads(models)["data"]}
    if not found:
        raise SystemExit("the scores table is empty: was the consumer run with --scores-topic and the store with it too?")
    if model is None:
        if len(found) > 1:
            raise SystemExit(f"the scores table holds more than one model, pick one with --model: {sorted(found)}")
        model = next(iter(found))
    elif model not in found:
        raise SystemExit(f"no scores for model {model}; the table has {sorted(found)}")
    body = query("SELECT tx_id, argMax(score, stored_at) AS score FROM detektive.scores "
                 "WHERE model = {model:String} GROUP BY tx_id", {"model": model}, "Parquet")
    return pl.read_parquet(BytesIO(body)), model


def read_scores(path: Path) -> pl.DataFrame:
    df = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path)
    return df.select(pl.col("tx_id").cast(pl.UInt32), pl.col("score").cast(pl.Float64))


def read_alerts(path: Path, references: Path | None) -> pl.DataFrame:
    """tx_id, rule and outcome for each alert, one row per payment."""
    df = pl.read_csv(path, infer_schema_length=0)
    if "tx_id" not in df.columns:
        if "reference" not in df.columns:
            raise SystemExit(f"{path} needs a tx_id or a reference column; it has {df.columns}")
        if references is None:
            raise SystemExit(f"{path} names payments by reference: pass the references file with --references")
        refs = pl.read_csv(references, schema_overrides={"tx_id": pl.UInt32, "reference": pl.String})
        unmatched = df.join(refs, on="reference", how="anti")
        if unmatched.height:
            raise SystemExit(f"{unmatched.height:,} alerts name references not in {references}, "
                             f"such as {unmatched['reference'].head(5).to_list()}")
        df = df.join(refs, on="reference")
    if "rule" not in df.columns:
        df = df.with_columns(pl.lit("(unnamed)").alias("rule"))
    if "outcome" not in df.columns:
        df = df.with_columns(pl.lit(None, pl.String).alias("outcome"))
    df = df.with_columns(pl.col("tx_id").cast(pl.UInt32),
                         pl.col("outcome").str.strip_chars().str.to_lowercase().replace("", None))
    bad = sorted(set(df["outcome"].drop_nulls().unique().to_list()) - set(OUTCOMES))
    if bad:
        raise SystemExit(f"{path}: outcomes must be confirmed, dismissed or empty (open), not {bad}")
    # one alert per payment; it is confirmed if any of its investigations was
    return df.group_by("tx_id").agg(
        pl.col("rule").unique().sort().str.join(";"),
        pl.when((pl.col("outcome") == "confirmed").any()).then(pl.lit("confirmed"))
        .when(pl.col("outcome").is_not_null().all()).then(pl.lit("dismissed"))
        .otherwise(pl.lit(None, pl.String)).alias("outcome"),
    )


def same_budget(period: pl.DataFrame, rules: pl.DataFrame) -> pl.DataFrame:
    """Each day, Detektive's top payments by score, as many as the rules raised
    that day. Equal scores go to the earlier payment."""
    budget = period.join(rules.select("tx_id"), on="tx_id").group_by("day").len("budget")
    return (
        period.drop_nulls("score")
        .sort(["day", "score", "tx_id"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("day").alias("rank"))
        .join(budget, on="day")
        .filter(pl.col("rank") <= pl.col("budget"))
        .select("tx_id", "day", "score", "rank")
    )


def compare(period: pl.DataFrame, rules: pl.DataFrame, reviewed: pl.DataFrame | None, truth: bool,
            sample: int, seed: int) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    """The numbers in the report, the sample to review, and the daily table."""
    ours = same_budget(period, rules)
    r, d = set(rules["tx_id"].to_list()), set(ours["tx_id"].to_list())
    both, only_rules, only_ours = r & d, r - d, d - r
    outcome = dict(zip(rules["tx_id"].to_list(), rules["outcome"].to_list()))

    def count(ids: set[int], what: str | None) -> int:
        return sum(1 for t in ids if outcome.get(t) == what)

    rec: dict = {
        "days": period["day"].n_unique(),
        "payments": period.height,
        "alerts": {"rules": len(r), "detektive": len(d), "both": len(both),
                   "rules_only": len(only_rules), "detektive_only": len(only_ours)},
        "rules_outcomes": {"confirmed": count(r, "confirmed"), "dismissed": count(r, "dismissed"),
                           "open": count(r, None)},
        "both_confirmed": count(both, "confirmed"),
        "rules_only_confirmed": count(only_rules, "confirmed"),
    }

    detail = period.select("tx_id", "timestamp", "src", "dst", "amount_paid", "payment_currency",
                           "payment_format", "score")
    pool = ours.filter(pl.col("tx_id").is_in(list(only_ours))).join(detail.drop("score"), on="tx_id")
    review = (pool.sample(min(sample, pool.height), seed=seed, shuffle=True) if pool.height else pool)
    review = review.sort("timestamp", "tx_id").select(
        "tx_id", pl.col("timestamp").dt.strftime("%Y-%m-%d %H:%M"), pl.col("src").alias("sender"), pl.col("dst").alias("receiver"),
        pl.col("amount_paid").alias("amount"), pl.col("payment_currency").alias("currency"),
        pl.col("payment_format").alias("method"), "score", pl.col("rank").alias("rank_that_day"),
        pl.lit(None, pl.String).alias("outcome"))

    if reviewed is not None:
        rv = reviewed.select(pl.col("tx_id").cast(pl.UInt32),
                             pl.col("outcome").cast(pl.String).str.strip_chars().str.to_lowercase())
        rv = rv.filter(pl.col("tx_id").is_in(list(only_ours)) & pl.col("outcome").is_in(list(OUTCOMES)))
        n, k = rv.height, int((rv["outcome"] == "confirmed").sum())
        lo, hi = wilson(k, n)
        rec["detektive_only_review"] = {
            "reviewed": n, "confirmed": k, "precision": k / n if n else None,
            "precision_95": [lo, hi],
            "estimated_confirmed": k / n * len(only_ours) if n else None,
            "estimated_confirmed_95": [lo * len(only_ours), hi * len(only_ours)],
        }

    flags = period.select("tx_id", "day", *(["is_laundering"] if truth else [])).with_columns(
        pl.col("tx_id").is_in(list(r)).alias("by_rules"), pl.col("tx_id").is_in(list(d)).alias("by_detektive"))
    if truth:
        bad = flags.filter(pl.col("is_laundering") == 1)
        caught = {
            "rules": int(bad["by_rules"].sum()), "detektive": int(bad["by_detektive"].sum()),
            "either": int((bad["by_rules"] | bad["by_detektive"]).sum()),
            "both": int((bad["by_rules"] & bad["by_detektive"]).sum()),
        }
        rec["truth"] = {
            "laundering": bad.height, "caught": caught,
            "precision": {"rules": caught["rules"] / max(len(r), 1), "detektive": caught["detektive"] / max(len(d), 1)},
            "recall": {k: v / max(bad.height, 1) for k, v in caught.items()},
            "detektive_only_laundering": int((bad["by_detektive"] & ~bad["by_rules"]).sum()),
        }

    agg = [pl.col("by_rules").sum().alias("rules"), pl.col("by_detektive").sum().alias("detektive"),
           (pl.col("by_rules") & pl.col("by_detektive")).sum().alias("both")]
    if truth:
        agg += [(pl.col("by_rules") & (pl.col("is_laundering") == 1)).sum().alias("rules_laundering"),
                (pl.col("by_detektive") & (pl.col("is_laundering") == 1)).sum().alias("detektive_laundering"),
                pl.col("is_laundering").sum().alias("laundering")]
    daily = flags.group_by("day").agg(pl.len().alias("payments"), *agg).sort("day")

    per_rule = (
        rules.with_columns(pl.col("rule").str.split(";")).explode("rule")
        .with_columns(pl.col("tx_id").is_in(list(d)).alias("also_detektive"))
        .group_by("rule")
        .agg(pl.len().alias("alerts"), (pl.col("outcome") == "confirmed").sum().alias("confirmed"),
             pl.col("also_detektive").sum().alias("also_raised_by_detektive"),
             (pl.col("also_detektive") & (pl.col("outcome") == "confirmed")).sum().alias("confirmed_and_raised"))
        .sort("alerts", descending=True)
    )
    rec["per_rule"] = per_rule.to_dicts()
    return rec, review, daily


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def markdown(rec: dict, daily: pl.DataFrame) -> str:
    a, o = rec["alerts"], rec["rules_outcomes"]
    lines = [
        "# Shadow comparison",
        "",
        f"{rec['payments']:,} payments over {rec['days']} days, from {rec['from']} to {rec['until']}. "
        f"Scores from model {rec['model']}; rule alerts from {rec['alerts_file']}.",
        "",
        "## Same number of alerts each day",
        "",
        f"The rules raised {a['rules']:,} alerts, {a['rules'] / max(rec['days'], 1):,.0f} a day. "
        f"Detektive raised the same number each day: its highest-scored payments.",
        "",
        "| | Rules | Detektive |",
        "|---|---:|---:|",
        f"| Alerts | {a['rules']:,} | {a['detektive']:,} |",
        f"| Raised by both | {a['both']:,} | {a['both']:,} |",
        f"| Raised by this one only | {a['rules_only']:,} | {a['detektive_only']:,} |",
        "",
        "## What investigation found",
        "",
        f"Of the rules' alerts, {o['confirmed']:,} were confirmed, {o['dismissed']:,} dismissed and "
        f"{o['open']:,} are still open. Of the confirmed, Detektive also raised {rec['both_confirmed']:,}; "
        f"the other {rec['rules_only_confirmed']:,} it would not have raised at this volume.",
        "",
    ]
    if "detektive_only_review" in rec:
        v = rec["detektive_only_review"]
        lo, hi = v["precision_95"]
        elo, ehi = v["estimated_confirmed_95"]
        est = "n/a" if v["estimated_confirmed"] is None else f"{v['estimated_confirmed']:,.0f}"
        lines += [
            f"Detektive's {a['detektive_only']:,} alerts the rules did not raise were never investigated. "
            f"A random {v['reviewed']:,} of them were reviewed and {v['confirmed']:,} confirmed: "
            f"{pct(v['precision'])} (95% interval {pct(lo)} to {pct(hi)}). Across all of them that is about "
            f"{est} confirmed cases ({elo:,.0f} to {ehi:,.0f}) the rules did not raise.",
            "",
            f"So at the same volume: the rules' alerts held {o['confirmed']:,} confirmed cases; Detektive's "
            f"held {rec['both_confirmed']:,} known ones plus those estimated above.",
            "",
        ]
    else:
        lines += [
            f"Detektive's {a['detektive_only']:,} alerts the rules did not raise were never investigated, so "
            f"their worth is not known yet. A random sample is in review.csv: fill in its outcome column "
            f"(confirmed or dismissed) and run again with --reviewed review.csv.",
            "",
        ]
    if "truth" in rec:
        t = rec["truth"]
        c, p, rc = t["caught"], t["precision"], t["recall"]
        lines += [
            "## Against the truth",
            "",
            f"The data is synthetic, so every payment's label is known: {t['laundering']:,} laundering "
            f"payments in the period. Real investigations do not know this; it is here to check the method.",
            "",
            "| | Rules | Detektive | Either | Both |",
            "|---|---:|---:|---:|---:|",
            f"| Laundering caught | {c['rules']:,} | {c['detektive']:,} | {c['either']:,} | {c['both']:,} |",
            f"| Share of all laundering | {pct(rc['rules'])} | {pct(rc['detektive'])} | {pct(rc['either'])} "
            f"| {pct(rc['both'])} |",
            f"| Share of alerts that were laundering | {pct(p['rules'])} | {pct(p['detektive'])} | | |",
            "",
            f"Laundering among Detektive's alerts that the rules did not raise: "
            f"{t['detektive_only_laundering']:,}.",
            "",
        ]
        if "detektive_only_review" in rec:
            v = rec["detektive_only_review"]
            elo, ehi = v["estimated_confirmed_95"]
            inside = elo <= t["detektive_only_laundering"] <= ehi
            lines += [f"The estimate from the reviewed sample was {elo:,.0f} to {ehi:,.0f}; the true number "
                      f"{'falls inside it' if inside else 'falls outside it'}.", ""]
    lines += ["## Each rule", "", "| Rule | Alerts | Confirmed | Also raised by Detektive | Of the confirmed |",
              "|---|---:|---:|---:|---:|"]
    for row in rec["per_rule"]:
        lines.append(f"| {row['rule']} | {row['alerts']:,} | {row['confirmed']:,} | "
                     f"{row['also_raised_by_detektive']:,} | {row['confirmed_and_raised']:,} |")
    lines += ["", "## Each day", ""]
    cols = daily.columns
    lines.append("| " + " | ".join(c.replace("_", " ") for c in cols) + " |")
    lines.append("|" + "---|" + "---:|" * (len(cols) - 1))
    for row in daily.iter_rows():
        lines.append("| " + " | ".join(str(v) if i == 0 else f"{v:,}" for i, v in enumerate(row)) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("transactions", type=Path, help="the IBM-format CSV that was replayed")
    parser.add_argument("alerts", type=Path, help="the rules' alerts: tx_id or reference, rule, outcome")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--clickhouse", help="read the shadow scores from the store, e.g. http://localhost:8123")
    src.add_argument("--scores", type=Path, help="or from a file with tx_id and score columns")
    parser.add_argument("--model", help="which model's scores (default: the only one in the table)")
    parser.add_argument("--user", default="detektive")
    parser.add_argument("--password", default="detektive")
    parser.add_argument("--references", type=Path, help="the references file the export adapter wrote")
    parser.add_argument("--from", dest="start", required=True, help="start of the period (YYYY-MM-DD HH:MM)")
    parser.add_argument("--until", help="end of the period (default: the end of the data)")
    parser.add_argument("--reviewed", type=Path, help="review.csv with its outcome column filled in")
    parser.add_argument("--truth", action="store_true",
                        help="the data's labels are the truth for every payment (synthetic data only)")
    parser.add_argument("--review-from-labels", action="store_true",
                        help="with --truth: review the sample by its labels, as perfect analysts would")
    parser.add_argument("--sample", type=int, default=SAMPLE, help="how many alerts to put up for review")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/shadow"))
    args = parser.parse_args()

    def when(s: str) -> datetime:
        return datetime.strptime(s, "%Y-%m-%d %H:%M")

    if args.clickhouse:
        scores, model = scores_from_clickhouse(args.clickhouse, args.model, args.user, args.password)
    else:
        scores, model = read_scores(args.scores), args.model or args.scores.name
    tx = load(args.transactions)
    period = tx.filter(pl.col("timestamp") >= when(args.start))
    if args.until:
        period = period.filter(pl.col("timestamp") < when(args.until))
    if period.is_empty():
        raise SystemExit("no payments in that period")
    period = period.with_columns(pl.col("tx_id").cast(pl.UInt32), pl.col("timestamp").dt.date().alias("day"))
    period = period.join(scores.with_columns(pl.col("tx_id").cast(pl.UInt32)), on="tx_id", how="left")
    unscored = period["score"].null_count()
    if unscored:
        raise SystemExit(f"{unscored:,} of the period's payments have no score: was all of it replayed, "
                         "through a consumer with this model?")

    rules = read_alerts(args.alerts, args.references)
    unknown = rules.join(tx.select(pl.col("tx_id").cast(pl.UInt32)), on="tx_id", how="anti")
    if unknown.height:
        raise SystemExit(f"{unknown.height:,} alerts are on payments not in {args.transactions}")
    outside = rules.join(period.select("tx_id"), on="tx_id", how="anti").height
    rules = rules.join(period.select("tx_id"), on="tx_id")
    reviewed = pl.read_csv(args.reviewed, infer_schema_length=0) if args.reviewed else None

    if args.review_from_labels:
        if not args.truth or reviewed is not None:
            raise SystemExit("--review-from-labels needs --truth, and no --reviewed")
        _, review, _ = compare(period, rules, None, False, args.sample, args.seed)
        reviewed = review.drop("outcome").join(period.select("tx_id", "is_laundering"), on="tx_id").select(
            "tx_id", pl.when(pl.col("is_laundering") == 1).then(pl.lit("confirmed"))
            .otherwise(pl.lit("dismissed")).alias("outcome"))
    rec, review, daily = compare(period, rules, reviewed, args.truth, args.sample, args.seed)
    rec.update({
        "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "model": model, "alerts_file": args.alerts.name, "alerts_outside_period": outside,
        "from": str(period["timestamp"].min()), "until": str(period["timestamp"].max()),
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(markdown(rec, daily))
    (args.out / "report.json").write_text(json.dumps(rec, indent=2, default=str))
    daily.write_csv(args.out / "daily.csv")
    if reviewed is None:
        review.write_csv(args.out / "review.csv")
    print((args.out / "report.md").read_text())
    print(f"written to {args.out}/")


if __name__ == "__main__":
    main()
