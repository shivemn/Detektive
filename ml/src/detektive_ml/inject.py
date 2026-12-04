"""Plant laundering the models have not seen, and measure how much they catch.

The test period measures the models on more of the same: IBM's generator
made the training and the test laundering alike. This asks what happens when
launderers change their habits. Laundering attempts are written into HI-Small
after the training period, between ordinary accounts' ordinary payments, in
seven variants:

  replayed      a training-period attempt copied as it was, onto other
                accounts and other days (the control)
  slower        the same attempts with every gap between payments doubled
  smaller       the same attempts with every amount cut to a tenth
  cheque        the same attempts paid by cheque instead of ACH
  chain         a new shape: money passed along 4 to 8 accounts, each
                keeping a few percent, hours apart
  tree          a new shape: one account pays 3, each of which pays 3 more
  clique        a new shape: 5 accounts all paying one another, once each way

The first four use the same source attempts, so they compare in pairs. The
models and their thresholds are not touched: the file goes through
`detektive-score` like any other, and `report` reads its scores.

    python -m detektive_ml.inject plant ../data/raw/HI-Small_Trans.csv \\
        ../data/raw/HI-Small_Patterns.txt ../data/injected ../models
    cargo run --release -p detektive-score -- data/injected/HI-Small-planted_Trans.csv \\
        --model models --network models/network \\
        --scores data/injected/scores.csv --network-scores data/injected/network_scores.csv
    python -m detektive_ml.inject report ../data/injected ../models

The data is IBM's synthetic set, and so is everything planted in it.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from detektive_ml.patterns import parse

FORMAT = "%Y/%m/%d %H:%M"
HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)
TRANSFORMS = ["replayed", "slower", "smaller", "cheque"]
SHAPES = ["chain", "tree", "clique"]
VARIANTS = TRANSFORMS + SHAPES
SLOWER = 2.0
SMALLER = 0.1


@dataclass
class Payment:
    ts: datetime
    src: tuple[str, str]
    dst: tuple[str, str]
    received: float
    received_currency: str
    paid: float
    paid_currency: str
    format: str

    def row(self) -> str:
        return ",".join(
            [
                self.ts.strftime(FORMAT),
                self.src[0],
                self.src[1],
                self.dst[0],
                self.dst[1],
                f"{self.received:.2f}",
                self.received_currency,
                f"{self.paid:.2f}",
                self.paid_currency,
                self.format,
                "1",
            ]
        )


def from_row(row: str) -> Payment:
    f = row.split(",")
    return Payment(
        datetime.strptime(f[0], FORMAT),
        (f[1], f[2]),
        (f[3], f[4]),
        float(f[5]),
        f[6],
        float(f[7]),
        f[8],
        f[9],
    )


def span(ps: list[Payment]) -> timedelta:
    return max(p.ts for p in ps) - min(p.ts for p in ps)


def settle(ps: list[Payment], day: datetime) -> list[Payment]:
    """Move an attempt so it starts on `day`, keeping each payment's time of
    day and the gaps between them."""
    first = min(p.ts for p in ps)
    shift = (day.date() - first.date()).days
    for p in ps:
        p.ts += timedelta(days=shift)
    return ps


def onto(ps: list[Payment], accounts: list[tuple[str, str]]) -> list[Payment]:
    """Put an attempt on other accounts, one for one."""
    mapping: dict[tuple[str, str], tuple[str, str]] = {}
    for p in ps:
        for a in (p.src, p.dst):
            if a not in mapping:
                mapping[a] = accounts[len(mapping)]
        p.src, p.dst = mapping[p.src], mapping[p.dst]
    return ps


def transform(kind: str, ps: list[Payment]) -> list[Payment]:
    if kind == "slower":
        start = min(p.ts for p in ps)
        for p in ps:
            p.ts = start + (p.ts - start) * SLOWER
    elif kind == "smaller":
        for p in ps:
            p.paid *= SMALLER
            p.received *= SMALLER
    elif kind == "cheque":
        for p in ps:
            p.format = "Cheque"
    return ps


def shape(kind: str, rng: random.Random, template: Payment, accounts) -> list[Payment]:
    """One attempt of a new shape, starting from a training laundering
    payment's amount, currency and time of day. Accounts are numbered in the
    order they first appear; `onto` gives them real ones."""
    acc = [("0", f"a{i}") for i in range(32)]
    t, amount, cur = template.ts, template.paid, template.paid_currency
    ps: list[Payment] = []

    def pay(when, a, b, x):
        ps.append(Payment(when, a, b, x, cur, x, cur, template.format))

    if kind == "chain":
        for i in range(rng.randint(3, 7)):
            pay(t, acc[i], acc[i + 1], amount)
            amount *= rng.uniform(0.90, 0.99)
            t += timedelta(minutes=rng.randint(60, 12 * 60))
    elif kind == "tree":
        mids = acc[1:4]
        for k, m in enumerate(mids):
            when = t + timedelta(minutes=rng.randint(0, 6 * 60))
            pay(when, acc[0], m, amount * rng.uniform(0.3, 0.34))
            for j in range(3):
                leaf = acc[4 + 3 * k + j]
                when = t + timedelta(minutes=rng.randint(7 * 60, 30 * 60))
                pay(when, m, leaf, amount * rng.uniform(0.09, 0.11))
    elif kind == "clique":
        members = acc[:5]
        for a in members:
            for b in members:
                if a != b:
                    when = t + timedelta(minutes=rng.randint(0, 48 * 60))
                    pay(when, a, b, amount * rng.uniform(0.95, 1.05))
    else:
        raise ValueError(kind)
    return onto(ps, accounts)


def plant(
    trans: Path, patterns: Path, out: Path, models: Path, per_variant: int = 200, seed: int = 0
) -> dict:
    rng = random.Random(seed)
    df = pl.read_csv(trans, infer_schema_length=0).with_columns(
        pl.col("Timestamp").str.strptime(pl.Datetime, FORMAT)
    )
    df.columns = ["ts", "src_bank", "src", "dst_bank", "dst", *df.columns[5:]]
    # the period after training, up to the sparse tail, as the model card has it
    split = json.loads((models / "model.json").read_text())["split"]
    val_start = datetime.fromisoformat(split["val_start"])
    tail_start = datetime.fromisoformat(split["sparse_tail_start"])

    # Accounts to plant on: ordinary ones (never in laundering) that pay or
    # are paid in the period, chosen so that how busy they are matches the
    # accounts IBM's laundering runs through. Those are busier than most
    # (22 payments over the whole file at the median, against 6), and an
    # attempt planted on quiet accounts would test quietness, not the shape.
    ends = pl.concat(
        [
            df.select(pl.concat_str(["src_bank", "src"], separator="|").alias("a"), "ts",
                      (pl.col("Is Laundering") == "1").alias("y")),
            df.select(pl.concat_str(["dst_bank", "dst"], separator="|").alias("a"), "ts",
                      (pl.col("Is Laundering") == "1").alias("y")),
        ]
    )
    busy = (
        ends.group_by("a")
        .agg(
            pl.len().alias("n"),
            pl.col("y").any().alias("dirty"),
            ((pl.col("ts") >= val_start) & (pl.col("ts") < tail_start)).sum().alias("in_period"),
        )
        .with_columns(pl.col("n").log(2).floor().cast(pl.Int32).alias("bin"))
        .sort("a")
    )
    ordinary = busy.filter(~pl.col("dirty") & (pl.col("in_period") >= 1))
    dirty = busy.filter(pl.col("dirty"))
    shares = (dirty if dirty.height else ordinary)["bin"].value_counts(normalize=True)
    weights = dict(zip(shares["bin"].to_list(), shares["proportion"].to_list()))
    by_bin: dict[int, list[str]] = {}
    for a_, b_ in zip(ordinary["a"].to_list(), ordinary["bin"].to_list()):
        by_bin.setdefault(b_, []).append(a_)
    for accounts in by_bin.values():
        rng.shuffle(accounts)
    bins = [b_ for b_ in sorted(weights) if by_bin.get(b_)]
    pool = []
    for b_ in rng.choices(bins, weights=[weights[b_] for b_ in bins], k=len(ordinary)):
        if by_bin[b_]:
            pool.append(tuple(by_bin[b_].pop().split("|")))

    first_day = datetime.combine(val_start.date() + timedelta(days=1), datetime.min.time())
    # training-period attempts short enough to fit the period when slowed,
    # whatever time of day they start
    room = tail_start - first_day - timedelta(days=1)
    sources = []
    for a in parse(patterns):
        ps = [from_row(r) for r in a.rows]
        if max(p.ts for p in ps) < val_start and span(ps) * SLOWER <= room:
            sources.append((a.kind, ps))
    templates = [p for _, ps in sources for p in ps]

    taken = 0

    def fresh(n: int) -> list[tuple[str, str]]:
        nonlocal taken
        chosen = pool[taken : taken + n]
        taken += n
        if len(chosen) < n:
            raise SystemExit("ran out of ordinary accounts to plant on")
        return chosen

    def day_for(ps: list[Payment]) -> datetime:
        # the last day it can start on and still end before the sparse tail
        free = (tail_start - first_day - timedelta(days=1) - span(ps)).days
        return first_day + timedelta(days=rng.randint(0, max(0, free)))

    planted: list[tuple[str, int, str, list[Payment]]] = []
    for i in range(per_variant):
        kind, original = sources[i % len(sources)]
        # the same source and day for every transform, so they compare in pairs
        base = [Payment(**vars(p)) for p in original]
        day = day_for(transform("slower", [Payment(**vars(p)) for p in base]))
        for v in TRANSFORMS:
            ps = transform(v, [Payment(**vars(p)) for p in base])
            n = len({a for p in ps for a in (p.src, p.dst)})
            planted.append((v, i, kind, settle(onto(ps, fresh(n)), day)))
        for v in SHAPES:
            ps = shape(v, rng, rng.choice(templates), fresh(16))
            planted.append((v, i, v, settle(ps, day_for(ps))))

    out.mkdir(parents=True, exist_ok=True)
    target = out / "HI-Small-planted_Trans.csv"
    n_original = 0
    with open(trans) as src, open(target, "w") as dst:
        for line in src:
            dst.write(line)
            n_original += 1
    n_original -= 1  # header
    tx = n_original
    with open(target, "a") as dst, open(out / "planted.csv", "w", newline="") as log:
        w = csv.writer(log)
        w.writerow(["tx_id", "variant", "attempt", "kind"])
        for v, i, kind, ps in planted:
            for p in sorted(ps, key=lambda p: p.ts):
                dst.write(p.row() + "\n")
                w.writerow([tx, v, i, kind])
                tx += 1
    summary = {
        "seed": seed,
        "per_variant": per_variant,
        "source_attempts": len(sources),
        "original_payments": n_original,
        "planted_payments": tx - n_original,
        "accounts_used": taken,
        "period": [str(val_start), str(tail_start)],
        "patterns": str(patterns),
    }
    (out / "planted.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def real_laundering(out: Path, patterns: Path, meta: dict) -> pl.DataFrame:
    """IBM's own laundering attempts in the same period, as the yardstick:
    every listed attempt whose payments all fall in it. Attempts are matched
    to their rows in the transactions file by the rows' text."""
    start, end = (datetime.fromisoformat(x) for x in meta["period"])
    wanted: dict[str, int] = {}
    kinds = []
    for i, a in enumerate(parse(patterns)):
        times = [datetime.strptime(r.split(",")[0], FORMAT) for r in a.rows]
        if min(times) >= start and max(times) < end:
            kinds.append(a.kind)
            for r in a.rows:
                wanted.setdefault(r, len(kinds) - 1)
    tx, attempt, kind = [], [], []
    with open(out / "HI-Small-planted_Trans.csv") as f:
        next(f)
        for tx_id, line in enumerate(f):
            if tx_id >= meta["original_payments"]:
                break
            i = wanted.pop(line.strip(), None)
            if i is not None:
                tx.append(tx_id)
                attempt.append(i)
                kind.append(kinds[i])
    return pl.DataFrame(
        {"tx_id": tx, "variant": ["real"] * len(tx), "attempt": attempt, "kind": kind},
        schema={"tx_id": pl.Int64, "variant": pl.String, "attempt": pl.Int64, "kind": pl.String},
    )


def report(out: Path, models: Path, boot: int = 2000, seed: int = 0) -> dict:
    planted = pl.read_csv(out / "planted.csv")
    meta = json.loads((out / "planted.json").read_text())
    card = json.loads((models / "model.json").read_text())
    net = json.loads((models / "network" / "network.json").read_text())
    trees = pl.read_csv(out / "scores.csv").rename({"score": "trees"})
    joined = planted.join(trees, on="tx_id", how="left")
    if (out / "network_scores.csv").exists():
        network = pl.read_csv(out / "network_scores.csv").rename({"score": "network"})
        joined = joined.join(network, on="tx_id", how="left")
    else:
        joined = joined.with_columns(pl.lit(None, dtype=pl.Float64).alias("network"))
    joined = joined.with_columns(
        (pl.col("trees") >= card["threshold"]).alias("t"),
        (pl.col("network").fill_null(-1) >= net["threshold"]).alias("n"),
    ).with_columns((pl.col("t") | pl.col("n")).alias("e"))

    real = real_laundering(out, Path(meta["patterns"]), meta)
    real = real.join(trees, on="tx_id", how="left")
    if "network" in joined.columns and (out / "network_scores.csv").exists():
        real = real.join(network, on="tx_id", how="left")
    else:
        real = real.with_columns(pl.lit(None, dtype=pl.Float64).alias("network"))
    real = real.with_columns(
        (pl.col("trees") >= card["threshold"]).alias("t"),
        (pl.col("network").fill_null(-1) >= net["threshold"]).alias("n"),
    ).with_columns((pl.col("t") | pl.col("n")).alias("e"))
    joined = pl.concat([real.select(joined.columns), joined])

    rng = np.random.default_rng(seed)
    rows = []
    for v in ["real", *VARIANTS]:
        d = joined.filter(pl.col("variant") == v)
        per_attempt = d.group_by("attempt").agg(
            pl.len().alias("payments"),
            pl.col("t").sum().alias("t"),
            pl.col("n").sum().alias("n"),
            pl.col("e").any().alias("caught"),
            pl.col("t").any().alias("caught_trees"),
        )
        pa = per_attempt.sort("attempt")
        n_pay, t_pay = pa["payments"].to_numpy(), pa["t"].to_numpy()
        n_net = pa["n"].to_numpy()
        # bootstrap over attempts: payments in one attempt are not independent
        idx = rng.integers(0, len(pa), (boot, len(pa)))
        recall_boot = t_pay[idx].sum(1) / n_pay[idx].sum(1)
        caught_boot = pa["caught"].to_numpy()[idx].mean(1)
        rows.append(
            {
                "variant": v,
                "attempts": len(pa),
                "payments": int(n_pay.sum()),
                "trees_recall": float(t_pay.sum() / n_pay.sum()),
                "trees_recall_ci": [float(x) for x in np.quantile(recall_boot, [0.025, 0.975])],
                "network_recall": float(n_net.sum() / n_pay.sum()),
                "attempts_caught": float(pa["caught"].mean()),
                "attempts_caught_ci": [float(x) for x in np.quantile(caught_boot, [0.025, 0.975])],
                "attempts_caught_trees": float(pa["caught_trees"].mean()),
                "trees_score_median": float(d["trees"].median()),
            }
        )
    thresholds = {"trees": card["threshold"], "network": net["threshold"]}
    result = {"planted": meta, "thresholds": thresholds, "variants": rows}
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{'variant':<10}{'attempts':>9}{'payments':>9}{'trees':>8}{'95% CI':>15}"
          f"{'network':>9}{'attempts caught':>17}{'95% CI':>15}")
    for r in rows:
        lo, hi = r["trees_recall_ci"]
        alo, ahi = r["attempts_caught_ci"]
        print(f"{r['variant']:<10}{r['attempts']:>9}{r['payments']:>9}{r['trees_recall']:>8.1%}"
              f"{f'{lo:.0%}–{hi:.0%}':>15}{r['network_recall']:>9.1%}"
              f"{r['attempts_caught']:>17.1%}"
              f"{f'{alo:.0%}–{ahi:.0%}':>15}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(
        description="Plant unseen laundering into HI-Small and measure recall."
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plant")
    a.add_argument("trans", type=Path)
    a.add_argument("patterns", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("models", type=Path, help="model directory: its card says where training ended")
    a.add_argument("--per-variant", type=int, default=200)
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("report")
    b.add_argument("out", type=Path)
    b.add_argument("models", type=Path)
    args = p.parse_args()
    if args.cmd == "plant":
        summary = plant(
            args.trans, args.patterns, args.out, args.models, args.per_variant, args.seed
        )
        print(json.dumps(summary, indent=2))
    else:
        report(args.out, args.models)


if __name__ == "__main__":
    main()
