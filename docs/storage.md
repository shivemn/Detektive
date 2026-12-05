# Storage and the API

The consumer scores every payment and publishes alerts to a topic. Until now
nothing kept them, so the alert queue lived only in Redpanda's retention. This
adds the layer the console sits on:

```
payments topic --+
                 +--> detektive-store --> ClickHouse: payments, alerts
alerts topic ----+                                  \
                                                     +--> detektive-api --> console
                      Postgres: cases, verdicts <---/
```

- **ClickHouse** holds what the stream produced: every payment and every
  alert. That is append-only, large (5 million rows for HI-Small, more for a
  bank) and read in scans and aggregates, which is what ClickHouse is for.
- **Postgres** holds what analysts decide: where each case stands, and every
  verdict ever given. That is small, updated in place, and needs transactions
  and an audit trail, which is what Postgres is for.

Neither database is in the hot path. The consumer still scores and alerts
with nothing but Redpanda; if ClickHouse is down, the store falls behind and
catches up from its committed offsets.

All payment data here is IBM's synthetic HI-Small. Nothing in the stack reads
real payments, and the label never reaches the store, even when the replayer
is run with `--with-labels`.

## One alert format

An alert is one JSON object (`crates/score/src/alert.rs`): the payment as the
replayer sent it, the score and threshold, the five reasons in words, the
graph network's score in shadow, and the graph facts (fan-in, fan-out, rings,
scatter-gather, the accounts of the shortest ring). The consumer writes it to
the `alerts` topic. `detektive-score --alerts FILE` now writes the same
objects for a whole file without Kafka, so a batch run and the stream can be
loaded the same way.

## detektive-store

```bash
# from the stream
cargo run --release -p detektive-store -- run --brokers localhost:19092
# from files, no Kafka: a replay CSV and an alerts file
cargo run --release -p detektive-score -- data/raw/HI-Small_Trans.csv \
    --model models --network models/network --warm-up 3046861 --alerts alerts.jsonl
cargo run --release -p detektive-store -- load \
    --payments data/raw/HI-Small_Trans.csv --alerts alerts.jsonl
```

- **Batches, then offsets.** Messages are parsed as they arrive and held in a
  batch. The batch is written when it holds 10,000 rows or its first row has
  waited a second. Offsets are committed only after ClickHouse has taken the
  batch. A crash can write a batch twice but never lose one.
- **Twice is once.** Both tables are `ReplacingMergeTree`, keyed on the
  payment. Rows written twice merge into one, and reads that must not double
  count use `FINAL`. The tests write the alerts twice and check that the count
  does not move.
- **Every score, in shadow mode.** With `--scores-topic scores`, the store
  also keeps one row per payment and model in a `scores` table, written by a
  consumer running with `--shadow` ([pilot.md](pilot.md)). It is ordered by
  model, then payment, so comparing two models reads two ranges.
- **Bad messages** are counted (`detektive_store_bad_messages_total`), logged
  and skipped. The consumer already sends unreadable payments to the
  dead-letter topic, so the store does not keep a second copy.
- **Rupees.** Each row also gets the amount in rupees, at the replayer's fixed
  illustrative rates (`replay/src/india.rs`), so the console can show rupees
  first whatever the stream carries.
- **Patterns.** Each alert gets a pattern for the queue, from its graph facts.
  The cut-offs are those of the plain rules the model is compared with:
  - a ring of 3 or more accounts;
  - a scatter-gather 3 or more wide;
  - a receiver paid by 10 or more accounts (fan-in);
  - a sender paying 10 or more (fan-out);
  - a payment straight back (back and forth).

  The first one that applies wins; an alert with none is "no shape".

Loading all of HI-Small from files takes about 21 seconds: 5,078,345 payments
and 1,580 alerts (15 before the account index below). From the stream, on
librdkafka's mock cluster, the store writes about 26,000 payments a second
([slo.md](slo.md#the-store)).

Metrics on port 9897: rows written per table, batch write time, bad
messages, and freshness: for the oldest message of each batch, the time from
entering Kafka to being in ClickHouse. Prometheus scrapes them as
`detektive-store`.

## Cases and verdicts

```sql
cases     (alert_id PK, status, assignee, updated_at)
verdicts  (id, alert_id, verdict, analyst, note, at)  -- never updated or deleted
```

An alert becomes a case the first time someone takes it or decides it. A
verdict is *genuine* (this looks like laundering), *false alarm* or *needs
more*. Recording one inserts into `verdicts` and moves the case, in one
transaction. A later verdict does not replace an earlier one: the history
shows both, with who, when and the note. That history is the audit trail a
compliance team keeps, and the labels the next model can learn from.

## detektive-api

```bash
cargo run --release -p detektive-api -- --console console/dist   # http://localhost:8090
```

| Route | What |
| --- | --- |
| `GET /api/overview` | totals, alerts by pattern and by day, cases by status |
| `GET /api/alerts` | the queue: `status` (open, decided, all), `pattern`, `min_score`, `limit` |
| `GET /api/alerts/{id}` | one alert: score, reasons, graph facts, case, verdict history |
| `GET /api/alerts/{id}/graph` | the payments around it, for drawing |
| `POST /api/alerts/{id}/verdict` | `{"verdict", "analyst", "note"}` |
| `POST /api/alerts/{id}/assign` | `{"analyst"}` |
| `GET /api/accounts/{id}` | an account's payments over the window, and its alerts |
| `GET /api/live` | server-sent events, one per alert as it is stored |

**The graph around an alert** holds what the case view draws, from the 4
days up to the alert and nothing after it:

- every payment among the alert's sender, receiver and ring accounts;
- the latest 40 payments in or out of the sender and the receiver;
- for a scatter-gather, the widest one the payment belongs to, found the way
  the graph engine counts it. The payment may be the gathering leg (another
  account paid the sender and others, all of whom paid the receiver) or the
  scattering leg.

Each payment is marked if it is part of the pattern: a ring hop, a leg of the
scatter-gather, or a payment into the receiver of a fan-in or out of the
sender of a fan-out (an account paying itself is not part of a fan).

**Speed**, on the 2-core VM with all of HI-Small loaded, one request at a
time (median, with the 99th percentile in brackets):

| Route | Time |
| --- | --- |
| Queue, 100 alerts | 7 ms (13) |
| One alert | 6 ms (12) |
| Overview | 28 ms (35) |
| Graph around an alert | 53 ms (144) |
| An account | 25 ms (47) |

Under load, and what it took to get here: [slo.md](slo.md#the-api).

### The account index

`payments` is sorted by time, which suits the queue and the overview. An
account's payments, though, are scattered through it, and the first version
found them by scanning the window with bloom-filter indexes on sender and
receiver. Those indexes skip nothing for an "either end" question (179 of 179
granules read), so the account view took 250–330 ms and the graph 160–230 ms,
and under a load test they were what gave way first.

`account_payments` holds every payment twice, once under its sender
(`sent = 1`) and once under its receiver (`sent = 0`), with the other end as
`counterparty`, sorted by account. Two materialized views fill it on every
insert into `payments`, so the store writes nothing extra; a database from
before the index is filled once when the store next starts. It costs
about 10 million narrow rows for HI-Small.

The API then reads an account's payments in two steps: their `(ts, tx_id)`
from the index, a few granules, then the rows from `payments`, where that
pair is the sort key (12 of 610 granules for a busy account). The
scatter-gather legs are answered from the index alone. On every one of the
1,580 HI-Small alerts, the new queries return exactly what the old ones did:
the same scatter-gather ends and middles, and the same payments around each.

**No sign-in.** The analyst's name is whatever the console sends. This is a
local stack, like the Grafana beside it with its anonymous admin. Anything
shared needs authentication in front of it, and that belongs with the
deployment work.

## Checks

- `crates/store/tests/clickhouse.rs` runs against a real ClickHouse:
  - loading files, including loading the alerts twice;
  - reading both topics from librdkafka's mock cluster, with bad messages
    mixed in;
  - a restart that must read nothing again, because everything was committed;
  - the account index holding each payment under both ends, and being
    refilled for a database that predates it.
- `crates/api/tests/api.rs` runs against real ClickHouse and Postgres. It goes
  from queue to verdict and back:
  - the queue is sorted by score;
  - the graph never shows anything after the alert;
  - both verdicts are kept;
  - a decided alert leaves the open queue;
  - bad requests come back as errors.
- Both run in CI against service containers (`DETEKTIVE_TEST_CLICKHOUSE`,
  `DETEKTIVE_TEST_POSTGRES`), and are skipped when those are not set.
- `scripts/smoke.sh` runs the whole stack. Payments go from the replayer
  through the consumer and the store into ClickHouse, and the API must report
  the same counts. A verdict must round-trip through Postgres, and the
  console must be served.

## Known gaps

- **Retention.** Nothing is ever deleted. For a bank, payments would get a
  TTL and alerts would be kept as long as the regulator requires.
- **The window is fixed** at 4 days in the API and must match the engine's.
- **One API process.** It holds no state of its own, so more could run behind
  a load balancer, but nothing here does that yet. On two cores ClickHouse,
  not the API, is what runs out first ([slo.md](slo.md#the-api)).
