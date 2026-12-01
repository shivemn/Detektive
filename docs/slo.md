# Objectives, alerts and load tests

What "working" means for each part of the pipeline, how Prometheus checks it,
and how much load each part takes on one small machine before it stops
meeting it.

Every number here comes from a 2-vCPU VM (Xeon at 2.1 GHz, 7 GB of memory),
with ClickHouse, Postgres, the service under test and the load generator all
on it. On the stream side Kafka is librdkafka's mock cluster, not Redpanda.
These are sanity checks on one box, not a capacity plan.

## The objectives

Each objective counts "bad" events, and allows a share of them over 30 days
(the error budget):

| Objective | A bad event | Target | Measured from |
| --- | --- | --- | --- |
| `handle` | a payment takes over 1 ms to decode, add to the graph and score | 99% | `detektive_consumer_handle_seconds` |
| `end_to_end` | a payment is handled over 5 s after it was produced | 99% | `detektive_consumer_end_to_end_latency_seconds` |
| `store` | a batch lands in ClickHouse over 5 s after its oldest message entered Kafka | 99% | `detektive_store_freshness_seconds` |
| `api_latency` | an API request takes over 500 ms | 99% | `detektive_api_request_seconds` |
| `api_errors` | an API request fails with a 5xx | 99.5% | `detektive_api_request_seconds_count{status}` |

Why these lines:

- **1 ms to handle a payment** leaves room for the network and the graph
  together. Measured, the 99th percentile is under 250 µs with the trees, the
  graph network and drift all running (below), so the line catches a real
  slowdown, not noise.
- **5 s from producer to handled** keeps alerts close to the payment:
  seconds, not minutes. An alert that comes after the money has moved on
  again is a report, not a warning.
  A replay at full speed breaks it on purpose (the replayer outruns the
  consumer and lag builds), and so it should: that is a backlog.
- **5 s to the store** is the console's freshness. A batch waits at most a
  second (the linger time) plus its write, so 5 s leaves room for a slow
  merge without hiding a stuck store.
- **500 ms for the API** is a page that feels immediate to an analyst. The
  live feed is left out, since its requests stay open as long as a console
  does.

The rules are in [observability/alerts.yml](../observability/alerts.yml).
Prometheus loads them (`rule_files` in `prometheus.yml`); firing alerts show
on http://localhost:9090/alerts and on the second Grafana dashboard,
"Detektive: store, API and objectives". Nothing routes them anywhere yet:
that needs an Alertmanager, and a decision on who gets paged.

## Burn-rate alerts

Each objective's bad share is recorded over 5 minutes, 30 minutes, 1 hour and
6 hours (`detektive:slo_errors:ratio_rate5m` and so on, one series per
objective). Two alerts read them, following the multiwindow method from
Google's SRE workbook:

| Alert | Fires when | Severity | Means |
| --- | --- | --- | --- |
| `DetektiveErrorBudgetBurn` | the last hour **and** the last 5 minutes are both over 14.4 × the allowed share | page | 2% of the month's budget gone in an hour; at this rate, all of it in about two days |
| `DetektiveErrorBudgetSlowBurn` | the last 6 hours **and** the last 30 minutes are both over 6 × | ticket | 5% gone in six hours; all of it in five days |

The long window keeps a short spike from paging; the short one lets the alert
stop soon after the problem does. A test checks exactly that: three bad
minutes in an hour of good ones (5% of the hour) do not page.

## Pipeline and drift

Not everything is a ratio:

| Alert | Fires when | Severity |
| --- | --- | --- |
| `DetektiveConsumerDown` | neither consumer target (Docker, host) has answered for 5 minutes | ticket |
| `DetektiveStoreDown` | the store has not answered for 5 minutes | ticket |
| `DetektiveConsumerLagging` | over 100,000 unread messages for 10 minutes | ticket |
| `DetektiveStoreNotWriting` | the consumer is processing payments and the store has written none for 10 minutes | ticket |
| `DetektiveDeadLetters` | any message went to the dead-letter topic in the last 15 minutes | ticket |

### Drift

| Alert | Fires when | Severity |
| --- | --- | --- |
| `DetektiveScoreDrift` | score PSI over 0.25 or KS over 0.2, for 30 minutes | ticket |
| `DetektiveFeatureDrift` | the most-drifted feature (hour and weekday left out) over 0.25 PSI, for 30 minutes | ticket |

Both wait until the drift window holds 10,000 payments, and neither pages:
drift is a reason to look, and perhaps to retrain, not to wake anyone. On
HI-Small the feature alert would fire through most of the test period, for
`pair_count` alone, and the score alert would not. Why:
[drift.md](drift.md#what-hi-small-shows).

## How the rules are tested

- `observability/alerts_test.yml` holds promtool unit tests: synthetic series
  in, expected alerts out. Fast and slow burn fire at a 20% bad share;
  nothing fires at 0.5%; a short spike does not page; whole-number bucket
  bounds work in the form Prometheus 3 stores them (`le="5.0"`); server errors
  on one route burn the API budget; the consumer alert fires only when both
  targets are down; drift waits 30 minutes and ignores a window that has
  barely started. CI runs them on every change to the rules
  (`.github/workflows/alerts.yml`):

  ```bash
  docker run --rm -v "$PWD/observability:/o" --entrypoint promtool \
    prom/prometheus:v3.16.0 test rules /o/alerts_test.yml
  ```

- A unit test in each of the consumer, the store and the API reads
  `alerts.yml` and the dashboards, and fails if a rule or a panel uses a
  metric name that service does not export.

## Load tests

### The consumer

`crates/consumer/tests/throughput.rs`, on real HI-Small payments through the
mock cluster, scoring every one with the trees and the graph network, with
the drift monitor on:

```bash
DETEKTIVE_DATA=$PWD/data/raw/HI-Small_Trans.csv DETEKTIVE_MODEL=$PWD/models \
  cargo test --release -p detektive-consumer --test throughput -- --ignored --nocapture
```

| | |
| --- | --- |
| Payments consumed | 83,654 (what the mock broker kept of 250,000) |
| Rate | about 29,000 a second, first message to last |
| Handling one payment, p99 | under 250 µs |
| The trees alone, p99 | under 50 µs |
| The network alone, p99 | under 100 µs |

The percentiles are bucket bounds from the consumer's own histograms, the
same reading Grafana gives. Handling stays about 4 times inside its 1 ms line
at the 99th percentile, with everything switched on.

### The store

`crates/store/tests/throughput.rs`: HI-Small payments on four partitions of
the mock cluster, read and written into a real ClickHouse in batches of
10,000:

```bash
DETEKTIVE_TEST_CLICKHOUSE=http://localhost:8123 DETEKTIVE_DATA=$PWD/data/raw/HI-Small_Trans.csv \
  cargo test --release -p detektive-store --test throughput -- --ignored --nocapture
```

96,658 payments in 3.7 s, about 26,000 a second, with each batch insert
taking 28 ms on average (the account index's views included). The ten
inserts take under a tenth of the time; the rest is reading from the mock
broker and parsing.

### The API

`scripts/load_api.py` runs simulated analysts against a running API. Each one
works the queue as the console does: load the queue, open an alert, draw its
graph, open the sender's account, now and then the overview. There is no
think time, so one simulated analyst is far busier than a person.

```bash
python scripts/load_api.py --analysts 1,4,16,64 --seconds 20
```

All of HI-Small loaded (5,078,345 payments, 1,580 alerts). The first run, on
the first version of the API:

| Analysts | Requests a second | p99 | Account p50 | Graph p50 | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 4.9 s | 251 ms | 115 ms | 0 |
| 4 | 12 | 1.2 s | 967 ms | 436 ms | 0 |
| 16 | 10 | 5.3 s | 4.0 s | 1.7 s | 0 |
| 64 | 10 | 10 s | 10 s | 9.4 s | 134 timeouts |

Throughput stopped growing at about 10 requests a second, and the account
and graph routes held almost all the time. Both found an account's payments
by scanning the 4-day window: bloom-filter indexes on sender and receiver
skip nothing for an "either end" question. The account route also looked for
the account's latest payment over the whole table.

The fix is the account index ([storage.md](storage.md#the-account-index)):
every payment kept a second time under each of its ends, sorted by account,
filled by materialized views. The two scatter-gather queries and the two
payment queries for the graph also run side by side now. After:

| Analysts | Requests a second | p99 | Account p50 | Graph p50 | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40 | 128 ms | 25 ms | 53 ms | 0 |
| 4 | 55 | 373 ms | 81 ms | 137 ms | 0 |
| 16 | 52 | 1.5 s | 360 ms | 589 ms | 0 |
| 64 | 44 | 6.3 s | 1.7 s | 2.6 s | 0 |

Five times the throughput, and no errors at 64. The API stays inside its
500 ms objective up to about 55 requests a second, where the two cores are
full; beyond that requests queue, and slow down evenly, rather than fail.
55 requests a second is a lot of people: an analyst who opens an alert every
half minute makes four requests in that time.

The graph route is now the slowest. It runs up to five queries, two pairs of
them side by side; folding them into fewer would be the next step if it
mattered.

## Not done

- **No Alertmanager**, so nothing is paged or ticketed for real. The
  severities say what each alert would do.
- **No load test against Redpanda.** The mock cluster keeps only so much and
  runs in-process; a real broker on separate hardware is a deployment
  question.
- **The objectives are guesses** made before anyone has used the console. A
  month of real traffic would set them better.
