# Detektive

Real-time detection of money-laundering rings in a payment stream.

Detektive keeps a live graph of who paid whom, looks for the shapes laundering
leaves behind (money going round in a cycle, many new accounts paying into
one, funds split out and gathered back), and scores each payment as it
arrives. Every alert says which pattern it matched and why.

The engine is in Rust: a replayer, a consumer reading the stream from
Redpanda, the graph and its pattern searches, the scorer, the store and the
API. Models are trained in Python and run in the Rust scorer. The analyst
console is React. Everything runs on one machine with `docker compose`.

## At a glance

On IBM's synthetic AML data (HI-Small, 5 million payments, 0.1% laundering),
scored in stream order with each payment seeing only the payments before it:

- **Live decisions use the trees.** The graph network runs in shadow when enabled.
  The [fixed offline report](console/src/evaluation.json) for one HI-Small tree
  export found 358 true positives among 525 alerts, including only 3 of 459
  positives outside listed attempts. See the [operating guide](docs/operations.md)
  for the split, restart mode, replay limits and reproduction commands.
- **59 F1 in offline evaluation** on the test period for the blend of a graph network and boosted
  trees, against 12 for a model of single payments, and 43 for trees on the
  graph engine's features alone. Every number is a mean over three seeds.
- **Every alert says why**: the ring or fan it closed and the features that
  moved its score, in words an analyst can repeat in a report.
- **Historical client benchmark** of about 29,000 payments/s with p99 below
  1 ms for the measured handler. This used a single mock Kafka partition on a
  shared 2-vCPU VM. It predates changes to drift and timing. See
  [measurement boundaries](docs/slo.md) before sizing a deployment.
- **Transfer limits.** Removing payment method reduced the reported blend from 58.94 to 39.75 F1 points. Unchanged HI-Small models scored near zero on SAML-D. Retrained on SAML-D, a separate simulator, the
  same pipeline reaches 65 F1. On Elliptic's real Bitcoin data the method
  matches the published random forest. And laundering planted in styles the
  models never saw shows plainly where they fail: paid by cheque instead of
  ACH, it gets through completely.

## Try it

- **[detektive-demo.pages.dev](https://detektive-demo.pages.dev)**: the analyst
  console on 74 recorded HI-Small alerts, with the payments around each one,
  the reasons it fired and the accounts involved. Work the queue with J and K,
  decide with G, F and N; a few new alerts arrive while the page is open.
  Nothing is stored, and the data is synthetic.
- **The live demo** replays HI-Small as a stream and scores it as it arrives,
  on one free server. How to run it: [docs/demo.md](docs/demo.md).
- **On your machine**, the whole stack: `docker compose up -d --build`, then
  the steps under [Running it](#running-it).
- **Beside a bank's system**: map its export, run in shadow mode, keep every
  score, and compare with its rules at the same number of alerts a day:
  [docs/pilot.md](docs/pilot.md). Alerts can go on to Marble's case manager:
  [docs/marble.md](docs/marble.md).
- **The write-up**, the whole project in one read, what worked, what did not
  and what it would take to use for real: [docs/write-up.md](docs/write-up.md).

> **Status: the planned work is done.** The data pipeline and evaluation
> protocol, the stream (replayer, consumer, Redpanda), the graph engine and
> its features, the tree models and a graph network scored in Rust with
> explanations, storage (ClickHouse, Postgres), the analyst console, drift
> monitoring, objectives with burn-rate alerts, load tests, robustness and
> cross-dataset validation, the public demo, and what a pilot needs: a
> bank's export mapped in (pseudonymised if wanted), a shadow mode that
> scores every payment and alerts no one, a comparison with the bank's rules
> at the same daily volume, and a forwarder into Marble. What is left needs
> a bank: its payments, its rules' alerts and its analysts' verdicts.

## Data

Development uses IBM's [Transactions for Anti-Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
datasets. They are **synthetic**, produced by an agent-based simulator, not
real bank data. See [data/README.md](data/README.md) for where to put the files.

## How results are measured

One protocol for every model: a 60/20/20 split by time, the alert threshold
chosen on validation only, minority-class F1 and PR-AUC on test, three seeds,
with and without the data's sparse tail.
The reasoning is in [docs/evaluation-protocol.md](docs/evaluation-protocol.md).

## Results

HI-Small, test set, mean ± std over 3 seeds, in percent.

| Model | F1 | PR-AUC | F1 incl. tail | PR-AUC incl. tail |
| --- | --- | --- | --- | --- |
| XGBoost on single-row features (floor) | 12.38 ± 0.49 | 5.16 ± 0.22 | 23.07 ± 0.33 | 11.53 ± 0.38 |
| XGBoost on row + graph features | 41.80 ± 0.99 | 38.68 ± 0.82 | 57.38 ± 0.80 | 58.17 ± 0.83 |
| LightGBM on row + graph features | 42.79 ± 0.73 | 39.90 ± 0.53 | 58.61 ± 0.59 | 59.39 ± 0.50 |
| LightGBM on row + graph features, payment method left out | 31.59 ± 0.62 | 28.66 ± 0.12 | 49.98 ± 0.50 | 49.93 ± 0.20 |
| Graph network (week 13), sees only earlier payments | 53.37 ± 0.35 | 46.26 ± 1.33 | 67.32 ± 0.49 | 62.17 ± 1.09 |
| Graph network (week 13), payment method left out | 34.47 ± 1.49 | 27.15 ± 1.20 | 50.26 ± 1.40 | 45.79 ± 0.94 |
| Graph network (week 14), with ports, in/out weights, edge updates | 55.08 ± 2.02 | 48.41 ± 2.40 | 68.69 ± 2.49 | 64.02 ± 2.06 |
| Graph network (week 14), payment method left out | 39.46 ± 1.08 | 33.35 ± 0.81 | 56.96 ± 1.24 | 52.22 ± 0.81 |
| Blend of the network and the trees (week 15) | **58.94 ± 0.44** | **53.38 ± 0.68** | **72.24 ± 0.48** | **69.43 ± 0.45** |
| Blend, payment method left out | 39.75 ± 0.35 | 38.18 ± 0.20 | 58.96 ± 0.26 | 58.64 ± 0.11 |

The main columns leave out the near-empty last days of the data, which are
mostly laundering and easy to catch; including them nearly doubles every
score. Why, and what else the data looks like:
[docs/data-notes-hi-small.md](docs/data-notes-hi-small.md).

The graph features are computed in stream order, so each payment only sees the
payments before it, as a live system would. They account for about 27 of the
30 points between the floor and the graph models; the other 3 come from
better tree settings, which lift single-row features to about 15 on their own.
Published results on HI-Small reach about 63 F1 with tree models on graph
features computed over the whole test graph, future payments included. The
comparison, ablations and how the settings were chosen:
[docs/models.md](docs/models.md).

### On other datasets

The same pipeline, retrained on each dataset under the same protocol, and the
HI-Small models run on them unchanged (F1 without the sparse tail):

| Dataset | Retrained on it | HI-Small models, unchanged |
| --- | ---: | ---: |
| IBM LI-Small: same generator, half the laundering | trees 15.7 | trees 17.5, network 22.9 |
| SAML-D: a separate simulator | trees 65.4 (14.9 without graph features) | about 0 |
| Elliptic: real Bitcoin transactions (account engine not applicable) | trees 76.2 (78.7 at the paper's threshold; published random forest 78.8) | n/a |

The method travels; trained models travel only within their generator.
Details and what each says: [docs/validation.md](docs/validation.md).

### When launderers change their habits

The test period is more of the same laundering. To see past it, laundering
is planted into HI-Small after training, on ordinary accounts, one change at
a time, and scored by the frozen models (payments caught by the trees;
attempts with at least one alert from either model):

| Planted | Payments caught | Attempts caught |
| --- | ---: | ---: |
| IBM's own attempts in the same days | 60% | 100% |
| The same kind of attempts, on ordinary accounts | 21% | 39% |
| ... slowed to half speed | 19% | 34% |
| ... with a tenth of the amounts | 2.7% | 8% |
| ... paid by cheque instead of ACH | 0% | 0% |
| New shape: a chain of 4 to 8 accounts | 18% | 54% |
| New shape: a two-level fan-out | 5.2% | 39% |
| New shape: five accounts all paying each other | 61% | 100% |

Both models lean on who is paying: attempts through accounts with a clean
past are caught far less, and the graph network, best on the test period,
catches under 2% of them. Changing the payment method gets past both models
completely. These set the next model work:
[docs/robustness.md](docs/robustness.md).

## The stream

`crates/replay` replays the transactions in time order, at real time, 100× or
full speed. On HI-Small it loads and sorts 5,078,345 rows in 3.9 s and writes
about 2.7 million events per second, in exactly the order the Python loader
uses. Laundering labels are kept off the stream. Details and design notes:
[docs/replayer.md](docs/replayer.md).

The replayer publishes to Redpanda, and `crates/consumer` reads it with
at-least-once delivery: offsets are stored only after a message is handled,
undecodable messages go to a dead-letter topic with the reason attached, and
repeats are skipped by transaction id. The end-to-end tests run the real
Kafka clients against librdkafka's mock cluster, so they need no Docker.
Delivery guarantees and how to run it: [docs/streaming.md](docs/streaming.md).

The consumer exports Prometheus metrics (throughput by outcome, lag per
partition, end-to-end latency, event-time lateness, handling time) and
`docker compose up` brings up Prometheus and a provisioned Grafana dashboard
with them. On a laptop it reads about 150,000 messages per second from
Redpanda. On a full replay of HI-Small, 95.4% of events arrive in event-time
order and none is more than 2 hours late; a consumer catching up on a backlog
sees days of disorder, which is why the graph engine keeps a watermark per
partition. What each metric means, and why event time and processing time are
kept apart: [docs/observability.md](docs/observability.md).

## The graph engine

`crates/graph` keeps a live graph of who paid whom over a sliding window of
event time (four days by default) and evicts what leaves it, so memory follows
the window, not the length of the stream: about 183 MB for the fullest
four-day window of HI-Small (2.3 million payments). Eviction follows a
watermark kept per partition, so a partition that is behind never loses
payments that are still on their way.

For every payment it reads degree, fan-in, fan-out and repeats for both
accounts off the window in constant time, from counts kept up to date as
payments enter and leave; every value matches an independent brute-force
recount in Python. On HI-Small, 83% of laundering payments are the sender's
first payment to that receiver in 24 hours, against 39% of normal ones.

It also finds the temporal cycles each payment closes (money coming back to
where it started, each payment no earlier than the one before), up to 12
payments long. It caught 49 of the 54 laundering cycles listed with HI-Small,
every one whose payments are in time order, as each closed. Payments that
close a ring of three or more are laundering 61.5% of the time, against a
base rate of 0.10%.

A second search drops the time order and finds the shortest ring a payment
closes whatever order its payments came in. It catches all 54 listed cycles.
The 344 extra rings it finds are only 3.2% laundering, though, and the model
gains nothing measurable from them. On HI-Small, what makes a ring suspicious
is that money could have travelled it. Details and costs:
[docs/graph-engine.md](docs/graph-engine.md#rings-in-any-time-order-week-12).

And it measures the widest scatter-gather each payment is part of (one
account paying several that each pay the same final account), from a
neighbour-set intersection. The last payment of 43 of the 44 scatter-gather
attempts in HI-Small sees the attempt's full width; payments in a
scatter-gather 5 accounts wide are laundering 78.8% of the time. The whole
engine runs at about 270,000 payments a second on one core. A batch mode
searches for cycles on several threads and gives exactly the same features,
byte for byte on all of HI-Small. Every structural feature also matches
NetworkX exactly. Design, measurements and tests:
[docs/graph-engine.md](docs/graph-engine.md).

## Scoring

The model is exported from Python to ONNX and run by `crates/score`, which
walks the trees itself:

- **It matches LightGBM.** On all 5,078,345 HI-Small payments its scores agree
  with LightGBM's to within 6 × 10⁻⁸, with no alert decision different.
  Getting there meant fixing how the export rounds split thresholds.
- **It is fast.** About 14 µs per payment for the model (p99 34 µs), and 21 µs
  with the graph (p99 63 µs), on one core.

The consumer scores every payment and writes alerts to an `alerts` topic. Each
alert is confirmed before its payment's offset is stored.

At a review budget of 100 alerts a day, 78% of the model's alerts are
laundering, and it catches 20.5% of the test period's laundering. Hand-written
rules on the same graph patterns manage 22% and 5.8%.

38% of HI-Small's laundering belongs to no pattern IBM lists, and the model
catches almost none of it. That caps recall at about 60% for features like
these. Details, timings and the validation-to-test gap:
[docs/scoring.md](docs/scoring.md).

## Why an alert fired

Each alert carries the five features that moved its score most, in words, and
how far each one pushed it:

```
  +4.58  paid by ACH
  +2.35  the sender's first payment to this receiver in the last 4 days
  +1.48  the sender's money reached the receiver through 13 different middle accounts
```

These come from TreeSHAP, computed in Rust. On 23,408 HI-Small payments they
match LightGBM's own `pred_contrib` to within 2 × 10⁻⁷, with the same top
reason on every one. Explaining takes about 5 ms a payment, so only alerts are
explained.

Summed over the test alerts, the explanations show what the model really
learned. ACH is the largest reason for every alert, and a first payment to a
new payee is usually the second; on HI-Small, ACH carries 48 times the
laundering rate of the other methods. The rings and scatter-gathers are among
the top five reasons for only 1 alert in 5, but those alerts are laundering
86% of the time, against 64% for the rest. What that means for the
project: [docs/explanations.md](docs/explanations.md).

The model was then trained with the payment method left out. F1 falls from
42.8 to 31.6, but without the method single-row features score only 3.9, so
nearly all of what is left comes from the graph features. On ACH payments
alone, where the method can give nothing away, the graph features lift PR-AUC
from 8 to 45. They hold up without IBM's ACH quirk:
[docs/models.md](docs/models.md#without-the-payment-method).

## A graph network

Week 13 adds a two-hop graph network in PyTorch. It scores each payment from
the payments around its sender and receiver: the last 8 in and out of each,
and the last 4 around each of those. All of them were made before the payment
it scores, so it could run live. It marks where a neighbour is one of the
payment's own two accounts, which lets it see payments back and forth and
rings of three. It never sees account ids or labels.

On HI-Small it beats the tree model clearly: F1 53.4 against 42.8, and 67.3
including the sparse tail. That is level with published results that also use
later payments. It catches more of every listed pattern, and its scores agree
between validation and test far better than the trees' do.

With the payment method left out, though, week 13's network was only about
even with the trees, so much of its lead came from IBM's ACH quirk. Week 14
adds the rest of the published network's ideas: port numbers (so it can tell
many payments to one account from payments to many), separate weights for
payments in and out, and updating each neighbour payment with its account's
summary. The design was chosen on validation, without the payment method.
Without the method the network now scores 39.5 F1 against the trees' 31.6;
with it, 55.1. A third hop cost five times as much and did not help.

Week 15 puts the network and the trees together. Feeding the trees'
hand-written graph features into the network made it worse with the payment
method and less steady without it. Blending the two models' scores worked:
`w · logit(network) + (1 − w) · logit(trees)`, with `w` chosen on validation
(it came out at one half). The blend scores 58.9 F1 and 53.4 PR-AUC, the best
so far, with the smallest spread over seeds of any model here.

Week 16 runs the network live. It is written out in Rust with no ML runtime,
and gets PyTorch's scores to within 1.2e-6 on all 2 million validation and
test payments. Each account's last 8 payments in and out are kept, and so is
every payment's encoding while it is inside the window. A payment costs about
150 µs (p99 360 µs), ten times the trees, and the history peaks at about
720 MB on HI-Small. The consumer runs it in shadow (`--network`). Details:
[docs/gnn.md](docs/gnn.md).

## The analyst console

An alert is only useful if someone can act on it. The console puts the
alert queue, the payments around the selected alert and the decision on one
screen:

- **Queue.** Highest score first. Each score is shown with a word beside it,
  so risk is never colour alone, and new alerts arrive live.
- **The payments around the alert,** drawn with money moving left to right.
  The pattern (a ring, a scatter-gather, a fan) is drawn in its colour and
  everything else faded.
- **Why it fired,** in words. Hovering a reason lights up the payments it is
  about.
- **Decision:** genuine, false alarm or needs more, with a note. J and K move
  through the queue; G, F and N decide.

Amounts are in rupees first, grouped in lakhs and crores, with the original
currency beside them. Times are in IST. `npm run build:demo` builds a
clickable version that runs on recorded alerts with no stack behind it.

Behind it, `detektive-store` reads the payment and alert topics into
ClickHouse, committing offsets only after each batch is written.
`detektive-api` (Rust, axum) serves the console from ClickHouse, and keeps
cases and every verdict, with who gave it and when, in Postgres. All of
HI-Small loads in about 20 seconds. The queue answers in under 10 ms, an
account in 25 ms and the payments around an alert in about 50 ms. Details:
[docs/console.md](docs/console.md) and [docs/storage.md](docs/storage.md).

## Keeping it honest in production

- **Drift.** The model export saves the validation period's distribution of
  every feature and of the score. The consumer compares the last 100,000
  payments with it (PSI per feature, PSI and KS for the score) and exports
  the numbers; Rust and Python agree to 10⁻⁹ on the same payments. On
  HI-Small the score stays stable through the full test days (PSI 0.07 to
  0.18), while one graph feature, how often a pair has paid each other, moves
  even between validation days. [docs/drift.md](docs/drift.md)
- **Objectives and alerts.** Five objectives (handling time, producer to
  scored, Kafka to ClickHouse, API latency, API errors), each with page and
  ticket burn-rate alerts over two windows, plus alerts for a stopped
  consumer, a store that is not writing, dead letters and drift. promtool
  tests check that they fire when they should and stay quiet when they should.
- **Load tests.** The consumer handles about 29,000 payments a second with
  the trees, the graph network and drift on, 99% of them in under 250 µs.
  The store writes about 26,000 a second into ClickHouse. The first API load
  test topped out at 10 requests a second with timeouts; it found the
  account and graph queries scanning the window, and an index by account
  took it to 55 with none. [docs/slo.md](docs/slo.md)

## Beside a bank's own system

Synthetic data shows the method works; only a bank's payments can show what
it catches. [docs/pilot.md](docs/pilot.md) covers the way to find out without
risk:

- **Its data in.** A mapping file rewrites any payment export into the
  format the engine reads, refusing values it has no mapping for, and can
  replace account numbers with keyed hashes before the file moves.
- **Shadow mode.** The consumer scores every payment and writes every score,
  with the model it came from, to ClickHouse, but publishes no alert. A crash
  can repeat a score, never skip one; on all of HI-Small that came to
  5,078,345 scores for 5,078,345 payments.
- **The comparison.** Each day, Detektive gets as many alerts as the bank's
  rules raised, its highest-scored payments, and the report sets out what
  the two lists share and what investigation found. Detektive's alerts that
  the rules did not raise were never looked at, so a random sample goes to
  analysts, and their verdicts become an estimate with a 95% interval. On
  HI-Small, against a stand-in for a bank's rules, the estimate's interval
  held the true number on every one of six samples. The stand-in rules
  themselves catch little there, which says more about the data than about
  rules.
- **Alerts where analysts work.** `detektive-forward` sends alerts to
  [Marble](https://github.com/checkmarble/marble), an open-source case
  manager, keyed so a repeat after a crash changes nothing:
  [docs/marble.md](docs/marble.md).

## Running it

Python needs 3.10+; Rust needs a stable toolchain (`rustup`); the console needs
Node 22. The Redpanda parts need Docker and, on Windows, WSL (see
[docs/streaming.md](docs/streaming.md)).

```bash
cd ml
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest

cd ..
python -m detektive_ml.prepare data/raw/HI-Small_Trans.csv data/processed/hi_small.parquet
python -m detektive_ml.explore data/processed/hi_small.parquet --patterns data/raw/HI-Small_Patterns.txt
python -m detektive_ml.baselines.raw_xgb data/processed/hi_small.parquet

# the graph network (CPU PyTorch; about 20 minutes a seed on 2 cores)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e "ml[gnn]"
python -m detektive_ml.gnn.train data/processed/hi_small.parquet --ports --directional --edge-update
```

```bash
cargo test --workspace --all-features
cargo run --release -p detektive-replay -- data/raw/HI-Small_Trans.csv --speed 100 --limit 20 --india

docker compose up -d --build          # Redpanda, consumer, Prometheus, Grafana
docker compose run --rm replay --speed 3600
# dashboard: http://localhost:3000

# the graph window over the whole file, with each payment's features
cargo run --release -p detektive-graph -- data/raw/HI-Small_Trans.csv --features features.csv
bash scripts/check_features.sh       # features against a brute-force recount

# boosted trees on row + graph features (about 6 GB of memory)
cd ml && python -m detektive_ml.models.graph_boost ../data/processed/hi_small.parquet ../features.csv

# the model the stream runs: export it, then score the whole file in Rust
python -m detektive_ml.models.export ../data/processed/hi_small.parquet ../features.csv ../models --scores
cd .. && cargo run --release -p detektive-score -- data/raw/HI-Small_Trans.csv --model models
cargo run --release -p detektive-score -- data/raw/HI-Small_Trans.csv --model models --explain explain.jsonl
DETEKTIVE_MODEL=/models docker compose up -d   # the consumer scores and alerts

# the graph network in Rust: save one, then score the file with it
cd ml && python -m detektive_ml.gnn.train ../data/processed/hi_small.parquet \
    --ports --directional --edge-update --seeds 0 --save ../models/network
cd .. && cargo run --release -p detektive-score -- data/raw/HI-Small_Trans.csv \
    --network models/network --warm-up 3046861 --batch 0
DETEKTIVE_MODEL=/models DETEKTIVE_NETWORK=/models/network docker compose up -d   # network in shadow

# the console: alerts for a whole file, into ClickHouse, then the API
cargo run --release -p detektive-score -- data/raw/HI-Small_Trans.csv --model models \
    --network models/network --warm-up 3046861 --alerts alerts.jsonl
cargo run --release -p detektive-store -- load --payments data/raw/HI-Small_Trans.csv --alerts alerts.jsonl
(cd console && npm install && npm run build)
cargo run --release -p detektive-api -- --console console/dist   # http://localhost:8090
# or the whole stack, which runs the store and the console itself: http://localhost:8090

# drift, day by day, against the validation period
cd ml && python -m detektive_ml.models.drift report ../data/processed/hi_small.parquet ../features.csv ../models
cd .. && cargo run --release -p detektive-score -- data/raw/HI-Small_Trans.csv --model models --drift-every 250000
# simulated analysts against a running API
python scripts/load_api.py --analysts 1,4,16 --seconds 30
# other datasets: SAML-D into IBM's format, Elliptic on its own (docs/validation.md)
cd ml && python -m detektive_ml.adapters saml-d ../data/raw/SAML-D.csv ../data/raw/SAML-D_Trans.csv
python -m detektive_ml.elliptic ../data/raw && cd ..
# plant unseen laundering, score it, report what was caught (docs/robustness.md)
cd ml && python -m detektive_ml.inject plant ../data/raw/HI-Small_Trans.csv ../data/raw/HI-Small_Patterns.txt ../data/injected ../models
# shadow mode, then the comparison with (stand-in) rules (docs/pilot.md)
DETEKTIVE_MODEL=/models docker compose -f compose.yaml -f deploy/pilot/compose.shadow.yaml up -d --build
docker compose run --rm replay --speed 3600
cd ml && python -m detektive_ml.rules ../data/raw/HI-Small_Trans.csv rule_alerts.csv \
    --calibrate-until "2022-09-06 13:36" --from "2022-09-08 16:12" --until "2022-09-11 00:00" --outcomes-from-labels
python -m detektive_ml.shadow_report ../data/raw/HI-Small_Trans.csv rule_alerts.csv --clickhouse http://localhost:8123 \
    --from "2022-09-08 16:12" --until "2022-09-11 00:00" --truth --review-from-labels
# alerts into Marble (docs/marble.md)
MARBLE_API_KEY=... docker compose -f compose.yaml -f deploy/marble/compose.marble.yaml up -d
```

No dataset yet? `python -m detektive_ml.synthetic sample.csv` writes a small
fake file in the same format, good enough to check the pipeline runs.

## Layout

```
crates/    Rust: replay (the payment stream), consumer (reads it from Redpanda),
           graph (the time-windowed graph and its features), score (runs
           the exported trees and the graph network), store (payments,
           alerts and shadow scores into ClickHouse), api (serves the
           console), forward (alerts into Marble)
console/   TypeScript: the analyst console (React)
observability/  Prometheus config and alert rules (with promtool tests),
           Grafana provisioning and dashboards
ml/        Python: data loading, time split, evaluation, baselines, models,
           the graph network, adapters for other data, the shadow comparison
docs/      design notes and the evaluation protocol
deploy/    the public demo (Caddy, setup, replay restarts), and the overrides for
           shadow mode and for sending alerts to Marble
data/      datasets (not committed)
models/    trained models (not committed)
results/   one JSON file per experiment (not committed)
```

## Licence

MIT. The IBM datasets carry their own licence (CDLA-Sharing 1.0).
