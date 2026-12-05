# Detektive: finding laundering rings in a payment stream

Money laundering through payment systems rarely looks suspicious one payment
at a time. A mule account receiving ₹49,000 is ordinary. What gives it away
is the shape around it: fourteen accounts that never dealt with it before
paying in within a day, the money leaving again in near-identical amounts,
and three hours later arriving back where it started. Banks mostly catch this
with rules over single payments and with analysts reading the alerts those
rules raise, most of them false.

Detektive is an attempt at doing it the other way round: keep the payment
graph live, look for the shapes as each payment arrives, score the payment
with what the shapes say, and hand the analyst an alert that explains itself.
This is a summary of what it does, how well, and where it stops working.

All the data is public, and most of it synthetic. No number here comes from
real bank payments.

## The data, and keeping the test honest

The main dataset is IBM's AML simulation (HI-Small): 5 million payments over
18 days, 0.10% of them laundering, generated with eight laundering patterns.
Simulated data has a trap in it. Its last days hold very few payments, most
of them laundering, which makes any model look far better than it is: every
F1 score here roughly doubles if those days are counted. The results below
leave them out, and say so.

The protocol is fixed before any model: a time split (the first 60% of
payments to train, the next 20% to choose settings and the alert threshold,
the last 20% to test, once), three seeds for everything, and the threshold
chosen on validation, never on test. The floor, a boosted-tree model on each
payment's own fields, scores 12.4 F1.

## The engine

The engine is Rust. A replayer turns the dataset into a timed stream on
Redpanda (Kafka's API); a consumer reads it with at-least-once delivery,
duplicates dropped and undecodable messages set aside. Each payment goes into
a graph that keeps the last four days, per account, and the pattern searches
run against it:

- **Rings**: money returning to where it started, up to 12 payments long,
  searched in time order with a budget so one busy account cannot stall the
  stream. It catches 49 of HI-Small's 54 laundering cycles as they close; a
  second search, not tied to time order, finds the rest.
- **Scatter-gather and gather-scatter**: money split across intermediaries
  and gathered again, found by intersecting neighbour sets. 43 of 44 are
  seen at full width by their last payment.
- **Fan-in, fan-out and first contact**: how many accounts paid this one, how
  many of them for the first time. 83% of laundering payments are a sender's
  first to that receiver in a day, against 39% of ordinary ones.

Each feature is checked against an independent recount, brute force or
NetworkX, in CI. The engine handles 270,000 payments a second on one core,
with the busiest four-day window in 183 MB.

The important detail is that every feature is computed in stream order:
each payment sees only the payments before it, as it would in production.
Published results on this dataset reach about 63 F1 with features computed
over the whole graph, later payments included. That is a number a live
system cannot have.

## The models

Boosted trees on the engine's features take F1 from 12.4 to 42.8. Of those
30 points, 27 come from the graph features. A graph neural network trained
on the payment graph itself (message passing over payments, with separate
weights for money in and money out, and edge updates) reaches 55.1, and a
blend of the two, weighted on validation, reaches **58.9 ± 0.4**.

Both run in Rust, inside the consumer. The trees are walked directly from
their ONNX export and match LightGBM to 6 × 10⁻⁸; the network is a few
matrix products over each account's recent history. With both on, a payment
is handled in under 250 microseconds at the 99th percentile, about 29,000 a
second through the full consumer.

Every alert carries its reasons, computed exactly for trees (TreeSHAP) and
written as sentences: *closes a ring of 4 accounts in 3 hours; the receiver
was paid by 14 accounts it never dealt with; all payments ACH, amounts within
8% of each other*.

## Around the models

A score is not a product. The rest is what lets someone use it:

- **Storage**: payments and alerts in ClickHouse, cases and every verdict,
  with who gave it and when, in Postgres. An index of payments by account
  came out of a load test, where the first version of the account view
  scanned four days of data per click; it took the API from 10 to 55
  requests a second.
- **The console**: the queue, the payments around the alert drawn in time
  order with the pattern highlighted, the reasons, and a verdict in one key.
  Amounts in rupees, times in IST.
- **Operations**: drift of every feature and of the score against the
  validation period, in Rust and Python with identical numbers; service level
  objectives for handling time, freshness and the API, with burn-rate alerts
  tested in promtool; Grafana dashboards for all of it.
- **Beside a bank**: a mapping that reads any payment export (pseudonymising
  accounts if wanted), a shadow mode that scores every payment and alerts no
  one, a report that sets those scores against the bank's own rule alerts at
  the same number a day, and a forwarder that sends alerts to Marble's case
  manager.

## Where it stops working

This is the part I learned most from.

**On laundering it has not seen.** I planted laundering into the test days,
changing one thing at a time, and scored it with the frozen models. IBM's own
attempts in those days are caught at 60% of payments. The same attempts moved
onto ordinary accounts drop to 21%: much of what the models learned is who is
paying, not what the payments look like. The graph network, best on the test
period, catches under 2% of them, because what it learned is mostly that
accounts which laundered before launder again. Paid by cheque instead of
ACH, nothing is caught at all: 87% of HI-Small's laundering is ACH, and both
models took the shortcut. Cut to a tenth of the amount, almost nothing.

**On other data.** Retrained on SAML-D, a separate simulator built with AML
specialists, the same pipeline reaches 65.4 F1, and the graph features are
worth 50 points of it. But the models trained on HI-Small score nothing on
SAML-D: two simulators encode laundering differently, and each model learns
its own. On Elliptic's real Bitcoin data, where the account-level engine has
nothing to run on, the same tree method matches the published random forest
(78.7 against 78.8 F1), and like every model on that data, it catches almost
nothing after a large dark market shut down and the illicit activity changed.

The pattern is the same three times: models catch what they have seen. The
engine and the training pipeline travel between datasets; a trained model
does not, and shortcuts in synthetic data become blind spots.

## What it would take to use for real

- **Retraining on the institution's own data**, with the robustness checks
  above as a gate: a new model has to be scored on planted laundering, not
  only on its test period.
- **Fixing the shortcuts**: training without the payment method or with it
  shuffled for part of the laundering, and thinning account history for the
  network so it has to learn shapes.
- **A shadow-mode pilot**, beside the existing rules, on payments that never
  leave the institution (in India, payment data must stay in India). That is
  the only way to know what it catches in real payments. The tooling for it
  is built and tested on HI-Small ([pilot.md](pilot.md)); what it needs now
  is a bank's payments, its rules' alerts and its analysts' verdicts, with a
  random sample of Detektive's own alerts reviewed blind.

## Built with

Rust (tokio, rdkafka, axum, the clickhouse and tokio-postgres clients),
Python (polars, LightGBM, XGBoost, PyTorch for the graph network), React and
TypeScript with Cytoscape for the console, Redpanda, ClickHouse, Postgres,
Prometheus, Grafana and Caddy. Everything in the repository is open source
under the MIT licence; the datasets carry their own licences.
