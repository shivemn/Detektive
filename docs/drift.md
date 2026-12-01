# Drift

A model is checked once, on the validation period, and then runs on whatever
the stream brings. Drift monitoring asks whether the stream still looks like
what it was checked on. If it does not, the threshold and the precision on
the model card may no longer hold.

The data here is IBM's synthetic AML set, so the shifts below come from the
simulator and from how the graph window fills, not from real customers. The
point is the method, and that its numbers are the same wherever they are
computed.

## What is compared

The reference is the validation period: 1,015,602 HI-Small payments, the ones
the alert threshold was chosen on. `detektive_ml.models.drift` keeps, for
each of the model's 30 features and for its score:

- decile bin edges, taken from the validation values themselves, and the share
  of validation payments in each bin;
- for the score, 99 percentile edges and its cumulative distribution at each.

Live data is compared with that in two ways:

- **PSI** (population stability index), per feature and for the score:
  `Σ (live − ref) · ln(live / ref)` over the bins. The usual reading is under
  0.1 stable, 0.1 to 0.25 worth a look, over 0.25 a real shift. Shares are
  floored at 10⁻⁴, so an empty bin does not make it infinite.
- **KS** for the score: the largest gap between the live and the reference
  cumulative distributions, read at the 99 percentile edges.

The model export writes the reference next to the model as `drift.json`, so a
model and its reference always travel together.

```bash
cd ml
# a reference on its own (the export writes one too)
python -m detektive_ml.models.drift reference ../data/processed/hi_small.parquet ../graph.csv ../models
# day by day over validation and test, against that reference
python -m detektive_ml.models.drift report ../data/processed/hi_small.parquet ../graph.csv ../models
```

## The same numbers in Python and in Rust

`crates/score/src/drift.rs` reads `drift.json` and keeps the same counts over
a rolling window. Getting the two to agree took three decisions:

- **Bins are right-closed, and edges are values that occur.** Bin *i* holds
  `edges[i−1] < x ≤ edges[i]`. The edges are lower quantiles, so each one is a
  real float32 value of the feature, and a value equal to an edge lands in the
  same bin in both languages (`searchsorted(side="left")` in NumPy,
  `partition_point(|e| e < x)` in Rust).
- **Scores are binned at six decimals**, rounding half to even in both. A tree
  model gives crowds of payments exactly the same score, and a bin edge often
  sits on such a crowd. The Rust scorer agrees with LightGBM to within 6 × 10⁻⁸,
  which was enough to tip a crowd across an edge: before rounding, one test
  window gave a KS of 0.25 in Rust and 0.045 in Python.
- **A missing value goes in the last bin**, in both.

A test (`crates/score/tests/drift_parity.rs`) runs a 4,000-payment sample
through the Rust graph engine, the scorer and the drift monitor, and checks
every feature's PSI and the score's PSI and KS against Python's to within
10⁻⁹.

## Hour and weekday are seasonal

A window shorter than a week always sees only some weekdays and some hours,
so these two features always differ from a reference that spans several days.
They are reported, and marked `seasonal`, but they are left out of "the
most-drifted feature" and never raise an alert.

## In the stream

The consumer keeps a drift monitor when its model directory holds
`drift.json`. It covers the last 100,000 scored payments by default
(`--drift-window`), not a span of time: a quiet hour and a busy one weigh the
same, and a handful of payments on an empty day cannot swing it. Every 1,000
scored payments it updates:

| Metric | Meaning |
| --- | --- |
| `detektive_drift_psi{feature,seasonal}` | PSI of each feature over the window |
| `detektive_drift_worst_psi` | the highest, hour and weekday left out |
| `detektive_drift_score_psi` | PSI of the score |
| `detektive_drift_score_ks` | KS of the score |
| `detektive_drift_window_payments` | payments the window holds so far |

The stream dashboard has a row for them, and two alert rules read them
([slo.md](slo.md#drift)). `detektive-score --drift-every N` prints the same
numbers over a file, every N payments.

## What HI-Small shows

Day by day against the validation reference (`drift report`, which also
saves the full table, every feature included, to `results/`):

| Day | Period | Payments | Score PSI | Score KS | Features over 0.25 | Most moved |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 6 Sep | validation | 202,060 | 0.24 | 0.17 | 0 | pair_count 0.20 |
| 7 Sep | validation | 482,751 | 0.05 | 0.07 | 0 | pair_count 0.07 |
| 8 Sep | validation | 330,791 | 0.21 | 0.20 | 1 | pair_count 0.82 |
| 8 Sep | test | 151,982 | 0.18 | 0.19 | 2 | pair_count 1.14 |
| 9 Sep | test | 654,467 | 0.10 | 0.08 | 1 | pair_count 0.88 |
| 10 Sep | test | 208,325 | 0.07 | 0.06 | 1 | pair_count 0.75 |
| 11–18 Sep | test (tail) | 11 to 396 a day | 5.8 to 7.3 | 0.75 to 0.81 | 17 to 21 | payment_format 8.8 |

What it says:

- **The score holds on the full test days.** Score PSI 0.07 to 0.18 is
  "worth a look" at most, which fits the test results staying close to
  validation ([scoring.md](scoring.md)).
- **One feature moves: `pair_count`,** how often the sender has paid this
  receiver inside the window. Even within validation it swings from 0.07 to
  0.82 between days. A reference built from three days averages over days
  that differ, so a single day sits away from it; this feature needs a longer
  reference or a wider bin before its alert means much.
- **The sparse tail is a different world.** After 10 September a few hundred
  payments a day remain, mostly laundering (see
  [data-notes-hi-small.md](data-notes-hi-small.md)). Everything shifts, the
  payment method most of all. This is why the main results leave the tail out.

Over the rolling window in Rust (`--drift-every 250000`) the start of the
stream shows something the daily table cannot: **warm-up**. In the first
days the graph window is still filling, so the graph features read lower than
they ever do in validation (`pair_count` PSI 7.5, 17 features over 0.25). It
falls as the window fills, to no feature over 0.25 by 7 September, then
`pair_count` climbs back to 0.75 to 1.15 through the test period. Drift
alerts in a freshly started consumer mean little until its graph window has
been full for a while; the alert rules wait for 10,000 payments in the drift
window, but not for a full graph window, so expect a ticket in the first days after a cold
start.

## Not done

- No automatic response. Drift raises a ticket; retraining is a person's
  decision.
- The reference is fixed at export. A rolling reference would hide slow drift,
  which is why it was not chosen, but it is a choice to revisit with real data.
- Label drift (how much laundering there is) cannot be watched live: labels
  stay out of the stream and the store by design. Analyst verdicts are the
  nearest thing, and the console keeps them.
