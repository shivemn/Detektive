# Account history and AML detection

## Decision

**Keep the current alert policy and evaluate the new model in shadow first.**
On the held-out HI-Small period the new model found about 179 additional
positive payments and raised about 52 fewer false alarms on average. It
also sent about 126 more payments for review. A fixed number of reviews
reached slightly fewer distinct listed laundering attempts. All three history runs
still missed every non-ACH positive at their validation thresholds.

The results below are offline measurements on synthetic transactions.
The candidate weights are separate research files. The default consumer still uses the
same 30 inputs and threshold. The [shadow comparison](history-shadow.md)
now tests the selected history model and a non-ACH specialist in Rust.
It leaves the analyst console and published alerts unchanged.

## HI-Small

The trimmed period contains 1,014,774 payments, 1,143 positives, 459 positives
outside listed attempts and 183 distinct listed attempts. The final sparse
1,108 payments include 655 positives. They are excluded here and reported
separately in the JSON. The baseline reproduces the original tree results.
F1, precision, recall and PR-AUC are percentages. Counts are per test period.
The control and history rows are the mean ± population standard deviation
over three training seeds. The baseline is the single shipped tree.

| Model | F1 | Precision | Recall | PR-AUC | True hits | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 42.93 | 68.19 | 31.32 | 40.18 | 358.0 | 167.0 |
| Control | 39.84 ± 1.33 | 63.32 ± 2.74 | 29.08 ± 0.92 | 37.19 ± 1.00 | 332.3 ± 10.5 | 193.0 ± 19.0 |
| History | 59.82 ± 0.22 | 82.41 ± 0.96 | 46.95 ± 0.15 | 54.22 ± 0.55 | 536.7 ± 1.7 | 114.7 ± 7.7 |

| Model | 50/day | 100/day | 250/day | Unlisted hits at threshold | Attempts reached at threshold |
|---|---:|---:|---:|---:|---:|
| Baseline | 136.0 | 234.0 | 409.0 | 3.0 | 143.0 |
| Control | 132.0 ± 3.6 | 227.0 ± 3.7 | 382.7 ± 12.3 | 4.3 ± 0.9 | 138.7 ± 2.4 |
| History | 146.3 ± 1.7 | 275.3 ± 2.1 | 529.0 ± 1.4 | 2.3 ± 2.1 | 170.3 ± 0.5 |

The first three budget columns count true positives among 150, 300 and 750
reviews respectively. The last two columns refer to the separate threshold
policy, where the number of alerts varies.

### Which detections changed?

- At 100 reviews per day, precision rose from 78.0% to 91.8% on average.
  The baseline reached 114 listed attempts and four unlisted positives.
  The new runs reached 106, 113 and 113 listed attempts and zero unlisted
  positives at that budget. More selected payments belonged to the same
  attempts. A team investigating cases should track this loss of breadth.
- At their validation thresholds, the history models raised 639–658 alerts
  versus 525. They gained 221–230 positive payments the baseline missed
  and lost 40–52 it caught. Positive sets overlap only partially.
- Of 999 ACH positives, the baseline found 358 and the history models found
  535–539. All four missed the 71 cheque, 38 credit card, 22 cash and
  13 Bitcoin positives. Only 0, 5 and 2 of the 459 unlisted positives
  were caught in the three new runs. The baseline found three.
- The clearest gain is coverage of known synthetic patterns. A future
  comparison should test a model without method-related features and
  a review strategy that values distinct investigations. Use a fresh
  evaluation period to choose between them. This period has now been examined.

## Transfer to LI-Small

The same six research models were scored unchanged on the lower-prevalence
dataset. Its trimmed test period contains 791 positives. Of these, 582 are
outside the 59 listed attempts. The full-period test contains 925 positives.

| Model | F1 | Precision | Recall | PR-AUC | True hits | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 17.83 | 28.90 | 12.90 | 12.08 | 102.0 | 251.0 |
| Control | 17.16 ± 1.06 | 26.81 ± 3.05 | 12.64 ± 0.45 | 11.04 ± 0.33 | 100.0 ± 3.6 | 276.7 ± 35.8 |
| History | 26.21 ± 0.35 | 48.26 ± 1.74 | 17.99 ± 0.26 | 19.31 ± 0.23 | 142.3 ± 2.1 | 153.0 ± 10.8 |

| Model | 50/day | 100/day | 250/day | Unlisted hits at threshold | Attempts reached at threshold |
|---|---:|---:|---:|---:|---:|
| Baseline | 74.0 | 93.0 | 128.0 | 4.0 | 37.0 |
| Control | 67.7 ± 3.3 | 91.0 ± 0.8 | 124.7 ± 6.6 | 7.7 ± 1.7 | 36.0 ± 2.2 |
| History | 101.7 ± 0.5 | 140.7 ± 3.7 | 173.7 ± 2.4 | 3.0 ± 0.0 | 41.0 ± 2.2 |

At 100 reviews per day the history models found 136–145 positive payments
and reached 41–44 listed attempts. The original tree found 93 and reached
37. At the validation thresholds, only three unlisted payments were found
per history run. Recall stayed below 19% despite the improved rankings.

The reference here is the local 30-input model.txt scored by Python
LightGBM against this replay. Its LI-Small F1 of 17.83% differs from the
17.5% historical transfer result in [validation](validation.md). Only
HI-Small had an archived score file for a transaction-level parity check.
Use the within-run comparison for this experiment. Verify LI-Small Rust
parity separately before using its scores for a release decision.

## What must happen before rollout

1. Implement the same lookbacks and missing values in Rust. Compare
   each input, score and decision across time ties, restart and expiry.
   The existing scorer cannot serve a 54-feature research model as-is.
2. Test the rare payment methods and unlisted cases on a new time period
   and a different simulator. Report workload and attempt coverage at the
   same budget as the original queue.
3. Calibrate on representative labels, measure latency and memory under
   load, then run beside the live system without publishing new alerts.
   Keep a tested rollback to the original bundle.

## What the experiment measures

The reference is the existing 30-feature HI-Small LightGBM tree, evaluated
with its saved threshold. Each of three seeds also trains a matched pair.

- The **control** uses just the 30 original inputs.
- The **history candidate** adds 24 measurements of prior activity.
- Each pair uses the same rows and LightGBM settings. Comparing the pair
  isolates the effect of adding history under this training recipe. Comparing
  to the reference also changes the training recipe.

For each sender and receiver, the candidate looks separately at incoming
and outgoing payments. It counts payments over the preceding hour and day.
For the most recent payment in that direction within a day it records elapsed
minutes, whether the method and counterparty match, and the change in log
amount. The amount comparison requires matching currencies. Inbound records
use the received amount and currency. Missing history stays missing.

The ascending (timestamp, tx_id) order matches the Rust replay. At equal
timestamps only smaller IDs are visible. The window includes the payment
exactly 24 hours earlier. IDs are lookup keys only. Neither labels, attempt
membership nor future activity enter the 24 features. Historical payments
before the split remain available as context. This assumes that the input
stream is in the same order as the replay.

## Evaluation rules

- The [project protocol](evaluation-protocol.md) sets the chronological
  60/20/20 split and excludes the sparse tail from headline results. Both
  variants run with seeds 0, 1 and 2. For training speed, each uses every
  positive and a seeded 15% sample of negatives from the training period.
  Validation and test keep every payment. A sampled model score is a ranking
  signal and needs separate calibration before probability interpretation.
- Each candidate and control uses 240 trees. Each threshold maximizes F1 on
  full HI-Small validation only. Training writes an artifact manifest before
  evaluation. The LI-Small transfer uses those same weights, category codes
  and thresholds without target-label tuning. Both datasets come from the
  IBM simulator. LI-Small tests a prevalence shift within that simulator.
- Counts at a fixed threshold measure the resulting queue size. The budget
  comparison instead ranks the entire day, breaking ties by ascending
  transaction ID and including partial days. It estimates retrospective
  triage capacity. It cannot predict live arrival latency or analyst time.
- A listed attempt counts as reached if any of its payments in the evaluated
  time range is selected. Unlisted means a positive label with no matching
  row in the IBM pattern file. It does not establish a new laundering type.
  Training-seed variation does not measure uncertainty over new data.

## Reproduce locally

Use the repository root with the ML package installed in a virtual environment
and the local baseline bundle (model.json, model.txt, scores.csv). Keep
feature matrices and tree weights outside version control. The script reads
the same prepared graph CSV format used by the original trainer.

```bash
set -eu
module=detektive_ml.models.history_experiment
work="$(mktemp -d)"
for name in HI LI; do
  raw="data/raw/${name}-Small_Trans.csv"
  cargo run --release --locked -p detektive-graph -- "$raw" \
    --batch 4096 --threads 4 --features "$work/$name.csv"
  opts=()
  if [ "$name" = LI ]; then opts=(--transfer); fi
  python -m "$module" prepare --raw "$raw" --graph "$work/$name.csv" \
    --cache "$work/$name" --models models "${opts[@]}"
done
python -m "$module" fit --cache "$work/HI" --models models --out "$work/run"
for name in HI LI; do
  python -m "$module" evaluate --cache "$work/$name" --models models \
    --raw "data/raw/${name}-Small_Trans.csv" \
    --patterns "data/raw/${name}-Small_Patterns.txt" --out "$work/run"
done
python -m pytest -q ml/tests/test_history.py
```

Inputs, software versions, seed-specific thresholds, confusion counts and
feature order are recorded in the [training manifest](history-training.json),
[HI-Small results](history-hi-small.json) and
[LI-Small transfer results](history-li-small.json).
The HI-Small evaluation checks the reference model against every saved test
score to within 1e-6 and requires identical threshold decisions. The hashes
identify the files used here. Line endings and software versions can affect
file hashes across platforms.
