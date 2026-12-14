# Behaviour, payment flows and investigation workload

**Keep the existing alert policy.** Across 21,507,246 synthetic payments,
the new features helped some measures and hurt others. The 78-input model
missed every non-ACH positive on both IBM test periods. Its lower HI-Small
false-positive count came with fewer hits, and LI-Small deteriorated on
both counts. The 54-input [history comparison](history-shadow.md) remains
the stronger overall candidate. The new models are offline experiments.

## 1. Account behaviour

The [Rust extractor](../crates/score/src/signals.rs) maintains a rolling
seven-day profile. Its 16 features cover sender and receiver counts,
distinct counterparties, one-hour velocity relative to the preceding
167 hours, prior directed pair frequency, novelty, self-payment and
currency changes. Amount deviations compare log amounts in the same
account, direction and currency. The standardized deviation requires
three observations and non-negligible variance. Missing history stays
missing. Counts start at zero. New counterparties include cold starts.

The caller supplies deduplicated transactions in increasing timestamp
and transaction ID order. Exact hour and week boundaries remain eligible.
A transfer reads prior state before updating either endpoint. Account
IDs serve as lookup keys. The standalone models never receive raw IDs,
payment method, scenario name or the laundering label as features.
Other signals may correlate with payment method.

## 2. Temporal graph

Ten more features track distinct incoming and outgoing neighbours of both
endpoints, elapsed time and same-currency amount change from the sender's
last receipt, direct returns, three-edge cycles, gather-then-distribute
activity and search truncation. The last hour excludes self-transfers.
A triangle requires two prior legs in increasing timestamp order and
a closing transaction later in replay order. Search examines up to 32
recent edges per side. A hub can hide a longer or older path.

The first comparison fits 120-tree LightGBM models with 16 or 26 inputs,
seed 42, all training positives and a seeded 20% sample of negatives.
The second uses the original 54-input history model and adds 24 new
inputs. Two flags already exist in the reference matrix. We verified
transaction IDs, labels and tail masks before joining. Both history runs
use seed 2, 458,753 identical sampled HI training rows and 240 trees.
Each model chooses its own F1 threshold on chronological validation.
This is a single-seed comparison and the IBM periods have been examined
in earlier experiments. Scores are uncalibrated.

| Test | Model | Hits | False positives | Precision | Recall | F1 | Non-ACH hits |
|---|---|---:|---:|---:|---:|---:|---:|
| HI | Behaviour | 277 | 1,403 | 16.49% | 24.23% | 19.62% | 0 / 144 |
| HI | Behaviour + flows | 282 | 1,881 | 13.04% | 24.67% | 17.06% | 0 / 144 |
| HI | History | 535 | 104 | 83.72% | 46.81% | 60.04% | 0 / 144 |
| HI | History + new signals | 521 | 91 | 85.13% | 45.58% | 59.37% | 0 / 144 |
| LI | Behaviour | 83 | 1,896 | 4.19% | 10.49% | 5.99% | 1 / 205 |
| LI | Behaviour + flows | 88 | 2,444 | 3.48% | 11.13% | 5.30% | 1 / 205 |
| LI | History | 142 | 138 | 50.71% | 17.95% | 26.52% | 0 / 205 |
| LI | History + new signals | 132 | 151 | 46.64% | 16.69% | 24.58% | 0 / 205 |

We used the existing 60/20/20 timestamp boundaries and excluded the
sparse suffix under the [history protocol](history-experiment.md). The
seven-day window warms up as the replay progresses. Both IBM files have
short histories, so full-week coverage differs between training and test.
LI uses the HI weights and thresholds unchanged.

## 3. Independent simulator

The SAML-D test interval contained 1,900,990 payments and 2,143 positives.
Both standalone models first scored this interval with frozen HI weights.
Separate runs trained on the earliest SAML-D period, chose a threshold on
its middle period and scored the same final interval. No final-period
labels went into training or threshold selection.

| Training | Model | Hits | False positives | Precision | Recall | F1 | Non-ACH hits |
|---|---|---:|---:|---:|---:|---:|---:|
| HI | Behaviour | 5 | 1,683 | 0.30% | 0.23% | 0.26% | 4 / 1,907 |
| HI | Behaviour + flows | 4 | 2,985 | 0.13% | 0.19% | 0.16% | 3 / 1,907 |
| SAML-D | Behaviour | 821 | 385 | 68.08% | 38.31% | 49.03% | 729 / 1,907 |
| SAML-D | Behaviour + flows | 804 | 388 | 67.45% | 37.52% | 48.22% | 714 / 1,907 |

Local training materially changes the result. The standalone model
trained on HI transfers poorly. These numbers cover the new feature
families only. The [SAML-D adapter](../ml/src/detektive_ml/adapters.py)
uses bank location, minute timestamps and one reported amount for both
sides. These simplifications limit cross-simulator comparisons. SAML-D is
synthetic and provides no evidence of real customer outcomes.

## 4. Grouping investigations

[Case review](../ml/src/detektive_ml/case_review.py) selects the highest
100 scores per UTC day, breaking ties by transaction ID. It groups selected
payments connected by a shared endpoint within one hour on the same day.
Links are transitive. A case can span more than an hour. Its priority is
the maximum member score. The queue contains ordered transfers and local
account indices. Case IDs are scoped to one source and model run.
Case membership never uses truth labels. The export contains no labels.

| Test | Model | Hits / 300 payments | Cases | Cases with a positive | Distinct listed attempts | Unlisted hits |
|---|---|---:|---:|---:|---:|---:|
| HI | History | 275 | 285 | 266 | 113 / 183 | 0 |
| HI | History + new signals | 276 | 280 | 262 | 113 / 183 | 0 |
| LI | History | 145 | 283 | 136 | 44 / 59 | 6 |
| LI | History + new signals | 131 | 284 | 121 | 42 / 59 | 3 |

Grouping holds payment volume fixed. It can merge unrelated attempts at
a shared account. On HI, two augmented cases contained multiple listed
attempts. On SAML-D the locally trained behaviour model found 1,055
positives in 6,600 daily picks, grouped into 6,587 cases. There were no
equivalent attempt IDs for that dataset. Daily ranking is retrospective.
A positive member does not establish that a whole case is valid. These
counts do not measure investigator time or production queue latency.

[IBM scores and cases](signals-ibm.json) · [SAML-D scores and cases](signals-saml.json).
The JSON files contain model locks, thresholds, training settings, file
fingerprints and aggregate counts. The individual queues and weights
stay outside version control.

## 5. Recovery and load measurements

The [interruption test](../crates/consumer/tests/throughput.rs) sends
synthetic payments in order on one input partition. It uses the installed
30-input reference tree and the existing shadow bundle. The new research
signals are benchmarked separately. A reader checks contiguous output
offsets across 12 score partitions and compares the SHA-256 of every
repeated payload. The test cancels the consumer task during processing,
then starts another consumer from disk against the same broker.

| Measurement | Local Redpanda result |
|---|---:|
| Unique inputs and unique outputs | 500,000 each |
| Scored when interrupted | 126,000 |
| Processed after restart | 376,000 |
| Total score records / identical retries | 502,000 / 2,000 |
| Lost IDs / inconsistent repeats / published alerts | 0 / 0 / 0 |
| Active processing time after restart | 13.287 s |
| Resumed throughput | 28,298 payments/s |
| Handler p99 histogram upper bound | 250 µs |
| Restart through exit, including a 5 s idle timeout | 20.766 s |
| Journal size | 132,713,615 bytes |
| Test process peak resident memory | 211,728 KiB |

The temporary Redpanda v26.1.14 broker ran with one CPU and a 1,536 MiB
container memory limit. This was a short local burst of regular, low
complexity transfers, with the input preloaded. The handler metric excludes
broker delivery time. The memory figure includes the client test harness.
The broker stayed up. Three 60,000-payment mock runs also recovered all
IDs with 2,000 retries each. The retry count depends on timing. At-least-once
delivery requires downstream deduplication by source, bundle and tx_id.
Long-duration backpressure, broker loss, disk exhaustion, arbitrary
partition schedules and real workloads remain unverified.

A separate release-mode in-memory test processed 500,000 one-minute
payments across roughly 347 simulated days. The signal window stayed at
10,081 events after warm-up. Observed p50 was 866 ns and p99 was 3,690 ns
on this synthetic workload. The IBM replays peaked at 3,732,489 and
5,092,558 retained events. The window bounds event age. Peak memory still depends on traffic. The extractor loads and orders the entire input file.

## Reproduce the study

Use the repository root with the project Python environment active.
Follow [history preparation and fitting](history-experiment.md) first.
Keep the same `work` variable, reference models, HI and LI caches and
`$work/run` weights. Use a disk with space for the CSV files and several
gigabytes of intermediate matrices. The two original caches can be
linked under lower-case names on Linux. The model commands require
fresh output directories.

```bash
set -eu
mkdir -p "$work/features" "$work/cache"
ln -s "$work/HI" "$work/cache/hi"
ln -s "$work/LI" "$work/cache/li"
python -m detektive_ml.adapters saml-d data/raw/SAML-D.csv "$work/saml.csv"
for key in hi li saml; do
  raw="data/raw/${key^^}-Small_Trans.csv"
  if [ "$key" = saml ]; then raw="$work/saml.csv"; fi
  cargo run --release --locked -p detektive-score --example signals -- \
      "$raw" "$work/features/$key"
done
for target in hi li saml; do
  python -m detektive_ml.models.signals "$work/features" "$work/trials" hi "$target"
done
python -m detektive_ml.models.signals "$work/features" "$work/trials" saml saml
for target in hi li; do
  python -m detektive_ml.models.augment_history "$work/features" \
      "$work/cache" "$work/run" "$work/trials/paired" "$target"
done
python -m detektive_ml.case_review "$work/features" "$work/trials" \
    data/raw "$work/ibm.json" --targets hi li --queues "$work/cases-ibm"
python -m detektive_ml.case_review "$work/features" "$work/trials" \
    data/raw "$work/saml.json" --targets saml --queues "$work/cases-saml"
python -m pytest -q ml/tests/test_signals.py ml/tests/test_adapters.py
cargo test --locked -p detektive-score -p detektive-consumer
cargo test --release --locked -p detektive-score --lib bounded_activity_soak \
    -- --ignored --nocapture
```

For the broker tests, [export the shadow bundle](history-shadow.md) and
set the two paths below. The final command requires local Docker, a cached
Redpanda image, cached Cargo dependencies and free loopback port 19763.
It starts and stops an isolated test container. The existing stack is
independent of the test.

```bash
export DETEKTIVE_REFERENCE="$PWD/models"
export DETEKTIVE_HISTORY="$work/bundle"
cargo test --release --locked -p detektive-consumer --test throughput \
    interrupted_shadow_run -- --ignored --nocapture
bash scripts/test-recovery-load.sh
```
