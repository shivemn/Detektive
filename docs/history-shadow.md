# Account history in the shadow consumer

**Keep the deployed tree and alert threshold unchanged.** The history model
detects more labelled payments in both synthetic datasets. It still misses
all labelled non-ACH payments at its threshold. The separate non-ACH model
adds very few hits for the review time it consumes. Neither model publishes
alerts. This comparison does not change case assignments or the console.

See [the follow-up study](signals.md) for seven-day profiles, temporal
graph signals, SAML-D transfer, case grouping and a Redpanda recovery test.

## What changed

The consumer can now score the same ordered stream with the existing 30
inputs and two extra models. The history model adds 24 inputs. For each
endpoint, it considers prior outgoing and incoming transactions separately.
It counts payments in the last hour and day, then compares time, payment
method, peer and log amount with the most recent eligible payment. A
currency mismatch produces a missing amount difference. An unseen account
has zero counts and four missing comparisons. Window boundaries are inclusive.
The consumer reads all four histories before updating either account.

The non-ACH model uses 48 of those 54 inputs. Its routing rule accepts
known payment formats with a positive reference code. ACH maps to zero.
Unknown methods skip this model. The model omits the format, same-format
ring flag and all four prior-method flags. Other variables can still
correlate with method. The consumer keeps the reference score and graph
network fields intact and adds a `comparison` object on the research topic
only. Its `bundle` identifies the SHA-256 of the manifest. The `history` and
`specialist` fields contain a score and an `over_threshold` flag, with a
null specialist outside the cohort. These scores are ranking signals.
Negative sampling makes an absolute risk interpretation unreliable.

## Held-out results

These are payment counts on the chronological test periods after excluding
the sparse tail, using validation-selected models and thresholds. Both
datasets come from the same simulator. LI-Small used frozen HI-Small
weights, feature codes and thresholds. See [the original experiment](history-experiment.md)
for the controls, split and all three seeds.

| Dataset | Model | Hits | False positives | Reviews | F1 |
|---|---|---:|---:|---:|---:|
| HI-Small | Current | 358 | 167 | 525 | 42.93% |
| HI-Small | History seed 2 | 535 | 104 | 639 | 60.04% |
| LI-Small | Current | 102 | 251 | 353 | 17.83% |
| LI-Small | History seed 2 | 142 | 138 | 280 | 26.52% |

On HI-Small the history model would add 114 reviews while finding 177 more
positive payments. At a fixed 100 reviews per day, the number of positive
payments rises from 234 to 275, but the number of distinct listed attempts
falls from 114 to 113. On LI-Small the same budget reaches 44 attempts
instead of 37. Daily rankings are retrospective. They use the whole day's
scores and do not measure real-time queue latency.

### Non-ACH experiment

We fitted three 140-tree models, retaining all 392 training positives and a
seeded 25% sample of negatives from the HI-Small non-ACH cohort. The
validation period contained 158 positives. Each seed used its own
validation F1 optimum. Seeds 0 and 2 tied at 1.373% and the first seed
won the tie. The chosen threshold was 0.0213012. The history model won
its own validation comparison at a threshold of 0.575177. Test results did
not select the exported weights.

| Dataset | Non-ACH payments | Hits / positives | False positives | Precision | Recall | Hits at 25 reviews/day |
|---|---:|---:|---:|---:|---:|---:|
| HI-Small | 876,633 | 1 / 144 | 187 | 0.53% | 0.69% | 0 / 75 |
| LI-Small | 1,201,518 | 5 / 205 | 500 | 0.99% | 2.44% | 1 / 75 |

Both the current tree and history tree made zero non-ACH referrals on these
periods. The specialist found one Bitcoin transaction on HI-Small and four
Bitcoin transactions plus one cheque on LI-Small. It found no cash or credit
card positives. Across seeds the HI-Small false positive count ranged from
169 to 579 for one hit. LI-Small ranged from 434 to 923 for three to five hits.
Adding the selected specialist to history would raise HI-Small false
positives from 104 to 291 and LI-Small from 138 to 638. Keep it out of
analyst queues. Better evidence requires fresh labelled examples, especially
cheques, and evaluation of distinct cases and analyst time at fixed capacity.

[Specialist training and validation](non-ach-training.json) ·
[All test results by seed and payment code](non-ach-results.json) ·
[Exported inputs, thresholds, hashes and score errors](history-shadow.json)

## Reproduce locally

Start at the repository root with the project's Python environment, reference
model files and the HI, LI and run directories created by the
[history experiment](history-experiment.md). Use that same `work` directory.
The training and export commands require new output directories.

```bash
python -m detektive_ml.models.non_ach --hi "$work/HI" --li "$work/LI" \
  --out "$work/specialist"
python -m detektive_ml.models.export_shadow --reference models \
  --history "$work/run" --specialist "$work/specialist" --hi "$work/HI" \
  --out "$work/bundle"
sample=crates/score/tests/fixtures/sample.csv
cargo run --locked --release -p detektive-graph -- "$sample" \
  --features "$work/sample-graph.csv"
python -m detektive_ml.models.shadow_fixture --sample "$sample" \
  --graph "$work/sample-graph.csv" --history "$work/run" \
  --specialist "$work/specialist" --bundle "$work/bundle" \
  --output "$work/expected.json"
export DETEKTIVE_REFERENCE="$PWD/models" DETEKTIVE_HISTORY="$work/bundle"
export DETEKTIVE_PREDICTIONS="$work/expected.json"
cargo test --locked -p detektive-consumer --test end_to_end \
  history_shadow_matches_lightgbm -- --ignored --nocapture
python -m pytest -q ml/tests/test_history.py ml/tests/test_non_ach.py
```

The export checked 32,781 history and 28,032 specialist predictions against
LightGBM on sampled validation rows, including every eligible positive.
Maximum absolute errors were below 0.0000002 with zero threshold flips.
The Rust test uses an in-process Kafka mock broker, stops after 2,000 events
and restores the journal for the final 2,000. It checks all 4,000 history
scores and 3,156 eligible specialist scores against independent LightGBM
predictions. Maximum absolute errors were 4.73e-8 and 2.25e-11 or less,
with zero routing or threshold disagreements and zero published alerts.
Full-stream parity and sustained deployment tests remain open.

## Run a separate local comparison

Use a fresh, single-partition synthetic input topic ordered strictly by
event timestamp and transaction ID. Use an isolated group, a separate
results topic and a private journal directory. Keep the default graph
settings. Point `DETEKTIVE_HISTORY` to the exported bundle. For the local
installation it is `$PWD/models/history-shadow`.

```bash
cargo run --release --locked -p detektive-consumer -- \
  --brokers localhost:19092 --topic payments-research --group history-eval-v1 \
  --model models --shadow --history-shadow "$DETEKTIVE_HISTORY" \
  --scores-topic scores-history-v1 --require-ordered --source-id synthetic-v1 \
  --recovery-dir "$work/journal" --metrics-addr none
```

The consumer verifies the reference card, input order, categories and
weight checksums. A different manifest changes journal identity. Start a
fresh comparison from the beginning of the retained stream when changing
weights. The journal holds replayable inputs and grows with the stream.
Use only synthetic data for this pilot. The activity window expires records
after 24 hours of event time. Its peak memory depends on traffic volume.
Downstream readers should deduplicate retries by source, bundle and tx_id.

Stop the comparison consumer to end the pilot. The existing alerting
consumer runs independently. Omitting `--history-shadow` preserves its
existing score payload and recovery identity. Before promoting any model,
test new independent data, measure queue quality and run a sustained
broker test with recovery and resource monitoring.
