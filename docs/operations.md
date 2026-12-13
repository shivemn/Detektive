# Operating and verifying Detektive

## Choose a processing mode

The existing consumer command still uses a Kafka group and commits offsets.
That mode can restart with an empty graph. For a durable local run, start a
fresh, single-owner stream. Use a private persistent directory outside the
checkout and a different source ID and directory for each dataset generation.

```sh
cargo run --locked -p detektive-consumer -- --model models \
  --source-id hi-small-v1 --recovery-dir "$HOME/.local/state/detektive/hi-small-v1" \
  --late-topic payments-late
```

Create the output topics first. Keep one owner per input topic. Recovery
assigns every partition directly and uses the journal as its offset authority.
Start with offset zero available on every partition. A file lock excludes a
second writer using the same directory. It cannot exclude a writer using a
different directory or machine. Use a fixed partition count and monitor topic
configuration. Choose a new ID if a topic is deleted or replaced. Use separate
stores for different datasets because ClickHouse still keys alerts by tx_id.

* The journal captures arrival order, partition offsets, original valid payloads
  and elapsed time between deliveries. A malformed input is represented by an
  empty payload. Protect this directory as payment data. The files are plaintext.
* Outputs must be acknowledged before a segment becomes visible. The consumer
  syncs and renames a segment at 2,000 inputs, about 4 MiB of input, the report
  tick or clean shutdown. On Unix it also syncs the directory. A crash before
  publication can repeat outputs. Deduplicate downstream by source and tx_id.
* Startup verifies the segment chain and settings, silently rebuilds state,
  validates offsets against broker retention, then assigns partitions. An
  incompatible bundle, corrupt segment or retention gap stops startup. Restore
  a good backup or rebuild from the beginning in a fresh directory with
  isolated outputs. Deleting recent segments can cause redelivery. A checksum
  alone cannot detect removal of the entire tail.
* The journal grows with history. Budget disk and startup time for the entire
  run. There is no compaction, remote fencing, encryption or failover service.
  Process downtime pauses the logical clock. The health endpoint reports
  process liveness. Use `/ready` for completed restoration and assignment.
* Normal ordering is arrival order. The watermark controls eviction. Add
  `--require-ordered` for a single partition already sorted by timestamp and
  transaction ID. A new out-of-order payment stops the run before scoring or
  advancing its durable position. Repair the source before resuming. The
  option does not reorder multiple partitions. A late-topic record carries
  the original bytes, location headers and the reason `outside_graph_window`.
  These payments never get a fabricated zero score.

## Recheck a decision

Only trees publish alerts. The network is observational and the blended F1
in the research report comes from an offline experiment. Set
`--expect-tree-sha256` to the reviewed tree bundle fingerprint logged on startup.
Keep artifact directories immutable throughout a run. The digest covers the
ordered filenames and SHA-256 values of model.json, model.onnx, cover.json
and drift.json when present. Keep a copy of each deployed bundle.

Download a new consumer alert from **Tree threshold · decision record**.
The export can contain private model inputs, analyst names and notes. Compare
the original tree result with the corresponding archived model on a trusted
machine without connecting to the broker.

```sh
cargo run --locked -p detektive-consumer -- --model models --verify-alert detektive-123.json
```

The verifier checks the policy, bundle, ordered feature schema, IEEE-754 input
bits, threshold and positive verdict. Score tolerance is 1e-12. It cannot
authenticate the record, recalculate the network or prove the upstream graph
was correct. Older records and alerts from the offline scorer lack this input
snapshot. Graph playback reconstructs selected payments in event-time order.
Final scores and reasons stay visible. A reconstruction may differ from what
the consumer saw at decision time.

The live endpoint uses a `milliseconds:tx_id` Last-Event-ID and drains 200-row
pages. The console refreshes authoritative queue and totals on connection,
after bursts and every 30 seconds. Server time can move backwards and old
rows can become visible late. The queue remains a filtered top-500 view.
Related alerts share a direct endpoint within that view. No alert is suppressed.

The console submits the last case revision. A stale update returns HTTP 409,
rolls back the history write and reloads the latest case while preserving the
note. Older callers that omit revision still use unconditional writes. These
checks do not authenticate the analyst. Keep write access local.

## Reproduce the evaluation

Run from the repository root with Node 20+ and the local HI-Small files.

```sh
node console/evaluate.cjs > evaluation.new.json
node -e "require('node:assert/strict').deepEqual(require('./evaluation.new.json'),require('./console/src/evaluation.json'))"
```

The script joins existing scores by original zero-based row ID, verifies the
split and reports hashes of the input files. It uses the saved validation
threshold, without retuning it on the test sample. See [protocol](evaluation-protocol.md)
for training and threshold selection. Scores are supplied inputs to this
report. Regenerate them with the original training pipeline to independently
validate the artifact pairing.

From 8 September 2022 at 16:12 until 11 September at 00:00 UTC, 1,014,774
synthetic payments include 1,143 positives. The excluded sparse tail adds
1,108 payments and 655 positives. Precision is 358/525 and recall 358/1,143.
At 100 reviews per day, ranking after the day closes gives 234/300 precision
and 234/1,143 recall. Excluding shared accounts yields 184/300 and 184/1,143.
Full-day rankings include a partial first day. The report is retrospective.
Measure analyst effort, confirmed labels, missed cases, calibration and delay
on representative new data before a pilot.

## Worked example and measurement boundaries

The accompanying offline demo was made from the first 20,000 HI-Small rows
plus the listed attempt rows, with identical lines removed. The local tree
scored 23,209 payments and flagged 713. This selection deliberately enriches
patterns. Its alert rate is unsuitable for evaluation.

Filter the recording to rings and open the highest-scoring ring, transaction
21121. Replay the 19 displayed edges. Transactions 20625 and 20912 move funds
from account 16739 via 16738 to 16741. Transaction 21121 returns to 16739.
The tree score is 0.860 against 0.161. The strongest explanation is ACH
payment format. Inspect the related alerts before judging the ring. Neither
the score nor the payment method establishes wrongdoing.

```sh
cargo test --locked -p detektive-consumer --test ordering -- --include-ignored --nocapture
cargo test --locked -p detektive-consumer --test end_to_end
```

One debug run on an i5-12500H under WSL used 20,000 synthetic payments one
second apart, a 120-second window and a fixture tree. Across 19,879 evictions
the graph retained 121 edges and drift refreshed 20 times. Median handler time
was 37 µs and p99 was 138 µs. This measures decoding, in-memory graph, tree
and drift, excluding event generation, broker, journal, network and storage.
See [service measurements](slo.md) for historical figures on different hardware.

With two partitions and 256 synthetic events, each chunk drained even IDs
before odd IDs. The sorted reference took 22.6 ms. No input was too late.

| Chunk size | Changed feature rows | Score changes over 1e-6 | Alert flips | Elapsed ms |
|---|---:|---:|---:|---:|
| 2 | 0 | 0 | 0 | 17.4 |
| 8 | 192 | 0 | 0 | 17.0 |
| 32 | 240 | 0 | 0 | 16.6 |
| 128 | 252 | 30 | 0 | 17.9 |

These timings are individual observations. A real broker, sustained load,
durable restarts, skewed accounts and concurrent analysts require separate
capacity measurements.
