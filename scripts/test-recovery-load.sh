#!/usr/bin/env bash
# Run only against a new loopback-only broker. Stop only the container we started.
set -euo pipefail
: "${DETEKTIVE_REFERENCE:?set the reference model directory}"
: "${DETEKTIVE_HISTORY:?set the history shadow directory}"
image=docker.redpanda.com/redpandadata/redpanda:v26.1.14
broker=$(docker run --pull=never --rm --detach --cpus=1 --memory=1536m \
    -p 127.0.0.1:19763:19763 "$image" redpanda start --mode dev-container \
    --smp 1 --memory 1G --reserve-memory 0M --overprovisioned \
    --kafka-addr 0.0.0.0:19763 --advertise-kafka-addr 127.0.0.1:19763)
trap 'docker stop --time 10 "$broker" >/dev/null' EXIT
rpk() { docker exec "$broker" rpk -X brokers=127.0.0.1:19763 "$@"; }
for _ in {1..45}; do
    if rpk cluster info >/dev/null 2>&1; then break; fi
    sleep 1
done
rpk topic create load alerts -p 1 -r 1
rpk topic create comparison -p 12 -r 1
DETEKTIVE_TEST_ISOLATED_REDPANDA=1 cargo test --release --locked --offline \
    -p detektive-consumer --test throughput interrupted_shadow_run -- --ignored --nocapture
