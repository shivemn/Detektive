#!/usr/bin/env bash
# Start the demo afresh: an empty stream, empty tables and no cases, then
# replay HI-Small into it. The timer runs this every few hours, so a visitor
# always finds a queue that is filling up. Run from anywhere:
#
#   bash deploy/demo/cycle.sh            # 200 times real speed
#   DEMO_SPEED=100 bash deploy/demo/cycle.sh
#
# At 200x, the busy days of HI-Small take about an hour and a half, a few
# alerts a minute; the last days are sparse and pass quietly. The models are
# not touched; Prometheus and Grafana keep their history.
set -euo pipefail
cd "$(dirname "$0")/../.."
compose() { docker compose -f compose.yaml -f deploy/demo/compose.demo.yaml "$@"; }

# a replay still going from the last cycle
docker ps -q --filter label=com.docker.compose.service=replay | xargs -r docker rm -f >/dev/null

compose stop consumer store api redpanda clickhouse postgres
compose rm -f consumer store api redpanda clickhouse postgres topics
docker volume rm -f detektive_redpanda-data detektive_clickhouse-data detektive_postgres-data >/dev/null
compose up -d
compose run -d --rm replay --speed "${DEMO_SPEED:-200}" >/dev/null
echo "$(date -u +%FT%TZ) demo restarted, replaying at ${DEMO_SPEED:-200}x"
