#!/usr/bin/env bash
# End-to-end check of the whole stack with real Redpanda, ClickHouse,
# Postgres, Prometheus and Grafana: replay a synthetic sample, then confirm
# the count arrives at every hop, down to the analyst console's API. The
# consumer scores with the scorer's small test model, and with its small test
# network in shadow. Runs in CI; works locally too (needs docker,
# curl, python3 with numpy).
#
#   bash scripts/smoke.sh            # leaves the stack running afterwards
#   KEEP=0 bash scripts/smoke.sh     # tears it down at the end
set -euo pipefail
cd "$(dirname "$0")/.."

ROWS=${ROWS:-20000}
METRICS_PORT=${METRICS_PORT:-9898}
PROMETHEUS_PORT=${PROMETHEUS_PORT:-9090}
GRAFANA_PORT=${GRAFANA_PORT:-3000}
APP_PORT=${APP_PORT:-8090}
SAMPLE_DIR=$(mktemp -d)
GROUP_HINT="consumer group detektive-consumer"

log() { printf '\n== %s\n' "$*"; }

# wait_for <description> <seconds> <command...>: retry until the command succeeds
wait_for() {
    local what=$1 limit=$2
    shift 2
    for _ in $(seq "$limit"); do
        if "$@" >/dev/null 2>&1; then
            echo "ok: $what"
            return 0
        fi
        sleep 1
    done
    echo "FAILED: $what (after ${limit}s)"
    docker compose ps
    docker compose logs --tail 50
    return 1
}

processed_on_consumer() {
    curl -fsS localhost:$METRICS_PORT/metrics | grep -qx "detektive_consumer_messages_total{outcome=\"processed\"} $ROWS"
}

# every payment is in the graph window or was evicted from it, none was
# refused as too late, and every partition arrived in order
graph_kept_every_payment() {
    curl -fsS localhost:$METRICS_PORT/metrics | python3 -c "
import sys
m = {}
for line in sys.stdin:
    if not line.startswith('#'):
        name, value = line.rsplit(' ', 1)
        m[name] = float(value)
behind = sum(v for k, v in m.items() if k.startswith('detektive_consumer_behind_partition_total'))
ok = (m['detektive_graph_edges'] + m['detektive_graph_evicted_total'] == $ROWS
      and m['detektive_graph_too_late_total'] == 0 and behind == 0)
sys.exit(0 if ok else 1)"
}

# exactly one consumer target up: two would mean the same consumer is
# scraped twice and every sum on the dashboard is doubled
one_consumer_target_up() {
    curl -fsS -G localhost:$PROMETHEUS_PORT/api/v1/query \
        --data-urlencode 'query=sum(up{job="detektive-consumer"})' |
        python3 -c "import json,sys; r=json.load(sys.stdin)['data']['result']; sys.exit(0 if r and float(r[0]['value'][1]) == 1 else 1)"
}

scored_on_consumer() {
    curl -fsS localhost:$METRICS_PORT/metrics | grep -qx "detektive_score_payments_total $ROWS"
}

network_scored_on_consumer() {
    curl -fsS localhost:$METRICS_PORT/metrics | grep -qx "detektive_network_payments_total $ROWS"
}

alerts_on_consumer() {
    curl -fsS localhost:$METRICS_PORT/metrics | python3 -c "
import sys
for line in sys.stdin:
    if line.startswith('detektive_score_alerts_total '):
        sys.exit(0 if float(line.split()[1]) > 0 else 1)
sys.exit(1)"
}

# the store wrote every payment and every alert, and the API sees them
stored_everything() {
    local alerts
    alerts=$(curl -fsS localhost:$METRICS_PORT/metrics | awk '/^detektive_score_alerts_total /{print $2}')
    curl -fsS localhost:$APP_PORT/api/overview | python3 -c "
import json, sys
o = json.load(sys.stdin)
sys.exit(0 if o['payments'] == $ROWS and o['alerts'] == int(float('$alerts')) else 1)"
}

# a verdict on the top alert is recorded and leaves the open queue
verdict_round_trip() {
    local id
    id=$(curl -fsS "localhost:$APP_PORT/api/alerts?limit=1" | python3 -c "import json,sys; print(json.load(sys.stdin)[0]['tx_id'])")
    curl -fsS -X POST -H 'content-type: application/json' \
        -d '{"verdict":"genuine","analyst":"smoke test"}' "localhost:$APP_PORT/api/alerts/$id/verdict" |
        grep -q '"status":"genuine"'
    curl -fsS "localhost:$APP_PORT/api/alerts/$id/graph" | grep -q '"alert":true'
    curl -fsS "localhost:$APP_PORT/api/alerts?status=decided" | grep -q "\"tx_id\":$id"
}

console_served() {
    curl -fsS localhost:$APP_PORT/ | grep -q '<div id="root">'
}

processed_in_prometheus() {
    curl -fsS -G localhost:$PROMETHEUS_PORT/api/v1/query \
        --data-urlencode 'query=sum(detektive_consumer_messages_total{outcome="processed"})' |
        python3 -c "import json,sys; r=json.load(sys.stdin)['data']['result']; sys.exit(0 if r and float(r[0]['value'][1]) == $ROWS else 1)"
}

grafana_has_dashboard() {
    curl -fsS localhost:$GRAFANA_PORT/api/dashboards/uid/detektive-stream | grep -q '"title":"Detektive: payment stream"'
}

grafana_reaches_prometheus() {
    curl -fsS localhost:$GRAFANA_PORT/api/datasources/uid/prometheus/health | grep -q '"status":"OK"'
}

log "checking configuration"
docker compose config -q
# the config names alerts.yml beside it, as compose mounts them
docker run --rm -v "$PWD/observability/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
    -v "$PWD/observability/alerts.yml:/etc/prometheus/alerts.yml:ro" --entrypoint promtool \
    prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml

log "building the image"
docker compose build consumer

log "starting the stack (fresh volumes)"
docker compose down -v --remove-orphans >/dev/null 2>&1 || true
docker compose up -d --wait redpanda
DETEKTIVE_MODEL=/models DETEKTIVE_MODEL_DIR=./crates/score/tests/fixtures \
    DETEKTIVE_NETWORK=/models/network \
    docker compose up -d consumer store api prometheus grafana

log "replaying $ROWS synthetic transactions"
PYTHONPATH=ml/src python3 -m detektive_ml.synthetic "$SAMPLE_DIR/HI-Small_Trans.csv" --rows "$ROWS"
chmod -R a+rX "$SAMPLE_DIR"
DETEKTIVE_DATA_DIR=$SAMPLE_DIR docker compose run --rm replay --speed max

log "following the count through every hop"
wait_for "consumer handled all $ROWS ($GROUP_HINT)" 90 processed_on_consumer
wait_for "the graph window accounts for every payment" 10 graph_kept_every_payment
wait_for "the model scored every payment" 10 scored_on_consumer
wait_for "the network scored every payment" 10 network_scored_on_consumer
wait_for "the model raised alerts" 10 alerts_on_consumer
wait_for "ClickHouse holds every payment and alert, and the API sees them" 60 stored_everything
wait_for "a verdict is recorded in Postgres" 10 verdict_round_trip
wait_for "the analyst console is served" 10 console_served
wait_for "Prometheus scrapes exactly one consumer" 30 one_consumer_target_up
wait_for "Prometheus scraped the same count" 60 processed_in_prometheus
wait_for "Grafana loaded the dashboard" 60 grafana_has_dashboard
wait_for "Grafana can query Prometheus" 30 grafana_reaches_prometheus

log "all checks passed"
rm -rf "$SAMPLE_DIR"
if [ "${KEEP:-1}" = "0" ]; then
    docker compose down -v
fi
