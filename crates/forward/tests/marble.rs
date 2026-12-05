//! Alerts topic -> forwarder -> a stand-in for Marble's API, on librdkafka's
//! mock cluster and a small HTTP server that answers like Marble does.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::post;
use rdkafka::config::ClientConfig;
use rdkafka::mocking::MockCluster;
use rdkafka::producer::{BaseProducer, BaseRecord, Producer};
use serde_json::{Value, json};

use detektive_forward::marble::Marble;
use detektive_forward::{Config, Summary, run};

const TOPIC: &str = "alerts";
const KEY: &str = "test-key";

#[derive(Default)]
struct Seen {
    /// (object type, objects) per ingestion call that succeeded
    ingested: Vec<(String, Vec<Value>)>,
    decisions: Vec<Value>,
    /// answer this many calls with 503 before taking any
    fail_first: usize,
    /// answer every ingestion with 400, as Marble does for an unknown field
    refuse: bool,
}

type Shared = Arc<Mutex<Seen>>;

async fn ingest(
    State(s): State<Shared>,
    Path(object): Path<String>,
    h: HeaderMap,
    body: String,
) -> StatusCode {
    let mut s = s.lock().unwrap();
    if h.get("x-api-key").and_then(|v| v.to_str().ok()) != Some(KEY) {
        return StatusCode::UNAUTHORIZED;
    }
    if s.fail_first > 0 {
        s.fail_first -= 1;
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    if s.refuse {
        return StatusCode::BAD_REQUEST;
    }
    let objects: Vec<Value> = serde_json::from_str(&body).unwrap();
    assert!(
        !objects.is_empty() && objects.len() <= 100,
        "Marble takes 1 to 100 objects a call"
    );
    s.ingested.push((object, objects));
    StatusCode::OK
}

async fn decide(State(s): State<Shared>, body: String) -> StatusCode {
    s.lock()
        .unwrap()
        .decisions
        .push(serde_json::from_str(&body).unwrap());
    StatusCode::OK
}

async fn marble(seen: Shared) -> String {
    let app = Router::new()
        .route("/v1/ingest/{object}/batch", post(ingest))
        .route("/v1/decisions", post(decide))
        .with_state(seen);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

fn alert(tx: u32) -> String {
    json!({
        "tx_id": tx, "score": 0.9, "threshold": 0.16,
        "payment": {"tx_id": tx, "ts": 1_662_000_000 + tx * 60, "src": tx % 7, "dst": 100 + tx,
                    "src_bank": 1, "dst_bank": 2, "amount": 250.0, "currency": "USD",
                    "received_amount": 250.0, "received_currency": "USD", "format": "ACH"},
        "explanation": {"reasons": [{"feature": "cycles", "text": "closes a ring of 3", "log_odds": 1.2}]},
        "graph": {"pair_count": 1, "sender_fan_out": 1, "receiver_fan_in": 2, "cycles": 1,
                  "shortest_cycle": 3, "ring_repeats": 0, "scatter_gather": 0, "ring": [1, 2, 3]}
    })
    .to_string()
}

fn publish(brokers: &str, payloads: &[String]) {
    let producer: BaseProducer = ClientConfig::new()
        .set("bootstrap.servers", brokers)
        .create()
        .unwrap();
    for (i, p) in payloads.iter().enumerate() {
        let key = i.to_string();
        producer
            .send(BaseRecord::to(TOPIC).key(&key).payload(p))
            .unwrap();
    }
    producer.flush(Duration::from_secs(10)).unwrap();
}

fn config(brokers: &str, url: String, scenario: Option<&str>) -> Config {
    Config {
        brokers: brokers.to_owned(),
        group: "forward-test".into(),
        topic: TOPIC.into(),
        marble: Marble {
            url,
            api_key: KEY.into(),
            object: "detektive_alerts".into(),
            scenario: scenario.map(str::to_owned),
            backoff: (Duration::from_millis(20), Duration::from_millis(100)),
            attempts: Some(10),
        },
        batch: 100,
        linger: Duration::from_millis(200),
        idle: Some(Duration::from_secs(8)),
    }
}

async fn forward(cfg: Config) -> anyhow::Result<Summary> {
    run(cfg, std::future::pending()).await
}

#[tokio::test(flavor = "multi_thread")]
async fn every_alert_reaches_marble_once_and_a_restart_sends_nothing() {
    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic(TOPIC, 3, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    let mut payloads: Vec<String> = (0..250).map(alert).collect();
    payloads.insert(17, "not an alert".into());
    publish(&brokers, &payloads);

    let seen = Shared::default();
    seen.lock().unwrap().fail_first = 2; // Marble is down for the first two calls
    let url = marble(seen.clone()).await;

    let s = forward(config(&brokers, url.clone(), None)).await.unwrap();
    assert_eq!((s.sent, s.decisions, s.skipped), (250, 0, 1));
    {
        let seen = seen.lock().unwrap();
        let mut ids: Vec<u64> = seen
            .ingested
            .iter()
            .flat_map(|(object, batch)| {
                assert_eq!(object, "detektive_alerts");
                batch
                    .iter()
                    .map(|o| o["object_id"].as_str().unwrap().parse().unwrap())
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            (0..250).collect::<Vec<u64>>(),
            "each alert exactly once"
        );
        let first = seen
            .ingested
            .iter()
            .flat_map(|(_, b)| b)
            .find(|o| o["object_id"] == "5")
            .unwrap();
        assert_eq!(first["sender_account"], "5");
        assert_eq!(first["pattern"], "ring");
        assert_eq!(first["reasons"], "closes a ring of 3");
        assert_eq!(first["updated_at"], "2022-09-01T02:45:00Z");
    }

    // offsets were committed once Marble took each batch
    let again = forward(config(&brokers, url, None)).await.unwrap();
    assert_eq!(again, Summary::default());
}

#[tokio::test(flavor = "multi_thread")]
async fn with_a_scenario_every_alert_also_asks_for_a_decision() {
    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic(TOPIC, 1, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    publish(&brokers, &(0..5).map(alert).collect::<Vec<_>>());
    let seen = Shared::default();
    let url = marble(seen.clone()).await;
    let scenario = "6f6f0a9c-3f1e-4b8e-9d55-2b7c1d0e4a11";

    let s = forward(config(&brokers, url, Some(scenario)))
        .await
        .unwrap();
    assert_eq!((s.sent, s.decisions), (5, 5));
    let seen = seen.lock().unwrap();
    assert!(seen.decisions.iter().all(|d| d["scenario_id"] == scenario));
    let mut ids: Vec<&str> = seen
        .decisions
        .iter()
        .map(|d| d["trigger_object"]["object_id"].as_str().unwrap())
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, ["0", "1", "2", "3", "4"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refusal_stops_the_forwarder_and_commits_nothing() {
    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic(TOPIC, 1, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    publish(&brokers, &(0..3).map(alert).collect::<Vec<_>>());
    let seen = Shared::default();
    seen.lock().unwrap().refuse = true;
    let url = marble(seen.clone()).await;

    let err = forward(config(&brokers, url.clone(), None))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("400"), "{err}");
    assert!(err.to_string().contains("detektive_alerts"), "{err}");

    // once Marble takes them, the same alerts are still there to send
    // (the stopped forwarder may still hold the partition until its session
    // runs out, so this one waits longer before calling the topic empty)
    seen.lock().unwrap().refuse = false;
    let mut cfg = config(&brokers, url, None);
    cfg.idle = Some(Duration::from_secs(15));
    let s = forward(cfg).await.unwrap();
    assert_eq!(s.sent, 3);
}
