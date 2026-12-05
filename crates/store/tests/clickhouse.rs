//! The store against a real ClickHouse. These run when
//! DETEKTIVE_TEST_CLICKHOUSE points at one (CI starts a ClickHouse service),
//! and are skipped otherwise. Each test gets its own database and drops it.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use clickhouse::Row;
use rdkafka::config::ClientConfig;
use rdkafka::mocking::MockCluster;
use rdkafka::producer::{BaseProducer, BaseRecord, Producer};
use serde::Deserialize;

use detektive_replay::event::{Event, EventOptions};
use detektive_replay::load::load_csv;
use detektive_store::db::{ClickHouse, ensure_schema};
use detektive_store::metrics::Metrics;
use detektive_store::stream::{Topics, run};

fn server() -> Option<ClickHouse> {
    static N: AtomicU32 = AtomicU32::new(0);
    let url = std::env::var("DETEKTIVE_TEST_CLICKHOUSE").ok()?;
    Some(ClickHouse {
        url,
        user: std::env::var("DETEKTIVE_TEST_CLICKHOUSE_USER").unwrap_or_else(|_| "default".into()),
        password: std::env::var("DETEKTIVE_TEST_CLICKHOUSE_PASSWORD").unwrap_or_default(),
        database: format!(
            "detektive_test_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ),
    })
}

async fn drop_database(ch: &ClickHouse) {
    ch.client()
        .query(&format!("DROP DATABASE IF EXISTS `{}`", ch.database))
        .execute()
        .await
        .unwrap();
}

fn sample() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../score/tests/fixtures/sample.csv")
}

fn alerts_file() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/alerts.jsonl")
}

async fn count(ch: &ClickHouse, table: &str) -> u64 {
    ch.client()
        .query(&format!("SELECT count() FROM {table} FINAL"))
        .fetch_one::<u64>()
        .await
        .unwrap()
}

#[derive(Debug, Row, Deserialize)]
struct Check {
    tx_id: u32,
    pattern: String,
    ring: Vec<u32>,
    network_score: Option<f64>,
}

#[tokio::test]
async fn loads_files_and_reads_them_back() {
    let Some(ch) = server() else {
        eprintln!("DETEKTIVE_TEST_CLICKHOUSE not set; skipping");
        return;
    };
    ensure_schema(&ch).await.unwrap();
    ensure_schema(&ch).await.unwrap(); // twice is fine
    let client = ch.client();
    let payments = detektive_store::load::payments(&client, &sample())
        .await
        .unwrap();
    let alerts = detektive_store::load::alerts(&client, &alerts_file())
        .await
        .unwrap();
    assert_eq!(payments, 4000);
    assert_eq!(alerts, 25);
    assert_eq!(count(&ch, "payments").await, 4000);
    assert_eq!(count(&ch, "alerts").await, 25);

    // the account index has every payment under both of its ends
    let indexed = |sent: u8| {
        let client = client.clone();
        async move {
            client
                .query("SELECT uniqExact(tx_id) FROM account_payments WHERE sent = ?")
                .bind(sent)
                .fetch_one::<u64>()
                .await
                .unwrap()
        }
    };
    assert_eq!(indexed(1).await, 4000);
    assert_eq!(indexed(0).await, 4000);
    // and a database from before the index gets it filled on start
    client
        .query("TRUNCATE TABLE account_payments")
        .execute()
        .await
        .unwrap();
    ensure_schema(&ch).await.unwrap();
    assert_eq!(indexed(1).await, 4000);
    assert_eq!(count(&ch, "account_payments").await, 8000);

    // loading again writes every row twice, and FINAL still sees one of each
    detektive_store::load::alerts(&client, &alerts_file())
        .await
        .unwrap();
    assert_eq!(count(&ch, "alerts").await, 25);

    let rows: Vec<Check> = client
        .query("SELECT ?fields FROM alerts FINAL ORDER BY tx_id")
        .fetch_all()
        .await
        .unwrap();
    assert!(rows.iter().all(|r| r.network_score.is_some()));
    assert!(rows.iter().all(|r| !r.pattern.is_empty()));
    for r in rows.iter().filter(|r| r.pattern == "ring") {
        assert!(r.ring.len() >= 3, "alert {}", r.tx_id);
    }
    drop_database(&ch).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn reads_the_topics_and_commits_after_writing() {
    let Some(ch) = server() else {
        eprintln!("DETEKTIVE_TEST_CLICKHOUSE not set; skipping");
        return;
    };
    ensure_schema(&ch).await.unwrap();
    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic("payments", 3, 1).unwrap();
    cluster.create_topic("alerts", 1, 1).unwrap();
    cluster.create_topic("scores", 2, 1).unwrap();
    let brokers = cluster.bootstrap_servers();

    let producer: BaseProducer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .create()
        .unwrap();
    let data = load_csv(&sample()).unwrap();
    for t in data.transactions.iter().take(1500) {
        let json =
            serde_json::to_vec(&Event::from_transaction(t, EventOptions::default())).unwrap();
        let key = t.src.to_string();
        producer
            .send(BaseRecord::to("payments").key(&key).payload(&json))
            .unwrap();
        producer.poll(Duration::ZERO);
    }
    for line in std::fs::read_to_string(alerts_file()).unwrap().lines() {
        producer
            .send(BaseRecord::<(), _>::to("alerts").payload(line))
            .unwrap();
    }
    // a shadow consumer's scores: one per payment, plus one that is not a
    // probability
    for t in data.transactions.iter().take(1500) {
        let score = format!(
            r#"{{"tx_id":{},"score":{},"network":null,"model":"m1"}}"#,
            t.tx_id,
            f64::from(t.tx_id % 100) / 100.0
        );
        producer
            .send(BaseRecord::<(), _>::to("scores").payload(&score))
            .unwrap();
        producer.poll(Duration::ZERO);
    }
    producer
        .send(
            BaseRecord::<(), _>::to("scores")
                .payload(r#"{"tx_id":1,"score":2.0,"network":null,"model":"m1"}"#),
        )
        .unwrap();
    for bad in ["not json", r#"{"tx_id":1}"#] {
        producer
            .send(BaseRecord::<(), _>::to("payments").payload(bad))
            .unwrap();
    }
    producer.flush(Duration::from_secs(10)).unwrap();

    let topics = Topics {
        brokers: brokers.clone(),
        group: "store-test".into(),
        payments: "payments".into(),
        alerts: "alerts".into(),
        scores: Some("scores".into()),
        batch: 400,
        linger: Duration::from_millis(200),
        idle: Some(Duration::from_secs(8)),
    };
    let metrics = Arc::new(Metrics::new().unwrap());
    run(topics.clone(), ch.client(), metrics.clone())
        .await
        .unwrap();
    assert_eq!(count(&ch, "payments").await, 1500);
    assert_eq!(count(&ch, "alerts").await, 25);
    assert_eq!(metrics.bad.with_label_values(&["payments"]).get(), 2);
    assert_eq!(count(&ch, "scores").await, 1500);
    assert_eq!(metrics.bad.with_label_values(&["scores"]).get(), 1);
    assert_eq!(metrics.rows.with_label_values(&["scores"]).get(), 1500);
    let written = metrics.rows.with_label_values(&["payments"]).get();
    assert_eq!(written, 1500);
    // every batch reports how stale its oldest row was when it landed
    let fresh = metrics.freshness_seconds.get_sample_count();
    assert!(fresh >= 4, "{fresh} batches timed");
    assert!(metrics.freshness_seconds.get_sample_sum() >= 0.0);

    // the same group again: everything was committed, so nothing is re-read
    let again = Arc::new(Metrics::new().unwrap());
    run(topics, ch.client(), again.clone()).await.unwrap();
    assert_eq!(again.rows.with_label_values(&["payments"]).get(), 0);
    assert_eq!(count(&ch, "payments").await, 1500);
    drop_database(&ch).await;
}
