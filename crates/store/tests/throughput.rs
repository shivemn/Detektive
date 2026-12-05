//! How fast the store writes payments into ClickHouse, using real HI-Small
//! transactions on librdkafka's mock cluster. Ignored by default; run with a
//! ClickHouse and an absolute path to the data:
//! `DETEKTIVE_TEST_CLICKHOUSE=http://localhost:8123 DETEKTIVE_DATA=$PWD/data/raw/HI-Small_Trans.csv cargo test --release -p detektive-store --test throughput -- --ignored --nocapture`
//! The mock broker keeps only so much per partition and drops the oldest, so
//! the store is checked against what it kept. The rate covers reading, parsing, writing and
//! committing; it says nothing about Redpanda itself.

use std::sync::Arc;
use std::time::{Duration, Instant};

use rdkafka::config::ClientConfig;
use rdkafka::mocking::MockCluster;
use rdkafka::producer::{BaseProducer, BaseRecord, Producer};

use detektive_replay::event::{Event, EventOptions};
use detektive_replay::load::load_csv;
use detektive_store::db::{ClickHouse, ensure_schema};
use detektive_store::metrics::Metrics;
use detektive_store::stream::{Topics, run};

#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn payments_into_clickhouse() {
    let url = std::env::var("DETEKTIVE_TEST_CLICKHOUSE").expect("set DETEKTIVE_TEST_CLICKHOUSE");
    let path = std::env::var("DETEKTIVE_DATA").expect("set DETEKTIVE_DATA to an IBM *_Trans.csv");
    let ch = ClickHouse {
        url,
        user: std::env::var("DETEKTIVE_TEST_CLICKHOUSE_USER").unwrap_or_else(|_| "default".into()),
        password: std::env::var("DETEKTIVE_TEST_CLICKHOUSE_PASSWORD").unwrap_or_default(),
        database: format!("detektive_load_{}", std::process::id()),
    };
    ensure_schema(&ch).await.unwrap();
    let n = 300_000;
    let data = load_csv(path.as_ref()).unwrap();

    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic("payments", 4, 1).unwrap();
    cluster.create_topic("alerts", 1, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    let producer: BaseProducer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .set("linger.ms", "5")
        .create()
        .unwrap();
    for t in data.transactions.iter().take(n) {
        let json =
            serde_json::to_vec(&Event::from_transaction(t, EventOptions::default())).unwrap();
        let key = t.src.to_string();
        while let Err((e, _)) = producer.send(BaseRecord::to("payments").key(&key).payload(&json)) {
            assert!(
                matches!(
                    e.rdkafka_error_code(),
                    Some(rdkafka::types::RDKafkaErrorCode::QueueFull)
                ),
                "{e}"
            );
            producer.poll(Duration::from_millis(10));
        }
        producer.poll(Duration::ZERO);
    }
    producer.flush(Duration::from_secs(60)).unwrap();
    // the mock broker drops the oldest messages past its limit: count what it kept
    let probe: rdkafka::consumer::BaseConsumer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .create()
        .unwrap();
    let retained: i64 = (0..4)
        .map(|p| {
            let (low, high) = rdkafka::consumer::Consumer::fetch_watermarks(
                &probe,
                "payments",
                p,
                Duration::from_secs(5),
            )
            .unwrap();
            high - low
        })
        .sum();
    eprintln!("produced {n}, the mock broker kept {retained}");

    let metrics = Arc::new(Metrics::new().unwrap());
    let topics = Topics {
        brokers,
        group: "store-load".into(),
        payments: "payments".into(),
        alerts: "alerts".into(),
        scores: None,
        batch: 10_000,
        linger: Duration::from_secs(1),
        idle: Some(Duration::from_secs(10)),
    };
    let started = Instant::now();
    run(topics, ch.client(), metrics.clone()).await.unwrap();
    // the run ends ten idle seconds after the last message (joining the
    // group on the mock cluster takes a few, so less can stop it early)
    let took = started.elapsed().as_secs_f64() - 10.0;
    let rows = metrics.rows.with_label_values(&["payments"]).get();
    let batches = metrics.insert_seconds.get_sample_count();
    eprintln!(
        "wrote {rows} payments in {took:.1}s ({:.0}/s), {batches} batches, {:.0} ms per insert on average",
        rows as f64 / took,
        1000.0 * metrics.insert_seconds.get_sample_sum() / batches as f64
    );
    assert_eq!(rows, retained as u64);

    ch.client()
        .query(&format!("DROP DATABASE IF EXISTS `{}`", ch.database))
        .execute()
        .await
        .unwrap();
}
