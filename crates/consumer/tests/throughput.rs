//! Rough throughput on the mock cluster, using real HI-Small transactions.
//! Ignored by default; run with an absolute path:
//! `DETEKTIVE_DATA=$PWD/data/raw/HI-Small_Trans.csv cargo test --release -p detektive-consumer --test throughput -- --ignored --nocapture`
//! The mock broker is not Redpanda and keeps only a limited amount of data
//! per partition, so this uses 250,000 events. Treat the numbers as a
//! client-side sanity check, not a broker benchmark.

use std::sync::Arc;
use std::time::{Duration, Instant};

use rdkafka::mocking::MockCluster;

use detektive_consumer::metrics::Metrics;
use detektive_consumer::{Config, run};
use detektive_replay::event::EventOptions;
use detektive_replay::kafka::KafkaSink;
use detektive_replay::pace::Speed;
use detektive_replay::{ReplayOptions, load, replay};

#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn events_through_the_mock_cluster() {
    let path = std::env::var("DETEKTIVE_DATA").expect("set DETEKTIVE_DATA to an IBM *_Trans.csv");
    let model = std::env::var_os("DETEKTIVE_MODEL").map(std::path::PathBuf::from);
    // the mock broker keeps only about 100k of these per partition and deletes
    // the oldest beyond that, so the consumer is checked against what it kept
    let n = 250_000;
    let data = load::load_csv(path.as_ref()).unwrap();

    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic("payments", 1, 1).unwrap();
    let brokers = cluster.bootstrap_servers();

    let mut sink = KafkaSink::new(&brokers, "payments").unwrap();
    let opts = ReplayOptions {
        speed: Speed::Max,
        limit: Some(n),
        event: EventOptions::default(),
    };
    let started = Instant::now();
    replay(&data.transactions, opts, &mut sink).unwrap();
    let produce = started.elapsed();
    eprintln!(
        "produced {n} in {:.2}s ({:.0}/s)",
        produce.as_secs_f64(),
        n as f64 / produce.as_secs_f64()
    );

    let probe: rdkafka::consumer::BaseConsumer = rdkafka::config::ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .create()
        .unwrap();
    let (low, high) = rdkafka::consumer::Consumer::fetch_watermarks(
        &probe,
        "payments",
        0,
        Duration::from_secs(5),
    )
    .unwrap();
    let retained = (high - low) as u64;
    eprintln!("mock broker retained offsets {low}..{high} ({retained} events)");

    let cfg = Config {
        brokers,
        topic: "payments".into(),
        group: "bench".into(),
        dead_letter_topic: None,
        stop_after: Some(retained),
        idle_timeout: Some(Duration::from_secs(15)),
        report_every: Duration::from_secs(600),
        graph: Default::default(),
        model: model
            .as_ref()
            .map(|m| detektive_score::Model::load(m).expect("loading the model")),
        network: model
            .as_ref()
            .map(|m| m.join("network"))
            .filter(|n| n.is_dir()),
        drift_window: 100_000,
        scores_topic: None,
        shadow: false,
        alerts_topic: None,
    };
    let metrics = Arc::new(Metrics::new().unwrap());
    let summary = run(cfg, metrics.clone(), std::future::pending())
        .await
        .unwrap();
    // everything the broker still holds must arrive, once
    assert_eq!(summary.processed, retained);
    eprintln!(
        "consumed {} in {:.2}s ({:.0}/s, first to last message)",
        summary.processed,
        summary.busy.as_secs_f64(),
        summary.per_second()
    );
    let text = metrics.render();
    for name in [
        "detektive_consumer_handle_seconds",
        "detektive_score_seconds",
        "detektive_network_seconds",
    ] {
        if let Some(p99) = quantile(&text, name, 0.99) {
            eprintln!("{name}: p99 under {:.0} µs", p99 * 1e6);
        }
    }
}

/// The upper bound of the first histogram bucket holding quantile `q`, read
/// from the text format: coarse, but the same answer Grafana would give.
fn quantile(text: &str, name: &str, q: f64) -> Option<f64> {
    let prefix = format!("{name}_bucket{{");
    let buckets: Vec<(f64, f64)> = text
        .lines()
        .filter(|l| l.starts_with(&prefix))
        .filter_map(|l| {
            let le = l.split("le=\"").nth(1)?.split('"').next()?;
            let count: f64 = l.rsplit(' ').next()?.parse().ok()?;
            Some((le.parse().unwrap_or(f64::INFINITY), count))
        })
        .collect();
    let total = buckets.last()?.1;
    if total == 0.0 {
        return None;
    }
    buckets
        .iter()
        .find(|(_, c)| *c >= q * total)
        .map(|(le, _)| *le)
}
