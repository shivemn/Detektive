//! Rough throughput on the mock cluster, using real HI-Small transactions.
//! Ignored by default; run with an absolute path:
//! `DETEKTIVE_DATA=$PWD/data/raw/HI-Small_Trans.csv cargo test --release -p detektive-consumer --test throughput events_through_the_mock_cluster -- --ignored --nocapture`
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

/// A small broker with real producers, a cancelled task, durable recovery and
/// score verification by ID. This workload uses the installed history bundle.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs research models, see docs/signals.md"]
async fn interrupted_shadow_run() {
    if std::env::var("DETEKTIVE_TEST_ISOLATED_REDPANDA").as_deref() == Ok("1") {
        exercise_recovery::<500_000>(true).await;
    } else {
        exercise_recovery::<60_000>(false).await;
    }
}

async fn exercise_recovery<const N: u32>(real: bool) {
    use detektive_consumer::{recovery::Options, run_with_options};
    use detektive_replay::model::{Currency, PaymentFormat, Transaction};
    use rdkafka::{
        Message, Offset, TopicPartitionList,
        consumer::{BaseConsumer, Consumer},
    };
    use std::{fs, path::PathBuf};
    let reference = PathBuf::from(std::env::var_os("DETEKTIVE_REFERENCE").unwrap());
    let bundle = PathBuf::from(std::env::var_os("DETEKTIVE_HISTORY").unwrap());
    let journal = std::env::temp_dir().join(format!(
        "detektive-load-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    // One ordered input. Shard the larger outputs so the mock log can
    // retain enough messages for a concurrent reader.
    const SHARDS: i32 = 12;
    let cluster;
    let brokers = if real {
        let addr = "127.0.0.1:19763";
        let probe: BaseConsumer = rdkafka::config::ClientConfig::new()
            .set("bootstrap.servers", addr)
            .set("group.id", "load-probe")
            .create()
            .unwrap();
        for (topic, count) in [("load", 1), ("comparison", SHARDS), ("alerts", 1)] {
            for p in 0..count {
                assert_eq!(
                    probe
                        .fetch_watermarks(topic, p, Duration::from_secs(10))
                        .unwrap(),
                    (0, 0),
                    "expected an empty test broker"
                );
            }
        }
        addr.to_owned()
    } else {
        cluster = MockCluster::new(1).unwrap();
        cluster.create_topic("comparison", SHARDS, 1).unwrap();
        for topic in ["load", "alerts"] {
            cluster.create_topic(topic, 1, 1).unwrap();
        }
        cluster.bootstrap_servers()
    };
    let txs: Vec<_> = (0..N)
        .map(|i| Transaction {
            tx_id: i,
            ts: 1661990400 + 60 * i64::from(i),
            src: i % 4096,
            dst: 4096 + (i * 17) % 4096,
            src_bank: 1,
            dst_bank: 2,
            amount_paid: f64::from(1 + i % 700),
            amount_received: f64::from(1 + i % 700),
            paid_currency: Currency::Euro,
            received_currency: Currency::Euro,
            format: if i % 5 == 0 {
                PaymentFormat::Ach
            } else {
                PaymentFormat::Cheque
            },
            is_laundering: false,
        })
        .collect();
    let mut sink = KafkaSink::new(&brokers, "load").unwrap();
    replay(
        &txs,
        ReplayOptions {
            speed: Speed::Max,
            limit: None,
            event: EventOptions::default(),
        },
        &mut sink,
    )
    .unwrap();
    drop(sink);
    let cfg = Config {
        brokers: brokers.clone(),
        topic: "load".into(),
        group: "recovery".into(),
        dead_letter_topic: None,
        stop_after: None,
        idle_timeout: Some(Duration::from_secs(5)),
        report_every: Duration::from_secs(600),
        graph: Default::default(),
        model: Some(detektive_score::Model::load(&reference).unwrap()),
        network: None,
        drift_window: 100_000,
        scores_topic: Some("comparison".into()),
        shadow: true,
        alerts_topic: Some("alerts".into()),
    };
    let opts = Options {
        directory: Some(journal.clone()),
        source: Some("synthetic-load-1".into()),
        require_ordered: true,
        history_shadow: Some(bundle),
        model_dir: Some(reference),
        ..Default::default()
    };
    let metrics = Arc::new(Metrics::new().unwrap());
    // Read concurrently. The mock broker retains only a limited number of batches.
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished = done.clone();
    let collector = tokio::task::spawn_blocking(move || {
        let reader: BaseConsumer = rdkafka::config::ClientConfig::new()
            .set("bootstrap.servers", &brokers)
            .set("group.id", "read-back")
            .set("fetch.wait.max.ms", "25")
            .set("auto.offset.reset", "error")
            .create()
            .unwrap();
        let wait = Duration::from_secs(10);
        let mut topics = TopicPartitionList::new();
        for p in 0..SHARDS {
            topics
                .add_partition_offset("comparison", p, Offset::Offset(0))
                .unwrap();
        }
        let mut offsets = [0i64; SHARDS as usize];
        reader.assign(&topics).unwrap();
        let deadline = Instant::now() + Duration::from_secs(240);
        let mut seen = vec![None; N as usize];
        let mut read = 0;
        let mut high = None;
        while Instant::now() < deadline {
            if high.is_none() && finished.load(std::sync::atomic::Ordering::Acquire) {
                high = Some(
                    (0..SHARDS)
                        .map(|p| reader.fetch_watermarks("comparison", p, wait).unwrap().1)
                        .sum::<i64>(),
                );
            }
            if high == Some(read) {
                break;
            }
            if let Some(msg) = reader.poll(Duration::from_millis(100)) {
                let m = msg.unwrap();
                let next = &mut offsets[m.partition() as usize];
                assert_eq!(m.offset(), *next, "broker output gap");
                *next += 1;
                let payload = m.payload().unwrap();
                let row: serde_json::Value = serde_json::from_slice(payload).unwrap();
                let id = row["tx_id"].as_u64().unwrap() as usize;
                assert!(row["comparison"]["history"]["score"].is_number());
                assert_eq!(
                    row["comparison"]["specialist"].is_null(),
                    id.is_multiple_of(5)
                );
                use sha2::Digest;
                let fingerprint = sha2::Sha256::digest(payload);
                if let Some(previous) = seen[id].replace(fingerprint) {
                    assert_eq!(
                        previous, fingerprint,
                        "different output after replay for {id}"
                    );
                }
                read += 1;
            }
        }
        assert_eq!(reader.fetch_watermarks("alerts", 0, wait).unwrap(), (0, 0));
        assert_eq!(Some(read), high);
        assert!(seen.iter().all(Option::is_some));

        read
    });
    let first = tokio::spawn(run_with_options(
        cfg.clone(),
        metrics.clone(),
        std::future::pending(),
        opts.clone(),
    ));
    tokio::time::timeout(Duration::from_secs(120), async {
        while metrics.scored.get() < if real { 125_000 } else { 12_500 } {
            assert!(
                !first.is_finished(),
                "consumer ended before fault injection"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    let interrupted = metrics.scored.get();
    let after = Arc::new(Metrics::new().unwrap());
    let clock = Instant::now();
    let summary = run_with_options(cfg, after.clone(), std::future::pending(), opts)
        .await
        .unwrap();
    let elapsed = clock.elapsed();
    assert_eq!(summary.processed, summary.scores_written);
    assert!(summary.processed < u64::from(N) && summary.processed + interrupted >= u64::from(N));
    assert!(summary.evicted > 0);
    assert_eq!(
        (summary.bad, summary.out_of_order, summary.too_late),
        (0, 0, 0)
    );
    done.store(true, std::sync::atomic::Ordering::Release);
    let hi = collector.await.unwrap();
    let disk: u64 = fs::read_dir(&journal)
        .unwrap()
        .map(|entry| entry.unwrap().metadata().unwrap().len())
        .sum();
    let hwm = fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines()
            .find(|line| line.starts_with("VmHWM:"))
            .map(String::from)
    });
    let p99 = quantile(&after.render(), "detektive_consumer_handle_seconds", 0.99);
    eprintln!(
        "load inputs={N} interrupted={interrupted} resumed={} output={hi} retries={} evicted={} busy_s={:.3} rate={:.1} restart_to_exit_s={:.3} p99_upper_s={p99:?} journal_bytes={disk} peak={hwm:?}",
        summary.processed,
        hi - i64::from(N),
        summary.evicted,
        summary.busy.as_secs_f64(),
        summary.per_second(),
        elapsed.as_secs_f64()
    );
    fs::remove_dir_all(journal).unwrap();
}
