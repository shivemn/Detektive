//! Replayer -> broker -> consumer, end to end, on librdkafka's in-process mock
//! cluster. The clients speak the real Kafka protocol; only the broker is a
//! stand-in, so these run anywhere `cargo test` does, CI included.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use rdkafka::config::ClientConfig;
use rdkafka::consumer::{BaseConsumer, Consumer};
use rdkafka::message::{Headers, Message};
use rdkafka::mocking::MockCluster;
use rdkafka::producer::{BaseProducer, BaseRecord, Producer};

use detektive_consumer::metrics::Metrics;
use detektive_consumer::{Config, GraphSettings, Summary, run};
use detektive_replay::event::EventOptions;
use detektive_replay::kafka::KafkaSink;
use detektive_replay::model::{Currency, PaymentFormat, Transaction};
use detektive_replay::pace::Speed;
use detektive_replay::{ReplayOptions, replay};

const TOPIC: &str = "payments";
const DEAD: &str = "payments-dead-letter";

fn cluster() -> (
    MockCluster<'static, rdkafka::producer::DefaultProducerContext>,
    String,
) {
    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic(TOPIC, 3, 1).unwrap();
    cluster.create_topic(DEAD, 1, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    (cluster, brokers)
}

fn transactions(n: u32) -> Vec<Transaction> {
    (0..n)
        .map(|i| Transaction {
            tx_id: i,
            ts: 1_661_990_400 + i64::from(i) * 60,
            src: i % 97,
            dst: (i * 7 + 3) % 131,
            src_bank: i % 5,
            dst_bank: (i * 3) % 5,
            amount_paid: 100.0 + f64::from(i),
            paid_currency: Currency::Euro,
            amount_received: 100.0 + f64::from(i),
            received_currency: Currency::Euro,
            format: if i % 3 == 0 {
                PaymentFormat::Ach
            } else {
                PaymentFormat::Cheque
            },
            is_laundering: false,
        })
        .collect()
}

fn publish(brokers: &str, txs: &[Transaction]) {
    publish_to(brokers, TOPIC, txs);
}

fn publish_to(brokers: &str, topic: &str, txs: &[Transaction]) {
    let mut sink = KafkaSink::new(brokers, topic).unwrap();
    let opts = ReplayOptions {
        speed: Speed::Max,
        limit: None,
        event: EventOptions::default(),
    };
    let stats = replay(txs, opts, &mut sink).unwrap();
    assert_eq!(sink.counter().delivered(), stats.sent as u64);
}

fn config(brokers: &str, group: &str) -> Config {
    Config {
        brokers: brokers.to_owned(),
        topic: TOPIC.to_owned(),
        group: group.to_owned(),
        dead_letter_topic: Some(DEAD.to_owned()),
        stop_after: None,
        idle_timeout: Some(Duration::from_secs(5)),
        report_every: Duration::from_secs(60),
        graph: Default::default(),
        model: None,
        network: None,
        drift_window: 100_000,
        scores_topic: None,
        shadow: false,
        alerts_topic: None,
    }
}

async fn consume(cfg: Config) -> Summary {
    run(
        cfg,
        Arc::new(Metrics::new().unwrap()),
        std::future::pending(),
    )
    .await
    .unwrap()
}

fn distinct_accounts(txs: &[Transaction]) -> usize {
    txs.iter()
        .flat_map(|t| [t.src, t.dst])
        .collect::<HashSet<_>>()
        .len()
}

#[tokio::test(flavor = "multi_thread")]
async fn every_replayed_event_arrives_exactly_once() {
    let (_cluster, brokers) = cluster();
    let txs = transactions(3_000);
    publish(&brokers, &txs);

    let summary = consume(Config {
        stop_after: Some(3_000),
        graph: GraphSettings {
            window: Duration::from_secs(24 * 3600),
            ..GraphSettings::default()
        },
        ..config(&brokers, "once")
    })
    .await;

    assert_eq!(summary.processed, 3_000);
    assert_eq!((summary.duplicates, summary.bad), (0, 0));
    assert_eq!(summary.accounts, distinct_accounts(&txs));

    // three partitions, read at their own pace: each must still arrive in
    // order, and with the watermark on the slowest one nothing is refused
    assert_eq!(summary.behind_partition, 0);
    assert_eq!(summary.too_late, 0);
    // 50 hours of payments through a 24-hour window: every payment is either
    // still in it or was evicted from it
    assert!(summary.evicted > 0);
    assert_eq!(summary.window_edges as u64 + summary.evicted, 3_000);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_restarted_consumer_resumes_where_it_stopped() {
    let (_cluster, brokers) = cluster();
    publish(&brokers, &transactions(1_000));

    let first = consume(Config {
        stop_after: Some(400),
        ..config(&brokers, "resume")
    })
    .await;
    let second = consume(Config {
        idle_timeout: Some(Duration::from_secs(12)),
        ..config(&brokers, "resume")
    })
    .await;

    assert_eq!(first.processed, 400);
    // committed offsets mean the second run starts at message 401, not at 0
    assert_eq!(second.processed, 600);

    // a different group has its own offsets and reads everything again
    let other = consume(Config {
        stop_after: Some(1_000),
        ..config(&brokers, "another-group")
    })
    .await;
    assert_eq!(other.processed, 1_000);
}

#[tokio::test(flavor = "multi_thread")]
async fn bad_messages_go_to_the_dead_letter_topic_with_the_reason() {
    let (_cluster, brokers) = cluster();
    publish(&brokers, &transactions(50));

    let producer: BaseProducer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .create()
        .unwrap();
    for payload in [&b"not json"[..], br#"{"tx_id":1}"#, b""] {
        producer
            .send(
                BaseRecord::<[u8], [u8]>::to(TOPIC)
                    .key(&b"k"[..])
                    .payload(payload),
            )
            .unwrap();
    }
    producer.flush(Duration::from_secs(10)).unwrap();

    let summary = consume(Config {
        stop_after: Some(53),
        ..config(&brokers, "dlq")
    })
    .await;
    assert_eq!(summary.processed, 50);
    assert_eq!((summary.bad, summary.dead_lettered), (3, 3));

    let reader: BaseConsumer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .set("group.id", "dlq-reader")
        .set("auto.offset.reset", "earliest")
        .create()
        .unwrap();
    reader.subscribe(&[DEAD]).unwrap();
    let mut reasons = Vec::new();
    for _ in 0..100 {
        if let Some(Ok(m)) = reader.poll(Duration::from_millis(200)) {
            let headers = m.headers().unwrap();
            let error = headers.iter().find(|h| h.key == "error").unwrap();
            reasons.push(String::from_utf8(error.value.unwrap().to_vec()).unwrap());
            assert!(headers.iter().any(|h| h.key == "source.offset"));
            if reasons.len() == 3 {
                break;
            }
        }
    }
    assert_eq!(reasons.len(), 3, "{reasons:?}");
    assert!(reasons.iter().any(|r| r == "empty payload"));
    assert!(
        reasons
            .iter()
            .filter(|r| r.starts_with("invalid event"))
            .count()
            == 2
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn replayed_duplicates_are_counted_once() {
    let (_cluster, brokers) = cluster();
    let txs = transactions(200);
    publish(&brokers, &txs);
    publish(&brokers, &txs[..50]); // a producer that crashed and re-sent

    let summary = consume(Config {
        stop_after: Some(250),
        ..config(&brokers, "dupes")
    })
    .await;
    assert_eq!(summary.processed, 200);
    assert_eq!(summary.duplicates, 50);
}

#[tokio::test(flavor = "multi_thread")]
async fn several_partitions_deliver_events_out_of_time_order() {
    let (_cluster, brokers) = cluster();
    publish(&brokers, &transactions(2_000));

    let summary = consume(Config {
        stop_after: Some(2_000),
        ..config(&brokers, "order")
    })
    .await;
    // 3 partitions interleave, so some events arrive after later ones: the
    // reason the graph engine will need event-time windows, not arrival order
    assert!(summary.out_of_order > 0, "{summary:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn stops_when_idle_even_with_frequent_progress_reports() {
    // regression: reports every 1 s used to restart a 3 s idle timer forever
    let (_cluster, brokers) = cluster();
    publish(&brokers, &transactions(100));

    let cfg = Config {
        idle_timeout: Some(Duration::from_secs(3)),
        report_every: Duration::from_secs(1),
        ..config(&brokers, "idle")
    };
    let summary = tokio::time::timeout(Duration::from_secs(30), consume(cfg))
        .await
        .expect("consumer never stopped after going idle");
    assert_eq!(summary.processed, 100);
    // busy time covers only the messages, not the join or the idle wait
    assert!(summary.busy < Duration::from_secs(2), "{summary:?}");
}

/// GET a path from a local HTTP server, the way Prometheus scrapes.
async fn http_get(addr: std::net::SocketAddr, path: &str) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).await.unwrap();
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    response.split_once("\r\n\r\n").unwrap().1.to_owned()
}

fn metric(text: &str, name: &str) -> f64 {
    text.lines()
        .find_map(|l| l.strip_prefix(name).and_then(|rest| rest.strip_prefix(' ')))
        .unwrap_or_else(|| panic!("no {name} in\n{text}"))
        .trim()
        .parse()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn metrics_endpoint_reports_what_the_consumer_did() {
    let (_cluster, brokers) = cluster();
    publish(&brokers, &transactions(500));
    let producer: BaseProducer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .create()
        .unwrap();
    producer
        .send(
            BaseRecord::<[u8], [u8]>::to(TOPIC)
                .key(&b"k"[..])
                .payload(&b"broken"[..]),
        )
        .unwrap();
    producer.flush(Duration::from_secs(10)).unwrap();

    let metrics = Arc::new(Metrics::new().unwrap());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(detektive_consumer::metrics::serve(
        listener,
        metrics.clone(),
    ));
    assert_eq!(http_get(addr, "/health").await, "ok");

    // run past one 5 s statistics interval so per-partition lag gets reported
    let cfg = Config {
        idle_timeout: Some(Duration::from_secs(7)),
        ..config(&brokers, "metrics")
    };
    let summary = run(cfg, metrics, std::future::pending()).await.unwrap();
    let text = http_get(addr, "/metrics").await;

    assert_eq!(
        metric(
            &text,
            "detektive_consumer_messages_total{outcome=\"processed\"}"
        ),
        500.0
    );
    assert_eq!(
        metric(&text, "detektive_consumer_messages_total{outcome=\"bad\"}"),
        1.0
    );
    assert_eq!(metric(&text, "detektive_consumer_dead_lettered_total"), 1.0);
    assert_eq!(
        metric(&text, "detektive_consumer_accounts"),
        summary.accounts as f64
    );
    assert_eq!(
        metric(&text, "detektive_consumer_out_of_order_total"),
        summary.out_of_order as f64
    );
    assert_eq!(
        metric(&text, "detektive_consumer_event_lateness_seconds_count"),
        500.0
    );
    assert_eq!(
        metric(&text, "detektive_consumer_end_to_end_latency_seconds_count"),
        501.0
    );
    assert_eq!(
        metric(&text, "detektive_consumer_event_time_seconds"),
        (1_661_990_400 + 499 * 60) as f64
    );
    // 500 minutes of payments all fit in the 24-hour window
    assert_eq!(metric(&text, "detektive_graph_edges"), 500.0);
    assert_eq!(metric(&text, "detektive_graph_evicted_total"), 0.0);
    assert_eq!(summary.window_edges, 500);
    // one fan-in and one fan-out observation per payment
    assert_eq!(
        metric(&text, "detektive_graph_receiver_fan_in_count"),
        500.0
    );
    assert_eq!(metric(&text, "detektive_graph_sender_fan_out_count"), 500.0);
    assert_eq!(
        metric(&text, "detektive_graph_cycle_search_truncated_total"),
        0.0
    );
    let watermark = metric(&text, "detektive_consumer_watermark_seconds");
    assert!(watermark >= 1_661_990_400.0 && watermark <= (1_661_990_400 + 499 * 60) as f64);
    // everything was read, so every partition's lag is 0
    let lag: Vec<f64> = (0..3)
        .map(|p| {
            metric(
                &text,
                &format!("detektive_consumer_lag_messages{{partition=\"{p}\"}}"),
            )
        })
        .collect();
    assert_eq!(lag, vec![0.0, 0.0, 0.0], "{text}");
}

#[tokio::test(flavor = "multi_thread")]
async fn alerts_reach_the_alerts_topic_and_match_lightgbm() {
    // the scorer's fixture: a synthetic file, a model trained on it, and
    // LightGBM's score for every payment
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../score/tests/fixtures");
    let data = detektive_replay::load::load_csv(&fixtures.join("sample.csv")).unwrap();
    let model = detektive_score::Model::load(&fixtures).unwrap();
    let threshold = model.threshold();
    let lightgbm: Vec<(u32, f64)> = std::fs::read_to_string(fixtures.join("scores.csv"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| {
            let (id, score) = l.trim_end().split_once(',').unwrap();
            (id.parse().unwrap(), score.parse().unwrap())
        })
        .collect();
    let pytorch: HashMap<u32, f64> = std::fs::read_to_string(fixtures.join("network/scores.csv"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| {
            let (id, score) = l.trim_end().split_once(',').unwrap();
            (id.parse().unwrap(), score.parse().unwrap())
        })
        .collect();

    // one partition, so payments arrive in time order and see exactly the
    // graph the batch tool saw
    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic("payments-one", 1, 1).unwrap();
    cluster.create_topic("alerts", 1, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    publish_to(&brokers, "payments-one", &data.transactions);

    let summary = detektive_consumer::run_with_options(
        Config {
            topic: "payments-one".to_owned(),
            stop_after: Some(data.transactions.len() as u64),
            model: Some(model),
            network: Some(fixtures.join("network")),
            drift_window: 1000,
            alerts_topic: Some("alerts".to_owned()),
            ..config(&brokers, "scoring")
        },
        Arc::new(Metrics::new().unwrap()),
        std::future::pending(),
        detektive_consumer::recovery::Options {
            model_dir: Some(fixtures.clone()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(summary.scored, data.transactions.len() as u64);
    assert!(summary.alerts > 0);

    let reader: BaseConsumer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .set("group.id", "alerts-reader")
        .set("auto.offset.reset", "earliest")
        .create()
        .unwrap();
    reader.subscribe(&["alerts"]).unwrap();
    let verifier = detektive_score::Model::load(&fixtures).unwrap();
    let digest = detektive_consumer::recovery::tree_hash(&fixtures).unwrap();
    let mut alerted = HashSet::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while std::time::Instant::now() < deadline {
        if let Some(Ok(m)) = reader.poll(Duration::from_millis(100)) {
            let alert: serde_json::Value = serde_json::from_slice(m.payload().unwrap()).unwrap();
            assert!(alert["score"].as_f64().unwrap() >= threshold);
            assert_eq!(alert["payment"]["tx_id"], alert["tx_id"]);
            assert_eq!(alert["decision"]["policy"]["active"], "tree");
            detektive_consumer::recovery::verify_with_model(&verifier, &digest, &alert).unwrap();
            if alerted.is_empty() {
                detektive_consumer::recovery::verify_alert(&fixtures, &alert).unwrap();
                let mut altered = alert.clone();
                altered["score"] = serde_json::json!(0.);
                assert!(detektive_consumer::recovery::verify_alert(&fixtures, &altered).is_err());
            }
            assert!(alert["decision"]["offset"].is_string());
            // the test model explains itself: five reasons, in words
            let reasons = alert["explanation"]["reasons"].as_array().unwrap();
            assert_eq!(reasons.len(), 5);
            assert!(
                reasons
                    .iter()
                    .all(|r| r["text"].as_str().is_some_and(|t| !t.is_empty()))
            );
            // and carries the graph network's score, in shadow, as PyTorch gave it
            let tx = alert["tx_id"].as_u64().unwrap() as u32;
            let network = alert["network"]["score"].as_f64().unwrap();
            assert!(
                (network - pytorch[&tx]).abs() < 1e-5,
                "payment {tx}: network {network}"
            );
            alerted.insert(tx);
            if alerted.len() as u64 == summary.alerts {
                break;
            }
        }
    }
    assert_eq!(alerted.len() as u64, summary.alerts);

    // the same payments LightGBM would alert on, apart from any sitting
    // exactly on the threshold
    for (tx, score) in lightgbm {
        if (score - threshold).abs() > 1e-6 {
            assert_eq!(
                alerted.contains(&tx),
                score >= threshold,
                "payment {tx}, LightGBM score {score}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn shadow_mode_writes_every_score_and_no_alert() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../score/tests/fixtures");
    let data = detektive_replay::load::load_csv(&fixtures.join("sample.csv")).unwrap();
    let model = detektive_score::Model::load(&fixtures).unwrap();
    let lightgbm: HashMap<u32, f64> = std::fs::read_to_string(fixtures.join("scores.csv"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| {
            let (id, score) = l.trim_end().split_once(',').unwrap();
            (id.parse().unwrap(), score.parse().unwrap())
        })
        .collect();

    let cluster = MockCluster::new(1).unwrap();
    cluster.create_topic("payments-one", 1, 1).unwrap();
    cluster.create_topic("alerts", 1, 1).unwrap();
    cluster.create_topic("scores", 1, 1).unwrap();
    let brokers = cluster.bootstrap_servers();
    publish_to(&brokers, "payments-one", &data.transactions);
    let n = data.transactions.len() as u64;

    let shadow = |group: &str| Config {
        topic: "payments-one".to_owned(),
        model: Some(model.clone()),
        network: Some(fixtures.join("network")),
        alerts_topic: Some("alerts".to_owned()),
        scores_topic: Some("scores".to_owned()),
        shadow: true,
        ..config(&brokers, group)
    };
    let summary = consume(Config {
        stop_after: Some(n),
        ..shadow("shadow")
    })
    .await;
    // the model still finds its alerts, and publishes none of them
    assert!(summary.alerts > 0);
    assert_eq!(summary.scored, n);
    assert_eq!(summary.scores_written, n);

    let read_all = |topic: &str| {
        let reader: BaseConsumer = ClientConfig::new()
            .set("bootstrap.servers", &brokers)
            .set("group.id", format!("{topic}-reader"))
            .set("auto.offset.reset", "earliest")
            .create()
            .unwrap();
        reader.subscribe(&[topic]).unwrap();
        let mut out = Vec::new();
        let mut quiet = std::time::Instant::now();
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while std::time::Instant::now() < deadline && quiet.elapsed() < Duration::from_secs(5) {
            if let Some(Ok(m)) = reader.poll(Duration::from_millis(100)) {
                out.push(
                    serde_json::from_slice::<serde_json::Value>(m.payload().unwrap()).unwrap(),
                );
                quiet = std::time::Instant::now();
                if out.len() as u64 == n {
                    break;
                }
            }
        }
        out
    };
    assert!(
        read_all("alerts").is_empty(),
        "shadow mode published an alert"
    );

    // one score per payment, the same LightGBM gave, from a named model
    let scores = read_all("scores");
    assert_eq!(scores.len() as u64, n);
    let ids: HashSet<u64> = scores
        .iter()
        .map(|s| s["tx_id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids.len() as u64, n);
    for s in &scores {
        let tx = s["tx_id"].as_u64().unwrap() as u32;
        let score = s["score"].as_f64().unwrap();
        assert!(
            (score - lightgbm[&tx]).abs() < 1e-6,
            "payment {tx}: {score}"
        );
        assert!(s["network"].as_f64().is_some());
        let id = model
            .card()
            .created_utc
            .clone()
            .unwrap_or_else(|| "unknown".into());
        assert_eq!(s["model"], id);
    }

    // and the offsets were stored once the scores were confirmed: the same
    // group starting again finds nothing left to read
    let again = consume(Config {
        idle_timeout: Some(Duration::from_secs(5)),
        ..shadow("shadow")
    })
    .await;
    assert_eq!(again.processed, 0);
}

#[tokio::test]
async fn journal_resumes_at_next_offsets_and_keeps_seen_transactions() {
    let (_cluster, brokers) = cluster();
    let path = std::env::temp_dir().join(format!(
        "detektive-restart-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let options = detektive_consumer::recovery::Options {
        source: Some("test-v1".into()),
        directory: Some(path.clone()),
        ..Default::default()
    };
    let txs = transactions(12);
    let run_batch = |n| {
        detektive_consumer::run_with_options(
            Config {
                stop_after: Some(n),
                ..config(&brokers, "durable")
            },
            Arc::new(Metrics::new().unwrap()),
            std::future::pending(),
            options.clone(),
        )
    };
    publish(&brokers, &txs[..6]);
    let first = run_batch(6).await.unwrap();
    assert_eq!(first.processed, 6);
    publish(&brokers, &txs[5..]);
    let rest = run_batch(7).await.unwrap();
    assert_eq!(
        (rest.processed, rest.duplicates, rest.window_edges),
        (6, 1, 12)
    );
    std::fs::remove_dir_all(path).unwrap();
}

#[tokio::test]
async fn comparison_requires_isolated_ordered_shadow_mode() {
    for (shadow, ordered, topic) in [
        (false, true, "research"),
        (true, false, "research"),
        (true, true, "scores"),
        (true, true, "alerts"),
        (true, true, TOPIC),
    ] {
        let cfg = Config {
            shadow,
            scores_topic: Some(topic.into()),
            alerts_topic: Some("alerts".into()),
            ..config("unused", "blocked")
        };
        let options = detektive_consumer::recovery::Options {
            history_shadow: Some("unused".into()),
            require_ordered: ordered,
            directory: Some("unused".into()),
            ..Default::default()
        };
        let err = detektive_consumer::run_with_options(
            cfg,
            Arc::new(Metrics::new().unwrap()),
            std::future::pending(),
            options,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("history"), "{err}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires external research weights and Python predictions, see docs/history-shadow.md"]
async fn history_shadow_matches_lightgbm_through_restart() {
    use std::path::PathBuf;
    let reference = PathBuf::from(std::env::var_os("DETEKTIVE_REFERENCE").unwrap());
    let dir = PathBuf::from(std::env::var_os("DETEKTIVE_HISTORY").unwrap());
    let expected = std::fs::read(std::env::var_os("DETEKTIVE_PREDICTIONS").unwrap()).unwrap();
    let mut expected: HashMap<u32, serde_json::Value> = serde_json::from_slice(&expected).unwrap();
    let sample =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../score/tests/fixtures/sample.csv");
    let data = detektive_replay::load::load_csv(&sample).unwrap();
    let n = data.transactions.len() as u64;
    assert_eq!(expected.len() as u64, n);
    let cluster = MockCluster::new(1).unwrap();
    for topic in [TOPIC, "alerts", "comparison"] {
        cluster.create_topic(topic, 1, 1).unwrap();
    }
    let brokers = cluster.bootstrap_servers();
    publish(&brokers, &data.transactions);
    let journal = std::env::temp_dir().join(format!(
        "detektive-comparison-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    for batch in [n / 2, n - n / 2] {
        let cfg = Config {
            model: Some(detektive_score::Model::load(&reference).unwrap()),
            shadow: true,
            scores_topic: Some("comparison".into()),
            alerts_topic: Some("alerts".into()),
            stop_after: Some(batch),
            ..config(&brokers, "compare")
        };
        let opts = detektive_consumer::recovery::Options {
            source: Some("sample-v1".into()),
            directory: Some(journal.clone()),
            require_ordered: true,
            model_dir: Some(reference.clone()),
            history_shadow: Some(dir.clone()),
            ..Default::default()
        };
        let summary = detektive_consumer::run_with_options(
            cfg,
            Arc::new(Metrics::new().unwrap()),
            std::future::pending(),
            opts,
        )
        .await
        .unwrap();
        assert_eq!(summary.scores_written, batch);
    }
    let reader: BaseConsumer = ClientConfig::new()
        .set("bootstrap.servers", &brokers)
        .set("group.id", "verify")
        .set("auto.offset.reset", "earliest")
        .create()
        .unwrap();
    assert_eq!(
        reader
            .fetch_watermarks("alerts", 0, Duration::from_secs(5))
            .unwrap(),
        (0, 0)
    );
    assert_eq!(
        reader
            .fetch_watermarks("comparison", 0, Duration::from_secs(5))
            .unwrap(),
        (0, n as i64)
    );
    reader.subscribe(&["comparison"]).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let mut worst = [0_f64; 2];
    while !expected.is_empty() && std::time::Instant::now() < deadline {
        if let Some(Ok(m)) = reader.poll(Duration::from_millis(100)) {
            let row: serde_json::Value = serde_json::from_slice(m.payload().unwrap()).unwrap();
            let tx = row["tx_id"].as_u64().unwrap() as u32;
            let target = expected.remove(&tx).unwrap();
            let comparison = &row["comparison"];
            assert_eq!(comparison["bundle"].as_str().unwrap().len(), 64);
            for (i, role) in ["history", "specialist"].iter().enumerate() {
                let predicted = &comparison[*role];
                let wanted = &target[*role];
                assert_eq!(predicted.is_null(), wanted.is_null(), "routing tx {tx}");
                if wanted.is_null() {
                    continue;
                }
                let error = (predicted["score"].as_f64().unwrap()
                    - wanted["score"].as_f64().unwrap())
                .abs();
                worst[i] = worst[i].max(error);
                assert!(error <= 1e-5, "tx {tx} {role}: {predicted} vs {wanted}");
                assert_eq!(
                    predicted["over_threshold"], wanted["over_threshold"],
                    "tx {tx} {role}"
                );
            }
        }
    }
    assert!(expected.is_empty());
    eprintln!("Verified {n} transactions, no alerts, maximum score errors {worst:?}");
    std::fs::remove_dir_all(journal).unwrap();
}
