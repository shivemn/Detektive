//! Reads the `payments` topic, decodes each event, keeps running counts,
//! adds every new payment to the time-windowed graph (`detektive-graph`) and,
//! with a model loaded, scores it (`detektive-score`). A payment that reaches
//! the model's threshold is logged and written to an alerts topic. With a
//! graph network loaded too, every payment is also scored by it in shadow:
//! its score and timing go to the metrics and into each alert, but it raises
//! no alerts of its own.
//!
//! Delivery is at-least-once, built from three rules:
//!
//! 1. An offset is stored only after its message has been handled. librdkafka
//!    then commits stored offsets every second. A crash can repeat a few
//!    messages but never skip one.
//! 2. A message that cannot be decoded goes to a dead-letter topic with the
//!    reason attached, and only then is its offset stored. One bad message
//!    never stops the stream, and it is never silently dropped.
//! 3. Repeats are recognised by `tx_id` and skipped (see `state.rs`).
//!
//! Alerts follow the same rule as dead letters: the broker must confirm an
//! alert before the payment's offset is stored. After a crash an alert can
//! therefore be written twice, never lost; whoever reads the alerts topic
//! should key on `tx_id`.

pub mod bitset;
pub mod event;
pub mod history;
pub mod metrics;
pub mod recovery;
pub mod scores;
pub mod state;

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use detektive_graph::Observation;
use detektive_score::{Live, Model, alert};
use rdkafka::config::ClientConfig;
use rdkafka::consumer::{CommitMode, Consumer, StreamConsumer};
use rdkafka::error::{KafkaError, RDKafkaErrorCode};
use rdkafka::message::{BorrowedMessage, Header, Message, OwnedHeaders, Timestamp};
use rdkafka::producer::{FutureProducer, FutureRecord};
use tracing::{info, warn};

use crate::metrics::{Assignment, Metrics, MetricsContext};
use crate::scores::Recorder;
use crate::state::{NetworkScored, Outcome, Scored, State};

pub use crate::state::GraphSettings;

#[derive(Debug, Clone)]
pub struct Config {
    pub brokers: String,
    pub topic: String,
    pub group: String,
    /// Where undecodable messages go. `None` logs and skips them instead.
    pub dead_letter_topic: Option<String>,
    /// Stop after handling this many messages (benchmarks and tests).
    pub stop_after: Option<u64>,
    /// Stop if no message arrives for this long (benchmarks and tests).
    pub idle_timeout: Option<Duration>,
    pub report_every: Duration,
    pub graph: GraphSettings,
    /// Score payments with this model. `None` builds the graph only.
    pub model: Option<Model>,
    /// Also score every payment, in shadow, with the graph network saved in
    /// this directory (network.safetensors and network.json).
    pub network: Option<std::path::PathBuf>,
    /// Watch the last this many scored payments for drift against the model's
    /// validation period (when the model has `drift.json`).
    pub drift_window: usize,
    /// Where alerts go. `None` only logs them.
    pub alerts_topic: Option<String>,
    /// Write every score here, not only alerts (see `scores`).
    pub scores_topic: Option<String>,
    /// Observe only: score and record, but publish no alerts, whatever
    /// `alerts_topic` says. For running beside an existing system.
    pub shadow: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub processed: u64,
    pub duplicates: u64,
    pub bad: u64,
    pub dead_lettered: u64,
    pub out_of_order: u64,
    /// Largest event-time lateness seen, in seconds.
    pub max_lateness: i64,
    pub accounts: usize,
    /// Events older than something their own partition had already
    /// delivered. Expected to be 0.
    pub behind_partition: u64,
    /// Payments inside the graph window when the consumer stopped.
    pub window_edges: usize,
    pub evicted: u64,
    /// Payments already older than the window when they arrived.
    pub too_late: u64,
    /// Payments the model scored, and how many of them alerted.
    pub scored: u64,
    pub alerts: u64,
    /// Scores written to the scores topic and confirmed by the broker.
    pub scores_written: u64,
    /// From the first message to the last: the time spent actually consuming,
    /// without the group join before it or the idle wait after it.
    pub busy: Duration,
}

impl Summary {
    pub fn per_second(&self) -> f64 {
        let handled = self.processed + self.duplicates + self.bad;
        handled as f64 / self.busy.as_secs_f64().max(f64::EPSILON)
    }
}

/// Run until `shutdown` resolves, `stop_after` messages are handled, or the
/// stream is idle for `idle_timeout`. Updates `metrics` as it goes.
pub async fn run(
    cfg: Config,
    metrics: Arc<Metrics>,
    shutdown: impl Future<Output = ()>,
) -> Result<Summary> {
    run_with_options(cfg, metrics, shutdown, recovery::Options::default()).await
}

pub async fn run_with_options(
    cfg: Config,
    metrics: Arc<Metrics>,
    shutdown: impl Future<Output = ()>,
    options: recovery::Options,
) -> Result<Summary> {
    let mut policy = recovery::policy(&cfg, &options)?;
    let history = if let Some(dir) = &options.history_shadow {
        anyhow::ensure!(
            cfg.shadow && options.require_ordered && options.directory.is_some(),
            "history requires shadow mode and ordered recovery"
        );
        let expected = GraphSettings {
            idle_partition: cfg.graph.idle_partition,
            ..GraphSettings::default()
        };
        anyhow::ensure!(
            cfg.graph == expected,
            "history requires the training graph configuration"
        );
        let topic = cfg
            .scores_topic
            .as_deref()
            .context("history requires a separate scores topic")?;
        anyhow::ensure!(
            !topic.trim().is_empty()
                && !matches!(topic, "scores" | "alerts" | "none")
                && topic != cfg.topic
                && [
                    cfg.alerts_topic.as_deref(),
                    cfg.dead_letter_topic.as_deref(),
                    options.late_topic.as_deref()
                ]
                .into_iter()
                .flatten()
                .all(|other| other != topic),
            "choose a dedicated history scores topic"
        );
        let reference = options
            .model_dir
            .as_deref()
            .context("missing reference directory")?;
        let model = cfg
            .model
            .as_ref()
            .context("history needs a reference model")?;
        let shadow = history::Shadow::load(dir, reference, model)?;
        policy["history_shadow_sha256"] = shadow.id().into();
        info!(bundle = shadow.id(), "history comparison enabled");
        Some(shadow)
    } else {
        None
    };
    let durable = options.directory.is_some();
    if let Some(late) = &options.late_topic {
        anyhow::ensure!(
            !late.is_empty() && late != &cfg.topic,
            "late topic must be a separate output"
        );
    }
    let assignment = Arc::new(Assignment::default());
    let consumer: StreamConsumer<MetricsContext> = ClientConfig::new()
        .set("bootstrap.servers", &cfg.brokers)
        .set("group.id", &cfg.group)
        .set(
            "auto.offset.reset",
            if durable { "error" } else { "earliest" },
        )
        .set("enable.auto.commit", if durable { "false" } else { "true" })
        .set("enable.auto.offset.store", "false") // rule 1: we store offsets ourselves
        .set("auto.commit.interval.ms", "1000")
        // a member that dies without leaving loses its partitions after 6 s
        // (default 45 s); heartbeats must come at least 3 times per session
        .set("session.timeout.ms", "6000")
        .set("heartbeat.interval.ms", "2000")
        // librdkafka reports per-partition lag (and more) every 5 s
        .set("statistics.interval.ms", "5000")
        .create_with_context(MetricsContext {
            metrics: metrics.clone(),
            assignment: assignment.clone(),
        })
        .with_context(|| format!("connecting consumer to {}", cfg.brokers))?;
    if !durable {
        consumer.subscribe(&[&cfg.topic]).context("subscribing")?;
    }

    // one producer for dead letters, alerts and scores, if any has a topic
    let producer: Option<FutureProducer> = if cfg.dead_letter_topic.is_some()
        || options.late_topic.is_some()
        || cfg.alerts_topic.is_some()
        || cfg.scores_topic.is_some()
    {
        Some(
            ClientConfig::new()
                .set("bootstrap.servers", &cfg.brokers)
                .set("enable.idempotence", "true")
                .create()
                .context("creating producer for dead letters and alerts")?,
        )
    } else {
        None
    };

    info!(topic = %cfg.topic, group = %cfg.group, "consuming");
    let mut state = State::new(cfg.graph);
    state.history = history;
    if let Some(model) = cfg.model.clone() {
        info!(
            trees = model.forest().trees(),
            threshold = model.threshold(),
            trained = model.card().created_utc.as_deref().unwrap_or("unknown"),
            "scoring with model"
        );
        metrics.threshold.set(model.threshold());
        state = state.with_model(model).with_drift(cfg.drift_window);
        if let Some(d) = &state.drift {
            info!(window = d.window(), period = %d.reference().period, "watching for drift");
        }
    }
    if let Some(dir) = &cfg.network {
        let live = Live::load(dir)
            .with_context(|| format!("loading the graph network in {}", dir.display()))?;
        let card = live.network.card();
        info!(
            dim = card.dim,
            neighbours = ?card.ks,
            graph_inputs = %card.options.graph,
            threshold = live.network.threshold(),
            "scoring with the graph network too, in shadow"
        );
        state = state.with_network(live);
    }
    let mut journal = recovery::Journal::open(&consumer, &cfg, &options, &policy, &mut state)?;
    if durable {
        metrics.ready.set(1);
    }
    let restored = state.handled();
    let previous = (
        state.processed,
        state.duplicates,
        state.bad,
        state.alerts,
        state.out_of_order,
        state.behind_partition(),
        state.graph().stats(),
    );
    if let Some(d) = &state.drift
        && restored > 0
    {
        metrics.set_drift(&d.drift());
    }
    record_graph(&metrics, &state, previous.6);
    metrics.accounts.set(state.accounts() as i64);
    metrics.event_time.set(state.max_ts.unwrap_or_default());
    let mut recorder = match (&cfg.scores_topic, &state.model, &producer) {
        (Some(topic), Some(model), Some(producer)) => {
            let id = model
                .card()
                .created_utc
                .clone()
                .unwrap_or_else(|| "unknown".into());
            info!(topic, model = %id, "writing every score");
            Some(Recorder::new(producer.clone(), topic.clone(), id))
        }
        _ => None,
    };
    if cfg.shadow {
        info!("shadow mode: observing only, no alerts are published");
    }
    let mut dead_lettered = 0u64;
    let mut progress = Progress::new();
    progress.last_handled = restored;
    let mut max_lateness = 0;
    let mut first_message: Option<Instant> = None;
    let mut last_message = Instant::now();
    let mut report = tokio::time::interval(cfg.report_every);
    report.tick().await; // the first tick fires at once; skip it
    tokio::pin!(shutdown);

    loop {
        if cfg
            .stop_after
            .is_some_and(|n| state.handled() - restored >= n)
        {
            break;
        }
        // The idle deadline is its own timer, measured from the last message.
        // (Wrapping `recv` in a timeout instead would restart the timer every
        // time a progress report interrupted the wait, so it never fired.)
        let idle = async {
            match cfg.idle_timeout {
                Some(limit) => tokio::time::sleep_until((last_message + limit).into()).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = &mut shutdown => {
                info!("shutdown requested");
                break;
            }
            _ = idle => {
                // still waiting to be given partitions (joining the group) is
                // not idleness: restart the clock and keep waiting
                if consumer.assignment().map_or(true, |a| a.count() == 0) {
                    last_message = Instant::now();
                    continue;
                }
                info!("no messages for {:?}, stopping", cfg.idle_timeout.unwrap_or_default());
                break;
            }
            _ = report.tick() => {
                progress.log(&state);
                // quiet spells release held offsets too
                if let Some(r) = recorder.as_mut() {
                    r.release(&consumer).await?;
                }
                if let Some(j)=&mut journal { j.flush()?; }
            }
            received = consumer.recv() => {
                let message = received.context("receiving")?;
                last_message = Instant::now();
                first_message.get_or_insert(last_message);
                // partitions just assigned hold the watermark until they deliver
                if !durable && let Some(partitions) = assignment.take() {
                    state.assign(&partitions, last_message);
                }
                let partition = u32::try_from(message.partition()).unwrap_or(0);
                let before = state.graph().stats();
                if options.require_ordered && !state.accepts_order(message.payload()) {
                    anyhow::bail!("input violates (timestamp, tx_id) order at partition {partition} offset {}",message.offset());
                }
                let now=match &mut journal {
                    Some(j)=>j.stage(partition,message.offset(),message.payload(),last_message)?,
                    None=>last_message,
                };
                let outcome = state.handle(partition, message.payload(), now);
                if let Some(j)=&mut journal && matches!(outcome,Outcome::Bad(_)) { j.mark_bad(); }
                if let Outcome::Processed{too_late:true,..}=&outcome
                    && let (Some(producer),Some(topic))=(&producer,&options.late_topic) {
                    dead_letter(producer,topic,&message,"outside_graph_window").await?;
                }
                match outcome {
                    Outcome::Processed { lateness, behind_partition, observation, scored, network, .. } => {
                        metrics.messages.with_label_values(&["processed"]).inc();
                        max_lateness=max_lateness.max(lateness);
                        metrics.event_lateness.observe(lateness as f64);
                        if lateness > 0 {
                            metrics.out_of_order.inc();
                        }
                        if behind_partition > 0 {
                            metrics.behind_partition.with_label_values(&[&partition.to_string()]).inc();
                        }
                        if let Some(n) = &network {
                            metrics.network_scored.inc();
                            metrics.network_time.observe(n.took.as_secs_f64());
                            if n.over_threshold {
                                metrics.network_over.inc();
                            }
                            if let Some(live) = &state.network {
                                metrics.network_history.set(live.history.stored() as i64);
                                metrics.network_bytes.set(live.history.bytes() as i64);
                            }
                        }
                        if let Some(d) = &state.drift
                            && scored.is_some()
                            && state.drift_due()
                        {
                            metrics.set_drift(&d.drift());
                        }
                        if let (Some(r), Some(s), Some(o)) = (recorder.as_mut(), &scored, &observation) {
                            r.record(o.tx, s.score, network.as_ref().map(|n| n.score),s.comparison.as_deref()).await?;
                        }
                        if let (Some(s), Some(o)) = (&scored, &observation) {
                            metrics.scored.inc();
                            metrics.score.observe(s.score);
                            metrics.score_time.observe(s.took.as_secs_f64());
                            if s.alert {
                                metrics.alerts.inc();
                                if let Some((_, took)) = s.explanation.as_deref() {
                                    metrics.explain_time.observe(took.as_secs_f64());
                                }
                                let threshold = state.model.as_ref().map_or(1.0, Model::threshold);
                                let alert = alert_json(&message, o, s, threshold, network.as_ref(), state.network.as_ref(), &policy);
                                let because = s
                                    .explanation
                                    .as_deref()
                                    .and_then(|(e, _)| e.reasons.first())
                                    .map_or(String::new(), |r| r.text.clone());
                                warn!(tx = o.tx, score = format!("{:.3}", s.score), threshold = format!("{threshold:.3}"), because, "alert");
                                if let (false, Some(producer), Some(topic)) = (cfg.shadow, &producer, &cfg.alerts_topic) {
                                    publish_alert(producer, topic, o.tx, &alert).await?;
                                    metrics.alerts_published.inc();
                                }
                            }
                        }
                        if let Some(o) = observation {
                            let f = o.features;
                            metrics.receiver_fan_in.observe(f64::from(f.dst_fan_in));
                            metrics.sender_fan_out.observe(f64::from(f.src_fan_out));
                            if o.cycles.truncated {
                                metrics.cycle_truncated.inc();
                            }
                            let sg = o.scatter_gather;
                            metrics.scatter_gather.observe(f64::from(f.scatter_gather));
                            if sg.truncated {
                                metrics.scatter_gather_truncated.inc();
                            }
                            if let Some(fan) = sg.widest.filter(|w| w.width >= 5) {
                                info!(
                                    tx = o.tx,
                                    source = fan.source,
                                    target = fan.target,
                                    width = fan.width,
                                    "payment is part of a wide scatter-gather"
                                );
                            }
                            if f.cycles > 0 {
                                metrics.cycles.inc_by(u64::from(f.cycles));
                                metrics.shortest_cycle.observe(f64::from(f.shortest_cycle));
                                info!(
                                    tx = o.tx,
                                    cycles = f.cycles,
                                    shortest = f.shortest_cycle,
                                    ring = ?o.cycles.example.iter().map(|h| h.src).collect::<Vec<_>>(),
                                    "payment closes a cycle"
                                );
                            }
                        }
                        record_graph(&metrics, &state, before);
                    }
                    Outcome::Duplicate => metrics.messages.with_label_values(&["duplicate"]).inc(),
                    Outcome::Bad(reason) => {
                        metrics.messages.with_label_values(&["bad"]).inc();
                        let reason = reason.to_string();
                        match (&producer, &cfg.dead_letter_topic) {
                            (Some(producer), Some(topic)) => {
                                dead_letter(producer, topic, &message, &reason).await?;
                                dead_lettered += 1;
                                metrics.dead_lettered.inc();
                            }
                            _ => warn!(partition = message.partition(), offset = message.offset(), %reason, "skipping bad message"),
                        }
                    }
                }
                metrics.handle_time.observe(last_message.elapsed().as_secs_f64());
                if let Some(latency) = end_to_end_latency(message.timestamp()) {
                    metrics.end_to_end_latency.observe(latency);
                }
                metrics.accounts.set(state.accounts() as i64);
                metrics.event_time.set(state.max_ts.unwrap_or_default());
                if let Some(j)=&mut journal {
                    // Manual assignment uses only the journal for positions. Never
                    // let a Kafka group commit get ahead of a confirmed segment.
                    if j.due() {
                        if let Some(r)=&mut recorder {r.release(&consumer).await?;}
                        j.flush()?;
                    }
                } else { match recorder.as_mut() {
                    // held until the payment's score is confirmed
                    Some(r) => {
                        r.hold(message.topic(), message.partition(), message.offset());
                        if r.due() {
                            r.release(&consumer).await?;
                        }
                    }
                    None => consumer.store_offset_from_message(&message).context("storing offset")?,
                }}
            }
        }
    }
    if let Some(r) = recorder.as_mut() {
        r.release(&consumer).await?;
    }

    // commit whatever was handled since the last automatic commit
    if let Some(j) = &mut journal {
        j.flush()?;
    } else {
        match consumer.commit_consumer_state(CommitMode::Sync) {
            Ok(()) | Err(KafkaError::ConsumerCommit(RDKafkaErrorCode::NoOffset)) => {}
            Err(e) => return Err(e).context("final commit"),
        }
    }
    // leave the group now, so its partitions move to another member at once
    // instead of after this one's session times out
    metrics.ready.set(0);
    consumer.unsubscribe();
    progress.log(&state);

    let graph = state.graph().stats();
    Ok(Summary {
        behind_partition: state.behind_partition() - previous.5,
        window_edges: graph.edges,
        evicted: graph.evicted - previous.6.evicted,
        too_late: graph.too_late - previous.6.too_late,
        scored: metrics.scored.get(),
        alerts: state.alerts - previous.3,
        scores_written: recorder.as_ref().map_or(0, |r| r.written),
        processed: state.processed - previous.0,
        duplicates: state.duplicates - previous.1,
        bad: state.bad - previous.2,
        dead_lettered,
        out_of_order: state.out_of_order - previous.4,
        max_lateness,
        accounts: state.accounts(),
        busy: first_message
            .map(|first| last_message - first)
            .unwrap_or_default(),
    })
}

/// Update the graph metrics after a payment went in. `before` is the graph
/// as it was just before, so the counters move by exactly what changed.
fn record_graph(metrics: &Metrics, state: &State, before: detektive_graph::Stats) {
    let after = state.graph().stats();
    metrics.graph_edges.set(after.edges as i64);
    metrics.graph_accounts.set(after.accounts as i64);
    metrics.graph_bytes.set(after.approx_bytes() as i64);
    metrics.graph_evicted.inc_by(after.evicted - before.evicted);
    metrics
        .graph_too_late
        .inc_by(after.too_late - before.too_late);
    metrics.live_cycles.set(state.engine.live_cycles() as i64);
    if let Some(w) = state.watermarks.current() {
        metrics.watermark.set(w);
    }
}

/// Seconds since the producer wrote the message, from the timestamp it set.
/// `None` if the message has no create time; clamped at 0 against clock skew.
fn end_to_end_latency(ts: Timestamp) -> Option<f64> {
    let Timestamp::CreateTime(created_ms) = ts else {
        return None;
    };
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_millis() as i64;
    Some((now_ms - created_ms).max(0) as f64 / 1000.0)
}

/// What an alert says: the payment, its score, why the model scored it so
/// (when the model can explain itself), and the graph facts around it.
///
/// Each reason is a feature, its value for this payment in words, and its
/// share of the score in log-odds (positive pushed towards the alert). The
/// expected log-odds plus every feature's share, not just the top few, is the
/// payment's log-odds. The ring is the accounts of the shortest ring the
/// payment closes, if any.
fn alert_json(
    msg: &BorrowedMessage<'_>,
    o: &Observation,
    s: &Scored,
    threshold: f64,
    network: Option<&NetworkScored>,
    live: Option<&Live>,
    policy: &serde_json::Value,
) -> String {
    let payment: serde_json::Value = msg
        .payload()
        .and_then(|p| serde_json::from_slice(p).ok())
        .unwrap_or(serde_json::Value::Null);
    let verdict = alert::Verdict {
        score: s.score,
        threshold,
        explanation: s.explanation.as_deref().map(|(e, _)| e),
        network: network
            .zip(live)
            .map(|(n, l)| (n.score, l.network.threshold())),
    };
    let mut result = alert::alert_json(payment, o, &verdict);
    result["decision"] = serde_json::json!({
        "policy":policy, "input_bits":s.input_bits, "partition":msg.partition(),"offset":msg.offset().to_string(),
        "cycles_truncated":o.cycles.truncated,
        "scatter_gather_truncated":o.scatter_gather.truncated,
    });
    result.to_string()
}

/// Write an alert, keyed by tx_id, and wait for the broker to confirm it.
async fn publish_alert(producer: &FutureProducer, topic: &str, tx: u32, alert: &str) -> Result<()> {
    let key = tx.to_string();
    producer
        .send(
            FutureRecord::to(topic).key(&key).payload(alert),
            Duration::from_secs(10),
        )
        .await
        .map_err(|(e, _)| e)
        .context("writing to the alerts topic")?;
    Ok(())
}

/// Copy a bad message to the dead-letter topic, with where it came from and
/// why it failed in its headers. Waits for the broker to confirm, so the
/// offset is only stored once the message is safe.
async fn dead_letter(
    producer: &FutureProducer,
    topic: &str,
    msg: &BorrowedMessage<'_>,
    reason: &str,
) -> Result<()> {
    let partition = msg.partition().to_string();
    let offset = msg.offset().to_string();
    let headers = OwnedHeaders::new()
        .insert(Header {
            key: "error",
            value: Some(reason),
        })
        .insert(Header {
            key: "source.topic",
            value: Some(msg.topic()),
        })
        .insert(Header {
            key: "source.partition",
            value: Some(&partition),
        })
        .insert(Header {
            key: "source.offset",
            value: Some(&offset),
        });
    let mut record = FutureRecord::<[u8], [u8]>::to(topic).headers(headers);
    if let Some(key) = msg.key() {
        record = record.key(key);
    }
    if let Some(payload) = msg.payload() {
        record = record.payload(payload);
    }
    producer
        .send(record, Duration::from_secs(10))
        .await
        .map_err(|(e, _)| e)
        .context("writing to dead-letter topic")?;
    warn!(partition = msg.partition(), offset = msg.offset(), %reason, "sent bad message to dead-letter topic");
    Ok(())
}

/// Logs counts and the rate since the previous report, so a quiet stream
/// shows 0/s instead of a slowly falling average.
struct Progress {
    last_handled: u64,
    last_at: Instant,
}

impl Progress {
    fn new() -> Self {
        Self {
            last_handled: 0,
            last_at: Instant::now(),
        }
    }

    fn log(&mut self, state: &State) {
        let handled = state.handled();
        let secs = self.last_at.elapsed().as_secs_f64().max(f64::EPSILON);
        let rate = (handled - self.last_handled) as f64 / secs;
        self.last_handled = handled;
        self.last_at = Instant::now();
        info!(
            processed = state.processed,
            duplicates = state.duplicates,
            bad = state.bad,
            out_of_order = state.out_of_order,
            behind_partition = state.behind_partition(),
            window_edges = state.graph().stats().edges,
            accounts = state.accounts(),
            rate = format!("{rate:.0}/s"),
            "progress"
        );
    }
}
