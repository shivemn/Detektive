//! Reading the payment and alert topics into ClickHouse.
//!
//! Messages are parsed as they arrive and held in a batch. A batch is written
//! when it is full or a second has passed, and only once ClickHouse has taken
//! it are the offsets committed. A crash can therefore write a batch twice,
//! never lose one; the tables are keyed so a repeat collapses into one row.
//! A message that cannot be read is counted, logged and skipped: the
//! consumer already sends bad payments to the dead-letter topic.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clickhouse::Client;
use rdkafka::consumer::{CommitMode, Consumer, StreamConsumer};
use rdkafka::{ClientConfig, Message, Offset, Timestamp, TopicPartitionList};
use tracing::{info, warn};

use crate::db::{insert_alerts, insert_payments, insert_scores};
use crate::metrics::Metrics;
use crate::rows::{AlertRow, PaymentRow, ScoreRow};

#[derive(Debug, Clone)]
pub struct Topics {
    pub brokers: String,
    pub group: String,
    pub payments: String,
    pub alerts: String,
    /// Every payment's score, from a consumer in shadow mode. `None` does not
    /// read it.
    pub scores: Option<String>,
    /// Write a batch once it holds this many rows...
    pub batch: usize,
    /// ...or once its first row has waited this long.
    pub linger: Duration,
    /// Stop after this long without a message (tests and one-off loads).
    pub idle: Option<Duration>,
}

#[derive(Default)]
struct Batch {
    payments: Vec<PaymentRow>,
    alerts: Vec<AlertRow>,
    scores: Vec<ScoreRow>,
    /// Highest offset seen per (topic, partition), committed after a write.
    offsets: HashMap<(String, i32), i64>,
    started: Option<Instant>,
    /// Kafka create time of the oldest message, in Unix milliseconds.
    oldest_ms: Option<i64>,
}

impl Batch {
    fn len(&self) -> usize {
        self.payments.len() + self.alerts.len() + self.scores.len()
    }
}

pub async fn run(t: Topics, client: Client, metrics: Arc<Metrics>) -> Result<()> {
    let consumer: StreamConsumer = ClientConfig::new()
        .set("bootstrap.servers", &t.brokers)
        .set("group.id", &t.group)
        .set("enable.auto.commit", "false")
        .set("auto.offset.reset", "earliest")
        .create()
        .context("creating the Kafka consumer")?;
    let mut topics = vec![t.payments.as_str(), t.alerts.as_str()];
    topics.extend(t.scores.as_deref());
    consumer.subscribe(&topics).context("subscribing")?;
    info!(payments = %t.payments, alerts = %t.alerts, scores = ?t.scores, group = %t.group, "reading");

    let mut batch = Batch::default();
    let mut last_message = Instant::now();
    loop {
        let wait = match batch.started {
            Some(s) => t.linger.saturating_sub(s.elapsed()),
            None => Duration::from_millis(500),
        };
        match tokio::time::timeout(wait, consumer.recv()).await {
            Ok(Ok(m)) => {
                last_message = Instant::now();
                let key = (m.topic().to_owned(), m.partition());
                let offset = batch.offsets.entry(key).or_insert(m.offset());
                *offset = (*offset).max(m.offset());
                if let Timestamp::CreateTime(ms) = m.timestamp() {
                    batch.oldest_ms = Some(batch.oldest_ms.map_or(ms, |o| o.min(ms)));
                }
                let payload = m.payload().unwrap_or_default();
                let parsed = if m.topic() == t.payments {
                    PaymentRow::from_json(payload).map(|r| batch.payments.push(r))
                } else if t.scores.as_deref() == Some(m.topic()) {
                    ScoreRow::from_json(payload).map(|r| batch.scores.push(r))
                } else {
                    AlertRow::from_json(payload).map(|r| batch.alerts.push(r))
                };
                if let Err(e) = parsed {
                    metrics.bad.with_label_values(&[m.topic()]).inc();
                    warn!(topic = m.topic(), partition = m.partition(), offset = m.offset(), error = %e, "skipping");
                }
                batch.started.get_or_insert_with(Instant::now);
            }
            Ok(Err(e)) => warn!(error = %e, "Kafka"),
            Err(_) => {} // the wait ran out
        }
        let due = batch.started.is_some_and(|s| s.elapsed() >= t.linger);
        if batch.len() >= t.batch || (due && !batch.offsets.is_empty()) {
            flush(&consumer, &client, &metrics, &mut batch).await?;
        }
        if t.idle.is_some_and(|idle| last_message.elapsed() >= idle) {
            flush(&consumer, &client, &metrics, &mut batch).await?;
            info!("idle, stopping");
            return Ok(());
        }
    }
}

async fn flush(
    consumer: &StreamConsumer,
    client: &Client,
    m: &Metrics,
    b: &mut Batch,
) -> Result<()> {
    if b.offsets.is_empty() {
        return Ok(());
    }
    let clock = Instant::now();
    insert_payments(client, &b.payments).await?;
    insert_alerts(client, &b.alerts).await?;
    insert_scores(client, &b.scores).await?;
    m.insert_seconds.observe(clock.elapsed().as_secs_f64());
    if let Some(oldest) = b.oldest_ms {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);
        m.freshness_seconds
            .observe((now - oldest).max(0) as f64 / 1000.0);
    }
    m.rows
        .with_label_values(&["payments"])
        .inc_by(b.payments.len() as u64);
    m.rows
        .with_label_values(&["alerts"])
        .inc_by(b.alerts.len() as u64);
    if !b.scores.is_empty() {
        m.rows
            .with_label_values(&["scores"])
            .inc_by(b.scores.len() as u64);
    }

    let mut tpl = TopicPartitionList::new();
    for ((topic, partition), offset) in &b.offsets {
        tpl.add_partition_offset(topic, *partition, Offset::Offset(offset + 1))?;
    }
    consumer
        .commit(&tpl, CommitMode::Sync)
        .context("committing offsets")?;
    *b = Batch::default();
    Ok(())
}
