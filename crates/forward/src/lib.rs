//! The forwarder: Detektive's alerts topic into a case manager the bank
//! already uses, so analysts work Detektive's alerts where they work the
//! rest. Marble is the one supported (see `marble`).
//!
//! Alerts are read in batches. A batch is sent when it is full or a second
//! has passed, and only once Marble has taken all of it are the offsets
//! committed. A crash can therefore send a batch twice, never lose one; the
//! objects are keyed by tx_id, so a repeat changes nothing. A message that
//! cannot be read as an alert is counted, logged and skipped.

pub mod marble;

use std::collections::HashMap;
use std::future::Future;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use detektive_store::rows::AlertRow;
use rdkafka::consumer::{CommitMode, Consumer, StreamConsumer};
use rdkafka::{ClientConfig, Message, Offset, TopicPartitionList};
use serde_json::Value;
use tracing::{info, warn};

use crate::marble::{Client, Marble, object};

#[derive(Debug, Clone)]
pub struct Config {
    pub brokers: String,
    pub group: String,
    pub topic: String,
    pub marble: Marble,
    /// Send once this many alerts are waiting...
    pub batch: usize,
    /// ...or once the first of them has waited this long.
    pub linger: Duration,
    /// Stop after this long without a message (tests and one-off runs).
    pub idle: Option<Duration>,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Summary {
    /// Alerts Marble took (a repeat after a restart counts again).
    pub sent: u64,
    pub decisions: u64,
    /// Messages that were not alerts.
    pub skipped: u64,
}

#[derive(Default)]
struct Batch {
    objects: Vec<Value>,
    offsets: HashMap<(String, i32), i64>,
    started: Option<Instant>,
}

pub async fn run(cfg: Config, shutdown: impl Future<Output = ()>) -> Result<Summary> {
    let marble = Client::new(cfg.marble.clone())?;
    let consumer: StreamConsumer = ClientConfig::new()
        .set("bootstrap.servers", &cfg.brokers)
        .set("group.id", &cfg.group)
        .set("enable.auto.commit", "false")
        .set("auto.offset.reset", "earliest")
        // a forwarder that dies without leaving loses its partitions after
        // 6 s (default 45 s), so a restarted one picks them up quickly
        .set("session.timeout.ms", "6000")
        .set("heartbeat.interval.ms", "2000")
        .create()
        .context("creating the Kafka consumer")?;
    consumer.subscribe(&[&cfg.topic]).context("subscribing")?;
    info!(topic = %cfg.topic, group = %cfg.group, marble = %cfg.marble.url, object = %cfg.marble.object,
          scenario = ?cfg.marble.scenario, "forwarding alerts");

    let batch_size = cfg.batch.clamp(1, marble::MAX_BATCH);
    let mut summary = Summary::default();
    let mut batch = Batch::default();
    let mut last_message = Instant::now();
    tokio::pin!(shutdown);
    loop {
        let wait = match batch.started {
            Some(s) => cfg.linger.saturating_sub(s.elapsed()),
            None => Duration::from_millis(500),
        };
        tokio::select! {
            () = &mut shutdown => {
                flush(&consumer, &marble, &mut batch, &mut summary).await?;
                info!(?summary, "stopping");
                return Ok(summary);
            }
            got = tokio::time::timeout(wait, consumer.recv()) => match got {
                Ok(Ok(m)) => {
                    last_message = Instant::now();
                    let key = (m.topic().to_owned(), m.partition());
                    let offset = batch.offsets.entry(key).or_insert(m.offset());
                    *offset = (*offset).max(m.offset());
                    match AlertRow::from_json(m.payload().unwrap_or_default()) {
                        Ok(a) => batch.objects.push(object(&a)),
                        Err(e) => {
                            summary.skipped += 1;
                            warn!(partition = m.partition(), offset = m.offset(), error = %e, "not an alert, skipping");
                        }
                    }
                    batch.started.get_or_insert_with(Instant::now);
                }
                Ok(Err(e)) => warn!(error = %e, "Kafka"),
                Err(_) => {} // the wait ran out
            }
        }
        let due = batch.started.is_some_and(|s| s.elapsed() >= cfg.linger);
        if batch.objects.len() >= batch_size || due {
            flush(&consumer, &marble, &mut batch, &mut summary).await?;
        }
        if cfg.idle.is_some_and(|idle| last_message.elapsed() >= idle) {
            flush(&consumer, &marble, &mut batch, &mut summary).await?;
            info!(?summary, "idle, stopping");
            return Ok(summary);
        }
    }
}

async fn flush(
    consumer: &StreamConsumer,
    marble: &Client,
    b: &mut Batch,
    s: &mut Summary,
) -> Result<()> {
    if b.offsets.is_empty() {
        return Ok(());
    }
    if !b.objects.is_empty() {
        marble.ingest(&b.objects).await?;
        s.sent += b.objects.len() as u64;
        for o in &b.objects {
            if marble.decide(o).await? {
                s.decisions += 1;
            }
        }
        info!(alerts = b.objects.len(), total = s.sent, "sent to Marble");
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
