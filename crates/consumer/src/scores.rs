//! Every score, not only the alerts, for shadow mode.
//!
//! A pilot beside a bank's existing system needs to compare the two at any
//! threshold, after the fact, so the consumer can write one small record per
//! scored payment to a topic (the store keeps them in ClickHouse):
//!
//! ```json
//! {"tx_id": 18, "score": 0.0123, "network": 0.0410, "model": "2026-11-30T09:12:44Z"}
//! ```
//!
//! Waiting for the broker after each record would cap the consumer at a few
//! hundred payments a second, so records are sent without waiting and
//! confirmed in groups. The offsets of the payments behind them are held
//! back until their group is confirmed: a crash can repeat payments (and so
//! write a score twice, which the store's table absorbs), but never commit a
//! payment whose score was not written.

use std::collections::HashMap;

use anyhow::{Context, Result};
use rdkafka::consumer::{Consumer, ConsumerContext};
use rdkafka::producer::{DeliveryFuture, FutureProducer, FutureRecord};
use rdkafka::{Offset, TopicPartitionList};
use serde::Serialize;

/// Confirm and release offsets after this many records.
const GROUP: usize = 2000;

#[derive(Debug, Serialize, PartialEq)]
pub struct ScoreRecord<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comparison: Option<&'a crate::history::Comparison>,
    pub tx_id: u32,
    pub score: f64,
    pub network: Option<f64>,
    pub model: &'a str,
}

pub struct Recorder {
    producer: FutureProducer,
    topic: String,
    /// Which model wrote the scores: its card's training time.
    pub model: String,
    sent: Vec<DeliveryFuture>,
    held: Vec<(String, i32, i64)>,
    pub written: u64,
}

impl Recorder {
    pub fn new(producer: FutureProducer, topic: String, model: String) -> Self {
        Self {
            producer,
            topic,
            model,
            sent: Vec::new(),
            held: Vec::new(),
            written: 0,
        }
    }

    /// Send one score; the broker confirms it later, in `release`.
    pub async fn record(
        &mut self,
        tx_id: u32,
        score: f64,
        network: Option<f64>,
        comparison: Option<&crate::history::Comparison>,
    ) -> Result<()> {
        let payload = serde_json::to_string(&ScoreRecord {
            comparison,
            tx_id,
            score,
            network,
            model: &self.model,
        })?;
        let key = tx_id.to_string();
        loop {
            match self
                .producer
                .send_result(FutureRecord::to(&self.topic).key(&key).payload(&payload))
            {
                Ok(delivery) => {
                    self.sent.push(delivery);
                    return Ok(());
                }
                // the producer's queue is full: confirm what is in flight first
                Err((
                    rdkafka::error::KafkaError::MessageProduction(
                        rdkafka::types::RDKafkaErrorCode::QueueFull,
                    ),
                    _,
                )) => self.confirm().await?,
                Err((e, _)) => return Err(e).context("writing to the scores topic"),
            }
        }
    }

    /// Hold a handled payment's offset until its score is confirmed.
    pub fn hold(&mut self, topic: &str, partition: i32, offset: i64) {
        self.held.push((topic.to_owned(), partition, offset));
    }

    pub fn due(&self) -> bool {
        self.sent.len() >= GROUP || self.held.len() >= GROUP
    }

    async fn confirm(&mut self) -> Result<()> {
        for delivery in self.sent.drain(..) {
            delivery
                .await
                .context("the producer went away")?
                .map_err(|(e, _)| e)
                .context("writing to the scores topic")?;
            self.written += 1;
        }
        Ok(())
    }

    /// Wait for every score sent so far, then store the held offsets.
    pub async fn release<X: ConsumerContext, C: Consumer<X>>(
        &mut self,
        consumer: &C,
    ) -> Result<()> {
        self.confirm().await?;
        if self.held.is_empty() {
            return Ok(());
        }
        // per partition, the next offset to read after the last one handled
        let mut next: HashMap<(String, i32), i64> = HashMap::new();
        for (topic, partition, offset) in self.held.drain(..) {
            let e = next.entry((topic, partition)).or_insert(offset + 1);
            *e = (*e).max(offset + 1);
        }
        let mut tpl = TopicPartitionList::new();
        for ((topic, partition), offset) in next {
            tpl.add_partition_offset(&topic, partition, Offset::Offset(offset))
                .context("listing offsets")?;
        }
        consumer.store_offsets(&tpl).context("storing offsets")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_are_small_json() {
        let r = ScoreRecord {
            comparison: None,
            tx_id: 18,
            score: 0.0123,
            network: None,
            model: "2026-11-30T09:12:44Z",
        };
        assert_eq!(
            serde_json::to_string(&r).unwrap(),
            r#"{"tx_id":18,"score":0.0123,"network":null,"model":"2026-11-30T09:12:44Z"}"#
        );
    }
}
