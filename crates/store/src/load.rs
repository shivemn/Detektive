//! Filling the tables from files, without Kafka: the payments of an IBM AML
//! CSV (as the replayer would send them) and an alerts file, one JSON alert
//! per line.

use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result};
use clickhouse::Client;
use detektive_replay::event::{Event, EventOptions};
use detektive_replay::load::load_csv;

use crate::db::{insert_alerts, insert_payments};
use crate::rows::{AlertRow, PaymentRow};

const CHUNK: usize = 100_000;

/// Returns how many payments were written.
pub async fn payments(client: &Client, csv: &Path) -> Result<usize> {
    let data = load_csv(csv)?;
    let mut rows = Vec::with_capacity(CHUNK);
    let mut written = 0;
    for t in &data.transactions {
        // the same JSON the replayer would put on the stream, labels left off
        let json = serde_json::to_vec(&Event::from_transaction(t, EventOptions::default()))?;
        rows.push(PaymentRow::from_json(&json)?);
        if rows.len() == CHUNK {
            insert_payments(client, &rows).await?;
            written += rows.len();
            rows.clear();
        }
    }
    insert_payments(client, &rows).await?;
    Ok(written + rows.len())
}

/// Returns how many alerts were written.
pub async fn alerts(client: &Client, jsonl: &Path) -> Result<usize> {
    let file =
        std::fs::File::open(jsonl).with_context(|| format!("opening {}", jsonl.display()))?;
    let mut rows = Vec::new();
    for (n, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        rows.push(
            AlertRow::from_json(line.as_bytes())
                .with_context(|| format!("{} line {}", jsonl.display(), n + 1))?,
        );
    }
    for chunk in rows.chunks(CHUNK) {
        insert_alerts(client, chunk).await?;
    }
    Ok(rows.len())
}
