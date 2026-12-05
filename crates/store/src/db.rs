//! The ClickHouse side: where the tables are, how they are made, and how rows
//! go in.

use anyhow::{Context, Result};
use clickhouse::Client;

use crate::rows::{AlertRow, PaymentRow, ScoreRow};

/// Where ClickHouse is.
#[derive(Debug, Clone)]
pub struct ClickHouse {
    pub url: String,
    pub user: String,
    pub password: String,
    pub database: String,
}

impl ClickHouse {
    fn server(&self) -> Client {
        Client::default()
            .with_url(&self.url)
            .with_user(&self.user)
            .with_password(&self.password)
    }

    pub fn client(&self) -> Client {
        self.server().with_database(&self.database)
    }
}

/// The tables. Both are ReplacingMergeTree keyed on the payment, so a row
/// written twice (after a restart, before its offset was committed) is one
/// row once ClickHouse merges, and reads that must not double count use
/// `FINAL`. `stored_at` says when a row arrived, which is how the API finds
/// new alerts for the live queue.
pub const TABLES: [&str; 3] = [
    "CREATE TABLE IF NOT EXISTS payments (
        tx_id UInt32,
        ts DateTime('UTC'),
        src UInt32,
        dst UInt32,
        src_bank UInt32,
        dst_bank UInt32,
        amount Float64,
        currency LowCardinality(String),
        received_amount Float64,
        received_currency LowCardinality(String),
        format LowCardinality(String),
        amount_inr Nullable(Float64),
        stored_at DateTime64(3, 'UTC') DEFAULT now64(3),
        INDEX by_src src TYPE bloom_filter GRANULARITY 4,
        INDEX by_dst dst TYPE bloom_filter GRANULARITY 4
    ) ENGINE = ReplacingMergeTree
    ORDER BY (ts, tx_id)",
    "CREATE TABLE IF NOT EXISTS alerts (
        tx_id UInt32,
        ts DateTime('UTC'),
        src UInt32,
        dst UInt32,
        amount Float64,
        currency LowCardinality(String),
        amount_inr Nullable(Float64),
        format LowCardinality(String),
        score Float64,
        threshold Float64,
        network_score Nullable(Float64),
        network_threshold Nullable(Float64),
        pattern LowCardinality(String),
        receiver_fan_in UInt32,
        sender_fan_out UInt32,
        cycles UInt32,
        shortest_cycle UInt32,
        scatter_gather UInt32,
        ring Array(UInt32),
        reasons String,
        alert String,
        stored_at DateTime64(3, 'UTC') DEFAULT now64(3)
    ) ENGINE = ReplacingMergeTree
    ORDER BY tx_id",
    // every payment's score, from a consumer in shadow mode; one model's
    // scores together, so comparing two models reads two ranges
    "CREATE TABLE IF NOT EXISTS scores (
        tx_id UInt32,
        model LowCardinality(String),
        score Float64,
        network Nullable(Float64),
        stored_at DateTime64(3, 'UTC') DEFAULT now64(3)
    ) ENGINE = ReplacingMergeTree
    ORDER BY (model, tx_id)",
];

/// Payments by account. `payments` is ordered by time, which suits the queue
/// and the overview but leaves "this account's payments" scanning the whole
/// window. Each payment is written here twice, once under its sender
/// (`sent` = 1) and once under its receiver (`sent` = 0), ordered by account,
/// so those lookups read a few granules instead. Two materialized views fill
/// it on every insert into `payments`; nothing writes to it directly.
///
/// Reads need no `FINAL`: a repeated row only repeats a `(ts, tx_id)` in a
/// set, which changes nothing.
pub const ACCOUNT_INDEX: [&str; 3] = [
    "CREATE TABLE IF NOT EXISTS account_payments (
        account UInt32,
        ts DateTime('UTC'),
        tx_id UInt32,
        counterparty UInt32,
        sent UInt8
    ) ENGINE = ReplacingMergeTree
    ORDER BY (account, ts, tx_id, sent)",
    "CREATE MATERIALIZED VIEW IF NOT EXISTS account_payments_sent TO account_payments AS
        SELECT src AS account, ts, tx_id, dst AS counterparty, toUInt8(1) AS sent FROM payments",
    "CREATE MATERIALIZED VIEW IF NOT EXISTS account_payments_received TO account_payments AS
        SELECT dst AS account, ts, tx_id, src AS counterparty, toUInt8(0) AS sent FROM payments",
];

/// Create the database and tables if they are missing.
pub async fn ensure_schema(ch: &ClickHouse) -> Result<()> {
    ch.server()
        .query(&format!("CREATE DATABASE IF NOT EXISTS `{}`", ch.database))
        .execute()
        .await
        .with_context(|| {
            format!(
                "creating database {} in ClickHouse at {}",
                ch.database, ch.url
            )
        })?;
    let client = ch.client();
    for sql in TABLES {
        client
            .query(sql)
            .execute()
            .await
            .context("creating a table")?;
    }
    for sql in ACCOUNT_INDEX {
        client
            .query(sql)
            .execute()
            .await
            .context("creating the account index")?;
    }
    // payments stored before the views existed: index them once
    let indexed = client
        .query("SELECT count() FROM account_payments")
        .fetch_one::<u64>()
        .await?;
    if indexed == 0 {
        client
            .query(
                "INSERT INTO account_payments
                 SELECT account, ts, tx_id, counterparty, sent FROM payments
                 ARRAY JOIN [src, dst] AS account, [dst, src] AS counterparty, [1, 0] AS sent",
            )
            .execute()
            .await
            .context("indexing stored payments by account")?;
    }
    Ok(())
}

pub async fn insert_payments(client: &Client, rows: &[PaymentRow]) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut insert = client.insert::<PaymentRow>("payments").await?;
    for r in rows {
        insert.write(r).await?;
    }
    insert.end().await.context("inserting payments")
}

pub async fn insert_scores(client: &Client, rows: &[ScoreRow]) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut insert = client.insert::<ScoreRow>("scores").await?;
    for r in rows {
        insert.write(r).await?;
    }
    insert.end().await.context("inserting scores")
}

pub async fn insert_alerts(client: &Client, rows: &[AlertRow]) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut insert = client.insert::<AlertRow>("alerts").await?;
    for r in rows {
        insert.write(r).await?;
    }
    insert.end().await.context("inserting alerts")
}
