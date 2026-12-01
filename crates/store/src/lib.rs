//! The store: payments and alerts from the stream, kept in ClickHouse for the
//! console and for anyone with SQL.
//!
//! - `rows` turns the stream's JSON into table rows;
//! - `db` holds the schema and the inserts;
//! - `stream` reads the topics, writes in batches and commits offsets only
//!   after a batch is written;
//! - `load` fills the tables from files instead (a replay CSV and the alerts
//!   file `detektive-score --alerts` writes), with no Kafka involved.
//!
//! See docs/storage.md.

pub mod db;
pub mod load;
pub mod metrics;
pub mod rows;
pub mod stream;
