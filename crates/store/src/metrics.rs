//! Prometheus metrics for the store, served on `/metrics`.

use std::sync::Arc;

use anyhow::Result;
use axum::Router;
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::response::IntoResponse;
use axum::routing::get;
use prometheus::{Encoder, Histogram, HistogramOpts, IntCounterVec, Opts, Registry, TextEncoder};
use tokio::net::TcpListener;

pub struct Metrics {
    registry: Registry,
    /// Rows written, by table.
    pub rows: IntCounterVec,
    /// Messages that could not be read, by topic.
    pub bad: IntCounterVec,
    /// Time to write one batch to ClickHouse.
    pub insert_seconds: Histogram,
    /// From a message entering Kafka to its row being in ClickHouse, taken
    /// for the oldest message of each batch (the worst row in it).
    pub freshness_seconds: Histogram,
}

impl Metrics {
    pub fn new() -> Result<Self> {
        let m = Self {
            registry: Registry::new(),
            rows: IntCounterVec::new(
                Opts::new("detektive_store_rows_total", "Rows written to ClickHouse"),
                &["table"],
            )?,
            bad: IntCounterVec::new(
                Opts::new(
                    "detektive_store_bad_messages_total",
                    "Messages the store could not read and skipped",
                ),
                &["topic"],
            )?,
            insert_seconds: Histogram::with_opts(
                HistogramOpts::new(
                    "detektive_store_insert_seconds",
                    "Time to write one batch to ClickHouse",
                )
                .buckets(vec![
                    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
                ]),
            )?,
            freshness_seconds: Histogram::with_opts(
                HistogramOpts::new(
                    "detektive_store_freshness_seconds",
                    "Seconds from a message entering Kafka to its row being in ClickHouse, oldest message per batch",
                )
                .buckets(vec![0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 60.0]),
            )?,
        };
        m.registry.register(Box::new(m.rows.clone()))?;
        m.registry.register(Box::new(m.bad.clone()))?;
        m.registry.register(Box::new(m.insert_seconds.clone()))?;
        m.registry.register(Box::new(m.freshness_seconds.clone()))?;
        Ok(m)
    }

    pub fn render(&self) -> String {
        let mut buf = Vec::new();
        TextEncoder::new()
            .encode(&self.registry.gather(), &mut buf)
            .expect("encoding metrics to a Vec cannot fail");
        String::from_utf8(buf).expect("metrics are UTF-8")
    }
}

/// Serve `/metrics` and `/health` until the process ends.
pub async fn serve(listener: TcpListener, metrics: Arc<Metrics>) -> Result<()> {
    let app = Router::new()
        .route(
            "/metrics",
            get(|State(m): State<Arc<Metrics>>| async move {
                ([(CONTENT_TYPE, "text/plain; version=0.0.4")], m.render()).into_response()
            }),
        )
        .route("/health", get(|| async { "ok" }))
        .with_state(metrics);
    axum::serve(listener, app).await?;
    Ok(())
}
