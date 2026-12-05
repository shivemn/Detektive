use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Args as ClapArgs, Parser, Subcommand};
use tracing::info;
use tracing_subscriber::EnvFilter;

use detektive_store::db::{ClickHouse, ensure_schema};
use detektive_store::metrics::{Metrics, serve};
use detektive_store::stream::{Topics, run};

/// Keep payments and alerts in ClickHouse: from the stream (`run`) or from
/// files (`load`).
#[derive(Parser)]
#[command(version)]
struct Args {
    #[command(flatten)]
    clickhouse: ClickHouseArgs,

    #[command(subcommand)]
    command: Command,
}

#[derive(ClapArgs)]
struct ClickHouseArgs {
    /// ClickHouse HTTP address
    #[arg(long, env = "CLICKHOUSE_URL", default_value = "http://localhost:8123")]
    clickhouse_url: String,

    #[arg(long, env = "CLICKHOUSE_USER", default_value = "default")]
    clickhouse_user: String,

    #[arg(long, env = "CLICKHOUSE_PASSWORD", default_value = "")]
    clickhouse_password: String,

    #[arg(long, env = "CLICKHOUSE_DATABASE", default_value = "detektive")]
    clickhouse_database: String,
}

#[derive(Subcommand)]
enum Command {
    /// Read the payment and alert topics and write them to ClickHouse
    Run {
        /// Redpanda/Kafka bootstrap servers
        #[arg(long, default_value = "localhost:19092")]
        brokers: String,

        /// Consumer group; offsets are tracked per group
        #[arg(long, default_value = "detektive-store")]
        group: String,

        #[arg(long, default_value = "payments")]
        payments_topic: String,

        #[arg(long, default_value = "alerts")]
        alerts_topic: String,

        /// Also store every payment's score from this topic, written by a
        /// consumer in shadow mode
        #[arg(long)]
        scores_topic: Option<String>,

        /// Write a batch once it holds this many rows
        #[arg(long, default_value_t = 10_000)]
        batch: usize,

        /// ... or once its first row has waited this many milliseconds
        #[arg(long, default_value_t = 1000)]
        linger_ms: u64,

        /// Stop after this many seconds without a message
        #[arg(long)]
        idle_secs: Option<u64>,

        /// Port for /metrics and /health
        #[arg(long, env = "METRICS_PORT", default_value_t = 9897)]
        metrics_port: u16,
    },
    /// Write payments (an IBM AML CSV) and alerts (a JSONL file from
    /// `detektive-score --alerts`) to ClickHouse, without Kafka
    Load {
        #[arg(long)]
        payments: Option<PathBuf>,

        #[arg(long)]
        alerts: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_ansi(std::io::stderr().is_terminal())
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    let c = &args.clickhouse;
    let ch = ClickHouse {
        url: c.clickhouse_url.clone(),
        user: c.clickhouse_user.clone(),
        password: c.clickhouse_password.clone(),
        database: c.clickhouse_database.clone(),
    };
    // ClickHouse may still be starting next to us in compose
    let mut tries = 0;
    while let Err(e) = ensure_schema(&ch).await {
        tries += 1;
        if tries >= 30 {
            return Err(e);
        }
        info!(error = %e, "waiting for ClickHouse");
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    let client = ch.client();

    match args.command {
        Command::Run {
            brokers,
            group,
            payments_topic,
            alerts_topic,
            scores_topic,
            batch,
            linger_ms,
            idle_secs,
            metrics_port,
        } => {
            let metrics = Arc::new(Metrics::new()?);
            let listener = tokio::net::TcpListener::bind(("0.0.0.0", metrics_port))
                .await
                .with_context(|| format!("binding the metrics port {metrics_port}"))?;
            tokio::spawn(serve(listener, metrics.clone()));
            let topics = Topics {
                brokers,
                group,
                payments: payments_topic,
                alerts: alerts_topic,
                scores: scores_topic,
                batch,
                linger: Duration::from_millis(linger_ms),
                idle: idle_secs.map(Duration::from_secs),
            };
            tokio::select! {
                r = run(topics, client, metrics) => r,
                _ = tokio::signal::ctrl_c() => {
                    info!("stopping");
                    Ok(())
                }
            }
        }
        Command::Load { payments, alerts } => {
            anyhow::ensure!(
                payments.is_some() || alerts.is_some(),
                "give --payments, --alerts or both"
            );
            if let Some(p) = payments {
                let n = detektive_store::load::payments(&client, &p).await?;
                info!(payments = n, file = %p.display(), "written");
            }
            if let Some(a) = alerts {
                let n = detektive_store::load::alerts(&client, &a).await?;
                info!(alerts = n, file = %a.display(), "written");
            }
            Ok(())
        }
    }
}
