use std::io::IsTerminal;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Parser;
use deadpool_postgres::{Config as PoolConfig, Runtime};
use tokio_postgres::NoTls;
use tracing::info;
use tracing_subscriber::EnvFilter;

use detektive_api::{AppState, cases, router};

/// Serve the analyst console and its API.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Port to listen on
    #[arg(long, env = "PORT", default_value_t = 8090)]
    port: u16,

    /// Address to listen on (0.0.0.0 in a container)
    #[arg(long, env = "HOST", default_value = "127.0.0.1")]
    host: String,

    /// ClickHouse HTTP address
    #[arg(long, env = "CLICKHOUSE_URL", default_value = "http://localhost:8123")]
    clickhouse_url: String,

    #[arg(long, env = "CLICKHOUSE_USER", default_value = "default")]
    clickhouse_user: String,

    #[arg(long, env = "CLICKHOUSE_PASSWORD", default_value = "")]
    clickhouse_password: String,

    #[arg(long, env = "CLICKHOUSE_DATABASE", default_value = "detektive")]
    clickhouse_database: String,

    /// Postgres connection string for cases and verdicts
    #[arg(
        long,
        env = "DATABASE_URL",
        default_value = "postgresql://detektive:detektive@localhost:5432/detektive"
    )]
    database_url: String,

    /// The graph window in hours: how far back the case view looks
    #[arg(long, default_value_t = 96)]
    window_hours: u32,

    /// Refuse verdicts and assignments, for a public demo: the console then
    /// keeps decisions in each visitor's browser
    #[arg(long, env = "READ_ONLY")]
    read_only: bool,

    /// Directory with the built console (console/dist) to serve at /
    #[arg(long, env = "CONSOLE_DIR")]
    console: Option<PathBuf>,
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

    let ch = clickhouse::Client::default()
        .with_url(&args.clickhouse_url)
        .with_user(&args.clickhouse_user)
        .with_password(&args.clickhouse_password)
        .with_database(&args.clickhouse_database);
    let pg = PoolConfig {
        url: Some(args.database_url.clone()),
        ..PoolConfig::default()
    }
    .create_pool(Some(Runtime::Tokio1), NoTls)
    .context("making the Postgres pool")?;
    // the databases may still be starting next to us in compose
    let mut tries = 0;
    while let Err(e) = cases::migrate(&pg).await {
        tries += 1;
        if tries >= 30 {
            return Err(e);
        }
        info!(error = %e, "waiting for Postgres");
        tokio::time::sleep(Duration::from_secs(2)).await;
    }

    let state = AppState {
        ch,
        pg,
        window: args.window_hours * 3600,
        metrics: std::sync::Arc::new(detektive_api::metrics::Metrics::new()?),
        read_only: args.read_only,
    };
    let app = router(state, args.console.clone());
    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port))
        .await
        .with_context(|| format!("binding {}:{}", args.host, args.port))?;
    info!(address = %listener.local_addr()?, console = ?args.console, read_only = args.read_only, "serving");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            tokio::signal::ctrl_c().await.ok();
        })
        .await?;
    Ok(())
}
