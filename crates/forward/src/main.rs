use std::io::IsTerminal;
use std::time::Duration;

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;

use detektive_forward::marble::Marble;
use detektive_forward::{Config, run};

/// Send Detektive's alerts to Marble, so analysts work them in its case
/// manager. See docs/marble.md.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Redpanda/Kafka bootstrap servers
    #[arg(long, default_value = "localhost:19092")]
    brokers: String,

    /// Consumer group; offsets are tracked per group
    #[arg(long, default_value = "detektive-forward")]
    group: String,

    #[arg(long, default_value = "alerts")]
    alerts_topic: String,

    /// Marble's API address, without /v1 (e.g. http://marble-api:8080)
    #[arg(long, env = "MARBLE_URL")]
    marble_url: String,

    /// An API key made in Marble's settings
    #[arg(long, env = "MARBLE_API_KEY", hide_env_values = true)]
    marble_api_key: String,

    /// The object type alerts go in as, from Marble's data model
    #[arg(long, env = "MARBLE_OBJECT", default_value = "detektive_alerts")]
    marble_object: String,

    /// Also ask this scenario (its id) for a decision on every alert
    #[arg(long, env = "MARBLE_SCENARIO")]
    marble_scenario: Option<String>,

    /// Send once this many alerts are waiting (at most 100)
    #[arg(long, default_value_t = 100)]
    batch: usize,

    /// ... or once the first has waited this many milliseconds
    #[arg(long, default_value_t = 1000)]
    linger_ms: u64,

    /// Stop after this many seconds without a message
    #[arg(long)]
    idle_secs: Option<u64>,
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
    let a = Args::parse();
    let cfg = Config {
        brokers: a.brokers,
        group: a.group,
        topic: a.alerts_topic,
        marble: Marble {
            url: a.marble_url,
            api_key: a.marble_api_key,
            object: a.marble_object,
            scenario: a.marble_scenario.filter(|s| !s.is_empty()),
            backoff: (Duration::from_millis(500), Duration::from_secs(30)),
            attempts: None,
        },
        batch: a.batch,
        linger: Duration::from_millis(a.linger_ms),
        idle: a.idle_secs.map(Duration::from_secs),
    };
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    run(cfg, shutdown).await?;
    Ok(())
}
