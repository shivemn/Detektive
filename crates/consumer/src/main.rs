use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Parser;
use std::io::IsTerminal;

use tracing_subscriber::EnvFilter;

use detektive_consumer::metrics::{self, Metrics};
use detektive_consumer::{Config, GraphSettings, recovery::Options, run_with_options};
use detektive_score::Model;

/// Consume the payments stream from Redpanda, build the payment graph and,
/// with a model, score every payment.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Redpanda/Kafka bootstrap servers
    #[arg(long, default_value = "localhost:19092")]
    brokers: String,

    #[arg(long, default_value = "payments")]
    topic: String,

    /// Consumer group; offsets are tracked per group
    #[arg(long, default_value = "detektive-consumer")]
    group: String,

    /// Topic for messages that cannot be decoded ("none" to only log them)
    #[arg(long, default_value = "payments-dead-letter")]
    dead_letter_topic: String,

    /// Stop after this many messages
    #[arg(long)]
    stop_after: Option<u64>,

    /// Stop after this many seconds without a message
    #[arg(long)]
    idle_secs: Option<u64>,

    /// Seconds between progress lines
    #[arg(long, default_value_t = 5)]
    report_secs: u64,

    /// Address for Prometheus to scrape /metrics from ("none" to turn off).
    /// 9899 on your machine; the Docker container uses 9898, so Prometheus
    /// can tell the two apart.
    #[arg(long, default_value = "0.0.0.0:9899")]
    metrics_addr: String,

    /// Hours of event time the payment graph keeps; cycles must fit inside
    #[arg(long, default_value_t = 96.0)]
    window_hours: f64,

    /// Longest cycle searched for, in payments
    #[arg(long, default_value_t = 12)]
    max_cycle_len: usize,

    /// Payments one cycle search may look at before it gives up
    #[arg(long, default_value_t = 100_000)]
    cycle_budget: u32,

    /// Accounts one scatter-gather search may look at before it gives up
    #[arg(long, default_value_t = 100_000)]
    scatter_gather_budget: u32,

    /// Payments one search for a ring in any time order may read before it
    /// gives up
    #[arg(long, default_value_t = 100_000)]
    loop_budget: u32,

    /// Seconds of silence after which a partition stops holding the
    /// watermark back
    #[arg(long, default_value_t = 10)]
    idle_partition_secs: u64,

    /// Directory with model.onnx and model.json (see docs/scoring.md);
    /// "none" puts payments into the graph without scoring them
    #[arg(long, default_value = "none")]
    model: String,

    /// Directory with network.safetensors and network.json (see docs/gnn.md):
    /// score every payment with the graph network too, in shadow; "none" for
    /// no network
    #[arg(long, default_value = "none")]
    network: String,

    /// Watch the last this many scored payments for drift (PSI per feature,
    /// KS of the score) against the model's validation period
    #[arg(long, default_value_t = 100_000)]
    drift_window: usize,

    /// Topic for alerts ("none" to only log them)
    #[arg(long, default_value = "alerts")]
    alerts_topic: String,

    /// Topic for every score, not only alerts ("none" for no scores; shadow
    /// mode writes them to "scores" unless told otherwise)
    #[arg(long)]
    scores_topic: Option<String>,

    /// Re-evaluate one saved consumer alert JSON with --model and exit without Kafka.
    #[arg(long)]
    verify_alert: Option<std::path::PathBuf>,

    /// Require this exact tree artifact fingerprint before starting.
    #[arg(long)]
    expect_tree_sha256: Option<String>,

    /// Single-owner recovery directory. Rebuild from confirmed inputs before resuming.
    #[arg(long, requires = "source_id")]
    recovery_dir: Option<std::path::PathBuf>,

    /// Stable ID for this dataset and topic generation.
    #[arg(long)]
    source_id: Option<String>,

    /// Require one partition in nondecreasing (event time, transaction ID) order.
    #[arg(long, requires = "recovery_dir")]
    require_ordered: bool,

    /// Compare history and non-ACH models on a dedicated research scores topic.
    #[arg(long,requires_all=["shadow","require_ordered","scores_topic"])]
    history_shadow: Option<std::path::PathBuf>,

    /// Publish unscored payments older than the graph window here.
    #[arg(long)]
    late_topic: Option<String>,

    /// Observe only: score every payment and write the scores, publish no
    /// alerts. For running beside an existing system (docs/pilot.md)
    #[arg(long)]
    shadow: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        // colours only on a terminal: in `docker compose logs` or a file the
        // escape codes would break grep and log tools
        .with_ansi(std::io::stdout().is_terminal())
        .init();
    let args = Args::parse();
    if args.model != "none" {
        let dir = std::path::Path::new(&args.model);
        let digest = detektive_consumer::recovery::tree_hash(dir)?;
        tracing::info!(%digest,"tree bundle SHA-256");
        if let Some(expected) = &args.expect_tree_sha256 {
            anyhow::ensure!(expected == &digest, "tree bundle fingerprint mismatch");
        }
        if let Some(path) = args.verify_alert {
            let alert = serde_json::from_slice(&std::fs::read(path)?)?;
            let score = detektive_consumer::recovery::verify_alert(dir, &alert)?;
            println!("verified tree score {score:.12} and threshold");
            return Ok(());
        }
    } else {
        anyhow::ensure!(
            args.verify_alert.is_none() && args.expect_tree_sha256.is_none(),
            "verification requires --model"
        );
    }
    let model = match args.model.as_str() {
        "none" => None,
        dir => {
            Some(Model::load(dir.as_ref()).with_context(|| format!("loading the model in {dir}"))?)
        }
    };

    let cfg = Config {
        brokers: args.brokers,
        topic: args.topic,
        group: args.group,
        dead_letter_topic: (args.dead_letter_topic != "none").then_some(args.dead_letter_topic),
        stop_after: args.stop_after,
        idle_timeout: args.idle_secs.map(Duration::from_secs),
        report_every: Duration::from_secs(args.report_secs),
        graph: GraphSettings {
            window: Duration::from_secs_f64(args.window_hours * 3600.0),
            max_cycle_len: args.max_cycle_len,
            cycle_budget: args.cycle_budget,
            scatter_gather_budget: args.scatter_gather_budget,
            loop_budget: args.loop_budget,
            idle_partition: Duration::from_secs(args.idle_partition_secs),
        },
        model,
        network: (args.network != "none").then(|| args.network.clone().into()),
        drift_window: args.drift_window,
        alerts_topic: (args.alerts_topic != "none").then_some(args.alerts_topic),
        scores_topic: match args.scores_topic {
            Some(t) if t == "none" => None,
            Some(t) => Some(t),
            None => args.shadow.then(|| "scores".to_owned()),
        },
        shadow: args.shadow,
    };
    if cfg.shadow && cfg.model.is_none() {
        anyhow::bail!("shadow mode records scores, so it needs a model (--model)");
    }
    let metrics = Arc::new(Metrics::new()?);
    if args.metrics_addr != "none" {
        let listener = tokio::net::TcpListener::bind(&args.metrics_addr)
            .await
            .with_context(|| format!("binding metrics server to {}", args.metrics_addr))?;
        tracing::info!(addr = %listener.local_addr()?, "serving /metrics and /health");
        tokio::spawn(metrics::serve(listener, metrics.clone()));
    }

    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let options = Options {
        directory: args.recovery_dir,
        require_ordered: args.require_ordered,
        history_shadow: args.history_shadow,
        source: args.source_id,
        model_dir: (args.model != "none").then(|| args.model.into()),
        late_topic: args.late_topic,
    };
    let summary = run_with_options(cfg, metrics, shutdown, options).await?;
    eprintln!(
        "processed {} | duplicates {} | bad {} (dead-lettered {}) | out of order {} (latest by {}s of event time), {} behind their own partition | accounts {} | {:.2}s busy, {:.0} msgs/s",
        summary.processed,
        summary.duplicates,
        summary.bad,
        summary.dead_lettered,
        summary.out_of_order,
        summary.max_lateness,
        summary.behind_partition,
        summary.accounts,
        summary.busy.as_secs_f64(),
        summary.per_second()
    );
    eprintln!(
        "graph window: {} payments now, {} evicted, {} too late to add",
        summary.window_edges, summary.evicted, summary.too_late
    );
    if summary.scored > 0 {
        eprintln!(
            "scored {} payments, {} alerts ({:.3}%)",
            summary.scored,
            summary.alerts,
            summary.alerts as f64 * 100.0 / summary.scored as f64
        );
    }
    Ok(())
}
