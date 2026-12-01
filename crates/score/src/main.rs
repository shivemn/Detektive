use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;

use detektive_graph::{Engine, EngineConfig, Observation, Payment};
use detektive_replay::event::{Event, EventOptions};
use detektive_replay::load;
use detektive_replay::model::Transaction;
use detektive_score::drift::Monitor;
use detektive_score::{Live, Model, Row, WIDTH, alert};

/// Run an IBM AML transactions file through the graph engine and the models,
/// in time order, and report how many payments would alert and how long
/// scoring takes. Optionally write every payment's score. The tree model
/// (--model), the graph network (--network) or both can be run.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Path to an IBM *_Trans.csv file
    input: PathBuf,

    /// Directory holding model.onnx and model.json
    #[arg(long)]
    model: Option<PathBuf>,

    /// Write tx_id and score of every payment to this CSV
    #[arg(long)]
    scores: Option<PathBuf>,

    /// Directory holding network.safetensors and network.json
    #[arg(long)]
    network: Option<PathBuf>,

    /// Write tx_id and network score of every payment scored to this CSV
    #[arg(long)]
    network_scores: Option<PathBuf>,

    /// With --network, remember the first N payments without scoring them
    /// (they still enter the history), e.g. the training period; no alerts
    /// are written for them either
    #[arg(long, default_value_t = 0)]
    warm_up: usize,

    /// Write every alert (score at or above the threshold) to this file, one
    /// JSON object per line, in the consumer's alert format
    #[arg(long)]
    alerts: Option<PathBuf>,

    /// Print drift (PSI, KS) over the last this many scored payments, every
    /// time that many more have been scored (needs drift.json with the model)
    #[arg(long)]
    drift_every: Option<usize>,

    /// Window length, in hours of event time
    #[arg(long, default_value_t = 96.0)]
    window_hours: f64,

    /// Add payments in batches of this many, searching for cycles on several
    /// threads (0: one by one). Scores are the same either way.
    #[arg(long, default_value_t = 4096)]
    batch: usize,

    /// Stop after this many transactions
    #[arg(long)]
    limit: Option<usize>,

    /// Explain every alert, writing one JSON line per payment to this file
    /// (needs cover.json next to the model)
    #[arg(long)]
    explain: Option<PathBuf>,

    /// With --explain, also explain every Nth payment that does not alert,
    /// so explanations can be checked away from the alerts too (0: none)
    #[arg(long, default_value_t = 0)]
    explain_every: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        args.model.is_some() || args.network.is_some(),
        "give --model, --network or both"
    );
    let model = args.model.as_deref().map(Model::load).transpose()?;
    if let Some(model) = &model {
        eprintln!(
            "model: {} trees, {} nodes, alert threshold {:.4}",
            model.forest().trees(),
            model.forest().nodes(),
            model.threshold()
        );
    }
    let mut live = args.network.as_deref().map(Live::load).transpose()?;
    if let Some(live) = &live {
        let card = live.network.card();
        eprintln!(
            "network: {} wide, neighbours {:?}, window {} h, graph inputs {}, alert threshold {:.4}",
            card.dim,
            card.ks,
            card.window_seconds / 3600,
            card.options.graph,
            live.network.threshold()
        );
    }

    let data = load::load_csv(&args.input)?;
    let take = args
        .limit
        .unwrap_or(data.transactions.len())
        .min(data.transactions.len());
    let rows = &data.transactions[..take];

    let mut out = match &args.scores {
        Some(path) => {
            let file =
                File::create(path).with_context(|| format!("creating {}", path.display()))?;
            let mut w = BufWriter::new(file);
            writeln!(w, "tx_id,score")?;
            Some(w)
        }
        None => None,
    };

    let mut alerts_out = match &args.alerts {
        Some(path) => {
            anyhow::ensure!(model.is_some(), "--alerts needs --model");
            let file =
                File::create(path).with_context(|| format!("creating {}", path.display()))?;
            Some(BufWriter::new(file))
        }
        None => None,
    };
    let mut alerts_written = 0u64;
    let mut drift = match (args.drift_every, model.as_ref()) {
        (Some(n), Some(m)) => {
            let r = m
                .drift_reference()
                .context("--drift-every needs drift.json next to the model")?;
            Some(Monitor::new(r.clone(), n.max(1)))
        }
        _ => None,
    };

    let mut network_out = match &args.network_scores {
        Some(path) => {
            let file =
                File::create(path).with_context(|| format!("creating {}", path.display()))?;
            let mut w = BufWriter::new(file);
            writeln!(w, "tx_id,score")?;
            Some(w)
        }
        None => None,
    };

    let mut explained = match &args.explain {
        Some(path) => {
            anyhow::ensure!(
                model.as_ref().is_some_and(Model::explains),
                "no cover.json next to the model, so it cannot explain scores"
            );
            let file =
                File::create(path).with_context(|| format!("creating {}", path.display()))?;
            Some(BufWriter::new(file))
        }
        None => None,
    };
    let mut explain_timings: Vec<u32> = Vec::new();
    let names: Vec<String> = model
        .as_ref()
        .map(|m| m.feature_order().to_vec())
        .unwrap_or_default();
    let window_words = match args.window_hours {
        h if h % 24.0 == 0.0 => format!("{} days", h / 24.0),
        h => format!("{h} hours"),
    };
    let mut seen = 0usize;

    let mut engine = Engine::new(EngineConfig {
        window: (args.window_hours * 3600.0).round() as i64,
        ..EngineConfig::default()
    });
    let payment = |t: &Transaction| Payment {
        tx: t.tx_id,
        ts: t.ts,
        src: t.src,
        dst: t.dst,
        amount: detektive_replay::india::to_inr(t.amount_paid, t.paid_currency),
        format: t.format as u8,
    };

    // nanoseconds per payment: the model alone, and (one by one only) the
    // graph and the model together, as the consumer does it
    let mut timings: Vec<u32> = Vec::with_capacity(take);
    let mut whole: Vec<u32> = Vec::with_capacity(if args.batch == 0 { take } else { 0 });
    let nanos = |d: std::time::Duration| d.as_nanos().min(u128::from(u32::MAX)) as u32;
    let mut alerts = 0u64;
    let mut network_timings: Vec<u32> = Vec::new();
    let mut network_whole: Vec<u32> = Vec::new();
    let mut network_alerts = 0u64;
    // the most the network's history held at any point: (payments, bytes)
    let mut network_peak = (0usize, 0usize);
    let mut position = 0usize;
    let started = Instant::now();
    for group in rows.chunks(args.batch.max(1)) {
        let mut graph_took = Vec::new();
        let observed: Vec<Option<Observation>> = if args.batch == 0 {
            group
                .iter()
                .map(|t| {
                    let clock = Instant::now();
                    engine.advance(t.ts);
                    let obs = engine.add(payment(t));
                    graph_took.push(clock.elapsed());
                    obs
                })
                .collect()
        } else {
            let batch: Vec<(i64, Payment)> = group.iter().map(|t| (t.ts, payment(t))).collect();
            engine.add_batch(&batch)
        };
        for (k, (t, obs)) in group.iter().zip(observed).enumerate() {
            // in time order nothing is ever too late
            let Some(obs) = obs else { continue };
            let row = Row::from(t);
            position += 1;
            let mut network_score = None;
            if let Some(live) = live.as_mut() {
                if position.is_multiple_of(1024) {
                    let h = &live.history;
                    network_peak = network_peak.max((h.stored(), h.bytes()));
                }
                if position <= args.warm_up {
                    live.remember(&row, Some(&obs.features));
                } else {
                    let clock = Instant::now();
                    let p = live.score(&row, Some(&obs.features));
                    let took = clock.elapsed();
                    network_timings.push(nanos(took));
                    if let Some(g) = graph_took.get(k) {
                        network_whole.push(nanos(*g + took));
                    }
                    if p >= live.network.threshold() {
                        network_alerts += 1;
                    }
                    network_score = Some((p, live.network.threshold()));
                    if let Some(w) = network_out.as_mut() {
                        writeln!(w, "{},{p}", t.tx_id)?;
                    }
                }
            }
            let Some(model) = model.as_ref() else {
                continue;
            };
            let clock = Instant::now();
            let x = model.features(&row, &obs.features);
            let score = model.score_features(&x);
            let took = clock.elapsed();
            if let Some(d) = drift.as_mut() {
                d.observe(model.inputs(&x), score);
                if d.filled() == d.window() && (seen + 1).is_multiple_of(d.window()) {
                    let r = d.drift();
                    let (worst, psi) = r.worst().unwrap_or(("-", 0.0));
                    eprintln!(
                        "drift at {}: score PSI {:.3}, KS {:.3}; worst {worst} {psi:.2}; {} features over 0.25",
                        detektive_replay::india::ist_label(t.ts),
                        r.score_psi,
                        r.score_ks,
                        r.features.iter().filter(|f| !f.2 && f.1 > 0.25).count()
                    );
                }
            }
            timings.push(nanos(took));
            if let Some(g) = graph_took.get(k) {
                whole.push(nanos(*g + took));
            }
            if score >= model.threshold() {
                alerts += 1;
                if let Some(w) = alerts_out.as_mut()
                    && position > args.warm_up
                {
                    let explanation =
                        model.explain(&row, &obs.features, alert::REASONS, &window_words);
                    let verdict = alert::Verdict {
                        score,
                        threshold: model.threshold(),
                        explanation: explanation.as_ref(),
                        network: network_score,
                    };
                    let event = Event::from_transaction(t, EventOptions::default());
                    let payment = serde_json::to_value(&event)?;
                    writeln!(w, "{}", alert::alert_json(payment, &obs, &verdict))?;
                    alerts_written += 1;
                }
            }
            if let Some(w) = out.as_mut() {
                writeln!(w, "{},{score}", t.tx_id)?;
            }
            seen += 1;
            let alert = score >= model.threshold();
            let sampled = args.explain_every > 0 && seen.is_multiple_of(args.explain_every);
            if let Some(w) = explained.as_mut()
                && (alert || sampled)
            {
                let clock = Instant::now();
                let e = model
                    .explain(&row, &obs.features, WIDTH, &window_words)
                    .expect("checked above");
                explain_timings.push(nanos(clock.elapsed()));
                // every feature's share in the model's feature order, then
                // the top five in words
                let mut phi = vec![0.0; names.len()];
                for r in &e.reasons {
                    phi[names
                        .iter()
                        .position(|n| n == r.feature)
                        .expect("known feature")] = r.log_odds;
                }
                let line = serde_json::json!({
                    "tx_id": t.tx_id,
                    "score": score,
                    "alert": alert,
                    "expected": e.expected_log_odds,
                    "contributions": phi,
                    "reasons": &e.reasons[..5],
                });
                writeln!(w, "{line}")?;
            }
        }
    }
    if let Some(mut w) = explained {
        w.flush()?;
    }
    if let Some(mut w) = out {
        w.flush()?;
    }
    if let Some(mut w) = network_out {
        w.flush()?;
    }
    if let Some(mut w) = alerts_out {
        w.flush()?;
        eprintln!("{alerts_written} alerts written");
    }
    let elapsed = started.elapsed().as_secs_f64();

    eprintln!("{position} payments through the graph engine in {elapsed:.1}s");
    if let Some(live) = &live {
        let h = &live.history;
        eprintln!(
            "network: {} payments scored, {} alerts at its threshold; history held at most {} \
             payments, {:.0} MB ({} accounts)",
            network_timings.len(),
            network_alerts,
            network_peak.0.max(h.stored()),
            network_peak.1.max(h.bytes()) as f64 / 1e6,
            h.accounts()
        );
        report("network alone", &mut network_timings);
        report("graph and network", &mut network_whole);
    }
    if model.is_none() {
        return Ok(());
    }
    report("model alone", &mut timings);
    if !explain_timings.is_empty() {
        report("explaining one payment", &mut explain_timings);
    }
    if !whole.is_empty() {
        report("graph and model", &mut whole);
    }
    eprintln!(
        "{alerts} alerts at the threshold ({:.3}% of payments)",
        alerts as f64 * 100.0 / timings.len() as f64
    );
    if let Some(path) = &args.scores {
        eprintln!("scores written to {}", path.display());
    }
    Ok(())
}

/// Percentiles of per-payment times given in nanoseconds, printed in µs.
fn report(what: &str, nanos: &mut [u32]) {
    if nanos.is_empty() {
        return;
    }
    nanos.sort_unstable();
    let pct = |p: f64| f64::from(nanos[((nanos.len() - 1) as f64 * p) as usize]) / 1000.0;
    let mean = nanos.iter().map(|&t| f64::from(t)).sum::<f64>() / nanos.len() as f64 / 1000.0;
    eprintln!(
        "{what}, per payment: mean {mean:.1} µs, p50 {:.1}, p99 {:.1}, p99.9 {:.1}, max {:.1}",
        pct(0.5),
        pct(0.99),
        pct(0.999),
        pct(1.0)
    );
}
