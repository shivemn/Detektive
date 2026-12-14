//! Replay into a little-endian feature matrix. The final manifest is the completion marker.
use anyhow::{Result, ensure};
use clap::Parser;
use detektive_replay::{load::from_reader, model::PaymentFormat};
use detektive_score::signals::{BEHAVIOUR, Signals, TEMPORAL};
use std::{
    fs::{File, create_dir},
    io::{BufWriter, Write},
    path::PathBuf,
};

#[derive(Parser)]
struct Args {
    input: PathBuf,
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let rows = from_reader(std::io::BufReader::with_capacity(
        1 << 22,
        File::open(&args.input)?,
    ))?
    .transactions;
    ensure!(!rows.is_empty(), "empty input");
    create_dir(&args.output)?;
    let mut output =
        BufWriter::with_capacity(1 << 22, File::create(args.output.join("events.bin"))?);
    let mut signals = Signals::default();
    let mut peak = 0;
    for tx in &rows {
        let (base, graph) = signals.observe(tx)?;
        peak = peak.max(signals.retained());
        output.write_all(&tx.ts.to_le_bytes())?;
        for value in [tx.tx_id, tx.src, tx.dst] {
            output.write_all(&value.to_le_bytes())?;
        }
        output.write_all(&[
            u8::from(tx.is_laundering),
            u8::from(tx.format == PaymentFormat::Ach),
        ])?;
        for v in base.into_iter().chain(graph) {
            output.write_all(&v.to_le_bytes())?;
        }
    }
    output.flush()?;
    let meta = serde_json::json!({"version":1,"rows":rows.len(),"peak_window_rows":peak,"behaviour":BEHAVIOUR,"temporal":TEMPORAL});
    serde_json::to_writer(File::create(args.output.join("features.json"))?, &meta)?;
    eprintln!("{} rows, peak {} retained", rows.len(), peak);
    Ok(())
}
