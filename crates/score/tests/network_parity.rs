//! The Rust network against PyTorch, on the fixture made by
//! scripts/make_network_fixture.py: the same payments, one at a time, must
//! get the scores PyTorch gave them reading the whole sorted file.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use detektive_graph::{Engine, EngineConfig, Payment};
use detektive_replay::load;
use detektive_score::{Live, Row};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn pytorch_scores() -> HashMap<u32, f64> {
    let text = std::fs::read_to_string(fixtures().join("network/scores.csv")).unwrap();
    text.lines()
        .skip(1)
        .map(|line| {
            let (id, score) = line.trim_end().split_once(',').unwrap();
            (id.parse().unwrap(), score.parse().unwrap())
        })
        .collect()
}

#[test]
fn every_payment_scores_as_pytorch_scored_it() {
    let mut live = Live::load(&fixtures().join("network")).unwrap();
    assert!(live.network.reads_graph());
    let expected = pytorch_scores();
    let data = load::load_csv(&fixtures().join("sample.csv")).unwrap();
    assert_eq!(data.transactions.len(), expected.len());

    let mut engine = Engine::new(EngineConfig::default());
    let threshold = live.network.threshold();
    let (mut worst, mut flips, mut alerts) = (0f64, 0, 0);
    for t in &data.transactions {
        engine.advance(t.ts);
        let payment = Payment {
            tx: t.tx_id,
            ts: t.ts,
            src: t.src,
            dst: t.dst,
            amount: detektive_replay::india::to_inr(t.amount_paid, t.paid_currency),
            format: t.format as u8,
        };
        let obs = engine.add(payment).expect("in time order nothing is late");
        let ours = live.score(&Row::from(t), Some(&obs.features));
        let theirs = expected[&t.tx_id];
        worst = worst.max((ours - theirs).abs());
        let clear = (theirs - threshold).abs() > 1e-5;
        if clear && (ours >= threshold) != (theirs >= threshold) {
            flips += 1;
        }
        alerts += usize::from(ours >= threshold);
    }
    // Both work in f32, but add up in different orders, so the last digit or
    // two can differ. Reading a different neighbour would move a score by far
    // more than this.
    eprintln!("largest difference from PyTorch: {worst:e}");
    assert!(worst < 1e-5, "largest difference from PyTorch: {worst:e}");
    assert_eq!(flips, 0);
    assert!(alerts > 0 && alerts < expected.len() / 2, "{alerts} alerts");
    assert_eq!(live.history.added(), expected.len() as u64);
}

#[test]
fn a_payment_with_no_history_scores() {
    let live = Live::load(&fixtures().join("network")).unwrap();
    let data = load::load_csv(&fixtures().join("sample.csv")).unwrap();
    let t = &data.transactions[0];
    let mut engine = Engine::new(EngineConfig::default());
    engine.advance(t.ts);
    let obs = engine
        .add(Payment {
            tx: t.tx_id,
            ts: t.ts,
            src: t.src,
            dst: t.dst,
            amount: 1.0,
            format: t.format as u8,
        })
        .unwrap();
    let (p, encoding) = live
        .network
        .score(&live.history, &Row::from(t), Some(&obs.features));
    assert!((0.0..=1.0).contains(&p));
    assert_eq!(encoding.len(), live.network.dim());
}
