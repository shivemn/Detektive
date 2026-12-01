//! The Rust drift monitor against Python's numbers, on the scorer's test
//! sample (scripts/make_drift_fixture.py): the same payments, one at a time,
//! must give the PSI and KS Python computed over the whole sample.

use std::path::{Path, PathBuf};

use detektive_graph::{Engine, EngineConfig, Payment};
use detektive_replay::load;
use detektive_score::drift::{Monitor, Reference};
use detektive_score::{Model, Row};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[test]
fn drift_matches_python() {
    let model = Model::load(&fixtures()).unwrap();
    let reference = Reference::load(&fixtures())
        .unwrap()
        .expect("fixture has drift.json");
    reference.check_features(model.feature_order()).unwrap();
    let mut monitor = Monitor::new(reference, 10_000);

    let data = load::load_csv(&fixtures().join("sample.csv")).unwrap();
    let mut engine = Engine::new(EngineConfig::default());
    for t in &data.transactions {
        engine.advance(t.ts);
        let obs = engine
            .add(Payment {
                tx: t.tx_id,
                ts: t.ts,
                src: t.src,
                dst: t.dst,
                amount: detektive_replay::india::to_inr(t.amount_paid, t.paid_currency),
                format: t.format as u8,
            })
            .expect("in time order nothing is late");
        let row = Row::from(t);
        let x = model.features(&row, &obs.features);
        monitor.observe(model.inputs(&x), model.score(&row, &obs.features));
    }
    let got = monitor.drift();

    let want: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("drift_expected.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(got.payments as u64, want["payments"].as_u64().unwrap());
    // the features are the same f32 values in both, so the same bins
    for (name, psi, _) in &got.features {
        let w = want["features"][name.as_str()].as_f64().unwrap();
        assert!((psi - w).abs() < 1e-9, "{name}: Rust {psi}, Python {w}");
    }
    // scores are binned at six decimals, so 1e-7 apart they share their bins
    assert!((got.score_ks - want["score_ks"].as_f64().unwrap()).abs() < 1e-9);
    assert!((got.score_psi - want["score_psi"].as_f64().unwrap()).abs() < 1e-9);
}

#[test]
fn a_reference_for_other_features_is_refused() {
    let reference = Reference::load(&fixtures()).unwrap().unwrap();
    assert!(reference.check_features(&["x".to_owned()]).is_err());
    assert!(
        Reference::load(Path::new("/no/such/dir"))
            .unwrap()
            .is_none()
    );
}
