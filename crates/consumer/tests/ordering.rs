//! Reproducible order sensitivity and a longer, broker-free window exercise.
use detektive_consumer::state::{GraphSettings, Outcome, State};
use detektive_score::Model;
use std::time::{Duration, Instant};

fn event(i: u32) -> Vec<u8> {
    let src = i % 97;
    let dst = (i + 1) % 97;
    format!(r#"{{"tx_id":{i},"ts":{},"src":{src},"dst":{dst},"amount":100.0,"currency":"EUR","received_amount":100.0,"received_currency":"EUR","format":"ach"}}"#,1661990400+i).into_bytes()
}

fn model() -> Model {
    Model::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../score/tests/fixtures"))
        .unwrap()
}

#[test]
fn measure_interleaving_at_fixed_partition_order() {
    let model = model();
    let compare = |skew: usize| {
        let mut state = State::default().with_model(model.clone());
        let now = Instant::now();
        state.assign(&[0, 1], now);
        let mut observations = std::collections::BTreeMap::new();
        let mut ids: Vec<u32> = (0..256).collect();
        // Each chunk drains the even partition before the odd one.
        for chunk in ids.chunks_mut(skew) {
            chunk.sort_by_key(|id| id % 2);
        }
        for id in ids {
            match state.handle(id % 2, Some(&event(id)), now) {
                Outcome::Processed {
                    observation: Some(o),
                    scored: Some(s),
                    behind_partition: 0,
                    ..
                } => {
                    observations.insert(id, (o.features, s.score, s.alert));
                }
                _ => panic!("unexpected late, duplicate or unscored input"),
            }
        }
        eprintln!(
            "chunk={skew} elapsed_us={} too_late={} out_of_order={}",
            now.elapsed().as_micros(),
            state.graph().stats().too_late,
            state.out_of_order
        );
        observations
    };
    let baseline = compare(1);
    assert_eq!(baseline, compare(2));
    for skew in [8, 32, 128] {
        let actual = compare(skew);
        let mut changed = [0u32; 3];
        for (id, (f, p, a)) in &baseline {
            let other = &actual[id];
            changed[0] += u32::from(other.0 != *f);
            changed[1] += u32::from((other.1 - p).abs() > 1e-6);
            changed[2] += u32::from(other.2 != *a);
        }
        eprintln!("chunk={skew} changed features, scores, alerts = {changed:?}");
        assert!(changed[0] > 0);
    }
}

#[test]
#[ignore = "multi-window measurement. Run with --ignored --nocapture"]
fn rolling_windows() {
    let mut state = State::new(GraphSettings {
        window: Duration::from_secs(120),
        ..Default::default()
    })
    .with_model(model())
    .with_drift(1001);
    let start = Instant::now();
    let mut samples = Vec::new();
    let mut ticks = 0;
    let total = 20000;
    for i in 0..total {
        let raw = event(i);
        let t = Instant::now();
        state.handle(0, Some(&raw), t);
        if state.drift_due() {
            std::hint::black_box(state.drift.as_ref().unwrap().drift());
            ticks += 1;
        }
        samples.push(t.elapsed().as_nanos());
        assert!(state.graph().stats().edges <= 121);
    }
    let elapsed = start.elapsed();
    samples.sort_unstable();
    assert_eq!(ticks, 20);
    assert_eq!(state.scored_total, total as u64);
    eprintln!(
        "synthetic payments={total} elapsed={elapsed:?} p50_ns={} p99_ns={} edges={} evicted={} drift_refreshes={ticks}",
        samples[samples.len() / 2],
        samples[samples.len() * 99 / 100],
        state.graph().stats().edges,
        state.graph().stats().evicted
    );
}
