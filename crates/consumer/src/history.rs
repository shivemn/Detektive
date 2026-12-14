//! Ordered, research-only tree scoring. Recovery replays the same accepted
//! events through this state, including the suffix of the previous day.
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use detektive_replay::model::{Currency, PaymentFormat};
use detektive_score::{Forest, Model, Row, onnx};
use serde::{Deserialize, Serialize};

use crate::recovery::hash;

const WIDTH: usize = 54;
const BASE: usize = 30;
const SUFFIXES: [&str; 6] = [
    "count_1h",
    "count_24h",
    "minutes",
    "same_method",
    "same_peer",
    "log_amount_delta",
];

#[derive(Clone, Copy, Debug)]
struct Last {
    ts: i64,
    peer: u32,
    method: Option<PaymentFormat>,
    unit: Option<Currency>,
    amount: f64,
}

#[derive(Debug)]
struct Count {
    last: Last,
    hour: usize,
    day: usize,
}

#[derive(Default, Debug)]
struct Activity {
    // Each event enters once. 'hour' is the index of the oldest event
    // still inside the one-hour window. Only nonempty accounts survive.
    events: VecDeque<(i64, u32, u32)>,
    hour: usize,
    roles: [HashMap<u32, Count>; 2],
}

impl Activity {
    fn observe(&mut self, row: &Row, out: &mut [f32]) {
        while let Some(&(ts, src, dst)) = self.events.get(self.hour) {
            if ts >= row.ts.saturating_sub(3600) {
                break;
            }
            for (role, key) in self.roles.iter_mut().zip([src, dst]) {
                role.get_mut(&key).unwrap().hour -= 1;
            }
            self.hour += 1;
        }
        while let Some(&(ts, src, dst)) = self.events.front() {
            if ts >= row.ts.saturating_sub(86400) {
                break;
            }
            for (role, key) in self.roles.iter_mut().zip([src, dst]) {
                let n = role.get_mut(&key).unwrap();
                n.day -= 1;
                if n.day == 0 {
                    role.remove(&key);
                }
            }
            self.events.pop_front();
            self.hour -= 1;
        }
        let ends = [
            (
                row.src,
                Last {
                    ts: row.ts,
                    peer: row.dst,
                    method: row.format,
                    unit: row.paid_currency,
                    amount: row.amount_paid.ln_1p(),
                },
            ),
            (
                row.dst,
                Last {
                    ts: row.ts,
                    peer: row.src,
                    method: row.format,
                    unit: row.received_currency,
                    amount: row.amount_received.ln_1p(),
                },
            ),
        ];
        // Read all four combinations before inserting even a self-payment.
        let mut chunks = out.as_chunks_mut::<6>().0.iter_mut();
        for role in &self.roles {
            for (id, now) in ends {
                let x = chunks.next().unwrap();
                x.fill(f32::NAN);
                x[..2].fill(0.);
                if let Some(n) = role.get(&id) {
                    x[0] = n.hour as f32;
                    x[1] = n.day as f32;
                    x[2] = ((row.ts - n.last.ts) as f64 / 60.) as f32;
                    x[3] = u8::from(now.method.is_some() && now.method == n.last.method) as f32;
                    x[4] = u8::from(now.peer == n.last.peer) as f32;
                    if now.unit.is_some() && now.unit == n.last.unit {
                        x[5] = (now.amount - n.last.amount) as f32;
                    }
                }
            }
        }
        self.events.push_back((row.ts, row.src, row.dst));
        for (role, (id, last)) in self.roles.iter_mut().zip(ends) {
            let n = role.entry(id).or_insert(Count {
                last,
                hour: 0,
                day: 0,
            });
            n.last = last;
            n.hour += 1;
            n.day += 1;
        }
    }
}

#[derive(Deserialize)]
struct Manifest {
    version: u32,
    reference_sha256: String,
    categories: HashMap<String, HashMap<String, i64>>,
    history: Spec,
    specialist: Spec,
}

#[derive(Deserialize)]
struct Spec {
    features: Vec<String>,
    sha256: String,
    threshold: f64,
}

#[derive(Debug)]
struct Candidate {
    forest: Forest,
    threshold: f64,
}

impl Candidate {
    fn load(path: &Path, spec: Spec, names: &[String]) -> Result<Self> {
        ensure!(
            spec.features == names,
            "unexpected shadow feature order in {}",
            path.display()
        );
        ensure!(
            (0.0..=1.0).contains(&spec.threshold),
            "invalid shadow threshold"
        );
        let bytes = fs::read(path).with_context(|| path.display().to_string())?;
        ensure!(
            hash(&bytes) == spec.sha256,
            "shadow weights changed in {}",
            path.display()
        );
        let forest = onnx::decode(&bytes)?;
        ensure!(
            forest.features() <= names.len(),
            "shadow model reads outside schema"
        );
        Ok(Self {
            forest,
            threshold: spec.threshold,
        })
    }

    fn predict(&self, x: &[f32]) -> Prediction {
        let score = self.forest.score(x);
        Prediction {
            score,
            over_threshold: score >= self.threshold,
        }
    }
}

#[derive(Debug, Serialize, PartialEq, Clone)]
pub struct Prediction {
    pub score: f64,
    pub over_threshold: bool,
}

#[derive(Debug, Serialize, PartialEq, Clone)]
pub struct Comparison {
    pub bundle: String,
    pub history: Prediction,
    pub specialist: Option<Prediction>,
}

#[derive(Debug)]
pub(crate) struct Shadow {
    id: String,
    activity: Activity,
    history: Candidate,
    specialist: Candidate,
    columns: Vec<usize>,
    method: usize,
}

impl Shadow {
    pub(crate) fn load(dir: &Path, reference: &Path, model: &Model) -> Result<Self> {
        let bytes = fs::read(dir.join("shadow.json")).context("reading shadow manifest")?;
        let card: Manifest = serde_json::from_slice(&bytes)?;
        ensure!(
            card.version == 1
                && card.reference_sha256 == hash(&fs::read(reference.join("model.json"))?),
            "shadow requires its original reference card"
        );
        ensure!(
            card.categories == model.card().categories
                && card
                    .categories
                    .get("payment_format")
                    .and_then(|m| m.get("ACH"))
                    == Some(&0),
            "incompatible payment codes"
        );
        let mut names = model.feature_order().to_vec();
        ensure!(names.len() == BASE, "expected 30 reference inputs");
        let method = names
            .iter()
            .position(|n| n == "payment_format")
            .context("missing payment format")?;
        for prefix in ["src_out", "dst_out", "src_in", "dst_in"] {
            names.extend(SUFFIXES.map(|s| format!("{prefix}_{s}")));
        }
        let columns: Vec<_> = (0..WIDTH)
            .filter(|&i| {
                !matches!(names[i].as_str(), "payment_format" | "ring_one_format")
                    && !names[i].ends_with("_same_method")
            })
            .collect();
        let subset: Vec<_> = columns.iter().map(|&i| names[i].clone()).collect();
        ensure!(subset.len() == 48, "unexpected specialist width");
        Ok(Self {
            id: hash(&bytes),
            activity: Activity::default(),
            history: Candidate::load(&dir.join("history.onnx"), card.history, &names)?,
            specialist: Candidate::load(&dir.join("specialist.onnx"), card.specialist, &subset)?,
            columns,
            method,
        })
    }

    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn score(&mut self, row: &Row, base: &[f32]) -> Comparison {
        let mut x = [0.; WIDTH];
        x[..BASE].copy_from_slice(base);
        self.activity.observe(row, &mut x[BASE..]);
        let history = self.history.predict(&x);
        let specialist = (x[self.method] > 0.).then(|| {
            let subset: [f32; 48] = std::array::from_fn(|j| x[self.columns[j]]);
            self.specialist.predict(&subset)
        });
        Comparison {
            bundle: self.id.clone(),
            history,
            specialist,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payment(ts: i64, src: u32, dst: u32) -> Row {
        Row {
            ts,
            src,
            dst,
            src_bank: None,
            dst_bank: None,
            amount_paid: 3.,
            amount_received: 7.,
            paid_currency: Some(Currency::Euro),
            received_currency: Some(Currency::Euro),
            format: Some(PaymentFormat::Ach),
        }
    }

    #[test]
    fn prior_events_only_and_inclusive_boundaries() {
        let mut a = Activity::default();
        let mut x = [0.; 24];
        for (ts, hour, day) in [
            (0, 0., 0.),
            (0, 1., 1.),
            (3600, 2., 2.),
            (3601, 1., 3.),
            (86400, 0., 4.),
            (86401, 1., 3.),
            (200000, 0., 0.),
        ] {
            a.observe(&payment(ts, 1, 1), &mut x);
            for block in x.as_chunks::<6>().0 {
                assert_eq!(block[..2], [hour, day]);
                if day == 0. {
                    assert!(block[2..].iter().all(|f| f.is_nan()));
                } else {
                    assert_eq!(block[3..5], [1., 1.]);
                }
            }
        }
        a.observe(&payment(300000, 3, 4), &mut x);
        assert_eq!(a.events.len(), 1);
        assert!(
            a.roles
                .iter()
                .all(|role| role.len() == 1 && !role.contains_key(&1))
        );
    }

    #[test]
    fn opposite_direction_uses_the_prior_receiving_side() {
        let mut a = Activity::default();
        let mut x = [0.; 24];
        a.observe(&payment(0, 1, 2), &mut x);
        let mut reverse = payment(120, 2, 1);
        reverse.format = Some(PaymentFormat::Cheque);
        reverse.received_currency = None;
        a.observe(&reverse, &mut x);
        assert_eq!(x[..2], [0., 0.]);
        assert_eq!(x[6..11], [1., 1., 2., 0., 1.]);
        assert!(x[11].is_nan());
        assert_eq!(x[12..17], [1., 1., 2., 0., 1.]);
        assert!((x[17] + std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(x[18..20], [0., 0.]);
    }

    #[test]
    fn rejects_changed_weights_before_decoding() {
        let spec = Spec {
            features: vec![],
            sha256: "bad".into(),
            threshold: 0.5,
        };
        let result = Candidate::load(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("Cargo.toml")
                .as_path(),
            spec,
            &[],
        );
        assert!(result.unwrap_err().to_string().contains("weights changed"));
    }
}
