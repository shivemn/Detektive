//! Drift: the live stream against the validation period, over a rolling
//! window of payments.
//!
//! `drift.json` (written by `detektive_ml.models.export` or
//! `detektive_ml.models.drift reference`) holds, for each of the model's
//! features and for its score, decile bin edges and the share of validation
//! payments in each bin, plus the score's cumulative distribution at its
//! percentiles. The monitor keeps the bin of every feature for the last
//! `window` payments and, from those counts, gives:
//!
//! - **PSI** per feature and for the score,
//!   `sum((live - ref) * ln(live / ref))`, shares floored at 1e-4;
//! - **KS** for the score: the largest gap between the two cumulative
//!   distributions at the percentile edges.
//!
//! The arithmetic is the same as Python's (`drift.py`), bin for bin, which
//! `tests/drift_parity.rs` checks. Bins are right-closed: a value equal to an
//! edge belongs to the bin that edge closes.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

pub const FORMAT: &str = "detektive-drift/1";
const FLOOR: f64 = 1e-4;

#[derive(Debug, Clone, Deserialize)]
pub struct Binned {
    pub name: String,
    pub edges: Vec<f64>,
    pub reference: Vec<f64>,
    /// Follows the clock (hour, weekday): a window shorter than a week always
    /// differs from the reference here, so it never counts as drift.
    #[serde(default)]
    pub seasonal: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScoreReference {
    pub edges: Vec<f64>,
    pub reference: Vec<f64>,
    pub cdf_edges: Vec<f64>,
    pub cdf: Vec<f64>,
}

/// `drift.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Reference {
    pub format: String,
    pub period: String,
    pub payments: u64,
    pub features: Vec<Binned>,
    pub score: ScoreReference,
}

impl Reference {
    /// `dir/drift.json`, or `None` when the model has no reference.
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join("drift.json");
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let r: Self =
            serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            r.format == FORMAT,
            "drift reference format {:?}, expected {FORMAT}",
            r.format
        );
        for f in &r.features {
            ensure!(
                f.reference.len() == f.edges.len() + 1,
                "feature {}: bins and edges disagree",
                f.name
            );
        }
        let s = &r.score;
        ensure!(
            s.reference.len() == s.edges.len() + 1,
            "score: bins and edges disagree"
        );
        ensure!(
            s.cdf.len() == s.cdf_edges.len(),
            "score: cdf and its edges disagree"
        );
        ensure!(s.cdf_edges.len() < 255, "too many score percentiles");
        Ok(Some(r))
    }

    /// Check the features are the model's, in its order.
    pub fn check_features(&self, names: &[String]) -> Result<()> {
        let ours: Vec<&str> = self.features.iter().map(|f| f.name.as_str()).collect();
        ensure!(
            ours.iter().copied().eq(names.iter().map(String::as_str)),
            "drift.json describes features {ours:?}, but the model reads {names:?}"
        );
        Ok(())
    }
}

/// A score at six decimals, halves to even, as Python's `np.rint` rounds.
/// Tree models give many payments exactly the same score, so an edge is
/// often shared by a crowd; the Rust and Python scores agree to about 1e-7,
/// and without rounding the crowd could land on either side of the edge.
pub fn rounded(score: f64) -> f64 {
    (score * 1e6).round_ties_even() / 1e6
}

/// The bin of `x`: how many edges are strictly below it.
pub fn bin(edges: &[f64], x: f64) -> usize {
    edges.partition_point(|&e| e < x)
}

pub fn psi(reference: &[f64], live: &[f64]) -> f64 {
    reference
        .iter()
        .zip(live)
        .map(|(&r, &l)| {
            let (r, l) = (r.max(FLOOR), l.max(FLOOR));
            (l - r) * (l / r).ln()
        })
        .sum()
}

/// What the monitor says about its window.
#[derive(Debug, Clone, PartialEq)]
pub struct Drift {
    /// Payments in the window.
    pub payments: usize,
    /// PSI per feature, in the model's feature order, and whether the
    /// feature is seasonal.
    pub features: Vec<(String, f64, bool)>,
    pub score_psi: f64,
    pub score_ks: f64,
}

impl Drift {
    /// The feature that moved most, and its PSI, leaving out seasonal ones.
    pub fn worst(&self) -> Option<(&str, f64)> {
        self.features
            .iter()
            .filter(|f| !f.2)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, p, _)| (n.as_str(), *p))
    }
}

/// Bin counts over the last `window` payments.
pub struct Monitor {
    r: Reference,
    window: usize,
    /// Per payment: each feature's bin, the score's bin, its percentile bin.
    slots: Vec<u8>,
    width: usize,
    next: usize,
    filled: usize,
    counts: Vec<Vec<u32>>,
}

impl std::fmt::Debug for Monitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Monitor")
            .field("period", &self.r.period)
            .field("window", &self.window)
            .field("filled", &self.filled)
            .finish()
    }
}

impl Monitor {
    pub fn new(r: Reference, window: usize) -> Self {
        assert!(window > 0, "a window of no payments");
        let mut counts: Vec<Vec<u32>> = r
            .features
            .iter()
            .map(|f| vec![0; f.reference.len()])
            .collect();
        counts.push(vec![0; r.score.reference.len()]);
        counts.push(vec![0; r.score.cdf_edges.len() + 1]);
        let width = counts.len();
        Self {
            r,
            window,
            slots: vec![0; window * width],
            width,
            next: 0,
            filled: 0,
            counts,
        }
    }

    pub fn reference(&self) -> &Reference {
        &self.r
    }

    pub fn window(&self) -> usize {
        self.window
    }

    /// Payments in the window so far (up to `window`).
    pub fn filled(&self) -> usize {
        self.filled
    }

    /// Add one payment: the model's inputs, in its feature order, and its score.
    pub fn observe(&mut self, inputs: &[f32], score: f64) {
        let at = self.next * self.width;
        if self.filled == self.window {
            for k in 0..self.width {
                self.counts[k][self.slots[at + k] as usize] -= 1;
            }
        } else {
            self.filled += 1;
        }
        let n = self.r.features.len();
        for k in 0..n {
            let edges = &self.r.features[k].edges;
            let x = inputs.get(k).copied().unwrap_or(f32::NAN);
            // a missing value takes the last bin, as in Python
            let b = if x.is_nan() {
                edges.len()
            } else {
                bin(edges, f64::from(x))
            };
            self.put(at, k, b);
        }
        let score = rounded(score);
        let b = bin(&self.r.score.edges, score);
        let c = bin(&self.r.score.cdf_edges, score);
        self.put(at, n, b);
        self.put(at, n + 1, c);
        self.next = (self.next + 1) % self.window;
    }

    fn put(&mut self, at: usize, k: usize, b: usize) {
        self.slots[at + k] = b as u8;
        self.counts[k][b] += 1;
    }

    pub fn drift(&self) -> Drift {
        let n = self.filled.max(1) as f64;
        let shares = |c: &[u32]| c.iter().map(|&x| f64::from(x) / n).collect::<Vec<_>>();
        let k = self.r.features.len();
        let features = self
            .r
            .features
            .iter()
            .zip(&self.counts)
            .map(|(f, c)| (f.name.clone(), psi(&f.reference, &shares(c)), f.seasonal))
            .collect();
        let s = &self.r.score;
        let score_psi = psi(&s.reference, &shares(&self.counts[k]));
        let mut below = 0.0;
        let mut score_ks: f64 = 0.0;
        for (i, &r) in s.cdf.iter().enumerate() {
            below += f64::from(self.counts[k + 1][i]) / n;
            score_ks = score_ks.max((below - r).abs());
        }
        Drift {
            payments: self.filled,
            features,
            score_psi,
            score_ks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference() -> Reference {
        Reference {
            format: FORMAT.into(),
            period: "validation".into(),
            payments: 4,
            features: vec![
                Binned {
                    name: "x".into(),
                    edges: vec![1.0, 2.0],
                    reference: vec![0.25, 0.5, 0.25],
                    seasonal: false,
                },
                Binned {
                    name: "hour".into(),
                    edges: vec![12.0],
                    reference: vec![0.5, 0.5],
                    seasonal: true,
                },
            ],
            score: ScoreReference {
                edges: vec![0.5],
                reference: vec![0.5, 0.5],
                cdf_edges: vec![0.25, 0.5, 0.75],
                cdf: vec![0.25, 0.5, 0.75],
            },
        }
    }

    #[test]
    fn bins_are_right_closed() {
        let e = [1.0, 2.0];
        assert_eq!(bin(&e, 0.5), 0);
        assert_eq!(bin(&e, 1.0), 0);
        assert_eq!(bin(&e, 1.5), 1);
        assert_eq!(bin(&e, 2.0), 1);
        assert_eq!(bin(&e, 9.0), 2);
        assert_eq!(bin(&[], 9.0), 0);
    }

    #[test]
    fn psi_matches_the_formula() {
        let r = [0.25, 0.25, 0.5];
        assert_eq!(psi(&r, &r), 0.0);
        let l = [0.5, 0.25, 0.25];
        let want = 0.25 * 2f64.ln() - 0.25 * 0.5f64.ln();
        assert!((psi(&r, &l) - want).abs() < 1e-12);
        assert!(psi(&r, &[0.0, 0.5, 0.5]).is_finite());
    }

    #[test]
    fn matching_data_has_no_drift_and_the_window_rolls() {
        let mut m = Monitor::new(reference(), 4);
        for (x, h, s) in [
            (0.5, 3.0, 0.1),
            (1.5, 20.0, 0.4),
            (1.8, 13.0, 0.6),
            (3.0, 2.0, 0.9),
        ] {
            m.observe(&[x, h], s);
        }
        let d = m.drift();
        assert_eq!(d.payments, 4);
        assert!(d.features[0].1.abs() < 1e-12);
        assert!(d.score_psi.abs() < 1e-12);
        assert!(d.score_ks.abs() < 1e-12);
        // four more, all high: the old ones roll out and everything moves
        for _ in 0..4 {
            m.observe(&[5.0, 23.0], 0.99);
        }
        let d = m.drift();
        assert_eq!(d.payments, 4);
        assert!(d.features[0].1 > 1.0);
        assert!(d.features[1].1 > 1.0, "the hour moved too");
        assert!(d.score_psi > 1.0);
        assert!((d.score_ks - 0.75).abs() < 1e-12);
        assert_eq!(d.worst().unwrap().0, "x", "but the hour never counts");
        let only_hour = Drift {
            payments: 1,
            features: vec![("hour".into(), 9.0, true)],
            score_psi: 0.0,
            score_ks: 0.0,
        };
        assert!(only_hour.worst().is_none());
    }
}
