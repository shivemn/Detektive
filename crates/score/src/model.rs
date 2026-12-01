//! A trained model as the stream runs it: the trees from `model.onnx` plus
//! `model.json`, which says what the trees expect and where to alert.
//!
//! The model reads its features by name. `model.json` lists the features it
//! was trained on, in its own order, and the scorer hands it exactly those.
//! So a model trained before a feature was added still loads and scores the
//! same, and so does one trained with some features left out. Loading is
//! still strict where it matters: a model that needs a feature this build
//! does not compute is refused at start-up rather than scoring every payment
//! wrongly.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use detektive_graph::Features;
use detektive_replay::model::{Currency, PaymentFormat};
use serde::Deserialize;

use crate::drift;
use crate::forest::Forest;
use crate::onnx;
use crate::reasons;
use crate::row::{self, Codes, Row};
use crate::shap::Shap;

/// Every feature this build computes: row features, then graph features.
/// A model reads some or all of them.
pub const WIDTH: usize = row::NAMES.len() + Features::NAMES.len();

/// The parts of `model.json` the scorer uses.
#[derive(Debug, Clone, Deserialize)]
pub struct Card {
    pub features: Vec<String>,
    pub categories: HashMap<String, HashMap<String, i64>>,
    pub threshold: f64,
    #[serde(default)]
    pub trees: Option<u64>,
    #[serde(default)]
    pub created_utc: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Model {
    forest: Forest,
    codes: Codes,
    card: Card,
    /// For each of the model's features, in its order, where that feature
    /// sits among the ones this build computes.
    positions: Vec<usize>,
    /// Present when the export wrote `cover.json` next to the model.
    shap: Option<Shap>,
    /// Present when the export wrote `drift.json` next to the model.
    drift: Option<drift::Reference>,
}

/// One reason behind a score: a feature, what it was for this payment, and how
/// far it moved the score.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Reason {
    pub feature: &'static str,
    /// The feature's value for this payment, in words.
    pub text: String,
    /// Its share of the raw score, in log-odds: positive pushed towards an
    /// alert, negative away from one.
    pub log_odds: f64,
}

/// Why a payment scored what it did.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Explanation {
    /// Log-odds before anything about the payment is known.
    pub expected_log_odds: f64,
    /// Log-odds of this payment: the expected value plus every feature's share.
    pub log_odds: f64,
    /// The features that moved the score most, largest first.
    pub reasons: Vec<Reason>,
}

/// Every feature name, row features first, as the model reads them.
pub fn feature_names() -> impl Iterator<Item = &'static str> {
    row::NAMES.iter().chain(Features::NAMES.iter()).copied()
}

impl Model {
    /// Load `model.onnx` and `model.json` from a directory, and `cover.json`
    /// if it is there (without it, scores cannot be explained).
    pub fn load(dir: &Path) -> Result<Self> {
        let trees = onnx::read(&dir.join("model.onnx"))?;
        let path = dir.join("model.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let card: Card =
            serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
        let mut model = Self::new(trees.forest()?, card)?;
        let path = dir.join("cover.json");
        if path.exists() {
            #[derive(Deserialize)]
            struct Cover {
                cover: Vec<f64>,
            }
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            let cover: Cover = serde_json::from_str(&text)
                .with_context(|| format!("reading {}", path.display()))?;
            let width = model.positions.len();
            let shap = Shap::new(&trees.nodes, &trees.roots, &cover.cover, width, trees.base)
                .with_context(|| format!("matching {} to the trees", path.display()))?;
            model.shap = Some(shap);
        }
        if let Some(r) = drift::Reference::load(dir)? {
            r.check_features(&model.card.features)?;
            model.drift = Some(r);
        }
        Ok(model)
    }

    pub fn new(forest: Forest, card: Card) -> Result<Self> {
        let computed: Vec<&str> = feature_names().collect();
        let positions = card
            .features
            .iter()
            .map(|f| {
                computed.iter().position(|c| c == f).ok_or_else(|| {
                    anyhow!("the model needs feature {f:?}, which this build does not compute")
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        let mut unique = positions.clone();
        unique.sort_unstable();
        unique.dedup();
        ensure!(
            unique.len() == positions.len(),
            "model.json lists a feature twice"
        );
        ensure!(
            forest.features() <= positions.len(),
            "the trees read feature {}, but the model has only {}",
            forest.features(),
            positions.len()
        );
        ensure!(
            (0.0..=1.0).contains(&card.threshold),
            "threshold {} is not a probability",
            card.threshold
        );
        if let Some(trees) = card.trees {
            ensure!(
                trees as usize == forest.trees(),
                "model.json says {trees} trees, model.onnx has {}",
                forest.trees()
            );
        }
        // codes are needed only for the categorical features the model uses
        let empty = HashMap::new();
        let table = |column: &str| -> Result<&HashMap<String, i64>> {
            match card.categories.get(column) {
                Some(t) => Ok(t),
                None if !card.features.iter().any(|f| f == column) => Ok(&empty),
                None => Err(anyhow!("model.json has no codes for {column}")),
            }
        };
        let code = |m: &HashMap<String, i64>, name: &str| m.get(name).map_or(-1.0, |&c| c as f32);
        let formats = table("payment_format")?;
        let paid = table("payment_currency")?;
        let received = table("receiving_currency")?;
        let codes = Codes {
            format: PaymentFormat::ALL.map(|f| code(formats, f.name())),
            paid_currency: Currency::ALL.map(|c| code(paid, c.name())),
            received_currency: Currency::ALL.map(|c| code(received, c.name())),
        };
        Ok(Self {
            forest,
            codes,
            card,
            positions,
            shap: None,
            drift: None,
        })
    }

    /// What the validation period looked like, to watch for drift, when the
    /// export wrote `drift.json`.
    pub fn drift_reference(&self) -> Option<&drift::Reference> {
        self.drift.as_ref()
    }

    /// Whether this model can explain its scores.
    pub fn explains(&self) -> bool {
        self.shap.is_some()
    }

    /// The model's features, by name, in the order it reads them.
    pub fn feature_order(&self) -> &[String] {
        &self.card.features
    }

    /// Each feature's share of the raw score, in the model's feature order
    /// (`feature_order`), or `None` without `cover.json`.
    pub fn contributions(&self, row: &Row, graph: &Features) -> Option<Vec<f64>> {
        let shap = self.shap.as_ref()?;
        Some(shap.contributions(self.inputs(&self.features(row, graph))))
    }

    /// Log-odds before anything about a payment is known, or `None` without
    /// `cover.json`.
    pub fn expected_log_odds(&self) -> Option<f64> {
        self.shap.as_ref().map(Shap::expected)
    }

    /// The `n` features that moved this payment's score most, in words.
    /// `window` describes the graph window, e.g. "4 days".
    pub fn explain(
        &self,
        row: &Row,
        graph: &Features,
        n: usize,
        window: &str,
    ) -> Option<Explanation> {
        let shap = self.shap.as_ref()?;
        let phi = shap.contributions(self.inputs(&self.features(row, graph)));
        let expected = shap.expected();
        let log_odds = expected + phi.iter().sum::<f64>();
        let names: Vec<&'static str> = feature_names().collect();
        let mut order: Vec<usize> = (0..phi.len()).collect();
        order.sort_by(|&a, &b| phi[b].abs().total_cmp(&phi[a].abs()));
        let reasons = order
            .into_iter()
            .take(n)
            .map(|i| {
                let at = self.positions[i];
                Reason {
                    feature: names[at],
                    text: reasons::describe(at, row, graph, window),
                    log_odds: phi[i],
                }
            })
            .collect();
        Some(Explanation {
            expected_log_odds: expected,
            log_odds,
            reasons,
        })
    }

    /// The feature vector the trees see for this payment: the model's
    /// features in its own order, in the first `feature_order().len()`
    /// places.
    pub fn features(&self, row: &Row, graph: &Features) -> [f32; WIDTH] {
        let mut all = [0f32; WIDTH];
        row::features(row, &self.codes, &mut all);
        for (slot, v) in all[row::NAMES.len()..].iter_mut().zip(graph.values()) {
            *slot = v as f32;
        }
        let mut x = [0f32; WIDTH];
        for (slot, &at) in x.iter_mut().zip(&self.positions) {
            *slot = all[at];
        }
        x
    }

    /// The model's inputs out of `features`: the first `width()` values.
    pub fn inputs<'a>(&self, x: &'a [f32; WIDTH]) -> &'a [f32] {
        &x[..self.positions.len()]
    }

    /// The score from features already computed (`features`), so a caller
    /// that needs both computes them once.
    pub fn score_features(&self, x: &[f32; WIDTH]) -> f64 {
        self.forest.score(self.inputs(x))
    }

    /// Probability that the payment is laundering, as the model sees it.
    pub fn score(&self, row: &Row, graph: &Features) -> f64 {
        self.forest.score(self.inputs(&self.features(row, graph)))
    }

    /// The alert threshold chosen on validation when the model was trained.
    pub fn threshold(&self) -> f64 {
        self.card.threshold
    }

    pub fn forest(&self) -> &Forest {
        &self.forest
    }

    pub fn card(&self) -> &Card {
        &self.card
    }
}
