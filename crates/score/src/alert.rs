//! The alert format: one JSON object per alert, the same whether it came from
//! the consumer on the stream or from `detektive-score --alerts` over a file.
//! `detektive-store` reads it into ClickHouse and the console shows it.
//!
//! ```json
//! {"tx_id": 1234, "score": 0.97, "threshold": 0.83,
//!  "payment": {...the payment event as the replayer sends it...},
//!  "explanation": {"expected_log_odds": .., "log_odds": .., "reasons": [..]},
//!  "network": {"score": 0.91, "threshold": 0.95},
//!  "graph": {"pair_count": 1, "sender_fan_out": 3, "receiver_fan_in": 14,
//!            "cycles": 2, "shortest_cycle": 4, "ring_repeats": 0,
//!            "scatter_gather": 0, "ring": [11, 52, 7, 90]}}
//! ```
//!
//! `explanation` is null when the model cannot explain, `network` when no
//! network runs. `ring` lists the accounts of the shortest ring the payment
//! closed, starting with the one that paid first; it is empty when there is
//! none.

use detektive_graph::Observation;
use serde_json::{Value, json};

use crate::model::Explanation;

/// How many reasons an alert carries.
pub const REASONS: usize = 5;

/// Everything an alert carries besides the graph facts.
pub struct Verdict<'a> {
    pub score: f64,
    pub threshold: f64,
    pub explanation: Option<&'a Explanation>,
    /// The graph network's score and threshold, when it runs (in shadow).
    pub network: Option<(f64, f64)>,
}

pub fn alert_json(payment: Value, o: &Observation, v: &Verdict<'_>) -> Value {
    let f = &o.features;
    json!({
        "tx_id": o.tx,
        "score": v.score,
        "threshold": v.threshold,
        "payment": payment,
        "explanation": v.explanation,
        // the graph network's view, in shadow: reported, never the reason for the alert
        "network": v.network.map(|(score, threshold)| json!({
            "score": score,
            "threshold": threshold,
        })),
        "graph": {
            "pair_count": f.pair_count,
            "sender_fan_out": f.src_fan_out,
            "receiver_fan_in": f.dst_fan_in,
            "cycles": f.cycles,
            "shortest_cycle": f.shortest_cycle,
            "ring_repeats": f.ring_repeats,
            "scatter_gather": f.scatter_gather,
            "ring": o.cycles.example.iter().map(|h| h.src).collect::<Vec<_>>(),
        },
    })
}
