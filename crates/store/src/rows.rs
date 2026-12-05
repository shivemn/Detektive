//! What goes into ClickHouse: one row per payment, one per alert, read from
//! the same JSON the stream carries.

use anyhow::{Context, Result};
use clickhouse::Row;
use detektive_replay::india::to_inr;
use detektive_replay::model::Currency;
use serde::{Deserialize, Serialize};

/// A payment, as the replayer puts it on the stream. Fields the stream may
/// carry besides these (the India view, a label in a labelled replay) are
/// ignored: labels never reach the store.
#[derive(Debug, Deserialize)]
struct EventIn {
    tx_id: u32,
    ts: i64,
    src: u32,
    dst: u32,
    src_bank: u32,
    dst_bank: u32,
    amount: f64,
    currency: String,
    received_amount: f64,
    received_currency: String,
    format: String,
}

#[derive(Debug, Clone, PartialEq, Row, Serialize, Deserialize)]
pub struct PaymentRow {
    pub tx_id: u32,
    /// Seconds since the Unix epoch (a ClickHouse DateTime).
    pub ts: u32,
    pub src: u32,
    pub dst: u32,
    pub src_bank: u32,
    pub dst_bank: u32,
    pub amount: f64,
    pub currency: String,
    pub received_amount: f64,
    pub received_currency: String,
    pub format: String,
    /// The amount paid in rupees, at the replayer's fixed illustrative rates;
    /// null for a currency it does not know.
    pub amount_inr: Option<f64>,
}

fn inr(amount: f64, currency: &str) -> Option<f64> {
    Currency::from_code(currency).map(|c| to_inr(amount, c))
}

fn seconds(ts: i64) -> Result<u32> {
    u32::try_from(ts).with_context(|| format!("timestamp {ts} is outside ClickHouse's DateTime"))
}

impl PaymentRow {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let e: EventIn = serde_json::from_slice(bytes).context("not a payment event")?;
        Ok(Self {
            tx_id: e.tx_id,
            ts: seconds(e.ts)?,
            src: e.src,
            dst: e.dst,
            src_bank: e.src_bank,
            dst_bank: e.dst_bank,
            amount_inr: inr(e.amount, &e.currency),
            amount: e.amount,
            currency: e.currency,
            received_amount: e.received_amount,
            received_currency: e.received_currency,
            format: e.format,
        })
    }
}

#[derive(Debug, Deserialize)]
struct AlertIn {
    tx_id: u32,
    score: f64,
    threshold: f64,
    payment: EventIn,
    #[serde(default)]
    explanation: Option<ExplanationIn>,
    #[serde(default)]
    network: Option<NetworkIn>,
    graph: GraphIn,
}

#[derive(Debug, Deserialize)]
struct ExplanationIn {
    reasons: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct NetworkIn {
    score: f64,
    threshold: f64,
}

#[derive(Debug, Deserialize)]
struct GraphIn {
    receiver_fan_in: u32,
    sender_fan_out: u32,
    cycles: u32,
    shortest_cycle: u32,
    scatter_gather: u32,
    #[serde(default)]
    ring: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Row, Serialize, Deserialize)]
pub struct AlertRow {
    pub tx_id: u32,
    pub ts: u32,
    pub src: u32,
    pub dst: u32,
    pub amount: f64,
    pub currency: String,
    pub amount_inr: Option<f64>,
    pub format: String,
    pub score: f64,
    pub threshold: f64,
    pub network_score: Option<f64>,
    pub network_threshold: Option<f64>,
    /// The shape the graph facts point to (see [`pattern`]).
    pub pattern: String,
    pub receiver_fan_in: u32,
    pub sender_fan_out: u32,
    pub cycles: u32,
    pub shortest_cycle: u32,
    pub scatter_gather: u32,
    /// The accounts of the shortest ring the payment closed, in order.
    pub ring: Vec<u32>,
    /// The reasons in words, as a JSON array ("[]" when there are none).
    pub reasons: String,
    /// The whole alert as it arrived, without a label (see `without_label`).
    pub alert: String,
}

/// The shape an alert's graph facts point to, using the same cut-offs as
/// the plain rules the model is compared with: a ring of 3 or more accounts,
/// a scatter-gather 3 or more wide, a receiver paid by 10 or more accounts,
/// a sender paying 10 or more. The first that applies wins.
pub fn pattern(
    shortest_cycle: u32,
    scatter_gather: u32,
    fan_in: u32,
    fan_out: u32,
) -> &'static str {
    if shortest_cycle >= 3 {
        "ring"
    } else if scatter_gather >= 3 {
        "scatter-gather"
    } else if fan_in >= 10 {
        "fan-in"
    } else if fan_out >= 10 {
        "fan-out"
    } else if shortest_cycle == 2 {
        "back-and-forth"
    } else {
        "none"
    }
}

/// The alert as it arrived, minus the payment's label if a labelled replay
/// put one there: labels never reach the store.
fn without_label(bytes: &[u8]) -> Result<String> {
    let mut v: serde_json::Value = serde_json::from_slice(bytes)?;
    if let Some(p) = v.get_mut("payment").and_then(|p| p.as_object_mut()) {
        p.remove("is_laundering");
    }
    Ok(v.to_string())
}

impl AlertRow {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let a: AlertIn = serde_json::from_slice(bytes).context("not an alert")?;
        anyhow::ensure!(
            a.tx_id == a.payment.tx_id,
            "alert {} carries payment {}",
            a.tx_id,
            a.payment.tx_id
        );
        let g = &a.graph;
        let p = a.payment;
        Ok(Self {
            tx_id: a.tx_id,
            ts: seconds(p.ts)?,
            src: p.src,
            dst: p.dst,
            amount_inr: inr(p.amount, &p.currency),
            amount: p.amount,
            currency: p.currency,
            format: p.format,
            score: a.score,
            threshold: a.threshold,
            network_score: a.network.as_ref().map(|n| n.score),
            network_threshold: a.network.as_ref().map(|n| n.threshold),
            pattern: pattern(
                g.shortest_cycle,
                g.scatter_gather,
                g.receiver_fan_in,
                g.sender_fan_out,
            )
            .to_owned(),
            receiver_fan_in: g.receiver_fan_in,
            sender_fan_out: g.sender_fan_out,
            cycles: g.cycles,
            shortest_cycle: g.shortest_cycle,
            scatter_gather: g.scatter_gather,
            ring: g.ring.clone(),
            reasons: a
                .explanation
                .map_or_else(|| "[]".to_owned(), |e| e.reasons.to_string()),
            alert: without_label(bytes)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAYMENT: &str = r#"{"tx_id":7,"ts":1662000000,"src":1,"dst":2,"src_bank":10,"dst_bank":20,
        "amount":100.0,"currency":"USD","received_amount":100.0,"received_currency":"USD",
        "format":"ACH","is_laundering":true,"src_vpa":"x@y"}"#;

    #[test]
    fn reads_a_payment_and_drops_the_label() {
        let p = PaymentRow::from_json(PAYMENT.as_bytes()).unwrap();
        assert_eq!((p.tx_id, p.ts, p.src, p.dst), (7, 1_662_000_000, 1, 2));
        assert_eq!(p.format, "ACH");
        assert!(p.amount_inr.unwrap() > 100.0, "dollars become more rupees");
        let unknown = PAYMENT.replace(r#""currency":"USD""#, r#""currency":"XXX""#);
        assert_eq!(
            PaymentRow::from_json(unknown.as_bytes())
                .unwrap()
                .amount_inr,
            None
        );
        assert!(PaymentRow::from_json(b"{}").is_err());
    }

    #[test]
    fn reads_an_alert() {
        let json = format!(
            r#"{{"tx_id":7,"score":0.97,"threshold":0.8,"payment":{PAYMENT},
            "explanation":{{"expected_log_odds":-7,"log_odds":3,"reasons":[{{"feature":"x","text":"t","log_odds":1.5}}]}},
            "network":{{"score":0.9,"threshold":0.95}},
            "graph":{{"pair_count":1,"sender_fan_out":2,"receiver_fan_in":14,"cycles":1,"shortest_cycle":4,
            "ring_repeats":0,"scatter_gather":0,"ring":[1,5,6,2]}}}}"#
        );
        let a = AlertRow::from_json(json.as_bytes()).unwrap();
        assert_eq!((a.tx_id, a.src, a.dst), (7, 1, 2));
        assert_eq!(a.pattern, "ring");
        assert_eq!(a.ring, vec![1, 5, 6, 2]);
        assert_eq!(a.network_score, Some(0.9));
        assert!(a.reasons.contains("\"text\":\"t\""));
        // the whole alert is kept, but not the label the labelled replay added
        assert!(!a.alert.contains("is_laundering"));
        assert!(a.alert.contains("\"src_vpa\":\"x@y\""));

        let bare = json
            .replace(r#""network":{"score":0.9,"threshold":0.95},"#, r#""network":null,"#)
            .replace(r#""explanation":{"expected_log_odds":-7,"log_odds":3,"reasons":[{"feature":"x","text":"t","log_odds":1.5}]},"#, r#""explanation":null,"#);
        let b = AlertRow::from_json(bare.as_bytes()).unwrap();
        assert_eq!((b.network_score, b.reasons.as_str()), (None, "[]"));
    }

    #[test]
    fn patterns_in_order() {
        assert_eq!(pattern(4, 5, 20, 20), "ring");
        assert_eq!(pattern(0, 3, 20, 0), "scatter-gather");
        assert_eq!(pattern(0, 0, 10, 0), "fan-in");
        assert_eq!(pattern(0, 0, 9, 10), "fan-out");
        assert_eq!(pattern(2, 0, 0, 0), "back-and-forth");
        assert_eq!(pattern(0, 2, 9, 9), "none");
    }
}

/// One payment's score, written by a consumer in shadow mode (or any
/// consumer given a scores topic). Kept for every payment, so a pilot can be
/// compared with an existing system at any threshold afterwards.
#[derive(Debug, Clone, PartialEq, Row, Serialize, Deserialize)]
pub struct ScoreRow {
    pub tx_id: u32,
    /// The model that scored it: its card's training time.
    pub model: String,
    pub score: f64,
    /// The graph network's score, when it ran.
    pub network: Option<f64>,
}

impl ScoreRow {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let r: Self = serde_json::from_slice(bytes).context("not a score")?;
        anyhow::ensure!(
            (0.0..=1.0).contains(&r.score),
            "score {} is not a probability",
            r.score
        );
        Ok(r)
    }
}
