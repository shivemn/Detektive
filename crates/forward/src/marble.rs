//! Marble's public API, as far as the forwarder needs it.
//!
//! Marble (github.com/checkmarble/marble) keeps a copy of whatever objects its
//! data model describes and runs scenarios (rules) on them; decisions that
//! need a person land in its case manager. An alert goes there as an object
//! of its own type, `detektive_alerts` by default, through the ingestion API.
//! Ingestion is an upsert keyed by `object_id`, so sending an alert twice
//! leaves one object: the forwarder can retry freely.
//!
//! Optionally each alert also asks for a decision from one scenario, so that
//! it is evaluated (and can open a case) as soon as it arrives instead of on
//! the scenario's schedule. A decision is not keyed: an alert sent twice gets
//! two. See docs/marble.md.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, SecondsFormat};
use detektive_store::rows::AlertRow;
use reqwest::StatusCode;
use serde_json::{Value, json};
use tracing::warn;

/// Marble takes at most this many objects in one ingestion call.
pub const MAX_BATCH: usize = 100;

/// The fields of the `detektive_alerts` object. Marble's data model must
/// have each of them, with these types; the ones marked nullable may be null.
pub const FIELDS: &[(&str, &str, bool)] = &[
    ("object_id", "String", false),
    ("updated_at", "Timestamp", false),
    ("paid_at", "Timestamp", false),
    ("sender_account", "String", false),
    ("receiver_account", "String", false),
    ("amount", "Float", false),
    ("currency", "String", false),
    ("amount_inr", "Float", true),
    ("payment_method", "String", false),
    ("score", "Float", false),
    ("threshold", "Float", false),
    ("network_score", "Float", true),
    ("pattern", "String", false),
    ("shortest_cycle", "Int", false),
    ("scatter_gather", "Int", false),
    ("receiver_fan_in", "Int", false),
    ("sender_fan_out", "Int", false),
    ("reasons", "String", false),
];

fn rfc3339(unix: u32) -> String {
    DateTime::from_timestamp(i64::from(unix), 0)
        .unwrap_or_default()
        .to_rfc3339_opts(SecondsFormat::Secs, true)
}

/// The reasons in words, one after another: Marble shows a string as it is.
fn reasons(json: &str) -> String {
    let parsed: Vec<Value> = serde_json::from_str(json).unwrap_or_default();
    parsed
        .iter()
        .filter_map(|r| r.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("; ")
}

/// An alert as a Marble object. `updated_at` is the payment's time, not the
/// time it was sent, so a repeat carries the same object with the same time.
pub fn object(a: &AlertRow) -> Value {
    json!({
        "object_id": a.tx_id.to_string(),
        "updated_at": rfc3339(a.ts),
        "paid_at": rfc3339(a.ts),
        "sender_account": a.src.to_string(),
        "receiver_account": a.dst.to_string(),
        "amount": a.amount,
        "currency": a.currency,
        "amount_inr": a.amount_inr,
        "payment_method": a.format,
        "score": a.score,
        "threshold": a.threshold,
        "network_score": a.network_score,
        "pattern": a.pattern,
        "shortest_cycle": a.shortest_cycle,
        "scatter_gather": a.scatter_gather,
        "receiver_fan_in": a.receiver_fan_in,
        "sender_fan_out": a.sender_fan_out,
        "reasons": reasons(&a.reasons),
    })
}

#[derive(Debug, Clone)]
pub struct Marble {
    /// The API's address, up to but not including /v1
    pub url: String,
    pub api_key: String,
    /// The object type alerts are ingested as
    pub object: String,
    /// Ask this scenario for a decision on every alert
    pub scenario: Option<String>,
    /// Waits between attempts when Marble is down or busy: doubling from the
    /// first to the second, then staying there
    pub backoff: (Duration, Duration),
    /// Give up after this many failed attempts at one call. `None` keeps
    /// trying: alerts wait in the topic until Marble is back.
    pub attempts: Option<u32>,
}

pub struct Client {
    http: reqwest::Client,
    cfg: Marble,
}

impl Client {
    pub fn new(cfg: Marble) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .context("building the HTTP client")?;
        Ok(Self { http, cfg })
    }

    pub async fn ingest(&self, objects: &[Value]) -> Result<()> {
        for chunk in objects.chunks(MAX_BATCH) {
            let path = format!("/v1/ingest/{}/batch", self.cfg.object);
            self.post(&path, &Value::from(chunk.to_vec())).await?;
        }
        Ok(())
    }

    pub async fn decide(&self, object: &Value) -> Result<bool> {
        let Some(scenario) = &self.cfg.scenario else {
            return Ok(false);
        };
        let body = json!({ "scenario_id": scenario, "trigger_object": object });
        self.post("/v1/decisions", &body).await?;
        Ok(true)
    }

    /// POST, retrying what may pass on a second try (no answer, 429, 5xx).
    /// Anything else Marble refuses stops the forwarder: it will refuse the
    /// next alert for the same reason.
    async fn post(&self, path: &str, body: &Value) -> Result<()> {
        let url = format!("{}{path}", self.cfg.url.trim_end_matches('/'));
        let (first, most) = self.cfg.backoff;
        let mut wait = first;
        let mut failed = 0;
        loop {
            let sent = self
                .http
                .post(&url)
                .header("X-API-Key", &self.cfg.api_key)
                .json(body)
                .send()
                .await;
            let why = match sent {
                Ok(r) if r.status().is_success() => return Ok(()),
                Ok(r)
                    if r.status() == StatusCode::TOO_MANY_REQUESTS
                        || r.status().is_server_error() =>
                {
                    format!("{}", r.status())
                }
                Ok(r) => {
                    let status = r.status();
                    let text = r.text().await.unwrap_or_default();
                    bail!(
                        "Marble refused {path} with {status}: {text}\n\
                         check the API key, and that the data model's {} table has the fields in docs/marble.md",
                        self.cfg.object
                    );
                }
                Err(e) => e.to_string(),
            };
            failed += 1;
            if self.cfg.attempts.is_some_and(|n| failed >= n) {
                bail!("giving up on {path} after {failed} attempts: {why}");
            }
            warn!(path, attempt = failed, error = %why, wait_ms = wait.as_millis() as u64, "Marble did not take it, retrying");
            tokio::time::sleep(wait).await;
            wait = (wait * 2).min(most);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alert() -> AlertRow {
        AlertRow {
            tx_id: 42,
            ts: 1_662_000_000,
            src: 7,
            dst: 9,
            amount: 1200.5,
            currency: "USD".into(),
            amount_inr: Some(96_040.0),
            format: "ACH".into(),
            score: 0.93,
            threshold: 0.16,
            network_score: None,
            network_threshold: None,
            pattern: "ring".into(),
            receiver_fan_in: 3,
            sender_fan_out: 1,
            cycles: 1,
            shortest_cycle: 4,
            scatter_gather: 0,
            ring: vec![7, 3, 5, 9],
            reasons: r#"[{"feature":"cycles","text":"closes a ring of 4","log_odds":2.1},{"feature":"x","text":"first payment to this payee","log_odds":0.4}]"#.into(),
            alert: String::new(),
        }
    }

    #[test]
    fn an_alert_becomes_an_object_with_every_field() {
        let o = object(&alert());
        assert_eq!(o["object_id"], "42");
        assert_eq!(o["updated_at"], "2022-09-01T02:40:00Z");
        assert_eq!(o["network_score"], Value::Null);
        assert_eq!(
            o["reasons"],
            "closes a ring of 4; first payment to this payee"
        );
        let keys: Vec<&str> = o.as_object().unwrap().keys().map(String::as_str).collect();
        let mut fields: Vec<&str> = FIELDS.iter().map(|f| f.0).collect();
        fields.sort_unstable();
        assert_eq!(keys, fields, "the object and the documented fields agree");
        for (name, kind, nullable) in FIELDS {
            let v = &o[*name];
            let ok = match *kind {
                "String" | "Timestamp" => v.is_string(),
                "Float" => v.is_f64(),
                "Int" => v.is_u64(),
                _ => false,
            };
            assert!(
                ok || (*nullable && v.is_null()),
                "{name} is not a {kind}: {v}"
            );
        }
    }

    #[test]
    fn reasons_that_cannot_be_read_become_empty() {
        assert_eq!(reasons("[]"), "");
        assert_eq!(reasons("not json"), "");
    }
}
