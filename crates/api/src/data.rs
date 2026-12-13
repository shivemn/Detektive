//! Reading alerts and payments from ClickHouse.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Result;
use clickhouse::{Client, Row};
use detektive_replay::india::vpa;
use serde::{Deserialize, Serialize};

/// One alert, as the queue lists it.
#[derive(Debug, Clone, PartialEq, Row, Serialize, Deserialize)]
pub struct AlertSummary {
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
    pub pattern: String,
    pub receiver_fan_in: u32,
    pub sender_fan_out: u32,
    pub shortest_cycle: u32,
    pub scatter_gather: u32,
}

fn serialize_decision<S: serde::Serializer>(value: &str, s: S) -> Result<S::Ok, S::Error> {
    serde_json::from_str::<serde_json::Value>(value)
        .ok()
        .serialize(s)
}

/// One alert with everything the case view needs.
#[derive(Debug, Clone, PartialEq, Row, Serialize, Deserialize)]
pub struct AlertDetail {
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
    pub pattern: String,
    pub receiver_fan_in: u32,
    pub sender_fan_out: u32,
    pub cycles: u32,
    pub shortest_cycle: u32,
    pub scatter_gather: u32,
    pub ring: Vec<u32>,
    pub reasons: String,
    #[serde(serialize_with = "serialize_decision")]
    pub decision: String,
}

#[derive(Debug, Clone, PartialEq, Row, Serialize, Deserialize)]
pub struct Payment {
    pub tx_id: u32,
    pub ts: u32,
    pub src: u32,
    pub dst: u32,
    pub amount: f64,
    pub currency: String,
    pub received_amount: f64,
    pub received_currency: String,
    pub format: String,
    pub amount_inr: Option<f64>,
}

/// Which alerts to list.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    pub pattern: Option<String>,
    pub min_score: f64,
    /// Keep only these alerts (when `Some`)...
    pub only: Option<Vec<u32>>,
    /// ...and never these.
    pub except: Vec<u32>,
    pub limit: u64,
}

pub async fn list(ch: &Client, f: &Filter) -> Result<Vec<AlertSummary>> {
    let only = f.only.clone().unwrap_or_default();
    Ok(ch
        .query(
            "SELECT ?fields FROM alerts FINAL
             WHERE score >= ?
               AND (? = '' OR pattern = ?)
               AND (? = 0 OR has(?, tx_id))
               AND NOT has(?, tx_id)
             ORDER BY score DESC, tx_id
             LIMIT ?",
        )
        .bind(f.min_score)
        .bind(f.pattern.as_deref().unwrap_or(""))
        .bind(f.pattern.as_deref().unwrap_or(""))
        .bind(u8::from(f.only.is_some()))
        .bind(only)
        .bind(f.except.clone())
        .bind(f.limit)
        .fetch_all()
        .await?)
}

pub async fn detail(ch: &Client, tx: u32) -> Result<Option<AlertDetail>> {
    Ok(ch
        .query("SELECT ?fields FROM (SELECT *, JSONExtractRaw(alert, 'decision') AS decision FROM alerts FINAL WHERE tx_id = ?)")
        .bind(tx)
        .fetch_optional()
        .await?)
}

/// Alerts that involve any of these accounts, sender or receiver.
pub async fn alerts_touching(
    ch: &Client,
    accounts: &[u32],
    limit: u64,
) -> Result<Vec<AlertSummary>> {
    Ok(ch
        .query(
            "SELECT ?fields FROM alerts FINAL
             WHERE has(?, src) OR has(?, dst)
             ORDER BY ts DESC, tx_id DESC LIMIT ?",
        )
        .bind(accounts.to_vec())
        .bind(accounts.to_vec())
        .bind(limit)
        .fetch_all()
        .await?)
}

#[derive(Debug, Clone, PartialEq, Row, Serialize, Deserialize)]
pub struct PatternCount {
    pub pattern: String,
    pub alerts: u64,
}

#[derive(Debug, Clone, PartialEq, Row, Serialize, Deserialize)]
pub struct DayCount {
    /// Midnight UTC, as seconds since the epoch.
    pub day: u32,
    pub alerts: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Totals {
    pub payments: u64,
    pub alerts: u64,
    pub first_ts: u32,
    pub last_ts: u32,
    pub by_pattern: Vec<PatternCount>,
    pub by_day: Vec<DayCount>,
}

pub async fn totals(ch: &Client) -> Result<Totals> {
    let (payments, first_ts, last_ts) = ch
        .query("SELECT count(), toUInt32(min(ts)), toUInt32(max(ts)) FROM payments FINAL")
        .fetch_one::<(u64, u32, u32)>()
        .await?;
    let alerts = ch
        .query("SELECT count() FROM alerts FINAL")
        .fetch_one::<u64>()
        .await?;
    let by_pattern = ch
        .query("SELECT pattern, count() AS alerts FROM alerts FINAL GROUP BY pattern ORDER BY alerts DESC")
        .fetch_all()
        .await?;
    let by_day = ch
        .query(
            "SELECT toUInt32(toStartOfDay(ts)) AS day, count() AS alerts
             FROM alerts FINAL GROUP BY day ORDER BY day",
        )
        .fetch_all()
        .await?;
    Ok(Totals {
        payments,
        alerts,
        first_ts,
        last_ts,
        by_pattern,
        by_day,
    })
}

pub const LIVE_PAGE: usize = 200;

/// The tie breaker is essential for multi-row inserts with one stored_at.
pub async fn stored_since(ch: &Client, after: (i64, u32)) -> Result<Vec<(i64, AlertSummary)>> {
    #[derive(Row, Deserialize)]
    struct Stamp {
        stored_ms: i64,
        tx_id: u32,
    }
    let stamps: Vec<Stamp> = ch
        .query(
            "SELECT toUnixTimestamp64Milli(stored_at) AS stored_ms, tx_id
             FROM alerts FINAL WHERE (stored_at, tx_id) > (fromUnixTimestamp64Milli(?), toUInt32(?))
             ORDER BY stored_at, tx_id LIMIT ?",
        )
        .bind(after.0)
        .bind(after.1)
        .bind(LIVE_PAGE as u64)
        .fetch_all()
        .await?;
    if stamps.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<u32> = stamps.iter().map(|s| s.tx_id).collect();
    let rows = list(
        ch,
        &Filter {
            only: Some(ids),
            limit: LIVE_PAGE as u64,
            ..Filter::default()
        },
    )
    .await?;
    let by_id: HashMap<u32, AlertSummary> = rows.into_iter().map(|r| (r.tx_id, r)).collect();
    Ok(stamps
        .into_iter()
        .filter_map(|s| by_id.get(&s.tx_id).cloned().map(|r| (s.stored_ms, r)))
        .collect())
}

pub async fn latest_stored_ms(ch: &Client) -> Result<i64> {
    Ok(ch
        .query("SELECT toUnixTimestamp64Milli(max(stored_at)) FROM alerts")
        .fetch_one::<i64>()
        .await?)
}

/// The `(ts, tx_id)` of every payment with an end in the bound accounts
/// inside the bound window, from the account index (see the store's
/// `ACCOUNT_INDEX`). Filtering `payments` on that tuple uses its sort key.
const TOUCHING: &str = "(ts, tx_id) IN (
    SELECT ts, tx_id FROM account_payments
    WHERE account IN ? AND ts BETWEEN toDateTime(?, 'UTC') AND toDateTime(?, 'UTC'))";

/// When the account last paid or was paid, if ever.
pub async fn last_payment(ch: &Client, account: u32) -> Result<Option<u32>> {
    Ok(ch
        .query(
            "SELECT toUInt32(max(ts)) FROM account_payments WHERE account = ?
             HAVING count() > 0",
        )
        .bind(account)
        .fetch_optional::<u32>()
        .await?)
}

/// Payments with either end in `accounts`, between `from` and `to`
/// (inclusive), newest first.
pub async fn payments_touching(
    ch: &Client,
    accounts: &[u32],
    from: u32,
    to: u32,
    limit: u64,
) -> Result<Vec<Payment>> {
    Ok(ch
        .query(&format!(
            "SELECT ?fields FROM payments FINAL WHERE {TOUCHING}
             ORDER BY ts DESC, tx_id DESC LIMIT ?"
        ))
        .bind(accounts.to_vec())
        .bind(from)
        .bind(to)
        .bind(limit)
        .fetch_all()
        .await?)
}

/// Payments between accounts of `accounts` (both ends in it).
pub async fn payments_among(
    ch: &Client,
    accounts: &[u32],
    from: u32,
    to: u32,
) -> Result<Vec<Payment>> {
    Ok(ch
        .query(&format!(
            "SELECT ?fields FROM payments FINAL WHERE {TOUCHING}
               AND has(?, src) AND has(?, dst)
             ORDER BY ts, tx_id LIMIT 500"
        ))
        .bind(accounts.to_vec())
        .bind(from)
        .bind(to)
        .bind(accounts.to_vec())
        .bind(accounts.to_vec())
        .fetch_all()
        .await?)
}

#[derive(Debug, Row, Deserialize)]
struct Widest {
    end: u32,
    middles: Vec<u32>,
}

/// The widest scatter-gather the alerted payment is part of, as the graph
/// engine counts it (docs/graph-engine.md): either the payment is the
/// gathering leg (another account paid the sender and other accounts, all of
/// which paid the receiver), or the scattering leg (the sender paid the
/// receiver and other accounts, all of which paid one later account).
/// Returns the payments that make it up, inside the window.
async fn scatter_gather(ch: &Client, a: &AlertDetail, from: u32) -> Result<Vec<Payment>> {
    let widest = |sql: &str, inner: u32, outer: u32| {
        ch.query(sql)
            .bind(from)
            .bind(a.ts)
            .bind(inner)
            .bind(from)
            .bind(a.ts)
            .bind(outer)
            .bind(from)
            .bind(a.ts)
    };
    // Both legs read the account index: a row with `sent` = 1 is a payment
    // from `account` to `counterparty`, with `sent` = 0 one the other way.
    // gathering leg: X paid the sender, and X's payees paid the receiver
    let gather = widest(
        "SELECT account AS end, groupUniqArray(counterparty) AS middles FROM account_payments
         WHERE sent = 1 AND ts BETWEEN toDateTime(?, 'UTC') AND toDateTime(?, 'UTC')
           AND account IN (SELECT counterparty FROM account_payments
                           WHERE account = ? AND sent = 0
                             AND ts BETWEEN toDateTime(?, 'UTC') AND toDateTime(?, 'UTC'))
           AND counterparty IN (SELECT counterparty FROM account_payments
                                WHERE account = ? AND sent = 0
                                  AND ts BETWEEN toDateTime(?, 'UTC') AND toDateTime(?, 'UTC'))
           AND account != counterparty
         GROUP BY end ORDER BY length(middles) DESC, end LIMIT 1",
        a.src,
        a.dst,
    )
    .fetch_optional::<Widest>();
    // scattering leg: the receiver paid Y, and the sender's payees paid Y
    let scatter = widest(
        "SELECT account AS end, groupUniqArray(counterparty) AS middles FROM account_payments
         WHERE sent = 0 AND ts BETWEEN toDateTime(?, 'UTC') AND toDateTime(?, 'UTC')
           AND account IN (SELECT counterparty FROM account_payments
                           WHERE account = ? AND sent = 1
                             AND ts BETWEEN toDateTime(?, 'UTC') AND toDateTime(?, 'UTC'))
           AND counterparty IN (SELECT counterparty FROM account_payments
                                WHERE account = ? AND sent = 1
                                  AND ts BETWEEN toDateTime(?, 'UTC') AND toDateTime(?, 'UTC'))
           AND account != counterparty
         GROUP BY end ORDER BY length(middles) DESC, end LIMIT 1",
        a.dst,
        a.src,
    )
    .fetch_optional::<Widest>();
    let (gather, scatter) = tokio::try_join!(gather, scatter)?;
    let width = |w: &Option<Widest>| w.as_ref().map_or(0, |w| w.middles.len());
    let (first, last, middles) = if width(&gather) >= width(&scatter) {
        match gather {
            Some(g) => (g.end, a.dst, g.middles),
            None => return Ok(Vec::new()),
        }
    } else {
        let s = scatter.expect("wider than nothing");
        (a.src, s.end, s.middles)
    };
    Ok(ch
        .query(&format!(
            "SELECT ?fields FROM payments FINAL WHERE {TOUCHING}
               AND ((src = ? AND has(?, dst)) OR (dst = ? AND has(?, src)))
             ORDER BY ts, tx_id LIMIT 500"
        ))
        .bind(vec![first, last])
        .bind(from)
        .bind(a.ts)
        .bind(first)
        .bind(middles.clone())
        .bind(last)
        .bind(middles)
        .fetch_all()
        .await?)
}

/// What the case view draws.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Node {
    pub id: u32,
    pub vpa: String,
    /// "sender", "receiver", "ring" or "other".
    pub role: &'static str,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Edge {
    #[serde(flatten)]
    pub payment: Payment,
    /// The alerted payment itself.
    pub alert: bool,
    /// Part of the shape behind the alert: a ring hop; a payment into the
    /// receiver of a fan-in, or out of the sender of a fan-out; or a leg of
    /// the widest scatter-gather the payment is part of.
    pub pattern: bool,
}

/// How many payments around the sender and receiver the graph shows.
pub const AROUND: u64 = 40;

/// The payments around an alert, up to the alert itself, within `window`
/// seconds before it: every payment among the alert's accounts (its sender,
/// receiver and ring), and the most recent ones in and out of the sender and
/// receiver.
pub async fn graph(ch: &Client, a: &AlertDetail, window: u32) -> Result<Graph> {
    let from = a.ts.saturating_sub(window);
    let mut core: Vec<u32> = vec![a.src, a.dst];
    core.extend(a.ring.iter().copied());
    core.sort_unstable();
    core.dedup();
    let ends = [a.src, a.dst];
    let (among, around) = tokio::try_join!(
        payments_among(ch, &core, from, a.ts),
        payments_touching(ch, &ends, from, a.ts, AROUND),
    )?;
    let mut payments: BTreeMap<u32, Payment> = BTreeMap::new();
    for p in among {
        payments.insert(p.tx_id, p);
    }
    for p in around {
        payments.entry(p.tx_id).or_insert(p);
    }
    let mut paths = HashSet::new();
    if a.pattern == "scatter-gather" {
        for p in scatter_gather(ch, a, from).await? {
            paths.insert(p.tx_id);
            payments.entry(p.tx_id).or_insert(p);
        }
    }
    // nothing after the alert: same second, later id, was not seen yet
    payments.retain(|&id, p| p.ts < a.ts || id <= a.tx_id);

    let hops: HashSet<(u32, u32)> = if a.ring.len() >= 2 {
        (0..a.ring.len())
            .map(|i| (a.ring[i], a.ring[(i + 1) % a.ring.len()]))
            .collect()
    } else {
        HashSet::new()
    };
    let edges: Vec<Edge> = payments
        .into_values()
        .map(|p| {
            let alert = p.tx_id == a.tx_id;
            let own = p.src == p.dst; // an account paying itself is not part of a fan
            let pattern = alert
                || hops.contains(&(p.src, p.dst))
                || (a.pattern == "fan-in" && p.dst == a.dst && !own)
                || (a.pattern == "fan-out" && p.src == a.src && !own)
                || paths.contains(&p.tx_id);
            Edge {
                payment: p,
                alert,
                pattern,
            }
        })
        .collect();

    let ring: HashSet<u32> = a.ring.iter().copied().collect();
    let mut seen = HashSet::new();
    let mut nodes = Vec::new();
    for id in edges.iter().flat_map(|e| [e.payment.src, e.payment.dst]) {
        if seen.insert(id) {
            let role = if id == a.src {
                "sender"
            } else if id == a.dst {
                "receiver"
            } else if ring.contains(&id) {
                "ring"
            } else {
                "other"
            };
            nodes.push(Node {
                id,
                vpa: vpa(id),
                role,
            });
        }
    }
    Ok(Graph { nodes, edges })
}
