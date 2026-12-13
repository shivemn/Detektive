//! The API behind the analyst console. It reads alerts and payments from
//! ClickHouse (written there by `detektive-store`) and keeps cases and
//! verdicts in Postgres.
//!
//! | Route | What |
//! | --- | --- |
//! | `GET /api/overview` | totals, alerts by pattern and by day, cases by status |
//! | `GET /api/alerts` | the queue: `status` (open, decided, all), `pattern`, `min_score`, `limit` |
//! | `GET /api/alerts/{id}` | one alert: score, reasons, graph facts, case, verdict history |
//! | `GET /api/alerts/{id}/graph` | the payments around it, for drawing |
//! | `POST /api/alerts/{id}/verdict` | `{"verdict": "genuine" \| "false_alarm" \| "needs_more", "analyst", "note"}` |
//! | `POST /api/alerts/{id}/assign` | `{"analyst"}` |
//! | `GET /api/accounts/{id}` | an account's payments in the window, and its alerts |
//! | `GET /api/live` | server-sent events: each new alert as it is stored |
//! | `GET /metrics` | Prometheus metrics: request times by route, live feed connections |
//!
//! There is no sign-in: the analyst's name is whatever the console sends.
//! This is for running locally, like the Grafana in the same stack; anything
//! shared needs authentication in front of it first. The one exception is the
//! public demo, which runs with `--read-only`: verdicts and assignments are
//! refused with 403, and the console keeps decisions in the visitor's browser.

pub mod cases;
pub mod data;
pub mod metrics;

use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clickhouse::Client;
use deadpool_postgres::Pool;
use serde::{Deserialize, Serialize};
use tokio_stream::Stream;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::services::{ServeDir, ServeFile};
use tracing::warn;

use crate::cases::{Case, Verdict, VerdictEntry};
use crate::data::{AlertDetail, AlertSummary, Filter, Graph, Payment, Totals};
use crate::metrics::Metrics;

#[derive(Clone)]
pub struct AppState {
    pub ch: Client,
    pub pg: Pool,
    /// The graph window, in seconds: how far back the case view looks.
    pub window: u32,
    pub metrics: Arc<Metrics>,
    /// A public demo: verdicts and assignments are refused, so nobody can
    /// write to the shared database. The console keeps decisions in the
    /// visitor's browser instead.
    pub read_only: bool,
}

pub fn router(state: AppState, console: Option<PathBuf>) -> Router {
    let metrics = state.metrics.clone();
    let api = Router::new()
        .route("/api/health", get(|| async { "ok" }))
        .route("/api/overview", get(overview))
        .route("/api/alerts", get(alerts))
        .route("/api/alerts/{id}", get(alert))
        .route("/api/alerts/{id}/graph", get(graph))
        .route("/api/alerts/{id}/verdict", post(verdict))
        .route("/api/alerts/{id}/assign", post(assign))
        .route("/api/accounts/{id}", get(account))
        .route("/api/live", get(live))
        .with_state(state)
        .route_layer(axum::middleware::from_fn_with_state(
            metrics.clone(),
            metrics::track,
        ))
        .route("/metrics", get(metrics::serve).with_state(metrics));
    match console {
        // the console is a single-page app: unknown paths get its index
        Some(dir) => api.fallback_service(
            ServeDir::new(&dir).not_found_service(ServeFile::new(dir.join("index.html"))),
        ),
        None => api,
    }
}

/// An error as JSON, with the status it deserves.
pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(serde_json::json!({ "error": self.1 }))).into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        warn!(error = %format!("{e:#}"), "request failed");
        Self(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"))
    }
}

fn writable(s: &AppState) -> Result<()> {
    if s.read_only {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "this is a read-only demo: decisions are kept in your browser, not stored".into(),
        ));
    }
    Ok(())
}

fn not_found(what: &str) -> ApiError {
    ApiError(StatusCode::NOT_FOUND, format!("no {what}"))
}

type Result<T> = std::result::Result<T, ApiError>;

#[derive(Serialize)]
struct Overview {
    #[serde(flatten)]
    totals: Totals,
    cases: HashMap<String, i64>,
    read_only: bool,
}

async fn overview(State(s): State<AppState>) -> Result<Json<Overview>> {
    Ok(Json(Overview {
        totals: data::totals(&s.ch).await?,
        cases: cases::counts(&s.pg).await?,
        read_only: s.read_only,
    }))
}

#[derive(Deserialize)]
struct QueueQuery {
    /// "open" (default), "decided" or "all".
    status: Option<String>,
    pattern: Option<String>,
    min_score: Option<f64>,
    limit: Option<u64>,
}

#[derive(Serialize)]
struct QueueRow {
    #[serde(flatten)]
    alert: AlertSummary,
    status: String,
    assignee: Option<String>,
}

async fn alerts(
    State(s): State<AppState>,
    Query(q): Query<QueueQuery>,
) -> Result<Json<Vec<QueueRow>>> {
    let decided = cases::decided(&s.pg).await?;
    let mut f = Filter {
        pattern: q.pattern.filter(|p| !p.is_empty()),
        min_score: q.min_score.unwrap_or(0.0),
        limit: q.limit.unwrap_or(200).min(5000),
        ..Filter::default()
    };
    match q.status.as_deref().unwrap_or("open") {
        "open" => f.except = decided,
        "decided" => f.only = Some(decided),
        "all" => {}
        other => {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                format!("status must be open, decided or all, not {other:?}"),
            ));
        }
    }
    let rows = data::list(&s.ch, &f).await?;
    let ids: Vec<u32> = rows.iter().map(|r| r.tx_id).collect();
    let found = cases::many(&s.pg, &ids).await?;
    Ok(Json(
        rows.into_iter()
            .map(|alert| {
                let c = found.get(&alert.tx_id);
                QueueRow {
                    status: c.map_or_else(|| "open".to_owned(), |c| c.status.clone()),
                    assignee: c.and_then(|c| c.assignee.clone()),
                    alert,
                }
            })
            .collect(),
    ))
}

#[derive(Serialize)]
struct AlertView {
    #[serde(flatten)]
    alert: AlertDetail,
    /// The reasons, parsed (they are stored as JSON text).
    explanation: serde_json::Value,
    case: Option<Case>,
    history: Vec<VerdictEntry>,
}

async fn load_alert(s: &AppState, id: u32) -> Result<AlertDetail> {
    data::detail(&s.ch, id)
        .await?
        .ok_or_else(|| not_found("such alert"))
}

async fn alert(State(s): State<AppState>, Path(id): Path<u32>) -> Result<Json<AlertView>> {
    let a = load_alert(&s, id).await?;
    let explanation = serde_json::from_str(&a.reasons).unwrap_or(serde_json::Value::Null);
    Ok(Json(AlertView {
        explanation,
        case: cases::get(&s.pg, id).await?,
        history: cases::history(&s.pg, id).await?,
        alert: a,
    }))
}

async fn graph(State(s): State<AppState>, Path(id): Path<u32>) -> Result<Json<Graph>> {
    let a = load_alert(&s, id).await?;
    Ok(Json(data::graph(&s.ch, &a, s.window).await?))
}

#[derive(Deserialize)]
struct VerdictBody {
    revision: Option<i64>,
    verdict: Verdict,
    analyst: String,
    #[serde(default)]
    note: String,
}

#[derive(Serialize)]
struct Decided {
    case: Case,
    history: Vec<VerdictEntry>,
}

fn analyst_name(name: &str) -> Result<&str> {
    let name = name.trim();
    if name.is_empty() || name.len() > 100 {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "analyst must be 1 to 100 characters".into(),
        ));
    }
    Ok(name)
}

fn conflict() -> ApiError {
    ApiError(
        StatusCode::CONFLICT,
        "Another analyst changed this case. Review the latest decision before retrying.".into(),
    )
}

async fn verdict(
    State(s): State<AppState>,
    Path(id): Path<u32>,
    Json(b): Json<VerdictBody>,
) -> Result<Json<Decided>> {
    writable(&s)?;
    load_alert(&s, id).await?;
    let analyst = analyst_name(&b.analyst)?;
    if b.note.len() > 4000 {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "a note is at most 4,000 characters".into(),
        ));
    }
    let case = cases::change(&s.pg, id, analyst, b.revision, Some((b.verdict, &b.note)))
        .await?
        .ok_or_else(conflict)?;
    Ok(Json(Decided {
        case,
        history: cases::history(&s.pg, id).await?,
    }))
}

#[derive(Deserialize)]
struct AssignBody {
    revision: Option<i64>,
    analyst: String,
}

async fn assign(
    State(s): State<AppState>,
    Path(id): Path<u32>,
    Json(b): Json<AssignBody>,
) -> Result<Json<Case>> {
    writable(&s)?;
    load_alert(&s, id).await?;
    Ok(Json(
        cases::change(&s.pg, id, analyst_name(&b.analyst)?, b.revision, None)
            .await?
            .ok_or_else(conflict)?,
    ))
}

#[derive(Deserialize)]
struct AccountQuery {
    /// Look back from this time (seconds since the epoch); by default from
    /// the account's latest payment.
    at: Option<u32>,
}

#[derive(Serialize)]
struct AccountView {
    id: u32,
    vpa: String,
    /// The window looked at: `from` to `to`, seconds since the epoch.
    from: u32,
    to: u32,
    payments: Vec<Payment>,
    paid_in: u32,
    paid_out: u32,
    inr_in: f64,
    inr_out: f64,
    counterparties: usize,
    alerts: Vec<AlertSummary>,
}

async fn account(
    State(s): State<AppState>,
    Path(id): Path<u32>,
    Query(q): Query<AccountQuery>,
) -> Result<Json<AccountView>> {
    let to = match q.at {
        Some(t) => t,
        None => data::last_payment(&s.ch, id)
            .await?
            .ok_or_else(|| not_found("payments for this account"))?,
    };
    let from = to.saturating_sub(s.window);
    let payments = data::payments_touching(&s.ch, &[id], from, to, 500).await?;
    let mut counterparties = std::collections::HashSet::new();
    let (mut paid_in, mut paid_out, mut inr_in, mut inr_out) = (0, 0, 0.0, 0.0);
    for p in &payments {
        if p.dst == id {
            paid_in += 1;
            inr_in += p.amount_inr.unwrap_or(0.0);
            counterparties.insert(p.src);
        }
        if p.src == id {
            paid_out += 1;
            inr_out += p.amount_inr.unwrap_or(0.0);
            counterparties.insert(p.dst);
        }
    }
    counterparties.remove(&id);
    Ok(Json(AccountView {
        id,
        vpa: detektive_replay::india::vpa(id),
        from,
        to,
        paid_in,
        paid_out,
        inr_in,
        inr_out,
        counterparties: counterparties.len(),
        alerts: data::alerts_touching(&s.ch, &[id], 100).await?,
        payments,
    }))
}

fn parse_cursor(value: &str) -> Option<(i64, u32)> {
    let (ms, id) = value.split_once(':')?;
    let ms = ms.parse::<i64>().ok()?;
    (ms >= 0).then_some((ms, id.parse().ok()?))
}

#[test]
fn validates_resume_ids() {
    assert_eq!(parse_cursor("1700000000000:0"), Some((1700000000000, 0)));
    for s in ["", "2", "-1:5", "10:1:2", "10:4294967296"] {
        assert!(parse_cursor(s).is_none());
    }
}

/// New alerts as server-sent events (`event: alert`), checked every second.
async fn live(
    headers: axum::http::HeaderMap,
    State(s): State<AppState>,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    let mut after = match headers.get("last-event-id") {
        Some(h) => h
            .to_str()
            .ok()
            .and_then(parse_cursor)
            .ok_or_else(|| ApiError(StatusCode::BAD_REQUEST, "invalid Last-Event-ID".into()))?,
        // Re-read the latest millisecond, including tx zero. Consumers deduplicate by tx_id.
        None => ((data::latest_stored_ms(&s.ch).await? - 1).max(0), u32::MAX),
    };
    let (tx, rx) = tokio::sync::mpsc::channel(256);
    let m = s.metrics.clone();
    m.live_clients.inc();
    tokio::spawn(async move {
        // counted down however the loop ends
        let _connected = Disconnect(m.clone());
        let mut more = true;
        loop {
            if !more {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            more = false;
            match data::stored_since(&s.ch, after).await {
                Ok(rows) => {
                    more = rows.len() == data::LIVE_PAGE;
                    for (stored, row) in rows {
                        after = (stored, row.tx_id);
                        let event = Event::default()
                            .id(format!("{}:{}", after.0, after.1))
                            .event("alert")
                            .json_data(&row)
                            .expect("an alert serialises");
                        if tx.send(Ok(event)).await.is_err() {
                            return; // the page went away
                        }
                        m.live_sent.inc();
                    }
                }
                Err(e) => warn!(error = %e, "live alerts"),
            }
            if tx.is_closed() {
                return;
            }
        }
    });
    Ok(Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()))
}

struct Disconnect(Arc<Metrics>);

impl Drop for Disconnect {
    fn drop(&mut self) {
        self.0.live_clients.dec();
    }
}
