//! Cases and verdicts, in Postgres.
//!
//! An alert becomes a case the first time someone touches it: assigns it or
//! gives a verdict. `cases` holds where each case stands now; `verdicts`
//! holds every verdict ever given, with who gave it, when and why, and is
//! never updated or deleted. That second table is the audit trail a
//! compliance team needs, and the labels the next model can learn from.

use std::collections::HashMap;

use anyhow::{Context, Result};
use deadpool_postgres::Pool;
use serde::{Deserialize, Serialize};

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS cases (
    alert_id    bigint PRIMARY KEY,
    status      text NOT NULL DEFAULT 'open'
                CHECK (status IN ('open', 'genuine', 'false_alarm', 'needs_more')),
    assignee    text,
    updated_at  timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE cases ADD COLUMN IF NOT EXISTS revision bigint NOT NULL DEFAULT 0;
CREATE TABLE IF NOT EXISTS verdicts (
    id        bigserial PRIMARY KEY,
    alert_id  bigint NOT NULL,
    verdict   text NOT NULL CHECK (verdict IN ('genuine', 'false_alarm', 'needs_more')),
    analyst   text NOT NULL,
    note      text NOT NULL DEFAULT '',
    at        timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS verdicts_by_alert ON verdicts (alert_id, at);
";

/// What an analyst can decide about an alert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The alert is real: this looks like laundering.
    Genuine,
    FalseAlarm,
    /// Not enough to decide yet.
    NeedsMore,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Genuine => "genuine",
            Self::FalseAlarm => "false_alarm",
            Self::NeedsMore => "needs_more",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Case {
    pub alert_id: u32,
    pub revision: i64,
    /// "open" until the first verdict, then the latest verdict.
    pub status: String,
    pub assignee: Option<String>,
    /// Seconds since the Unix epoch.
    pub updated_at: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VerdictEntry {
    pub verdict: String,
    pub analyst: String,
    pub note: String,
    pub at: f64,
}

pub async fn migrate(pool: &Pool) -> Result<()> {
    let client = pool.get().await.context("connecting to Postgres")?;
    client
        .batch_execute(SCHEMA)
        .await
        .context("creating the case tables")?;
    Ok(())
}

fn case(row: &tokio_postgres::Row) -> Case {
    Case {
        alert_id: row.get::<_, i64>("alert_id") as u32,
        revision: row.get("revision"),
        status: row.get("status"),
        assignee: row.get("assignee"),
        updated_at: row.get("updated_at"),
    }
}

const CASE_COLUMNS: &str =
    "alert_id, revision, status, assignee, extract(epoch FROM updated_at)::float8 AS updated_at";

pub async fn get(pool: &Pool, alert: u32) -> Result<Option<Case>> {
    let client = pool.get().await?;
    let row = client
        .query_opt(
            &format!("SELECT {CASE_COLUMNS} FROM cases WHERE alert_id = $1"),
            &[&i64::from(alert)],
        )
        .await?;
    Ok(row.as_ref().map(case))
}

/// Cases for these alerts, where they exist.
pub async fn many(pool: &Pool, alerts: &[u32]) -> Result<HashMap<u32, Case>> {
    let ids: Vec<i64> = alerts.iter().map(|&a| i64::from(a)).collect();
    let client = pool.get().await?;
    let rows = client
        .query(
            &format!("SELECT {CASE_COLUMNS} FROM cases WHERE alert_id = ANY($1)"),
            &[&ids],
        )
        .await?;
    Ok(rows.iter().map(case).map(|c| (c.alert_id, c)).collect())
}

/// Alerts whose case is no longer open.
pub async fn decided(pool: &Pool) -> Result<Vec<u32>> {
    let client = pool.get().await?;
    let rows = client
        .query("SELECT alert_id FROM cases WHERE status <> 'open'", &[])
        .await?;
    Ok(rows.iter().map(|r| r.get::<_, i64>(0) as u32).collect())
}

/// How many cases stand at each status.
pub async fn counts(pool: &Pool) -> Result<HashMap<String, i64>> {
    let client = pool.get().await?;
    let rows = client
        .query("SELECT status, count(*) FROM cases GROUP BY status", &[])
        .await?;
    Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
}

pub async fn history(pool: &Pool, alert: u32) -> Result<Vec<VerdictEntry>> {
    let client = pool.get().await?;
    let rows = client
        .query(
            "SELECT verdict, analyst, note, extract(epoch FROM at)::float8 AS at
             FROM verdicts WHERE alert_id = $1 ORDER BY at, id",
            &[&i64::from(alert)],
        )
        .await?;
    Ok(rows
        .iter()
        .map(|r| VerdictEntry {
            verdict: r.get("verdict"),
            analyst: r.get("analyst"),
            note: r.get("note"),
            at: r.get("at"),
        })
        .collect())
}

/// First-touch and subsequent changes use the same conditional update. An
/// absent revision keeps older clients compatible. Stale writes roll back
/// before touching the append-only verdict history.
pub async fn change(
    pool: &Pool,
    alert: u32,
    analyst: &str,
    expected: Option<i64>,
    decision: Option<(Verdict, &str)>,
) -> Result<Option<Case>> {
    let mut client = pool.get().await?;
    let tx = client.transaction().await?;
    let id = i64::from(alert);
    tx.execute(
        "INSERT INTO cases (alert_id) VALUES ($1) ON CONFLICT DO NOTHING",
        &[&id],
    )
    .await?;
    let status = decision.map(|(v, _)| v.as_str());
    let row = tx
        .query_opt(
            &format!(
                "UPDATE cases SET revision=revision+1, updated_at=clock_timestamp(),
         status=coalesce($2,status),
         assignee=CASE WHEN $2::text IS NULL THEN $3 ELSE coalesce(assignee,$3) END
         WHERE alert_id=$1 AND ($4::bigint IS NULL OR revision=$4)
         RETURNING {CASE_COLUMNS}"
            ),
            &[&id, &status, &analyst, &expected],
        )
        .await?;
    let Some(row) = row else {
        tx.rollback().await?;
        return Ok(None);
    };
    if let Some((v, note)) = decision {
        tx.execute("INSERT INTO verdicts (alert_id,verdict,analyst,note,at) VALUES ($1,$2,$3,$4,clock_timestamp())",
            &[&id,&v.as_str(),&analyst,&note]).await?;
    }
    tx.commit().await?;
    Ok(Some(case(&row)))
}
