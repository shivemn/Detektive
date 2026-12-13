//! The API against real ClickHouse and Postgres, loaded with the scorer's
//! test sample. Runs when DETEKTIVE_TEST_CLICKHOUSE and DETEKTIVE_TEST_POSTGRES
//! are set (CI starts both); skipped otherwise. Each run gets its own
//! databases and drops them.

use std::path::Path;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use deadpool_postgres::{Config as PoolConfig, Runtime};
use serde_json::{Value, json};
use tokio_postgres::NoTls;
use tower::ServiceExt;

use detektive_api::{AppState, cases, router};
use detektive_store::db::{ClickHouse, ensure_schema};

struct Setup {
    app: Router,
    state: AppState,
    ch: ClickHouse,
    admin: String,
    pg_name: String,
}

async fn setup() -> Option<Setup> {
    let ch_url = std::env::var("DETEKTIVE_TEST_CLICKHOUSE").ok()?;
    let admin = std::env::var("DETEKTIVE_TEST_POSTGRES").ok()?;
    let name = format!("detektive_api_test_{}", std::process::id());
    let ch = ClickHouse {
        url: ch_url,
        user: std::env::var("DETEKTIVE_TEST_CLICKHOUSE_USER").unwrap_or_else(|_| "default".into()),
        password: std::env::var("DETEKTIVE_TEST_CLICKHOUSE_PASSWORD").unwrap_or_default(),
        database: name.clone(),
    };
    ensure_schema(&ch).await.unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let client = ch.client();
    detektive_store::load::payments(&client, &fixtures.join("score/tests/fixtures/sample.csv"))
        .await
        .unwrap();
    detektive_store::load::alerts(&client, &fixtures.join("store/tests/fixtures/alerts.jsonl"))
        .await
        .unwrap();

    let (pg, conn) = tokio_postgres::connect(&admin, NoTls).await.unwrap();
    tokio::spawn(conn);
    // one statement at a time: several in one go run as a transaction
    pg.batch_execute(&format!("DROP DATABASE IF EXISTS {name}"))
        .await
        .unwrap();
    pg.batch_execute(&format!("CREATE DATABASE {name}"))
        .await
        .unwrap();
    let url = format!("{}/{name}", admin.rsplit_once('/').unwrap().0);
    let pool = PoolConfig {
        url: Some(url),
        ..PoolConfig::default()
    }
    .create_pool(Some(Runtime::Tokio1), NoTls)
    .unwrap();
    cases::migrate(&pool).await.unwrap();
    cases::migrate(&pool).await.unwrap(); // twice is fine

    let state = AppState {
        ch: client,
        pg: pool,
        window: 96 * 3600,
        metrics: std::sync::Arc::new(detektive_api::metrics::Metrics::new().unwrap()),
        read_only: false,
    };
    Some(Setup {
        app: router(state.clone(), None),
        state,
        ch,
        admin,
        pg_name: name,
    })
}

async fn teardown(s: Setup) {
    s.ch.client()
        .query(&format!("DROP DATABASE IF EXISTS `{}`", s.ch.database))
        .execute()
        .await
        .unwrap();
    let (pg, conn) = tokio_postgres::connect(&s.admin, NoTls).await.unwrap();
    tokio::spawn(conn);
    pg.batch_execute(&format!(
        "DROP DATABASE IF EXISTS {} WITH (FORCE)",
        s.pg_name
    ))
    .await
    .unwrap();
}

async fn call(app: &Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let mut req = Request::builder().method(method).uri(uri);
    let body = match body {
        Some(b) => {
            req = req.header("content-type", "application/json");
            Body::from(b.to_string())
        }
        None => Body::empty(),
    };
    let res = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
    let status = res.status();
    let bytes = axum::body::to_bytes(res.into_body(), 10 << 20)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn from_queue_to_verdict() {
    let Some(s) = setup().await else {
        eprintln!("DETEKTIVE_TEST_CLICKHOUSE or DETEKTIVE_TEST_POSTGRES not set; skipping");
        return;
    };
    let app = &s.app;

    let (status, overview) = call(app, "GET", "/api/overview", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(overview["payments"], 4000);
    assert_eq!(overview["alerts"], 25);

    // the queue: highest score first, all open
    let (_, queue) = call(app, "GET", "/api/alerts", None).await;
    let queue = queue.as_array().unwrap();
    assert_eq!(queue.len(), 25);
    let scores: Vec<f64> = queue.iter().map(|r| r["score"].as_f64().unwrap()).collect();
    assert!(scores.windows(2).all(|w| w[0] >= w[1]));
    assert!(queue.iter().all(|r| r["status"] == "open"));
    let first = queue[0]["tx_id"].as_u64().unwrap();

    // one alert, with its reasons in words
    let (status, alert) = call(app, "GET", &format!("/api/alerts/{first}"), None).await;
    assert_eq!(status, StatusCode::OK, "{alert}");
    assert!(alert["decision"].is_null());
    assert_eq!(alert["explanation"].as_array().unwrap().len(), 5);
    assert!(alert["explanation"][0]["text"].is_string());
    assert!(alert["case"].is_null());

    // the graph around it ends with the alert and never looks past it
    let (_, graph) = call(app, "GET", &format!("/api/alerts/{first}/graph"), None).await;
    let edges = graph["edges"].as_array().unwrap();
    let ts = alert["ts"].as_u64().unwrap();
    assert_eq!(edges.iter().filter(|e| e["alert"] == true).count(), 1);
    assert!(edges.iter().all(|e| e["ts"].as_u64().unwrap() <= ts));
    let nodes = graph["nodes"].as_array().unwrap();
    assert!(nodes.iter().any(|n| n["role"] == "sender"));
    assert!(nodes.iter().any(|n| n["role"] == "receiver"));

    // assign, then decide; the case leaves the open queue
    let (status, case) = call(
        app,
        "POST",
        &format!("/api/alerts/{first}/assign"),
        Some(json!({"analyst": "asha"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        (case["status"].as_str(), case["assignee"].as_str()),
        (Some("open"), Some("asha"))
    );
    assert_eq!(case["revision"], 1);
    let (status, _) = call(
        app,
        "POST",
        &format!("/api/alerts/{first}/verdict"),
        Some(json!({"verdict":"false_alarm","analyst":"ravi","revision":0})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(
        cases::history(&s.state.pg, first as u32)
            .await
            .unwrap()
            .is_empty()
    );
    let (status, decided) = call(
        app,
        "POST",
        &format!("/api/alerts/{first}/verdict"),
        Some(json!({"verdict": "needs_more", "analyst": "asha", "note": "ask the bank", "revision":1})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(decided["case"]["status"], "needs_more");
    assert_eq!(decided["case"]["revision"], 2);
    let (_, decided) = call(
        app,
        "POST",
        &format!("/api/alerts/{first}/verdict"),
        Some(json!({"verdict": "genuine", "analyst": "ravi"})),
    )
    .await;
    assert_eq!(decided["case"]["status"], "genuine");
    assert_eq!(
        decided["case"]["assignee"], "asha",
        "a verdict does not take the case away"
    );
    let history = decided["history"].as_array().unwrap();
    assert_eq!(history.len(), 2, "every verdict is kept");
    assert_eq!(history[0]["note"], "ask the bank");

    let (_, open) = call(app, "GET", "/api/alerts?status=open", None).await;
    assert_eq!(open.as_array().unwrap().len(), 24);
    let (_, done) = call(app, "GET", "/api/alerts?status=decided", None).await;
    assert_eq!(done.as_array().unwrap().len(), 1);
    let (_, overview) = call(app, "GET", "/api/overview", None).await;
    assert_eq!(overview["cases"]["genuine"], 1);

    // an account from the alert
    let src = alert["src"].as_u64().unwrap();
    let (status, account) = call(app, "GET", &format!("/api/accounts/{src}"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(account["paid_out"].as_u64().unwrap() >= 1);
    assert!(account["vpa"].as_str().unwrap().ends_with("@dkbank"));

    // mistakes come back as errors, not crashes
    let (status, _) = call(app, "GET", "/api/alerts/99999999", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = call(
        app,
        "POST",
        &format!("/api/alerts/{first}/verdict"),
        Some(json!({"verdict": "maybe", "analyst": "x"})),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = call(
        app,
        "POST",
        &format!("/api/alerts/{first}/verdict"),
        Some(json!({"verdict": "genuine", "analyst": " "})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = call(app, "GET", "/api/alerts?status=closed", None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // a read-only demo shows everything and stores nothing
    let demo = router(
        AppState {
            read_only: true,
            // its own metrics, so the counts checked below are the main app's
            metrics: std::sync::Arc::new(detektive_api::metrics::Metrics::new().unwrap()),
            ..s.state.clone()
        },
        None,
    );
    let (status, body) = call(&demo, "GET", "/api/overview", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["read_only"], true);
    let (status, body) = call(
        &demo,
        "POST",
        &format!("/api/alerts/{first}/verdict"),
        Some(json!({"verdict": "genuine", "analyst": "Visitor", "note": ""})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let (status, _) = call(
        &demo,
        "POST",
        &format!("/api/alerts/{first}/assign"),
        Some(json!({"analyst": "Visitor"})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (_, body) = call(app, "GET", "/api/overview", None).await;
    assert_eq!(body["read_only"], false);

    // every call above was timed under its route, not its path
    let res = app
        .clone()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let text = String::from_utf8(
        axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    for line in [
        r#"detektive_api_request_seconds_count{method="GET",route="/api/overview",status="200"} 3"#,
        r#"detektive_api_request_seconds_count{method="GET",route="/api/alerts",status="400"} 1"#,
        r#"detektive_api_request_seconds_count{method="POST",route="/api/alerts/{id}/verdict",status="400"} 1"#,
    ] {
        assert!(text.contains(line), "missing {line}");
    }
    assert!(!text.contains(&format!("/api/alerts/{first}")));

    // Every row has the same store timestamp. A timestamp-only cursor loses 50.
    let ch = &s.state.ch;
    let ms = 2_000_000_000_000i64;
    ch.query(
        "INSERT INTO alerts (tx_id,stored_at)
        SELECT toUInt32(9000000+number), fromUnixTimestamp64Milli(?) FROM numbers(250)",
    )
    .bind(ms)
    .execute()
    .await
    .unwrap();
    let page = detektive_api::data::stored_since(ch, (ms - 1, u32::MAX))
        .await
        .unwrap();
    assert_eq!(page.len(), 200);
    let (stamp, row) = page.last().unwrap();
    let rest = detektive_api::data::stored_since(ch, (*stamp, row.tx_id))
        .await
        .unwrap();
    assert_eq!(rest.len(), 50);
    assert_eq!(rest[0].1.tx_id, 9000200);
    assert_eq!(rest[49].1.tx_id, 9000249);
    teardown(s).await;
}
