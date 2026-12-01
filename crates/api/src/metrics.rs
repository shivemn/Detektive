//! Prometheus metrics for the API, served on `/metrics`.
//!
//! Each request is timed under the route it matched (`/api/alerts/{id}`, not
//! the id itself), so the label set stays small. The live feed is left out of
//! the timings, since its requests stay open for as long as a console does;
//! it is counted as connections instead.

use std::sync::Arc;
use std::time::Instant;

use axum::extract::{MatchedPath, Request, State};
use axum::http::header::CONTENT_TYPE;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use prometheus::{
    Encoder, HistogramOpts, HistogramVec, IntCounter, IntGauge, Opts, Registry, TextEncoder,
};

pub struct Metrics {
    registry: Registry,
    /// Request time by route, method and status.
    pub requests: HistogramVec,
    /// Consoles connected to the live feed right now.
    pub live_clients: IntGauge,
    /// Alerts sent down the live feed, over all consoles.
    pub live_sent: IntCounter,
}

impl Metrics {
    pub fn new() -> anyhow::Result<Self> {
        let m = Self {
            registry: Registry::new(),
            requests: HistogramVec::new(
                HistogramOpts::new(
                    "detektive_api_request_seconds",
                    "API request time by route, method and status",
                )
                .buckets(vec![
                    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
                ]),
                &["route", "method", "status"],
            )?,
            live_clients: IntGauge::with_opts(Opts::new(
                "detektive_api_live_clients",
                "Consoles connected to the live alert feed",
            ))?,
            live_sent: IntCounter::with_opts(Opts::new(
                "detektive_api_live_alerts_sent_total",
                "Alerts sent on the live feed, over all consoles",
            ))?,
        };
        m.registry.register(Box::new(m.requests.clone()))?;
        m.registry.register(Box::new(m.live_clients.clone()))?;
        m.registry.register(Box::new(m.live_sent.clone()))?;
        Ok(m)
    }

    pub fn render(&self) -> String {
        let mut buf = Vec::new();
        TextEncoder::new()
            .encode(&self.registry.gather(), &mut buf)
            .expect("encoding metrics to a Vec cannot fail");
        String::from_utf8(buf).expect("metrics are UTF-8")
    }
}

/// Time a request under the route it matched. Paths that matched no route
/// (the console's files) and the live feed are not timed.
pub async fn track(State(m): State<Arc<Metrics>>, req: Request, next: Next) -> Response {
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|p| p.as_str().to_owned());
    let method = req.method().as_str().to_owned();
    let clock = Instant::now();
    let response = next.run(req).await;
    if let Some(route) = route.filter(|r| r.starts_with("/api/") && r != "/api/live") {
        m.requests
            .with_label_values(&[&route, &method, response.status().as_str()])
            .observe(clock.elapsed().as_secs_f64());
    }
    response
}

pub async fn serve(State(m): State<Arc<Metrics>>) -> impl IntoResponse {
    ([(CONTENT_TYPE, "text/plain; version=0.0.4")], m.render())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Names in the dashboard starting with `prefix`, each checked against
    /// what `render` exports (histograms by their base name).
    pub(crate) fn queried_names(dashboard: &str, prefix: &str) -> Vec<String> {
        dashboard
            .match_indices(prefix)
            .map(|(start, _)| {
                dashboard[start..]
                    .chars()
                    .take_while(|c| c.is_ascii_lowercase() || *c == '_')
                    .collect()
            })
            .collect()
    }

    #[test]
    fn every_api_metric_the_dashboard_queries_is_exported() {
        let dashboard = include_str!("../../../observability/grafana/dashboards/services.json");
        let m = Metrics::new().unwrap();
        m.requests
            .with_label_values(&["/api/alerts", "GET", "200"])
            .observe(0.01);
        let text = m.render();
        let names = queried_names(dashboard, "detektive_api_");
        assert!(names.len() >= 5, "the dashboard should query the API");
        for name in names {
            assert!(
                text.lines().any(|l| l.starts_with(&name)),
                "dashboard queries {name}, which is not exported"
            );
        }
    }

    #[test]
    fn the_alert_rules_use_exported_names() {
        let rules = include_str!("../../../observability/alerts.yml");
        let m = Metrics::new().unwrap();
        m.requests
            .with_label_values(&["/api/alerts", "GET", "200"])
            .observe(0.01);
        let text = m.render();
        let names = queried_names(rules, "detektive_api_");
        assert!(!names.is_empty());
        for name in names {
            assert!(
                text.lines().any(|l| l.starts_with(&name)),
                "alerts.yml uses {name}, which is not exported"
            );
        }
    }
}
