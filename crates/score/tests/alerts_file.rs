//! `detektive-score --alerts` writes the consumer's alert format, one alert
//! per line, for exactly the payments at or above the threshold.

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[test]
fn alerts_file_has_one_line_per_alert() {
    let out = std::env::temp_dir().join(format!("detektive-alerts-{}.jsonl", std::process::id()));
    let status = Command::new(env!("CARGO_BIN_EXE_detektive-score"))
        .arg(fixtures().join("sample.csv"))
        .args(["--model".as_ref(), fixtures().as_os_str()])
        .args(["--network".as_ref(), fixtures().join("network").as_os_str()])
        .args(["--alerts".as_ref(), out.as_os_str()])
        .status()
        .unwrap();
    assert!(status.success());

    let card: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("model.json")).unwrap())
            .unwrap();
    let threshold = card["threshold"].as_f64().unwrap();
    let scores: Vec<f64> = std::fs::read_to_string(fixtures().join("scores.csv"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| l.trim_end().split(',').nth(1).unwrap().parse().unwrap())
        .collect();
    // LightGBM's scores, from Python; a payment right on the threshold can
    // fall either side in f32, so it may or may not alert
    let surely = scores.iter().filter(|&&s| s >= threshold + 1e-6).count();
    let maybe = scores.iter().filter(|&&s| s >= threshold - 1e-6).count();

    let text = std::fs::read_to_string(&out).unwrap();
    std::fs::remove_file(&out).ok();
    let alerts: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(surely > 0);
    assert!(
        (surely..=maybe).contains(&alerts.len()),
        "{} alerts, expected {surely} to {maybe}",
        alerts.len()
    );
    for a in &alerts {
        assert!(a["score"].as_f64().unwrap() >= threshold);
        assert_eq!(a["payment"]["tx_id"], a["tx_id"]);
        assert!(
            a["payment"].get("is_laundering").is_none(),
            "labels stay off"
        );
        assert_eq!(a["explanation"]["reasons"].as_array().unwrap().len(), 5);
        let n = a["network"]["score"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&n));
        for key in ["receiver_fan_in", "sender_fan_out", "cycles", "ring"] {
            assert!(a["graph"].get(key).is_some(), "graph.{key}");
        }
    }
}
