//! Single-owner recovery for a fixed, append-only set of payment partitions.
//! A segment becomes visible only after all of its outputs are confirmed.
//! Replaying it rebuilds the graph, seen IDs, drift and network in arrival order.
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use rdkafka::consumer::{Consumer, ConsumerContext};
use rdkafka::{Offset, TopicPartitionList};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Config, State};

#[derive(Clone, Debug, Default)]
pub struct Options {
    pub require_ordered: bool,
    pub history_shadow: Option<PathBuf>,
    pub directory: Option<PathBuf>,
    pub source: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub late_topic: Option<String>,
}

pub(crate) fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn artifacts(dir: &Option<PathBuf>, names: &[&str]) -> Result<Option<String>> {
    let Some(dir) = dir else { return Ok(None) };
    let mut files = vec![];
    for name in names {
        let path = dir.join(name);
        if path.try_exists()? {
            files.push((
                *name,
                hash(&fs::read(&path).with_context(|| path.display().to_string())?),
            ));
        }
    }
    Ok(Some(hash(&serde_json::to_vec(&files)?)))
}

const TREE_FILES: &[&str] = &["model.json", "model.onnx", "cover.json", "drift.json"];

pub fn tree_hash(dir: &Path) -> Result<String> {
    artifacts(&Some(dir.to_owned()), TREE_FILES)?.context("tree artifact directory required")
}

/// Re-evaluate a saved tree decision without the current graph, correctly
/// preserving NaNs. This checks reproducibility, not record authenticity.
pub fn verify_alert(dir: &Path, alert: &serde_json::Value) -> Result<f64> {
    let model = detektive_score::Model::load(dir)?;
    verify_with_model(&model, &tree_hash(dir)?, alert)
}

pub fn verify_with_model(
    model: &detektive_score::Model,
    digest: &str,
    alert: &serde_json::Value,
) -> Result<f64> {
    let decision = &alert["decision"];
    let p = &decision["policy"];
    ensure!(
        p["version"] == "tree-threshold-v1" && p["active"] == "tree",
        "unsupported decision policy"
    );
    ensure!(
        p["tree_sha256"] == digest,
        "tree bundle fingerprint mismatch"
    );
    ensure!(
        p["feature_order_sha256"] == hash(&serde_json::to_vec(model.feature_order())?),
        "feature order mismatch"
    );
    let bits: Vec<u32> =
        serde_json::from_value(decision["input_bits"].clone()).context("missing tree inputs")?;
    ensure!(
        bits.len() == model.feature_order().len(),
        "wrong feature count"
    );
    let x: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();
    let score = model.forest().score(&x);
    let threshold = model.threshold();
    ensure!(score >= threshold, "saved inputs do not trigger this alert");
    for (field, expected) in [
        (&alert["score"], score),
        (&alert["threshold"], threshold),
        (&p["threshold"], threshold),
    ] {
        ensure!(
            field.as_f64().is_some_and(|v| (v - expected).abs() < 1e-12),
            "score or threshold mismatch"
        );
    }
    Ok(score)
}

pub fn policy(cfg: &Config, opts: &Options) -> Result<serde_json::Value> {
    let trees = artifacts(&opts.model_dir, TREE_FILES)?;
    let network = artifacts(&cfg.network, &["network.json", "network.safetensors"])?;
    let features = cfg.model.as_ref().map(|m| m.feature_order());
    Ok(serde_json::json!({
        "version": "tree-threshold-v1", "source":opts.source.as_ref().unwrap_or(&cfg.topic),
        "topic":cfg.topic, "tree_sha256":trees, "network_sha256":network,
        "feature_order_sha256":hash(&serde_json::to_vec(&features)?),
        "trained":cfg.model.as_ref().and_then(|m|m.card().created_utc.as_ref()),
        "active": if cfg.shadow || cfg.model.is_none() {"none"} else {"tree"},
        "threshold": cfg.model.as_ref().map(|m|m.threshold()),
        "network_role": cfg.network.as_ref().map(|_|"shadow"),
        "order":if opts.require_ordered {"timestamp_tx"} else {"arrival"}, "window_seconds":cfg.graph.window.as_secs(),
        "graph":format!("{:?}",cfg.graph)
    }))
}

#[derive(Serialize, Deserialize)]
struct Input {
    partition: u32,
    offset: i64,
    nanos: u64,
    // Invalid inputs affect only the bad counter. Never retain undecodable bytes.
    payload: Option<String>,
}

pub struct Journal {
    _lock: File,
    dir: PathBuf,
    chain: String,
    index: u64,
    positions: Vec<i64>,
    clock: Instant,
    wall: Instant,
    batch: Vec<Input>,
    bytes: usize,
}

impl Journal {
    pub fn open<C: ConsumerContext>(
        consumer: &impl Consumer<C>,
        cfg: &Config,
        opts: &Options,
        policy: &serde_json::Value,
        state: &mut State,
    ) -> Result<Option<Self>> {
        ensure!(
            !opts.require_ordered || opts.directory.is_some(),
            "ordered mode requires recovery"
        );
        let Some(dir) = &opts.directory else {
            return Ok(None);
        };
        ensure!(
            opts.source.as_ref().is_some_and(|s| !s.trim().is_empty()),
            "recovery needs a unique source ID"
        );
        ensure!(
            cfg.model.is_some() == opts.model_dir.is_some(),
            "recovery requires a matching model directory"
        );
        let wait = Duration::from_secs(10);
        let meta = consumer.fetch_metadata(Some(&cfg.topic), wait)?;
        let topic = meta
            .topics()
            .iter()
            .find(|t| t.name() == cfg.topic)
            .context("missing input topic")?;
        let count = topic.partitions().len();
        ensure!(
            !opts.require_ordered || count == 1,
            "ordered mode requires a single partition"
        );
        ensure!(count > 0, "input has no partitions");
        let identity = serde_json::json!([
            1,
            policy,
            count,
            cfg.group,
            cfg.drift_window,
            cfg.alerts_topic,
            cfg.scores_topic,
            cfg.dead_letter_topic,
            opts.late_topic,
            cfg.shadow
        ]);
        let j = Self::restore(dir, count, &identity, state)?;
        let mut assignment = TopicPartitionList::new();
        for (i, &next) in j.positions.iter().enumerate() {
            let (low, high) = consumer.fetch_watermarks(&cfg.topic, i as i32, wait)?;
            ensure!(
                (low..=high).contains(&next),
                "partition {i}: recovery offset {next} outside retained [{low},{high}]"
            );
            assignment.add_partition_offset(&cfg.topic, i as i32, Offset::Offset(next))?;
        }
        consumer.assign(&assignment)?;
        tracing::info!(
            restored = state.handled(),
            segments = j.index,
            "restored graph and assigned all partitions"
        );
        Ok(Some(j))
    }

    fn restore(
        dir: &Path,
        count: usize,
        identity: &serde_json::Value,
        state: &mut State,
    ) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("owner.lock"))?;
        lock.try_lock()
            .context("recovery directory already in use or locking unavailable")?;
        let mut clock = Instant::now();
        state.assign(&(0..count as u32).collect::<Vec<_>>(), clock);
        let mut positions = vec![0; count];
        let mut chain = hash(&serde_json::to_vec(identity)?);
        let mut segments = vec![];
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|s| s == "segment") {
                segments.push(path);
            }
        }
        segments.sort();
        for (i, path) in segments.iter().enumerate() {
            let bytes = fs::read(path)?;
            let digest = hash(&bytes);
            ensure!(
                path.ends_with(format!("{i:016}-{digest}.segment")),
                "invalid checksum or missing segment at {i}"
            );
            let (parent, inputs): (String, Vec<Input>) = serde_json::from_slice(&bytes)?;
            ensure!(
                parent == chain,
                "incompatible recovery settings, artifacts or chain at {i}"
            );
            for input in inputs {
                let pos = positions
                    .get_mut(input.partition as usize)
                    .context("invalid partition")?;
                ensure!(input.offset >= *pos, "offset went backwards");
                *pos = input.offset.checked_add(1).context("invalid offset")?;
                clock = clock
                    .checked_add(Duration::from_nanos(input.nanos))
                    .context("invalid elapsed time")?;
                state.handle(
                    input.partition,
                    input.payload.as_deref().map(str::as_bytes),
                    clock,
                );
            }
            chain = digest;
        }
        Ok(Self {
            _lock: lock,
            dir: dir.into(),
            chain,
            index: segments.len() as u64,
            positions,
            clock,
            wall: Instant::now(),
            batch: vec![],
            bytes: 0,
        })
    }

    pub fn stage(
        &mut self,
        partition: u32,
        offset: i64,
        payload: Option<&[u8]>,
        now: Instant,
    ) -> Result<Instant> {
        let pos = self
            .positions
            .get_mut(partition as usize)
            .context("unknown partition")?;
        ensure!(offset >= *pos, "unexpected backwards offset");
        *pos = offset.checked_add(1).context("invalid offset")?;
        let elapsed = now.duration_since(self.wall);
        self.wall = now;
        self.clock += elapsed;
        let payload = payload
            .and_then(|b| std::str::from_utf8(b).ok())
            .map(str::to_owned);
        self.bytes += payload.as_ref().map_or(0, String::len);
        self.batch.push(Input {
            partition,
            offset,
            nanos: elapsed.as_nanos().try_into()?,
            payload,
        });
        Ok(self.clock)
    }

    pub fn mark_bad(&mut self) {
        if let Some(input) = self.batch.last_mut() {
            input.payload = None;
        }
    }

    pub fn due(&self) -> bool {
        self.batch.len() >= 2000 || self.bytes >= 4 * 1024 * 1024
    }

    pub fn flush(&mut self) -> Result<()> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let data = serde_json::to_vec(&(&self.chain, &self.batch))?;
        let digest = hash(&data);
        let tmp = self.dir.join("pending.tmp");
        let mut file = File::create(&tmp)?;
        file.write_all(&data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(
            tmp,
            self.dir
                .join(format!("{:016}-{digest}.segment", self.index)),
        )?;
        #[cfg(unix)]
        File::open(&self.dir)?.sync_all()?;
        self.chain = digest;
        self.index += 1;
        self.batch.clear();
        self.bytes = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Outcome;

    #[test]
    fn replay_matches_tree_and_network_through_a_restart() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "det-parity-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../score/tests/fixtures");
        let build = || -> Result<State> {
            Ok(State::default()
                .with_model(detektive_score::Model::load(&fixtures)?)
                .with_drift(20)
                .with_network(detektive_score::Live::load(&fixtures.join("network"))?))
        };
        let identity = serde_json::json!("test");
        let mut continuous = build()?;
        let mut journal = Journal::restore(&dir, 1, &identity, &mut continuous)?;
        let mut resumed = None;
        for i in 0..100 {
            let event = serde_json::to_vec(
                &serde_json::json!({"tx_id":i,"ts":1661990400+i,"src":i%7,"dst":(i+1)%7,
                "amount":100.,"currency":"EUR","received_amount":100.,"received_currency":"EUR","format":"ach"}),
            )?;
            if i == 50 {
                journal.flush()?;
                drop(journal);
                let mut restored = build()?;
                journal = Journal::restore(&dir, 1, &identity, &mut restored)?;
                assert_eq!(restored.scored_total, 50);
                resumed = Some(restored);
            }
            let t = journal.stage(0, i, Some(&event), Instant::now())?;
            let view = |outcome| match outcome {
                Outcome::Processed {
                    observation,
                    scored: Some(s),
                    network: Some(n),
                    ..
                } => (observation, s.score, s.alert, n.score),
                _ => panic!("expected a scored payment"),
            };
            let expected = view(continuous.handle(0, Some(&event), t));
            if let Some(s) = &mut resumed {
                assert_eq!(expected, view(s.handle(0, Some(&event), t)));
            }
        }
        drop(journal);
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn recover_ring_reject_incompatible_or_damaged_history() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "det-ring-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        let key = serde_json::json!(["stream-a", 1]);
        let mut s = State::default();
        let mut j = Journal::restore(&dir, 2, &key, &mut s)?;
        assert!(Journal::restore(&dir, 2, &key, &mut State::default()).is_err());
        let event = |id, src, dst| {
            serde_json::to_vec(&serde_json::json!({"tx_id":id,"ts":id,"src":src,"dst":dst,
          "amount":1.,"currency":"EUR","received_amount":1.,"received_currency":"EUR","format":"ach"})).unwrap()
        };
        let one = event(1, 1, 2);
        let two = event(2, 2, 3);
        for (p, b) in [(0, &one), (1, &two)] {
            let now = j.stage(p, 0, Some(b), Instant::now())?;
            s.handle(p, Some(b), now);
            j.flush()?;
        }
        drop(j);
        assert!(
            Journal::restore(&dir, 2, &serde_json::json!("other"), &mut State::default()).is_err()
        );
        let mut restored = State::default();
        let j = Journal::restore(&dir, 2, &key, &mut restored)?;
        assert_eq!(j.positions, [1, 1]);
        assert_eq!(restored.handle(0, Some(&one), j.clock), Outcome::Duplicate);
        let close = event(3, 3, 1);
        let result = restored.handle(0, Some(&close), j.clock);
        assert_eq!(result, s.handle(0, Some(&close), j.clock));
        assert!(
            matches!(result,Outcome::Processed{observation:Some(o),..} if o.features.shortest_cycle==3)
        );
        let last = dir.join(format!("0000000000000001-{}.segment", j.chain));
        drop(j);
        fs::write(last, b"corrupt")?;
        assert!(Journal::restore(&dir, 2, &key, &mut State::default()).is_err());
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
