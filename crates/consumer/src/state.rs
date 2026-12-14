//! What the consumer does with each message, kept free of Kafka so it can be
//! tested directly.
//!
//! The stream is at-least-once: after a crash, messages processed but not yet
//! committed come back. Every event carries a unique `tx_id`, so repeats are
//! recognised and skipped instead of being counted twice.
//!
//! Every new payment goes into the time-windowed graph. The window moves with
//! the watermark, the slowest partition's clock, so a partition that is
//! behind never has its payments evicted before they arrive. With a model
//! loaded, each payment is then scored on its row and graph features, and
//! alerts when its score reaches the model's threshold. With a graph network
//! loaded too, each payment is also scored by the network, in shadow: its
//! score is measured and reported, but only the trees raise alerts.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use detektive_graph::{
    Arrival, Engine, EngineConfig, Observation, Payment, Watermarks, WindowGraph,
};

use detektive_replay::india;
use detektive_replay::model::{Currency, PaymentFormat};
use detektive_score::drift::Monitor;
use detektive_score::{Explanation, Live, Model, Row};

use crate::bitset::BitSet;
use crate::event::{DecodeError, decode};

// One Outcome exists per message, for as long as it takes to count it; none
// are kept. Boxing the large variant would add an allocation per payment to
// save memory that is never held.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Processed {
        /// Seconds this event's time is behind the newest event seen before
        /// it, from any partition (0 when it arrives in order).
        lateness: i64,
        /// Seconds it is behind the newest event from its own partition.
        /// Should always be 0: each partition arrives in order.
        behind_partition: i64,
        /// Already older than the graph window, so not added to it.
        too_late: bool,
        /// The payment's features and the cycles it closes, read from the
        /// window right after it went in. `None` if it was too late to go in.
        observation: Option<Observation>,
        /// The model's verdict, when a model is loaded and the payment made
        /// it into the window.
        scored: Option<Scored>,
        /// The graph network's verdict, likewise.
        network: Option<NetworkScored>,
    },
    Duplicate,
    Bad(DecodeError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    pub comparison: Option<Box<crate::history::Comparison>>,
    /// Exact IEEE-754 inputs in model order for an alert, including missing values.
    pub input_bits: Option<Box<[u32]>>,
    /// Probability of laundering, as the model sees it.
    pub score: f64,
    /// The score reached the model's alert threshold.
    pub alert: bool,
    /// Time spent in the model alone.
    pub took: Duration,
    /// For an alert, when the model can explain itself: the reasons behind
    /// the score, and the time it took to work them out.
    pub explanation: Option<Box<(Explanation, Duration)>>,
}

/// The graph network's score for a payment (shadow: it does not alert).
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkScored {
    pub score: f64,
    /// The score reached the network's own threshold.
    pub over_threshold: bool,
    /// Time spent in the network, history update included.
    pub took: Duration,
}

/// How many reasons an alert carries.
pub use detektive_score::alert::REASONS;

/// "4 days", "36 hours": the window as an alert's reasons describe it.
pub fn describe_window(window: Duration) -> String {
    let secs = window.as_secs();
    match (secs / 86_400, secs % 86_400) {
        (1, 0) => "day".to_owned(),
        (d, 0) => format!("{d} days"),
        _ if secs.is_multiple_of(3600) => match secs / 3600 {
            1 => "hour".to_owned(),
            h => format!("{h} hours"),
        },
        _ => format!("{} minutes", secs / 60),
    }
}

/// How much event time the graph keeps, how far cycle searches go, and when
/// a silent partition stops holding the watermark back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphSettings {
    pub window: Duration,
    pub max_cycle_len: usize,
    pub cycle_budget: u32,
    pub scatter_gather_budget: u32,
    pub loop_budget: u32,
    pub idle_partition: Duration,
}

impl Default for GraphSettings {
    /// The engine's defaults (four days, cycles of up to twelve payments; see
    /// `EngineConfig`), and 10 s of silence before a partition counts as idle.
    fn default() -> Self {
        let engine = EngineConfig::default();
        Self {
            window: Duration::from_secs(engine.window as u64),
            max_cycle_len: engine.max_cycle_len,
            cycle_budget: engine.cycle_budget,
            scatter_gather_budget: engine.scatter_gather_budget,
            loop_budget: engine.loop_budget,
            idle_partition: Duration::from_secs(10),
        }
    }
}

#[derive(Debug)]
pub struct State {
    pub(crate) history: Option<crate::history::Shadow>,
    seen_tx: BitSet,
    last_key: Option<(i64, u32)>,
    seen_accounts: BitSet,
    pub processed: u64,
    pub duplicates: u64,
    pub bad: u64,
    /// Events older than the newest one seen so far. With several partitions,
    /// or a sender running late, event time and arrival order differ.
    pub out_of_order: u64,
    /// Largest event time seen (seconds since the epoch).
    pub max_ts: Option<i64>,
    /// The latest any event arrived, in seconds of event time.
    pub max_lateness: i64,
    pub by_format: BTreeMap<String, u64>,
    pub watermarks: Watermarks,
    pub engine: Engine,
    pub model: Option<Model>,
    pub alerts: u64,
    pub scored_total: u64,
    pub network: Option<Live>,
    /// Payments the network scored at or above its own threshold.
    pub network_over: u64,
    /// The scored payments against the model's validation period, when the
    /// model came with `drift.json`.
    pub drift: Option<Monitor>,
    window_words: String,
}

impl Default for State {
    fn default() -> Self {
        Self::new(GraphSettings::default())
    }
}

impl State {
    pub fn new(settings: GraphSettings) -> Self {
        Self {
            history: None,
            seen_tx: BitSet::default(),
            last_key: None,
            seen_accounts: BitSet::default(),
            processed: 0,
            duplicates: 0,
            bad: 0,
            out_of_order: 0,
            max_ts: None,
            max_lateness: 0,
            by_format: BTreeMap::new(),
            watermarks: Watermarks::new(settings.idle_partition),
            engine: Engine::new(EngineConfig {
                window: settings.window.as_secs() as i64,
                max_cycle_len: settings.max_cycle_len,
                cycle_budget: settings.cycle_budget,
                scatter_gather_budget: settings.scatter_gather_budget,
                loop_budget: settings.loop_budget,
            }),
            model: None,
            alerts: 0,
            scored_total: 0,
            network: None,
            network_over: 0,
            drift: None,
            window_words: describe_window(settings.window),
        }
    }

    /// Score every payment with this model from now on.
    pub fn with_model(mut self, model: Model) -> Self {
        self.model = Some(model);
        self
    }

    /// Watch the last `window` scored payments for drift, if the model has a
    /// reference to compare them with.
    pub fn with_drift(mut self, window: usize) -> Self {
        self.drift = self
            .model
            .as_ref()
            .and_then(Model::drift_reference)
            .map(|r| Monitor::new(r.clone(), window.max(1)));
        self
    }

    /// Also score every payment with this graph network, in shadow.
    pub fn with_network(mut self, live: Live) -> Self {
        self.network = Some(live);
        self
    }

    /// Bad records go to the normal DLQ. Redelivery cannot break the
    /// ordering contract because a duplicate never changes graph features.
    pub fn accepts_order(&self, payload: Option<&[u8]>) -> bool {
        let Ok(e) = decode(payload) else { return true };
        self.seen_tx.contains(e.tx_id) || self.last_key.is_none_or(|k| (e.ts, e.tx_id) > k)
    }

    pub fn drift_due(&self) -> bool {
        self.scored_total != 0 && self.scored_total.is_multiple_of(1_000)
    }

    /// Handle one message from `partition`, read at `now`.
    pub fn handle(&mut self, partition: u32, payload: Option<&[u8]>, now: Instant) -> Outcome {
        let event = match decode(payload) {
            Ok(e) => e,
            Err(e) => {
                self.bad += 1;
                return Outcome::Bad(e);
            }
        };
        if !self.seen_tx.insert(event.tx_id) {
            self.duplicates += 1;
            return Outcome::Duplicate;
        }

        self.last_key = Some((event.ts, event.tx_id));
        self.processed += 1;
        self.seen_accounts.insert(event.src);
        self.seen_accounts.insert(event.dst);
        let lateness = match self.max_ts {
            Some(max) if event.ts < max => {
                self.out_of_order += 1;
                max - event.ts
            }
            _ => {
                self.max_ts = Some(event.ts);
                0
            }
        };
        self.max_lateness = self.max_lateness.max(lateness);
        let parsed_format = PaymentFormat::from_code(&event.format);
        let format = parsed_format.map_or(u8::MAX, |f| f as u8);
        // only allocates the first time a format is seen
        match self.by_format.get_mut(event.format.as_ref()) {
            Some(n) => *n += 1,
            None => {
                self.by_format.insert(event.format.into_owned(), 1);
            }
        }

        let behind_partition = match self.watermarks.observe(partition, event.ts, now) {
            Arrival::InOrder => 0,
            Arrival::BehindPartition(secs) => secs,
        };
        if let Some(w) = self.watermarks.advance(now) {
            self.engine.advance(w);
        }
        let payment = Payment {
            tx: event.tx_id,
            ts: event.ts,
            src: event.src,
            dst: event.dst,
            // one unit for every currency, so the engine can compare amounts
            amount: Currency::from_code(&event.currency)
                .map_or(event.amount, |c| india::to_inr(event.amount, c)),
            format,
        };
        let observation = self.engine.add(payment);
        let row = Row {
            ts: event.ts,
            src: event.src,
            dst: event.dst,
            src_bank: event.src_bank,
            dst_bank: event.dst_bank,
            amount_paid: event.amount,
            paid_currency: Currency::from_code(&event.currency),
            amount_received: event.received_amount,
            received_currency: Currency::from_code(&event.received_currency),
            format: parsed_format,
        };
        let network = match (self.network.as_mut(), &observation) {
            (Some(live), Some(obs)) => {
                let clock = Instant::now();
                let score = live.score(&row, Some(&obs.features));
                let over_threshold = score >= live.network.threshold();
                self.network_over += u64::from(over_threshold);
                Some(NetworkScored {
                    score,
                    over_threshold,
                    took: clock.elapsed(),
                })
            }
            _ => None,
        };
        let scored = match (&self.model, &observation) {
            (Some(model), Some(obs)) => {
                let clock = Instant::now();
                let x = model.features(&row, &obs.features);
                let score = model.score_features(&x);
                self.scored_total += 1;
                let took = clock.elapsed();
                if let Some(d) = self.drift.as_mut() {
                    d.observe(model.inputs(&x), score);
                }
                let alert = score >= model.threshold();
                self.alerts += u64::from(alert);
                let explanation = if alert {
                    let clock = Instant::now();
                    model
                        .explain(&row, &obs.features, REASONS, &self.window_words)
                        .map(|e| Box::new((e, clock.elapsed())))
                } else {
                    None
                };
                Some(Scored {
                    comparison: self
                        .history
                        .as_mut()
                        .map(|h| Box::new(h.score(&row, model.inputs(&x)))),
                    input_bits: alert
                        .then(|| model.inputs(&x).iter().map(|x| x.to_bits()).collect()),
                    score,
                    alert,
                    took,
                    explanation,
                })
            }
            _ => None,
        };
        Outcome::Processed {
            lateness,
            behind_partition,
            too_late: observation.is_none(),
            observation,
            scored,
            network,
        }
    }

    pub fn graph(&self) -> &WindowGraph {
        self.engine.graph()
    }

    /// The partitions this consumer now owns (after a rebalance).
    pub fn assign(&mut self, partitions: &[u32], now: Instant) {
        self.watermarks.assign(partitions, now);
    }

    /// Events that arrived older than something their own partition had
    /// already delivered, summed over partitions.
    pub fn behind_partition(&self) -> u64 {
        self.watermarks.out_of_order().map(|(_, n)| n).sum()
    }

    /// Every message looked at, whatever its outcome.
    pub fn handled(&self) -> u64 {
        self.processed + self.duplicates + self.bad
    }

    pub fn accounts(&self) -> usize {
        self.seen_accounts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(tx_id: u32, ts: i64, src: u32, dst: u32, format: &str) -> Vec<u8> {
        format!(
            r#"{{"tx_id":{tx_id},"ts":{ts},"src":{src},"dst":{dst},"amount":1.0,"currency":"USD","received_amount":1.0,"received_currency":"USD","format":"{format}"}}"#
        )
        .into_bytes()
    }

    fn in_order(lateness: i64) -> Outcome {
        Outcome::Processed {
            lateness,
            behind_partition: 0,
            too_late: false,
            observation: None,
            scored: None,
            network: None,
        }
    }

    /// The outcome without its features, which have their own tests.
    fn strip(o: Outcome) -> Outcome {
        match o {
            Outcome::Processed {
                lateness,
                behind_partition,
                too_late,
                ..
            } => Outcome::Processed {
                lateness,
                behind_partition,
                too_late,
                observation: None,
                scored: None,
                network: None,
            },
            other => other,
        }
    }

    /// Everything from partition 0, read now; features stripped.
    fn handle(s: &mut State, payload: Option<&[u8]>) -> Outcome {
        strip(s.handle(0, payload, Instant::now()))
    }

    #[test]
    fn counts_events_accounts_and_formats() {
        let mut s = State::default();
        for (id, ts, src, dst, fmt) in [
            (0, 10, 1, 2, "ach"),
            (1, 20, 2, 3, "ach"),
            (2, 30, 3, 3, "wire"),
        ] {
            assert_eq!(
                handle(&mut s, Some(&event(id, ts, src, dst, fmt))),
                in_order(0)
            );
        }
        assert_eq!(s.processed, 3);
        assert_eq!(s.accounts(), 3);
        assert_eq!(s.by_format["ach"], 2);
        assert_eq!(s.max_ts, Some(30));
    }

    #[test]
    fn redelivered_events_are_skipped() {
        let mut s = State::default();
        let e = event(9, 10, 1, 2, "ach");
        assert_eq!(handle(&mut s, Some(&e)), in_order(0));
        assert_eq!(handle(&mut s, Some(&e)), Outcome::Duplicate);
        assert_eq!((s.processed, s.duplicates), (1, 1));
        assert_eq!(s.graph().stats().edges, 1, "a repeat is not a second edge");
    }

    #[test]
    fn late_events_are_counted_but_do_not_move_time_back() {
        let mut s = State::default();
        handle(&mut s, Some(&event(0, 100, 1, 2, "ach")));
        // from another partition: late for the stream, in order for its own
        let now = Instant::now();
        assert_eq!(
            strip(s.handle(1, Some(&event(1, 50, 1, 2, "ach")), now)),
            in_order(50)
        );
        assert_eq!(
            strip(s.handle(1, Some(&event(2, 90, 1, 2, "ach")), now)),
            in_order(10)
        );
        assert_eq!(s.out_of_order, 2);
        assert_eq!(s.max_ts, Some(100));
        assert_eq!(s.max_lateness, 50);
        assert_eq!(s.behind_partition(), 0);
    }

    #[test]
    fn an_event_behind_its_own_partition_is_flagged() {
        let mut s = State::default();
        handle(&mut s, Some(&event(0, 100, 1, 2, "ach")));
        assert_eq!(
            handle(&mut s, Some(&event(1, 40, 1, 2, "ach"))),
            Outcome::Processed {
                lateness: 60,
                behind_partition: 60,
                too_late: false,
                observation: None,
                scored: None,
                network: None,
            }
        );
        assert_eq!(s.behind_partition(), 1);
    }

    #[test]
    fn the_window_follows_the_slowest_partition() {
        let hour = 3600;
        let mut s = State::new(GraphSettings {
            window: Duration::from_secs(hour as u64),
            ..GraphSettings::default()
        });
        let now = Instant::now();
        s.handle(0, Some(&event(0, 0, 1, 2, "ach")), now);
        s.handle(1, Some(&event(1, 0, 3, 4, "ach")), now);
        // partition 0 races three hours ahead; partition 1 is still at 0,
        // so nothing may be evicted yet
        s.handle(0, Some(&event(2, 3 * hour, 5, 6, "ach")), now);
        assert_eq!(s.graph().stats().edges, 3);
        // partition 1 catches up: now the first two leave the window
        s.handle(1, Some(&event(3, 3 * hour, 7, 8, "ach")), now);
        assert_eq!(s.graph().stats().edges, 2);
        assert_eq!(s.graph().stats().evicted, 2);
    }

    #[test]
    fn payments_older_than_the_window_are_not_added() {
        let mut s = State::new(GraphSettings {
            window: Duration::from_secs(60),
            ..GraphSettings::default()
        });
        let now = Instant::now();
        s.handle(0, Some(&event(0, 1000, 1, 2, "ach")), now);
        let outcome = s.handle(1, Some(&event(1, 900, 1, 2, "ach")), now);
        assert!(matches!(outcome, Outcome::Processed { too_late: true, .. }));
        assert_eq!(s.graph().stats().edges, 1);
    }

    #[test]
    fn each_payment_comes_with_its_features() {
        let mut s = State::default();
        let now = Instant::now();
        s.handle(0, Some(&event(0, 10, 1, 9, "ach")), now);
        s.handle(0, Some(&event(1, 20, 2, 9, "ach")), now);
        let Outcome::Processed {
            observation: Some(o),
            ..
        } = s.handle(0, Some(&event(2, 30, 9, 5, "wire")), now)
        else {
            panic!("expected features");
        };
        let f = o.features;
        assert_eq!((f.src_fan_in, f.src_out_degree, f.pair_count), (2, 1, 1));
    }

    #[test]
    fn a_payment_that_closes_a_ring_says_so() {
        let mut s = State::default();
        let now = Instant::now();
        s.handle(0, Some(&event(0, 10, 1, 2, "ach")), now);
        s.handle(0, Some(&event(1, 20, 2, 3, "ach")), now);
        let Outcome::Processed {
            observation: Some(o),
            ..
        } = s.handle(0, Some(&event(2, 30, 3, 1, "ach")), now)
        else {
            panic!("expected an observation");
        };
        assert_eq!((o.features.cycles, o.features.shortest_cycle), (1, 3));
        assert_eq!(o.cycles.example.len(), 3);
    }

    #[test]
    fn bad_messages_are_reported_not_fatal() {
        let mut s = State::default();
        assert!(matches!(handle(&mut s, Some(b"garbage")), Outcome::Bad(_)));
        assert_eq!(handle(&mut s, None), Outcome::Bad(DecodeError::Empty));
        assert_eq!((s.bad, s.processed), (2, 0));
    }

    fn fixture_model() -> Model {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../score/tests/fixtures");
        Model::load(&dir).expect("the scorer's test model")
    }

    #[test]
    fn with_a_model_every_payment_in_the_window_is_scored() {
        let mut s = State::default().with_model(fixture_model());
        let now = Instant::now();
        let mut scores = Vec::new();
        for i in 0..50u32 {
            let e = event(
                i,
                60 * i64::from(i),
                i % 7,
                (i * 3) % 11,
                ["ach", "wire", "cheque"][i as usize % 3],
            );
            let Outcome::Processed {
                scored: Some(scored),
                observation: Some(_),
                ..
            } = s.handle(0, Some(&e), now)
            else {
                panic!("payment {i} was not scored");
            };
            assert!((0.0..=1.0).contains(&scored.score));
            assert_eq!(
                scored.alert,
                scored.score >= s.model.as_ref().unwrap().threshold()
            );
            // only alerts are explained, and then with the full set of reasons
            match scored.explanation.as_deref() {
                Some((e, _)) => {
                    assert!(scored.alert);
                    assert_eq!(e.reasons.len(), REASONS);
                    let p = 1.0 / (1.0 + (-e.log_odds).exp());
                    assert!((p - scored.score).abs() < 1e-9);
                }
                None => assert!(!scored.alert),
            }
            scores.push(scored.score);
        }
        assert_eq!(
            s.alerts,
            scores
                .iter()
                .filter(|&&x| x >= s.model.as_ref().unwrap().threshold())
                .count() as u64
        );
        assert!(
            scores.windows(2).any(|w| w[0] != w[1]),
            "the features should move the score"
        );
    }

    #[test]
    fn ordered_mode_checks_timestamp_ties_and_ignores_retries() {
        let mut state = State::default();
        let old = event(1, 1, 1, 2, "ach");
        state.handle(0, Some(&old), Instant::now());
        state.handle(0, Some(&event(5, 10, 2, 3, "ach")), Instant::now());
        assert!(state.accepts_order(Some(&old)));
        assert!(!state.accepts_order(Some(&event(4, 10, 4, 5, "ach"))));
        assert!(!state.accepts_order(Some(&event(6, 9, 4, 5, "ach"))));
        assert!(state.accepts_order(Some(&event(6, 10, 4, 5, "ach"))));
    }

    #[test]
    fn drift_refreshes_on_scores_even_after_window_fills() {
        for window in [30, 1000, 1001] {
            let mut s = State::default()
                .with_model(fixture_model())
                .with_drift(window);
            let now = Instant::now();
            let mut ticks = vec![];
            for i in 1..=2100 {
                let e = event(i, i64::from(i), i, i + 1, "ach");
                s.handle(0, Some(&e), now);
                if s.drift_due() {
                    ticks.push(i);
                }
                assert_eq!(s.handle(0, Some(&e), now), Outcome::Duplicate);
            }
            assert_eq!(ticks, [1000, 2000]);
            assert_eq!(s.scored_total, 2100);
        }
    }

    #[test]
    fn scored_payments_feed_the_drift_monitor() {
        // no drift monitor without asking, or without a model
        assert!(State::default().with_drift(10).drift.is_none());
        let mut s = State::default().with_model(fixture_model()).with_drift(30);
        assert!(s.drift.is_some(), "the test model comes with drift.json");
        let now = Instant::now();
        for i in 0..50u32 {
            let e = event(i, 60 * i64::from(i), i % 7, (i * 3) % 11, "ach");
            s.handle(0, Some(&e), now);
        }
        let d = s.drift.as_ref().unwrap().drift();
        assert_eq!(d.payments, 30, "the window holds the last 30");
        assert_eq!(
            d.features.len(),
            s.model.as_ref().unwrap().feature_order().len()
        );
        // every one paid by ACH: the payment method has moved a long way
        let format = d.features.iter().find(|f| f.0 == "payment_format").unwrap();
        assert!(format.1 > 0.25, "payment_format PSI {}", format.1);
        assert!(d.score_ks >= 0.0 && d.score_ks <= 1.0);
    }

    #[test]
    fn windows_in_words() {
        assert_eq!(describe_window(Duration::from_secs(4 * 86_400)), "4 days");
        assert_eq!(describe_window(Duration::from_secs(86_400)), "day");
        assert_eq!(describe_window(Duration::from_secs(36 * 3600)), "36 hours");
        assert_eq!(describe_window(Duration::from_secs(3600)), "hour");
        assert_eq!(describe_window(Duration::from_secs(90 * 60)), "90 minutes");
    }

    #[test]
    fn the_stream_scores_as_the_scorer_does() {
        // the consumer builds the row from the event; the batch tool from the
        // file. Same payment, same score.
        let model = fixture_model();
        let mut s = State::default().with_model(model.clone());
        let e = br#"{"tx_id":1,"ts":1661991600,"src":4,"dst":8,"src_bank":2,"dst_bank":2,"amount":351.0,"currency":"EUR","received_amount":351.0,"received_currency":"USD","format":"ach"}"#;
        let Outcome::Processed {
            scored: Some(scored),
            observation: Some(o),
            ..
        } = s.handle(0, Some(e), Instant::now())
        else {
            panic!("not scored");
        };
        let row = Row {
            ts: 1_661_991_600,
            src: 4,
            dst: 8,
            src_bank: Some(2),
            dst_bank: Some(2),
            amount_paid: 351.0,
            paid_currency: Some(Currency::Euro),
            amount_received: 351.0,
            received_currency: Some(Currency::UsDollar),
            format: Some(PaymentFormat::Ach),
        };
        assert_eq!(scored.score, model.score(&row, &o.features));
    }

    #[test]
    fn a_payment_too_late_for_the_window_is_not_scored() {
        let mut s = State::new(GraphSettings {
            window: Duration::from_secs(60),
            ..GraphSettings::default()
        })
        .with_model(fixture_model());
        let now = Instant::now();
        s.handle(0, Some(&event(0, 1000, 1, 2, "ach")), now);
        let outcome = s.handle(1, Some(&event(1, 900, 1, 2, "ach")), now);
        assert!(matches!(
            outcome,
            Outcome::Processed {
                too_late: true,
                scored: None,
                network: None,
                ..
            }
        ));
    }
}
