//! Prefix-only research features for ordered payments. Account IDs and payment
//! codes are never emitted as predictors. A caller must deduplicate retries.
use anyhow::{Result, ensure};
use detektive_replay::model::{Currency, Transaction};
use std::collections::{HashMap, VecDeque};

const WEEK: i64 = 7 * 86400;
const HOUR: i64 = 3600;

pub const BEHAVIOUR: [&str; 16] = [
    "src_sent_7d",
    "dst_received_7d",
    "src_peers_7d",
    "dst_peers_7d",
    "src_velocity",
    "dst_velocity",
    "pair_7d",
    "new_counterparty",
    "src_amount_delta",
    "dst_amount_delta",
    "src_amount_z",
    "dst_amount_z",
    "src_currency_support",
    "dst_currency_support",
    "self_transfer",
    "cross_currency",
];

#[derive(Default)]
struct Moments {
    n: u32,
    sum: f64,
    squares: f64,
}

impl Moments {
    fn deviation(&self, value: f64) -> (f32, f32, f32) {
        let n = f64::from(self.n);
        let mean = self.sum / n;
        let delta = value - mean;
        let variance = (self.squares - mean * self.sum).max(0.) / (n - 1.);
        let z = if self.n >= 3 && variance >= 1e-8 {
            (delta / variance.sqrt()) as f32
        } else {
            f32::NAN
        };
        (delta as f32, z, self.n as f32)
    }
}

#[derive(Default)]
struct Role {
    week: u32,
    hour: u32,
    peers: u32,
}

impl Role {
    // Smoothed relative speed against the prior 167 hours.
    fn velocity(&self) -> f32 {
        ((self.hour as f64 + 1.) / (1. + (self.week - self.hour) as f64 / 167.)) as f32
    }
}

struct Edge {
    ts: i64,
    src: u32,
    dst: u32,
    sent: (Currency, f64),
    received: (Currency, f64),
}

impl Edge {
    fn sides(&self) -> [(u32, Currency, f64); 2] {
        [
            (self.src, self.sent.0, self.sent.1),
            (self.dst, self.received.0, self.received.1),
        ]
    }
}

#[derive(Default)]
struct Profile {
    counts: HashMap<u32, Role>,
    amounts: HashMap<(u32, Currency), Moments>,
}

impl Profile {
    fn amount(&self, (id, unit, value): (u32, Currency, f64)) -> (f32, f32, f32) {
        self.amounts
            .get(&(id, unit))
            .map_or((f32::NAN, f32::NAN, 0.), |m| m.deviation(value))
    }

    fn add(&mut self, (id, unit, value): (u32, Currency, f64), new: bool) {
        let c = self.counts.entry(id).or_default();
        c.week += 1;
        c.hour += 1;
        c.peers += u32::from(new);
        let m = self.amounts.entry((id, unit)).or_default();
        m.n += 1;
        m.sum += value;
        m.squares += value * value;
    }

    fn expire(&mut self, (id, unit, value): (u32, Currency, f64), last: bool) {
        let c = self.counts.get_mut(&id).unwrap();
        c.week -= 1;
        c.peers -= u32::from(last);
        if c.week == 0 {
            self.counts.remove(&id);
        }
        let m = self.amounts.get_mut(&(id, unit)).unwrap();
        m.n -= 1;
        m.sum -= value;
        m.squares -= value * value;
        if m.n == 0 {
            self.amounts.remove(&(id, unit));
        }
    }
}

#[derive(Default)]
pub struct Signals {
    last: Option<(i64, u32)>,
    events: VecDeque<Edge>,
    hour: usize,
    pairs: HashMap<(u32, u32), u32>,
    profiles: [Profile; 2],
    flow: Flow,
}

impl Signals {
    pub fn retained(&self) -> usize {
        self.events.len()
    }

    fn expire(&mut self, ts: i64) {
        while let Some(e) = self.events.get(self.hour) {
            if e.ts >= ts.saturating_sub(HOUR) {
                break;
            }
            for (profile, id) in self.profiles.iter_mut().zip([e.src, e.dst]) {
                profile.counts.get_mut(&id).unwrap().hour -= 1;
            }
            self.flow.expire(e);
            self.hour += 1;
        }
        while self
            .events
            .front()
            .is_some_and(|e| e.ts < ts.saturating_sub(WEEK))
        {
            let e = self.events.pop_front().unwrap();
            self.hour -= 1;
            let key = (e.src, e.dst);
            let count = self.pairs.get_mut(&key).unwrap();
            *count -= 1;
            let last = *count == 0;
            if last {
                self.pairs.remove(&key);
            }
            for (profile, side) in self.profiles.iter_mut().zip(e.sides()) {
                profile.expire(side, last);
            }
        }
    }

    pub fn observe(
        &mut self,
        tx: &Transaction,
    ) -> Result<([f32; BEHAVIOUR.len()], [f32; TEMPORAL.len()])> {
        let key = (tx.ts, tx.tx_id);
        ensure!(
            self.last.is_none_or(|prior| prior < key),
            "expected increasing (timestamp, tx_id)"
        );
        ensure!(
            [tx.amount_paid, tx.amount_received]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.),
            "invalid payment amount"
        );
        self.last = Some(key);
        self.expire(tx.ts);
        let e = Edge {
            ts: tx.ts,
            src: tx.src,
            dst: tx.dst,
            sent: (tx.paid_currency, tx.amount_paid.ln_1p()),
            received: (tx.received_currency, tx.amount_received.ln_1p()),
        };
        let empty = Role::default();
        let src = self.profiles[0].counts.get(&e.src).unwrap_or(&empty);
        let dst = self.profiles[1].counts.get(&e.dst).unwrap_or(&empty);
        let [sent, received] = e.sides();
        let (a, az, an) = self.profiles[0].amount(sent);
        let (b, bz, bn) = self.profiles[1].amount(received);
        let n = self.pairs.entry((e.src, e.dst)).or_default();
        let new = *n == 0;
        let features = [
            src.week as f32,
            dst.week as f32,
            src.peers as f32,
            dst.peers as f32,
            src.velocity(),
            dst.velocity(),
            *n as f32,
            u8::from(new) as f32,
            a,
            b,
            az,
            bz,
            an,
            bn,
            u8::from(e.src == e.dst) as f32,
            u8::from(e.sent.0 != e.received.0) as f32,
        ];
        let graph = self.flow.observe(&e);
        *n += 1;
        for (profile, side) in self.profiles.iter_mut().zip(e.sides()) {
            profile.add(side, new);
        }
        self.events.push_back(e);
        Ok((features, graph))
    }
}

pub const TEMPORAL: [&str; 10] = [
    "src_fan_in_1h",
    "src_fan_out_1h",
    "dst_fan_in_1h",
    "dst_fan_out_1h",
    "forward_minutes",
    "forward_log_delta",
    "return_1h",
    "triangle_1h",
    "gather_scatter_1h",
    "search_truncated",
];

#[derive(Default)]
struct Neighbours {
    edges: VecDeque<(u32, i64, Currency, f64)>,
    peers: HashMap<u32, u32>,
}

#[derive(Default)]
struct Flow {
    // Incoming and outgoing queues omit self-transfers.
    roles: [HashMap<u32, Neighbours>; 2],
}

impl Flow {
    fn expire(&mut self, e: &Edge) {
        if e.src == e.dst {
            return;
        }
        for (map, id) in self.roles.iter_mut().zip([e.dst, e.src]) {
            let adj = map.get_mut(&id).unwrap();
            let (peer, ..) = adj.edges.pop_front().unwrap();
            let n = adj.peers.get_mut(&peer).unwrap();
            *n -= 1;
            if *n == 0 {
                adj.peers.remove(&peer);
            }
            if adj.edges.is_empty() {
                map.remove(&id);
            }
        }
    }

    fn observe(&mut self, e: &Edge) -> [f32; TEMPORAL.len()] {
        let [inc, out] = &self.roles;
        let empty = Neighbours::default();
        let incoming = inc.get(&e.src).unwrap_or(&empty);
        let outgoing = out.get(&e.dst).unwrap_or(&empty);
        let fan_in = incoming.peers.len();
        let fan_out = out.get(&e.src).map_or(0, |adj| adj.peers.len());
        let mut x = [
            fan_in as f32,
            fan_out as f32,
            inc.get(&e.dst).map_or(0, |adj| adj.peers.len()) as f32,
            outgoing.peers.len() as f32,
            f32::NAN,
            f32::NAN,
            0.,
            0.,
            0.,
            0.,
        ];
        if e.src == e.dst {
            return x;
        }
        if let Some(&(_, ts, unit, amount)) = incoming.edges.back() {
            x[4] = (e.ts - ts) as f32 / 60.;
            if unit == e.sent.0 {
                x[5] = (e.sent.1 - amount) as f32;
            }
        }
        x[6] = u8::from(incoming.peers.contains_key(&e.dst)) as f32;
        // A -> B -> C -> A. Each leg was observed in stream order.
        // Bound work on hubs and expose any truncation to the evaluator.
        const LIMIT: usize = 32;
        if !incoming.edges.is_empty() && !outgoing.edges.is_empty() {
            x[9] = u8::from(incoming.edges.len() > LIMIT || outgoing.edges.len() > LIMIT) as f32;
            x[7] = u8::from(
                incoming
                    .edges
                    .iter()
                    .rev()
                    .take(LIMIT)
                    .any(|&(mid, t, _, _)| {
                        outgoing
                            .edges
                            .iter()
                            .rev()
                            .take(LIMIT)
                            .any(|&(peer, start, _, _)| peer == mid && start < t)
                    }),
            ) as f32;
        }
        let next_fan = fan_out
            + usize::from(
                out.get(&e.src)
                    .is_none_or(|a| !a.peers.contains_key(&e.dst)),
            );
        x[8] = u8::from(fan_in >= 2 && next_fan >= 2) as f32;
        for (map, (id, peer, (unit, amount))) in self
            .roles
            .iter_mut()
            .zip([(e.dst, e.src, e.received), (e.src, e.dst, e.sent)])
        {
            let adj = map.entry(id).or_default();
            adj.edges.push_back((peer, e.ts, unit, amount));
            *adj.peers.entry(peer).or_default() += 1;
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use detektive_replay::model::PaymentFormat;

    fn tx(tx_id: u32, ts: i64, src: u32, dst: u32, amount: f64) -> Transaction {
        Transaction {
            tx_id,
            ts,
            src,
            dst,
            src_bank: 0,
            dst_bank: 0,
            amount_paid: amount,
            amount_received: amount,
            paid_currency: Currency::Euro,
            received_currency: Currency::Euro,
            format: PaymentFormat::Ach,
            is_laundering: false,
        }
    }

    #[test]
    fn window_edges_and_currency_specific_baselines() {
        let mut s = Signals::default();
        for i in 0..3 {
            let (b, _) = s
                .observe(&tx(i, 0, 1, 2, 2_f64.powi(i as i32 + 1) - 1.))
                .unwrap();
            assert_eq!(b[0], i as f32);
            assert_eq!(b[2], i.min(1) as f32);
            assert_eq!(b[6], i as f32);
            assert!(b[10].is_nan());
        }
        let mut change = tx(3, HOUR, 1, 3, 15.);
        change.received_currency = Currency::Yen;
        let (b, _) = s.observe(&change).unwrap();
        assert_eq!(b[4], 4.);
        assert_eq!(b[7], 1.);
        assert!((b[10] - 2.).abs() < 1e-5);
        let mut other = tx(4, WEEK, 1, 2, 10.);
        other.paid_currency = Currency::Yen;
        let (b, _) = s.observe(&other).unwrap();
        assert_eq!(b[0], 4.);
        assert!(b[8].is_nan());
        assert_eq!(b[13], 3.);
        let (b, _) = s.observe(&tx(5, WEEK + 1, 1, 2, 1.)).unwrap();
        assert_eq!(b[0], 2.);
        assert_eq!(b[2], 2.);
        assert_eq!(b[6], 1.);
        let (b, _) = s.observe(&tx(6, 3 * WEEK, 1, 1, 2.)).unwrap();
        assert_eq!(&b[..4], &[0.; 4]);
        assert_eq!(s.retained(), 1);
        assert_eq!(s.pairs.len(), 1);
        assert!(s.flow.roles.iter().all(|m| m.is_empty()));
    }

    #[test]
    fn returns_cycles_forwarding_and_fans_use_only_prior_edges() {
        let mut s = Signals::default();
        s.observe(&tx(0, 0, 1, 2, 10.)).unwrap();
        s.observe(&tx(1, 60, 2, 3, 10.)).unwrap();
        let (_, g) = s.observe(&tx(2, 120, 3, 1, 10.)).unwrap();
        assert_eq!(&g[4..8], &[1., 0., 0., 1.]);
        s.observe(&tx(3, 120, 4, 3, 10.)).unwrap();
        let (_, g) = s.observe(&tx(4, HOUR, 3, 2, 10.)).unwrap();
        assert_eq!(g[0], 2.);
        assert_eq!(g[6], 1.);
        assert_eq!(g[8], 1.);
        let (_, g) = s.observe(&tx(5, HOUR * 3, 3, 1, 10.)).unwrap();
        assert!(g[4].is_nan());
        assert_eq!(g[7], 0.);
    }

    #[test]
    fn reject_retries_and_time_regression_without_mutating() {
        let mut s = Signals::default();
        let p = tx(3, 2, 7, 7, 10.);
        let (b, _) = s.observe(&p).unwrap();
        assert_eq!(&b[..4], &[0.; 4]);
        assert!(s.observe(&p).is_err());
        assert!(s.observe(&tx(4, 1, 7, 7, 1.)).is_err());
        assert!(s.observe(&tx(4, 3, 7, 7, f64::NAN)).is_err());
        assert_eq!(s.retained(), 1);
        let (b, g) = s.observe(&tx(4, 2, 7, 7, 1.)).unwrap();
        assert_eq!(&b[..4], &[1.; 4]);
        assert_eq!(&g[..4], &[0.; 4]);
    }

    #[test]
    fn no_label_or_method_dependency() {
        let mut a = Signals::default();
        let mut b = Signals::default();
        for i in 0..50 {
            let mut t = tx(i, i64::from(i), i % 3, (i + 1) % 3, 100.);
            let (x, y) = a.observe(&t).unwrap();
            t.is_laundering = true;
            t.format = PaymentFormat::Cheque;
            let (u, v) = b.observe(&t).unwrap();
            assert_eq!(x.map(f32::to_bits), u.map(f32::to_bits));
            assert_eq!(y.map(f32::to_bits), v.map(f32::to_bits));
        }
    }

    #[test]
    fn bound_hub_search_and_refuse_reverse_time_triangles() {
        let mut s = Signals::default();
        s.observe(&tx(0, 0, 2, 3, 1.)).unwrap();
        s.observe(&tx(1, 1, 1, 2, 1.)).unwrap();
        let (_, g) = s.observe(&tx(2, 2, 3, 1, 1.)).unwrap();
        assert_eq!(g[7], 0.);
        for i in 3..36 {
            s.observe(&tx(i, i64::from(i), i + 10, 3, 1.)).unwrap();
        }
        let (_, g) = s.observe(&tx(36, 36, 3, 1, 1.)).unwrap();
        assert_eq!(g[9], 1.);
        assert_eq!(g[0], 34.);
    }

    #[test]
    #[ignore = "multi-window release benchmark"]
    fn bounded_activity_soak() {
        let mut s = Signals::default();
        let mut timings = Vec::new();
        let n = 500_000;
        let started = std::time::Instant::now();
        for i in 0..n {
            let transfer = tx(
                i,
                i64::from(i) * 60,
                i % 10000,
                10000 + (i * 17) % 10000,
                f64::from(i % 997),
            );
            let now = std::time::Instant::now();
            std::hint::black_box(s.observe(&transfer).unwrap());
            timings.push(now.elapsed().as_nanos());
            if i >= 10080 {
                assert_eq!(s.retained(), 10081);
                assert_eq!(s.pairs.len(), 10000);
                assert_eq!(s.hour, 10020);
                for p in &s.profiles {
                    assert_eq!(p.counts.len(), 10000);
                    assert_eq!(p.amounts.len(), 10000);
                }
                for map in &s.flow.roles {
                    assert_eq!(map.len(), 61);
                }
            }
        }
        let elapsed = started.elapsed();
        timings.sort_unstable();
        eprintln!(
            "signals n={n} elapsed_s={:.3} rate={:.1} p50_ns={} p99_ns={} retained={}",
            elapsed.as_secs_f64(),
            f64::from(n) / elapsed.as_secs_f64(),
            timings[timings.len() / 2],
            timings[timings.len() * 99 / 100],
            s.retained()
        );
    }
}
