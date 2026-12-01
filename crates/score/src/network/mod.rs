//! The graph network (weeks 13–15), scored in Rust (week 16).
//!
//! `detektive_ml.gnn.export` writes the trained network as two files:
//! `network.safetensors` (the weights) and `network.json` (how a payment
//! becomes inputs, the options it was trained with, the alert threshold).
//! This module runs the same arithmetic as `detektive_ml.gnn.model`, one
//! payment at a time, reading the neighbourhood from a [`History`] instead
//! of the sorted file.
//!
//! No ML runtime is involved. The network is a few small dense layers,
//! embeddings and pooling, and written out directly it stays readable and
//! fast. The work per payment is dominated by the hop-2 messages: up to 32
//! accounts × 8 payments, each a 71 × 64 matrix-vector product. Each distinct
//! hop-1 account is summarised once per payment, even when several hop-1
//! payments lead to it, which gives the same numbers with less work.

mod history;
mod safetensors;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use detektive_graph::Features;
use detektive_replay::model::{Currency, PaymentFormat};

pub use history::{CAPACITY, History, Stored};
use safetensors::Tensor;

use crate::row::{Row, hour_and_weekday};

pub const FORMAT: &str = "detektive-network/1";
const PORT_DIM: usize = 4;
const NUMERIC: [&str; 6] = [
    "log_amount_paid",
    "log_amount_received",
    "log_amount_ratio",
    "cross_currency",
    "same_bank",
    "self_transfer",
];
const CATEGORICAL: [&str; 5] = [
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "hour",
    "weekday",
];

#[derive(Debug, Clone, Deserialize)]
pub struct Transform {
    pub names: Vec<String>,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Switches {
    pub ports: bool,
    pub directional: bool,
    pub edge_update: bool,
    pub graph: String,
}

/// `network.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct NetworkCard {
    pub format: String,
    pub ks: Vec<usize>,
    pub window_seconds: i64,
    pub dim: usize,
    pub options: Switches,
    pub numeric: Transform,
    pub categorical: Vec<String>,
    pub vocab: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub dropped: Vec<String>,
    pub graph: Option<Transform>,
    pub threshold: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Graph {
    None,
    Own,
    All,
}

struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    inputs: usize,
}

impl Linear {
    fn load(
        t: &HashMap<String, Tensor>,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self> {
        let w = get(t, &format!("{name}.weight"), &[outputs, inputs])?;
        let b = get(t, &format!("{name}.bias"), &[outputs])?;
        Ok(Self { w, b, inputs })
    }

    fn outputs(&self) -> usize {
        self.b.len()
    }

    /// `out = W x + b`, then ReLU if asked.
    fn apply(&self, x: &[f32], out: &mut [f32], relu: bool) {
        debug_assert_eq!(x.len(), self.inputs);
        for (o, (row, b)) in out
            .iter_mut()
            .zip(self.w.chunks_exact(self.inputs).zip(&self.b))
        {
            let y = dot(row, x) + b;
            *o = if relu { y.max(0.0) } else { y };
        }
    }
}

/// A dot product in eight lanes, which the compiler turns into SIMD.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    let mut lanes = [0f32; 8];
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let mut s = lanes.iter().sum::<f32>();
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

fn get(t: &HashMap<String, Tensor>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let x = t
        .get(name)
        .with_context(|| format!("the weights have no {name}"))?;
    ensure!(
        x.shape == shape,
        "{name} has shape {:?}, expected {shape:?}",
        x.shape
    );
    Ok(x.data.clone())
}

struct Embedding {
    table: Vec<f32>,
    width: usize,
}

impl Embedding {
    fn load(t: &HashMap<String, Tensor>, name: &str, rows: usize) -> Result<Self> {
        let x = t
            .get(&format!("{name}.weight"))
            .with_context(|| format!("the weights have no {name}"))?;
        ensure!(
            x.shape.len() == 2 && x.shape[0] == rows,
            "{name} has shape {:?}, expected {rows} rows",
            x.shape
        );
        Ok(Self {
            table: x.data.clone(),
            width: x.shape[1],
        })
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.table[i * self.width..(i + 1) * self.width]
    }
}

/// Category codes, as learned on training payments: 0 for a value training
/// never saw, or for a column the network was trained without.
struct Codes {
    format: [usize; PaymentFormat::ALL.len()],
    paid: [usize; Currency::ALL.len()],
    received: [usize; Currency::ALL.len()],
    hour: [usize; 24],
    weekday: [usize; 8],
}

impl Codes {
    fn new(card: &NetworkCard) -> Result<Self> {
        let code = |column: &str, value: &str| -> Result<usize> {
            if card.dropped.iter().any(|d| d == column) {
                return Ok(0);
            }
            let vocab = card
                .vocab
                .get(column)
                .with_context(|| format!("no vocabulary for {column}"))?;
            Ok(vocab.iter().position(|v| v == value).map_or(0, |i| i + 1))
        };
        let mut c = Self {
            format: [0; PaymentFormat::ALL.len()],
            paid: [0; Currency::ALL.len()],
            received: [0; Currency::ALL.len()],
            hour: [0; 24],
            weekday: [0; 8],
        };
        for (i, f) in PaymentFormat::ALL.iter().enumerate() {
            c.format[i] = code("payment_format", f.name())?;
        }
        for (i, x) in Currency::ALL.iter().enumerate() {
            c.paid[i] = code("payment_currency", x.name())?;
            c.received[i] = code("receiving_currency", x.name())?;
        }
        for (h, slot) in c.hour.iter_mut().enumerate() {
            *slot = code("hour", &h.to_string())?;
        }
        // weekdays are 1 (Monday) to 7; slot 0 stays unused
        for (d, slot) in c.weekday.iter_mut().enumerate().skip(1) {
            *slot = code("weekday", &d.to_string())?;
        }
        Ok(c)
    }

    fn of(&self, row: &Row) -> [usize; 5] {
        let (hour, weekday) = hour_and_weekday(row.ts);
        let format = row
            .format
            .and_then(|f| PaymentFormat::ALL.iter().position(|&x| x == f))
            .map_or(0, |i| self.format[i]);
        let currency = |table: &[usize], c: Option<Currency>| {
            c.and_then(|c| Currency::ALL.iter().position(|&x| x == c))
                .map_or(0, |i| table[i])
        };
        [
            format,
            currency(&self.paid, row.paid_currency),
            currency(&self.received, row.received_currency),
            self.hour[hour as usize],
            self.weekday[weekday as usize],
        ]
    }
}

/// A trained network, ready to score.
pub struct Network {
    card: NetworkCard,
    graph: Graph,
    /// For each graph input, its position in `Features::NAMES`.
    graph_at: Vec<usize>,
    codes: Codes,
    embed: Vec<Embedding>,
    enc0: Linear,
    enc1: Linear,
    /// Hop-2 messages: one for payments into W and one for payments out of
    /// it when directional, else one for both.
    msg2: Vec<Linear>,
    node2: Linear,
    msg1: Vec<Linear>,
    near: Option<(Linear, Linear)>,
    port: Option<(Embedding, Embedding)>,
    own_graph: Option<Linear>,
    head: [Linear; 3],
}

impl Network {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("network.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let card: NetworkCard =
            serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
        let weights = safetensors::read(&dir.join("network.safetensors"))?;
        Self::new(card, &weights)
    }

    fn new(card: NetworkCard, t: &HashMap<String, Tensor>) -> Result<Self> {
        ensure!(
            card.format == FORMAT,
            "network format {:?}, expected {FORMAT}",
            card.format
        );
        ensure!(
            card.ks.len() == 2,
            "only two-hop networks are supported, this one has {} hops",
            card.ks.len()
        );
        let (k1, k2) = (card.ks[0], card.ks[1]);
        ensure!(
            (1..=CAPACITY).contains(&k1) && (1..=k1).contains(&k2),
            "neighbour counts {:?} need 1 ≤ k2 ≤ k1 ≤ {CAPACITY}",
            card.ks
        );
        ensure!(
            card.numeric.names == NUMERIC,
            "numeric inputs {:?} are not the ones this scorer computes",
            card.numeric.names
        );
        ensure!(
            card.categorical == CATEGORICAL,
            "categorical inputs {:?} are not the ones this scorer computes",
            card.categorical
        );
        let graph = match card.options.graph.as_str() {
            "none" => Graph::None,
            "own" => Graph::Own,
            "all" => Graph::All,
            other => bail!("unknown graph option {other:?}"),
        };
        let graph_at = match (&card.graph, graph) {
            (_, Graph::None) => Vec::new(),
            (Some(g), _) => g
                .names
                .iter()
                .map(|n| {
                    Features::NAMES
                        .iter()
                        .position(|x| x == n)
                        .with_context(|| format!("the graph engine has no feature {n}"))
                })
                .collect::<Result<_>>()?,
            (None, _) => {
                bail!("the network reads graph features but the card has no transform for them")
            }
        };
        let o = &card.options;
        let dim = card.dim;
        let pooled = 2 * dim + 1;
        let port = if o.ports { PORT_DIM } else { 0 };
        let g = graph_at.len();

        let mut embed = Vec::new();
        let mut embedded = 0;
        for (j, c) in CATEGORICAL.iter().enumerate() {
            let rows = card
                .vocab
                .get(*c)
                .with_context(|| format!("no vocabulary for {c}"))?
                .len()
                + 1;
            let e = Embedding::load(t, &format!("encode.embed.{j}"), rows)?;
            embedded += e.width;
            embed.push(e);
        }
        let encoded_inputs = NUMERIC.len() + if graph == Graph::All { g } else { 0 } + embedded;
        let enc0 = Linear::load(t, "encode.mlp.0", encoded_inputs, dim)?;
        let enc1 = Linear::load(t, "encode.mlp.2", dim, dim)?;

        let width2 = dim + 1 + 2 + port;
        let width1 = dim + 1 + 1 + port + dim;
        let (msg2, msg1) = if o.directional {
            (
                vec![
                    Linear::load(t, "deep_msg.2.0.0", width2, dim)?,
                    Linear::load(t, "deep_msg.2.1.0", width2, dim)?,
                ],
                vec![
                    Linear::load(t, "msg1.0.0", width1, dim)?,
                    Linear::load(t, "msg1.1.0", width1, dim)?,
                ],
            )
        } else {
            (
                vec![Linear::load(t, "deep_msg.2.0", width2, dim)?],
                vec![Linear::load(t, "msg1.0", width1, dim)?],
            )
        };
        let node2 = Linear::load(
            t,
            "deep_node.2.0",
            if o.directional { 2 * pooled } else { pooled },
            dim,
        )?;
        let near = if o.edge_update {
            Some((
                Linear::load(t, "near.0", pooled, dim)?,
                Linear::load(t, "update.0", 2 * dim, dim)?,
            ))
        } else {
            None
        };
        let port_tables = if o.ports {
            Some((
                Embedding::load(t, "port.0", k1)?,
                Embedding::load(t, "port.1", k2)?,
            ))
        } else {
            None
        };
        let own_graph = if graph == Graph::Own {
            Some(Linear::load(t, "graph.0", g, dim)?)
        } else {
            None
        };
        let head_in = dim + 4 * pooled + if graph == Graph::Own { dim } else { 0 };
        let head = [
            Linear::load(t, "head.0", head_in, 2 * dim)?,
            Linear::load(t, "head.3", 2 * dim, dim)?,
            Linear::load(t, "head.5", dim, 1)?,
        ];
        let codes = Codes::new(&card)?;
        Ok(Self {
            card,
            graph,
            graph_at,
            codes,
            embed,
            enc0,
            enc1,
            msg2,
            node2,
            msg1,
            near,
            port: port_tables,
            own_graph,
            head,
        })
    }

    pub fn card(&self) -> &NetworkCard {
        &self.card
    }

    pub fn threshold(&self) -> f64 {
        self.card.threshold
    }

    pub fn dim(&self) -> usize {
        self.card.dim
    }

    /// Whether scoring needs the graph engine's features.
    pub fn reads_graph(&self) -> bool {
        self.graph != Graph::None
    }

    /// An empty history sized for this network.
    pub fn history(&self) -> History {
        History::new(self.card.dim, self.card.window_seconds)
    }

    /// The graph features as the network reads them: log(1 + x),
    /// standardised with training statistics, in f32 as Python does it.
    fn graph_inputs(&self, f: &Features) -> Vec<f32> {
        let t = self.card.graph.as_ref().expect("checked on load");
        let values = f.values();
        self.graph_at
            .iter()
            .enumerate()
            .map(|(i, &at)| ((values[at] as f32).ln_1p() - t.mean[i]) / t.std[i])
            .collect()
    }

    /// The payment's own encoding: what it contributes wherever it is read.
    pub fn encode(&self, row: &Row, graph: Option<&Features>) -> Vec<f32> {
        let t = &self.card.numeric;
        let ratio = row.amount_received / row.amount_paid;
        let ratio = if ratio.is_nan() { 1.0 } else { ratio };
        let flag = |b: bool| if b { 1.0f64 } else { 0.0 };
        let raw = [
            row.amount_paid.ln_1p(),
            row.amount_received.ln_1p(),
            ratio.clamp(1e-6, 1e6).ln(),
            match (row.paid_currency, row.received_currency) {
                (Some(a), Some(b)) => flag(a != b),
                _ => 0.0,
            },
            match (row.src_bank, row.dst_bank) {
                (Some(a), Some(b)) => flag(a == b),
                _ => 0.0,
            },
            flag(row.src == row.dst),
        ];
        let mut x: Vec<f32> = raw
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f32 - t.mean[i]) / t.std[i])
            .collect();
        if self.graph == Graph::All {
            x.extend(self.graph_inputs(graph.expect("graph features are needed")));
        }
        for (e, code) in self.embed.iter().zip(self.codes.of(row)) {
            x.extend_from_slice(e.row(code));
        }
        let mut hidden = vec![0f32; self.card.dim];
        self.enc0.apply(&x, &mut hidden, true);
        let mut out = vec![0f32; self.card.dim];
        self.enc1.apply(&hidden, &mut out, false);
        out
    }

    fn age(&self, now: i64, then: i64) -> f32 {
        let hours = (now - then) as f64 / 3600.0;
        ((hours.max(0.0)).ln_1p() / (self.card.window_seconds as f64 / 3600.0).ln_1p()) as f32
    }

    /// Score a payment against what came before it. `graph` is the graph
    /// engine's features for this payment (needed when `reads_graph`).
    /// Returns the probability and the payment's encoding, for
    /// `History::add` afterwards.
    pub fn score(&self, history: &History, row: &Row, graph: Option<&Features>) -> (f64, Vec<f32>) {
        let mut s = Scratch::new(self);
        self.score_with(history, row, graph, &mut s)
    }

    fn score_with(
        &self,
        history: &History,
        row: &Row,
        graph: Option<&Features>,
        s: &mut Scratch,
    ) -> (f64, Vec<f32>) {
        let dim = self.card.dim;
        let (k1, k2) = (self.card.ks[0], self.card.ks[1]);
        let pooled = 2 * dim + 1;
        let (u, v) = (row.src, row.dst);
        let oldest = row.ts - self.card.window_seconds;
        let own = self.encode(row, graph);
        let o = &self.card.options;

        // hop 1: into U, out of U, into V, out of V
        s.summaries.clear();
        s.m1.clear();
        let mut counts = [0usize; 4];
        for (d, count) in counts.iter_mut().enumerate() {
            let account = if d < 2 { u } else { v };
            let outgoing = d % 2 == 1;
            let other = if d < 2 { v } else { u };
            history.recent(account, outgoing, k1, oldest, &mut s.list);
            let list = std::mem::take(&mut s.list);
            let fars: Vec<u32> = list
                .iter()
                .map(|&q| {
                    let p = history.get(q).expect("listed");
                    if outgoing { p.dst } else { p.src }
                })
                .collect();
            let ports = ports(&fars);
            for (j, &q) in list.iter().enumerate() {
                let p = history.get(q).expect("listed");
                let far = fars[j];
                let w = self.summary(history, far, u, v, row.ts, oldest, k2, s);
                s.x.clear();
                s.x.extend_from_slice(p.encoding);
                s.x.push(self.age(row.ts, p.ts));
                s.x.push(if far == other { 1.0 } else { 0.0 });
                if let Some((p1, _)) = &self.port {
                    s.x.extend_from_slice(p1.row(ports[j]));
                }
                s.x.extend_from_slice(&s.summaries[w].1);
                let msg = &self.msg1[if o.directional { d % 2 } else { 0 }];
                let at = s.m1.len();
                s.m1.resize(at + dim, 0.0);
                msg.apply(&s.x, &mut s.m1[at..], true);
            }
            *count = list.len();
            s.list = list;
        }
        let starts = [
            0,
            counts[0],
            counts[0] + counts[1],
            counts[0] + counts[1] + counts[2],
        ];

        if let Some((near, update)) = &self.near {
            // each hop-1 payment, read with what its own account (U or V) did
            let mut sides = vec![vec![0f32; dim]; 2];
            for (side, out) in sides.iter_mut().enumerate() {
                let from = starts[2 * side];
                let to = from + counts[2 * side] + counts[2 * side + 1];
                let mut p = vec![0f32; pooled];
                pool(&s.m1[from * dim..to * dim], dim, &mut p);
                near.apply(&p, out, true);
            }
            let mut x = vec![0f32; 2 * dim];
            let mut delta = vec![0f32; dim];
            for (d, (&start, &count)) in starts.iter().zip(&counts).enumerate() {
                for j in 0..count {
                    let at = (start + j) * dim;
                    x[..dim].copy_from_slice(&s.m1[at..at + dim]);
                    x[dim..].copy_from_slice(&sides[d / 2]);
                    update.apply(&x, &mut delta, true);
                    for (m, dd) in s.m1[at..at + dim].iter_mut().zip(&delta) {
                        *m += dd;
                    }
                }
            }
        }

        let mut head_in = Vec::with_capacity(self.head[0].inputs);
        head_in.extend_from_slice(&own);
        let mut p = vec![0f32; pooled];
        for d in 0..4 {
            pool(
                &s.m1[starts[d] * dim..(starts[d] + counts[d]) * dim],
                dim,
                &mut p,
            );
            head_in.extend_from_slice(&p);
        }
        if let Some(g) = &self.own_graph {
            let mut out = vec![0f32; dim];
            g.apply(
                &self.graph_inputs(graph.expect("graph features are needed")),
                &mut out,
                true,
            );
            head_in.extend_from_slice(&out);
        }
        let mut h0 = vec![0f32; self.head[0].outputs()];
        self.head[0].apply(&head_in, &mut h0, true);
        let mut h1 = vec![0f32; self.head[1].outputs()];
        self.head[1].apply(&h0, &mut h1, true);
        let mut logit = [0f32];
        self.head[2].apply(&h1, &mut logit, false);
        let prob = 1.0 / (1.0 + (-f64::from(logit[0])).exp());
        (prob, own)
    }

    /// The summary of hop-1 account `w`, from its own recent payments (hop
    /// 2), computed once per scored payment. Returns its index in
    /// `s.summaries`.
    #[allow(clippy::too_many_arguments)]
    fn summary(
        &self,
        history: &History,
        w: u32,
        u: u32,
        v: u32,
        now: i64,
        oldest: i64,
        k2: usize,
        s: &mut Scratch,
    ) -> usize {
        if let Some(i) = s.summaries.iter().position(|(a, _)| *a == w) {
            return i;
        }
        let dim = self.card.dim;
        let o = &self.card.options;
        let mut pooled_parts: Vec<f32> = Vec::with_capacity(2 * (2 * dim + 1));
        let mut all = Vec::new(); // both directions, when not directional
        let mut list = Vec::new();
        let mut x = Vec::with_capacity(dim + 3 + PORT_DIM);
        for outgoing in [false, true] {
            history.recent(w, outgoing, k2, oldest, &mut list);
            let fars: Vec<u32> = list
                .iter()
                .map(|&q| {
                    let p = history.get(q).expect("listed");
                    if outgoing { p.dst } else { p.src }
                })
                .collect();
            let ports = ports(&fars);
            let msg = &self.msg2[if o.directional {
                usize::from(outgoing)
            } else {
                0
            }];
            let mut m = vec![0f32; list.len() * dim];
            for (j, &q) in list.iter().enumerate() {
                let p = history.get(q).expect("listed");
                x.clear();
                x.extend_from_slice(p.encoding);
                x.push(self.age(now, p.ts));
                x.push(if fars[j] == u { 1.0 } else { 0.0 });
                x.push(if fars[j] == v { 1.0 } else { 0.0 });
                if let Some((_, p2)) = &self.port {
                    x.extend_from_slice(p2.row(ports[j]));
                }
                msg.apply(&x, &mut m[j * dim..(j + 1) * dim], true);
            }
            if o.directional {
                let mut p = vec![0f32; 2 * dim + 1];
                pool(&m, dim, &mut p);
                pooled_parts.extend_from_slice(&p);
            } else {
                all.extend_from_slice(&m);
            }
        }
        if !o.directional {
            pooled_parts.resize(2 * dim + 1, 0.0);
            pool(&all, dim, &mut pooled_parts);
        }
        let mut out = vec![0f32; dim];
        self.node2.apply(&pooled_parts, &mut out, true);
        s.summaries.push((w, out));
        s.summaries.len() - 1
    }
}

/// Mean, max and log(1 + count) of `rows` (each `dim` wide, never negative:
/// they come out of a ReLU), as `masked_pool` in Python.
fn pool(rows: &[f32], dim: usize, out: &mut [f32]) {
    let n = rows.len() / dim;
    out.fill(0.0);
    for r in rows.chunks_exact(dim) {
        for i in 0..dim {
            out[i] += r[i];
            out[dim + i] = out[dim + i].max(r[i]);
        }
    }
    let denominator = n.max(1) as f32;
    for x in &mut out[..dim] {
        *x /= denominator;
    }
    out[2 * dim] = (n as f32).ln_1p();
}

/// Port numbers within a list, oldest first: the first account to appear gets
/// 0, the next new one 1, and a repeat gets its account's number.
fn ports(fars: &[u32]) -> Vec<usize> {
    let mut seen: Vec<u32> = Vec::with_capacity(fars.len());
    fars.iter()
        .map(|f| match seen.iter().position(|x| x == f) {
            Some(i) => i,
            None => {
                seen.push(*f);
                seen.len() - 1
            }
        })
        .collect()
}

/// Buffers reused while scoring one payment.
struct Scratch {
    list: Vec<u64>,
    x: Vec<f32>,
    m1: Vec<f32>,
    summaries: Vec<(u32, Vec<f32>)>,
}

impl Scratch {
    fn new(n: &Network) -> Self {
        Self {
            list: Vec::with_capacity(CAPACITY),
            x: Vec::with_capacity(4 * n.card.dim),
            m1: Vec::with_capacity(4 * CAPACITY * n.card.dim),
            summaries: Vec::with_capacity(4 * CAPACITY),
        }
    }
}

/// A network with its history: score a payment, then remember it.
pub struct Live {
    pub network: Network,
    pub history: History,
    scratch: Scratch,
}

impl std::fmt::Debug for Live {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Live")
            .field("dim", &self.network.dim())
            .field("ks", &self.network.card().ks)
            .field("added", &self.history.added())
            .field("stored", &self.history.stored())
            .finish()
    }
}

impl Live {
    pub fn new(network: Network) -> Self {
        let history = network.history();
        let scratch = Scratch::new(&network);
        Self {
            network,
            history,
            scratch,
        }
    }

    pub fn load(dir: &Path) -> Result<Self> {
        Ok(Self::new(Network::load(dir)?))
    }

    /// Score the payment, then add it to the history.
    pub fn score(&mut self, row: &Row, graph: Option<&Features>) -> f64 {
        let (p, encoding) = self
            .network
            .score_with(&self.history, row, graph, &mut self.scratch);
        self.history.add(row.ts, row.src, row.dst, &encoding);
        p
    }

    /// Add a payment without scoring it (warming up on history).
    pub fn remember(&mut self, row: &Row, graph: Option<&Features>) {
        let encoding = self.network.encode(row, graph);
        self.history.add(row.ts, row.src, row.dst, &encoding);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ports_follow_first_appearance() {
        assert_eq!(ports(&[7, 3, 7, 9, 3]), vec![0, 1, 0, 2, 1]);
        assert!(ports(&[]).is_empty());
    }

    #[test]
    fn pooling_matches_python() {
        let rows = [1.0, 0.0, 3.0, 4.0];
        let mut out = [0f32; 5];
        pool(&rows, 2, &mut out);
        assert_eq!(out[..4], [2.0, 2.0, 3.0, 4.0]);
        assert_eq!(out[4], 2f32.ln_1p());
        pool(&[], 2, &mut out);
        assert_eq!(out, [0.0; 5], "nothing to pool gives zeros");
    }

    #[test]
    fn dot_any_length() {
        for n in [0, 1, 7, 8, 9, 71, 134] {
            let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
            let b: Vec<f32> = (0..n).map(|i| 1.0 - i as f32 * 0.25).collect();
            let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!(
                (dot(&a, &b) - want).abs() <= 1e-3 * want.abs().max(1.0),
                "n = {n}"
            );
        }
    }
}
