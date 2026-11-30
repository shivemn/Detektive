//! What the network remembers between payments: for every account, its last
//! few payments in and out, and for every payment still inside the window,
//! when it happened, between whom, and its encoding.
//!
//! This is the live version of `detektive_ml.gnn.sampler`. The sampler looks
//! a payment's neighbourhood up in the whole sorted file; here the
//! neighbourhood is whatever came before, because a payment is only added
//! after it has been scored. Read as of a payment, the two give the same
//! lists, which `tests/network_parity.rs` checks.
//!
//! A payment's encoding (the network's first layer, applied to the payment's
//! own features) is stored rather than its raw features. Every payment is
//! read again by up to dozens of later payments, so encoding it once, when it
//! arrives, saves most of the work at the price of `dim` floats each.

use std::collections::VecDeque;

/// Most payments kept per account and direction. The network reads at most
/// this many (`ks[0]`, 8 for the trained networks).
pub const CAPACITY: usize = 8;

#[derive(Clone, Copy, Default)]
struct Ring {
    seq: [u64; CAPACITY],
    len: u8,
    next: u8,
}

impl Ring {
    fn push(&mut self, seq: u64) {
        self.seq[self.next as usize] = seq;
        self.next = ((self.next as usize + 1) % CAPACITY) as u8;
        self.len = (self.len + 1).min(CAPACITY as u8);
    }

    /// Newest first.
    fn newest(&self) -> impl Iterator<Item = u64> + '_ {
        (1..=self.len as usize)
            .map(move |i| self.seq[(self.next as usize + CAPACITY - i) % CAPACITY])
    }
}

#[derive(Clone, Copy, Default)]
struct Account {
    into: Ring,
    out: Ring,
}

/// One payment as the network reads it back.
#[derive(Debug, Clone, Copy)]
pub struct Stored<'a> {
    pub ts: i64,
    pub src: u32,
    pub dst: u32,
    pub encoding: &'a [f32],
}

/// Payments are stored in blocks of this many, and a block is dropped as a
/// whole once its newest payment has left the window. Memory stays close to
/// what the window holds, without moving stored payments around.
const BLOCK: usize = 4096;

struct Block {
    ts: Vec<i64>,
    src: Vec<u32>,
    dst: Vec<u32>,
    encoding: Vec<f32>,
    newest: i64,
}

impl Block {
    fn new(dim: usize) -> Self {
        Self {
            ts: Vec::with_capacity(BLOCK),
            src: Vec::with_capacity(BLOCK),
            dst: Vec::with_capacity(BLOCK),
            encoding: Vec::with_capacity(BLOCK * dim),
            newest: i64::MIN,
        }
    }
}

pub struct History {
    dim: usize,
    window: i64,
    accounts: Vec<Account>,
    blocks: VecDeque<Block>,
    /// Sequence number of the first payment in the first block.
    base: u64,
    added: u64,
}

impl History {
    pub fn new(dim: usize, window: i64) -> Self {
        Self {
            dim,
            window,
            accounts: Vec::new(),
            blocks: VecDeque::new(),
            base: 0,
            added: 0,
        }
    }

    /// Payments added so far.
    pub fn added(&self) -> u64 {
        self.added
    }

    /// Payments currently stored (whole blocks: at most one block more than
    /// the window holds).
    pub fn stored(&self) -> usize {
        (self.added - self.base) as usize
    }

    /// Accounts seen so far (the highest account index, plus one).
    pub fn accounts(&self) -> usize {
        self.accounts.len()
    }

    /// Bytes held, roughly: stored payments and per-account rings.
    pub fn bytes(&self) -> usize {
        self.blocks.len() * BLOCK * (8 + 4 + 4 + 4 * self.dim)
            + self.accounts.capacity() * std::mem::size_of::<Account>()
    }

    pub fn get(&self, seq: u64) -> Option<Stored<'_>> {
        if seq >= self.added {
            return None;
        }
        let i = usize::try_from(seq.checked_sub(self.base)?).ok()?;
        let b = &self.blocks[i / BLOCK];
        let j = i % BLOCK;
        Some(Stored {
            ts: b.ts[j],
            src: b.src[j],
            dst: b.dst[j],
            encoding: &b.encoding[j * self.dim..(j + 1) * self.dim],
        })
    }

    /// The last `k` payments into (or out of) `account` at or after time
    /// `oldest`, oldest first, written into `out` as sequence numbers.
    pub fn recent(&self, account: u32, outgoing: bool, k: usize, oldest: i64, out: &mut Vec<u64>) {
        out.clear();
        let Some(a) = self.accounts.get(account as usize) else {
            return;
        };
        let ring = if outgoing { &a.out } else { &a.into };
        for seq in ring.newest().take(k) {
            match self.get(seq) {
                Some(p) if p.ts >= oldest => out.push(seq),
                _ => break, // older ones are older still, or gone
            }
        }
        out.reverse();
    }

    /// Add a payment after it has been scored. Blocks whose payments have all
    /// left the window are dropped.
    pub fn add(&mut self, ts: i64, src: u32, dst: u32, encoding: &[f32]) -> u64 {
        assert_eq!(encoding.len(), self.dim, "encoding of the wrong width");
        let seq = self.added;
        if self.blocks.back().is_none_or(|b| b.ts.len() == BLOCK) {
            self.blocks.push_back(Block::new(self.dim));
        }
        let b = self.blocks.back_mut().expect("just made sure");
        b.ts.push(ts);
        b.src.push(src);
        b.dst.push(dst);
        b.encoding.extend_from_slice(encoding);
        b.newest = b.newest.max(ts);
        self.added += 1;
        let need = src.max(dst) as usize + 1;
        if self.accounts.len() < need {
            self.accounts.resize(need, Account::default());
        }
        self.accounts[src as usize].out.push(seq);
        self.accounts[dst as usize].into.push(seq);
        // a payment can only be read while it is inside the window
        let before = ts - self.window;
        while self.blocks.len() > 1 && self.blocks[0].newest < before {
            self.blocks.pop_front();
            self.base += BLOCK as u64;
        }
        seq
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_last_few_each_way() {
        let mut h = History::new(1, 1000);
        for i in 0..12 {
            h.add(i, 1, 2, &[i as f32]);
        }
        h.add(20, 2, 1, &[99.0]);
        let mut out = Vec::new();
        h.recent(1, true, 8, 0, &mut out);
        assert_eq!(out, (4..12).collect::<Vec<u64>>(), "last 8, oldest first");
        h.recent(1, true, 3, 0, &mut out);
        assert_eq!(out, vec![9, 10, 11]);
        h.recent(1, false, 8, 0, &mut out);
        assert_eq!(out, vec![12]);
        assert_eq!(h.get(12).unwrap().encoding, &[99.0]);
        h.recent(2, true, 8, 0, &mut out);
        assert_eq!(out, vec![12]);
        h.recent(7, true, 8, 0, &mut out);
        assert!(out.is_empty(), "an account never seen");
    }

    #[test]
    fn honours_the_window() {
        let mut h = History::new(1, 1000);
        for t in [0, 500, 900, 1600] {
            h.add(t, 1, 2, &[0.0]);
        }
        let mut out = Vec::new();
        h.recent(1, true, 8, 1600 - 1000, &mut out);
        assert_eq!(out, vec![2, 3]);
    }

    #[test]
    fn self_transfers_go_both_ways() {
        let mut h = History::new(1, 10);
        h.add(0, 5, 5, &[1.0]);
        let mut out = Vec::new();
        h.recent(5, true, 8, 0, &mut out);
        assert_eq!(out, vec![0]);
        h.recent(5, false, 8, 0, &mut out);
        assert_eq!(out, vec![0]);
    }

    #[test]
    fn drops_what_left_the_window() {
        let mut h = History::new(2, 100);
        for t in 0..200_000i64 {
            h.add(t, (t % 50) as u32, 50 + (t % 7) as u32, &[t as f32, 0.0]);
        }
        assert!(
            h.stored() < 140_000,
            "old payments are dropped: {}",
            h.stored()
        );
        assert_eq!(h.added(), 200_000);
        assert!(h.get(0).is_none());
        let p = h.get(199_999).unwrap();
        assert_eq!((p.ts, p.encoding[0]), (199_999, 199_999.0));
        let mut out = Vec::new();
        h.recent(49, true, 8, 199_999 - 100, &mut out);
        assert_eq!(out, vec![199_899, 199_949, 199_999]);
    }
}
