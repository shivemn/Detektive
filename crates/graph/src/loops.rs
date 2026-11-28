//! Rings closed in any time order.
//!
//! The cycle search (`cycles.rs`) follows money: each payment of a ring has to
//! come after the one before it, so the money could have travelled the whole
//! way round. That misses rings whose payments were made in another order,
//! for instance when an account pays on before the money it is passing on has
//! arrived. Five of the 54 CYCLE attempts in HI-Small's patterns file are like
//! that.
//!
//! This search drops the time order. When a payment from A to B arrives, it
//! looks for the shortest route of payments already in the window that leads
//! from B back to A, in any order. It reports how long the ring is, counting
//! the new payment, and how many distinct shortest rings there are. Two rings
//! count as distinct when their sequences of accounts differ; repeated
//! payments between the same two accounts count once.
//!
//! It is a breadth-first search from both ends at once: forward from B over
//! payments B (and then each account reached) made, and backward from A over
//! payments A received. Each step grows whichever side has fewer accounts at
//! its edge. On a ring of length L that touches no busy account, that reads
//! about the edges of L accounts, where a search from one end alone would read
//! every account within L steps of B. As with the cycle search, a budget on
//! payments read stops a search that wanders into a hub. A stopped search
//! reports no ring and says it was stopped.
//!
//! Like the cycle search, it can see the window as it was right after an
//! earlier payment went in (`closing_as_of`), so batches can run it in
//! parallel and still get what one-by-one adding would.

use rustc_hash::FxHashMap;

use crate::graph::{Payment, WindowGraph};

/// The shortest ring a payment closes, in any time order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Loop {
    /// Payments in the shortest ring, the new one included; 0 if none.
    pub length: u32,
    /// Distinct shortest rings (by their sequence of accounts), capped at
    /// `u32::MAX`.
    pub paths: u32,
    /// The search hit its budget; `length` and `paths` are 0.
    pub truncated: bool,
}

/// Reusable state for loop searches (the visited maps are kept between calls
/// to save allocations).
#[derive(Debug)]
pub struct LoopFinder {
    max_len: usize,
    budget: u32,
    /// account -> (steps from B, shortest routes from B)
    forward: FxHashMap<u32, (u32, u64)>,
    /// account -> (steps to A, shortest routes to A)
    backward: FxHashMap<u32, (u32, u64)>,
}

impl LoopFinder {
    /// Rings of at most `max_len` payments; at most `budget` payments read
    /// per search.
    pub fn new(max_len: usize, budget: u32) -> Self {
        Self {
            max_len,
            budget,
            forward: FxHashMap::default(),
            backward: FxHashMap::default(),
        }
    }

    /// The shortest ring `p` closes in the window as it is now.
    pub fn closing(&mut self, g: &WindowGraph, p: &Payment) -> Loop {
        self.closing_as_of(g, p, g.cutoff().unwrap_or(i64::MIN), u32::MAX)
    }

    /// The shortest ring `p` closes in the window as it was right after the
    /// payment with insertion order `seq` went in, when the window started at
    /// `cutoff`.
    pub fn closing_as_of(&mut self, g: &WindowGraph, p: &Payment, cutoff: i64, seq: u32) -> Loop {
        if p.src == p.dst || self.max_len < 2 {
            return Loop::default();
        }
        // a ring of `max_len` payments is a route of max_len - 1 back
        let max_route = (self.max_len - 1) as u32;
        let (from, to) = (p.dst, p.src);
        self.forward.clear();
        self.backward.clear();
        self.forward.insert(from, (0, 1));
        self.backward.insert(to, (0, 1));
        let mut front_f = vec![from];
        let mut front_b = vec![to];
        let (mut depth_f, mut depth_b) = (0u32, 0u32);
        let mut read = 0u32;

        while depth_f + depth_b < max_route && !front_f.is_empty() && !front_b.is_empty() {
            // grow the smaller edge
            let grow_forward = front_f.len() <= front_b.len();
            let mut next = Vec::new();
            let (side, other, front, depth) = if grow_forward {
                (&mut self.forward, &self.backward, &front_f, depth_f)
            } else {
                (&mut self.backward, &self.forward, &front_b, depth_b)
            };
            let mut meeting: u64 = 0;
            for &a in front {
                let (_, routes) = side[&a];
                // distinct accounts one payment away, as of `seq`
                let mut peers: Vec<u32> = if grow_forward {
                    g.out_edges_as_of(a, cutoff, seq).map(|h| h.peer).collect()
                } else {
                    g.in_edges_as_of(a, cutoff, seq).map(|h| h.peer).collect()
                };
                read = read.saturating_add(peers.len() as u32);
                if read > self.budget {
                    return Loop {
                        truncated: true,
                        ..Loop::default()
                    };
                }
                peers.sort_unstable();
                peers.dedup();
                for b in peers {
                    match side.get_mut(&b) {
                        // reached before at this same depth: more routes to it
                        Some((d, r)) if *d == depth + 1 => *r = r.saturating_add(routes),
                        Some(_) => {}
                        None => {
                            side.insert(b, (depth + 1, routes));
                            next.push(b);
                        }
                    }
                }
            }
            // where the new edge touches the other side's accounts, the
            // routes join; every such account is at the other side's depth
            for &b in &next {
                if let Some(&(_, theirs)) = other.get(&b) {
                    meeting = meeting.saturating_add(side[&b].1.saturating_mul(theirs));
                }
            }
            if grow_forward {
                depth_f += 1;
                front_f = next;
            } else {
                depth_b += 1;
                front_b = next;
            }
            if meeting > 0 {
                return Loop {
                    length: depth_f + depth_b + 1,
                    paths: u32::try_from(meeting).unwrap_or(u32::MAX),
                    truncated: false,
                };
            }
        }
        Loop::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pay(tx: u32, ts: i64, src: u32, dst: u32) -> Payment {
        Payment {
            tx,
            ts,
            src,
            dst,
            amount: 1.0,
            format: 0,
        }
    }

    fn graph(payments: &[(i64, u32, u32)]) -> WindowGraph {
        let mut g = WindowGraph::new(1_000_000);
        for (i, &(ts, s, d)) in payments.iter().enumerate() {
            g.insert(pay(i as u32, ts, s, d));
        }
        g
    }

    #[test]
    fn a_ring_in_the_wrong_time_order_is_found() {
        // 2 -> 3 happens before 1 -> 2: no money could flow 1 -> 2 -> 3 -> 1,
        // but the three accounts still pay each other in a ring
        let mut g = graph(&[(100, 2, 3), (200, 1, 2)]);
        let closing = pay(9, 300, 3, 1);
        g.insert(closing);
        let l = LoopFinder::new(12, 1000).closing(&g, &closing);
        assert_eq!(
            l,
            Loop {
                length: 3,
                paths: 1,
                truncated: false
            }
        );
    }

    #[test]
    fn counts_distinct_shortest_rings_once_each() {
        // 1 pays 2 and 3, both pay 4 (2 twice); then 4 pays 1. The routes
        // back from 1 to 4 are 1-2-4 and 1-3-4: two rings of three
        let mut g = graph(&[(1, 1, 2), (2, 1, 3), (3, 2, 4), (4, 3, 4), (5, 2, 4)]);
        let closing = pay(9, 10, 4, 1);
        g.insert(closing);
        let l = LoopFinder::new(12, 1000).closing(&g, &closing);
        assert_eq!(l.length, 3);
        assert_eq!(l.paths, 2, "the repeated 2 -> 4 payment is the same ring");
    }

    #[test]
    fn length_limit_and_no_ring() {
        // a chain 1 -> 2 -> 3 -> 4 -> 5, closed by 5 -> 1: a ring of five
        let mut g = graph(&[(1, 1, 2), (2, 2, 3), (3, 3, 4), (4, 4, 5)]);
        let closing = pay(9, 10, 5, 1);
        g.insert(closing);
        assert_eq!(LoopFinder::new(5, 1000).closing(&g, &closing).length, 5);
        assert_eq!(
            LoopFinder::new(4, 1000).closing(&g, &closing),
            Loop::default()
        );
        let open = pay(10, 11, 5, 9);
        g.insert(open);
        assert_eq!(
            LoopFinder::new(12, 1000).closing(&g, &open),
            Loop::default()
        );
    }

    #[test]
    fn a_payment_back_and_forth_is_a_ring_of_two() {
        let mut g = graph(&[(1, 2, 1)]);
        let closing = pay(9, 10, 1, 2);
        g.insert(closing);
        let l = LoopFinder::new(12, 1000).closing(&g, &closing);
        assert_eq!((l.length, l.paths), (2, 1));
    }

    #[test]
    fn the_budget_stops_a_search() {
        // B pays 50 accounts that lead nowhere
        let mut payments: Vec<(i64, u32, u32)> = (0..50).map(|i| (i, 2, 100 + i as u32)).collect();
        payments.push((60, 7, 1)); // someone pays A, so A has an edge too
        let mut g = graph(&payments);
        let p = pay(99, 100, 1, 2);
        g.insert(p);
        let l = LoopFinder::new(12, 10).closing(&g, &p);
        assert!(l.truncated && l.length == 0);
        assert!(!LoopFinder::new(12, 10_000).closing(&g, &p).truncated);
    }

    #[test]
    fn sees_the_window_as_of_an_earlier_payment() {
        let mut g = graph(&[(1, 2, 3)]);
        let early = pay(5, 5, 1, 2);
        g.insert(early);
        let seq_early = g.last_seq();
        g.insert(pay(6, 6, 3, 1)); // arrives later; closes the ring for itself
        let mut f = LoopFinder::new(12, 1000);
        assert_eq!(
            f.closing_as_of(&g, &early, i64::MIN, seq_early),
            Loop::default()
        );
        assert_eq!(f.closing(&g, &early).length, 3, "now the ring is there");
    }
}
