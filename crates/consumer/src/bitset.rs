//! A growable set of `u32` ids stored as bits: one bit per possible id.
//!
//! Allocate 4096-bit pages lazily. A single large ID no longer forces the
//! intervening 512 MiB of bits into memory. Dense IDs still use one bit each.
use std::collections::HashMap;

#[derive(Debug, Default)]
pub struct BitSet {
    pages: HashMap<u32, Box<[u64; 64]>>,
    len: usize,
}

impl BitSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `id`. Returns `true` if it was not there before.
    pub fn insert(&mut self, id: u32) -> bool {
        let words = self
            .pages
            .entry(id >> 12)
            .or_insert_with(|| Box::new([0; 64]));
        let word = ((id >> 6) & 63) as usize;
        let mask = 1u64 << (id & 63);
        let fresh = words[word] & mask == 0;
        if fresh {
            words[word] |= mask;
            self.len += 1;
        }
        fresh
    }

    pub fn contains(&self, id: u32) -> bool {
        self.pages
            .get(&(id >> 12))
            .is_some_and(|w| w[((id >> 6) & 63) as usize] & (1u64 << (id & 63)) != 0)
    }

    /// Number of ids in the set.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_reports_new_ids_once() {
        let mut set = BitSet::new();
        assert!(set.insert(5));
        assert!(!set.insert(5));
        assert!(set.insert(64));
        assert!(set.insert(5_000_000));
        assert_eq!(set.len(), 3);
    }

    #[test]
    fn contains_handles_ids_beyond_the_end() {
        let mut set = BitSet::new();
        set.insert(1);
        assert!(set.contains(1));
        assert!(!set.contains(2));
        assert!(!set.contains(u32::MAX));
        assert!(set.insert(u32::MAX));
        assert!(set.contains(u32::MAX));
        assert_eq!(set.pages.len(), 2);
    }

    #[test]
    fn works_at_word_boundaries() {
        let mut set = BitSet::new();
        for id in [0, 63, 64, 127, 128] {
            assert!(set.insert(id));
        }
        assert!((0..=128).all(|id| set.contains(id) == [0, 63, 64, 127, 128].contains(&id)));
    }
}
