//! Sharded state key definitions for TempoDB MVCC.

use tempodb_primitives::checksum::{fast_hash_addr, fast_hash_slot};
use tempodb_primitives::types::{Address, U256};

/// Fixed number of independent MVCC memory shards (power of two).
pub const NUM_SHARDS: usize = 16;

const KEY_HASH_SEED_ACCOUNT: u64 = 0x7e39_0db1_5a1d_4c29;
const KEY_HASH_SEED_SLOT: u64 = 0xe00e_7408_2557_303c;

/// Canonical state key tracked by the per-block MVCC table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StateKey {
    Account(Address),
    Slot(Address, U256),
}

impl Default for StateKey {
    #[inline]
    fn default() -> Self {
        Self::Account(Address::ZERO)
    }
}

/// Deterministic 64-bit hash for a [StateKey].
#[inline]
pub fn key_hash(key: &StateKey) -> u64 {
    match key {
        StateKey::Account(addr) => fast_hash_addr(KEY_HASH_SEED_ACCOUNT, addr),
        StateKey::Slot(addr, slot) => fast_hash_slot(KEY_HASH_SEED_SLOT, addr, slot),
    }
}

/// Deterministic shard index in 0..NUM_SHARDS (0..16) for a [StateKey].
#[inline]
pub fn shard_of(key: &StateKey) -> usize {
    (key_hash(key) as usize) & (NUM_SHARDS - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_of_is_deterministic_and_bounded() {
        let mut counts = [0usize; NUM_SHARDS];
        for i in 0u64..1024 {
            let k_acc = StateKey::Account(Address::from_u64(i));
            let s1 = shard_of(&k_acc);
            let s2 = shard_of(&k_acc);
            assert_eq!(s1, s2);
            assert!(s1 < NUM_SHARDS);
            counts[s1] += 1;

            let k_slot = StateKey::Slot(Address::from_u64(i), U256::from_u64(i.wrapping_mul(31)));
            let ss1 = shard_of(&k_slot);
            let ss2 = shard_of(&k_slot);
            assert_eq!(ss1, ss2);
            assert!(ss1 < NUM_SHARDS);
            counts[ss1] += 1;
        }
        for c in counts {
            assert!(c > 0);
        }
    }
}
