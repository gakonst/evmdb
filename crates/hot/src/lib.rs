#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod code_cache;
pub mod overlay;
pub mod sharded;
pub mod table;

pub use code_cache::CodeCache;
pub use overlay::{BlockOverlay, PendingAccount, PendingNdbSlot, PendingSlot};
pub use sharded::{HOT_SHARDS, HotShard, ShardedHotStats, ShardedHotTable};
pub use table::{HotAccountTable, HotLookup, HotSlotTable};

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::Ordering;
    use tempodb_primitives::{Account, Address, Error, H256, Refusal, U256, keccak256};

    #[test]
    fn hot_tables_mlp_batch_negative_cache_and_clock_eviction() {
        let mut accs = HotAccountTable::with_capacity_pow2(128);
        let a1 = Address::from_u64(1);
        let a2 = Address::from_u64(2);
        let a3 = Address::from_u64(3);

        assert_eq!(accs.get(&a1), HotLookup::Miss);
        accs.insert(
            a1,
            Some(Account {
                nonce: 5,
                ..Account::EMPTY
            }),
            false,
        )
        .unwrap();
        accs.insert(a2, None, false).unwrap();
        assert_eq!(
            accs.get(&a1),
            HotLookup::Present(Account {
                nonce: 5,
                ..Account::EMPTY
            })
        );
        assert_eq!(accs.get(&a2), HotLookup::Absent);
        assert_eq!(accs.get(&a3), HotLookup::Miss);

        // Force CLOCK eviction over 128-slot table with clean entries.
        for i in 10u64..300 {
            accs.insert(
                Address::from_u64(i),
                Some(Account {
                    nonce: i,
                    ..Account::EMPTY
                }),
                false,
            )
            .unwrap();
        }
        assert!(accs.len() <= accs.capacity());

        // Slot batch MLP lookup.
        let mut slots = HotSlotTable::with_capacity_pow2(256);
        let mut keys = Vec::new();
        for i in 0u64..64 {
            let k = (Address::from_u64(i & 7), U256::from_u64(i));
            slots
                .insert(k.0, k.1, U256::from_u64(i + 1), false)
                .unwrap();
            keys.push(k);
        }
        let mut out = vec![HotLookup::Miss; 64];
        slots.get_batch(&keys, &mut out);
        for (i, r) in out.iter().enumerate() {
            assert_eq!(*r, HotLookup::Present(U256::from_u64(i as u64 + 1)));
        }
    }

    #[test]
    fn sharded_hot_table_negative_cache_and_stats() {
        let mut table = ShardedHotTable::with_per_shard_capacity_pow2(64, 64);
        let present_addr = Address::from_u64(100);
        let absent_addr = Address::from_u64(200);
        let miss_addr = Address::from_u64(300);
        let slot_present = U256::from_u64(1);
        let slot_absent = U256::from_u64(2);
        let slot_miss = U256::from_u64(3);

        assert!(ShardedHotTable::shard_for_account(&present_addr) < HOT_SHARDS);
        assert!(ShardedHotTable::shard_for_slot(&present_addr, &slot_present) < HOT_SHARDS);

        table
            .insert_account(
                present_addr,
                Some(Account {
                    nonce: 42,
                    ..Account::EMPTY
                }),
                false,
            )
            .unwrap();
        table.insert_account(absent_addr, None, false).unwrap();
        table
            .insert_slot(present_addr, slot_present, U256::from_u64(999), false)
            .unwrap();
        // Zero value records a negative cache entry (HotLookup::Absent).
        table
            .insert_slot(present_addr, slot_absent, U256::ZERO, false)
            .unwrap();

        assert_eq!(
            table.get_account(&present_addr),
            HotLookup::Present(Account {
                nonce: 42,
                ..Account::EMPTY
            })
        );
        assert_eq!(table.get_account(&absent_addr), HotLookup::Absent);
        assert_eq!(table.get_account(&miss_addr), HotLookup::Miss);

        assert_eq!(
            table.get_slot(&present_addr, &slot_present),
            HotLookup::Present(U256::from_u64(999))
        );
        assert_eq!(
            table.get_slot(&present_addr, &slot_absent),
            HotLookup::Absent
        );
        assert_eq!(table.get_slot(&present_addr, &slot_miss), HotLookup::Miss);

        let stats = table.stats();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.neg_hits, 2);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.live_accounts, 2);
        assert_eq!(stats.live_slots, 2);
        assert_eq!(stats.account_capacity, HOT_SHARDS * 64);
        assert_eq!(stats.slot_capacity, HOT_SHARDS * 64);
    }

    #[test]
    fn sharded_hot_table_16_thread_parallel_disjoint_shards() {
        let mut table = ShardedHotTable::with_per_shard_capacity_pow2(256, 256);

        // Pre-partition keys by shard so each of the 16 threads owns strictly disjoint shards.
        let mut acct_by_shard: [Vec<(Address, u64)>; HOT_SHARDS] =
            core::array::from_fn(|_| Vec::new());
        let mut slot_by_shard: [Vec<(Address, U256, U256)>; HOT_SHARDS] =
            core::array::from_fn(|_| Vec::new());

        for i in 1u64..=1024 {
            let addr = Address::from_u64(i);
            let a_shard = ShardedHotTable::shard_for_account(&addr);
            if acct_by_shard[a_shard].len() < 48 {
                acct_by_shard[a_shard].push((addr, i));
            }
            let slot = U256::from_u64(i * 17);
            let s_shard = ShardedHotTable::shard_for_slot(&addr, &slot);
            if slot_by_shard[s_shard].len() < 48 {
                let val = if i % 4 == 0 {
                    U256::ZERO
                } else {
                    U256::from_u64(i * 100 + 7)
                };
                slot_by_shard[s_shard].push((addr, slot, val));
            }
        }

        std::thread::scope(|scope| {
            let shards = table.shards_mut();
            for ((shard_idx, shard), (accts, slots)) in shards
                .iter_mut()
                .enumerate()
                .zip(acct_by_shard.iter().zip(slot_by_shard.iter()))
            {
                scope.spawn(move || {
                    for &(addr, nonce) in accts {
                        let acct = if nonce % 5 == 0 {
                            None
                        } else {
                            Some(Account {
                                nonce,
                                ..Account::EMPTY
                            })
                        };
                        shard.insert_account(addr, acct, false).unwrap();
                    }
                    for &(addr, slot, val) in slots {
                        shard.insert_slot(addr, slot, val, false).unwrap();
                    }

                    // Verify every inserted account and slot on this shard.
                    for &(addr, nonce) in accts {
                        let expected = if nonce % 5 == 0 {
                            HotLookup::Absent
                        } else {
                            HotLookup::Present(Account {
                                nonce,
                                ..Account::EMPTY
                            })
                        };
                        assert_eq!(shard.get_account(&addr), expected);
                    }
                    for &(addr, slot, val) in slots {
                        let expected = if val.is_zero() {
                            HotLookup::Absent
                        } else {
                            HotLookup::Present(val)
                        };
                        assert_eq!(shard.get_slot(&addr, &slot), expected);
                    }

                    assert_eq!(
                        shard.seq.load(Ordering::Relaxed) as usize,
                        accts.len() + slots.len(),
                        "shard {shard_idx} seq mismatch"
                    );
                });
            }
        });

        let total_accts: usize = acct_by_shard.iter().map(Vec::len).sum();
        let total_slots: usize = slot_by_shard.iter().map(Vec::len).sum();
        let stats = table.stats();
        assert_eq!(stats.live_accounts, total_accts);
        assert_eq!(stats.live_slots, total_slots);
        assert_eq!(
            stats.hits + stats.neg_hits,
            (total_accts + total_slots) as u64
        );
        assert_eq!(stats.misses, 0);
        assert!(stats.neg_hits > 0);
    }

    #[test]
    fn code_cache_insert_get_idempotent_and_full_refusal() {
        let mut cache = CodeCache::with_capacity(16, 128);
        assert!(cache.is_empty());
        assert_eq!(cache.capacity(), 16);
        assert_eq!(cache.arena_capacity(), 128);

        let code1 = [0x60u8, 0x80, 0x60, 0x40, 0x52];
        let hash1 = keccak256(&code1);
        assert_eq!(cache.get(&hash1), None);

        cache.insert(hash1, &code1).unwrap();
        assert_eq!(cache.get(&hash1), Some(code1.as_slice()));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.arena_used(), code1.len());

        // Idempotent re-insert does not consume additional arena bytes or index slots.
        cache.insert(hash1, &code1).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.arena_used(), code1.len());

        // Empty bytecode with H256::ZERO key is supported.
        cache.insert(H256::ZERO, &[]).unwrap();
        assert_eq!(cache.get(&H256::ZERO), Some(&[][..]));
        assert_eq!(cache.len(), 2);

        // Arena full refusal.
        let big = [0xaau8; 124];
        let big_hash = keccak256(&big);
        let err = cache.insert(big_hash, &big).unwrap_err();
        assert_eq!(
            err,
            Error::Refusal(Refusal::Full {
                resource: "code_cache_arena",
                capacity: 128,
            })
        );
        assert_eq!(cache.get(&big_hash), None);

        // Index full refusal (index_cap=16 => max_entries=12).
        let mut idx_cache = CodeCache::with_capacity(16, 4096);
        for i in 0u64..12 {
            let payload = i.to_le_bytes();
            let h = keccak256(&payload);
            idx_cache.insert(h, &payload).unwrap();
            assert_eq!(idx_cache.get(&h), Some(payload.as_slice()));
        }
        let overflow_payload = 999u64.to_le_bytes();
        let overflow_hash = keccak256(&overflow_payload);
        let err = idx_cache
            .insert(overflow_hash, &overflow_payload)
            .unwrap_err();
        assert_eq!(
            err,
            Error::Refusal(Refusal::Full {
                resource: "code_cache_index",
                capacity: 12,
            })
        );

        idx_cache.clear();
        assert!(idx_cache.is_empty());
        assert_eq!(idx_cache.arena_used(), 0);
        idx_cache.insert(overflow_hash, &overflow_payload).unwrap();
        assert_eq!(
            idx_cache.get(&overflow_hash),
            Some(overflow_payload.as_slice())
        );
    }
}
