#![allow(clippy::expect_used, clippy::unwrap_used)]

use tempodb_hot::{CodeCache, HotLookup, ShardedHotTable};
use tempodb_primitives::{
    Account, Address, AllocGuard, CountingAllocator, Error, H256, Refusal, U256, keccak256,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

#[test]
fn hot_path_zero_allocations_sharded_and_code_cache() {
    // Sanity-check that CountingAllocator is active in this test binary.
    let before = CountingAllocator::snapshot();
    let canary = Box::new(123u64);
    assert_eq!(*canary, 123);
    let after = CountingAllocator::snapshot();
    assert!(
        after.allocs > before.allocs,
        "CountingAllocator must record allocations"
    );

    // Preallocate all structures before entering the hot path.
    let mut sharded = ShardedHotTable::with_per_shard_capacity_pow2(128, 128);
    let mut code_cache = CodeCache::with_capacity(64, 4096);

    let sample_code = [
        0x60u8, 0x00, 0x35, 0x54, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xf3,
    ];
    let sample_hashes: [H256; 16] = core::array::from_fn(|i| {
        let mut buf = [0u8; 16];
        buf[0..12].copy_from_slice(&sample_code);
        buf[12..16].copy_from_slice(&(i as u32).to_le_bytes());
        keccak256(&buf)
    });
    let oversized_code = [0xfeu8; 4097];
    let oversized_hash = keccak256(&oversized_code);

    // Enter zero-allocation hot path.
    let guard = AllocGuard::enter("tempodb_hot_sharded_and_code_cache");

    for i in 1u64..=128 {
        let addr = Address::from_u64(i);
        let acct = if i % 3 == 0 {
            None
        } else {
            Some(Account {
                nonce: i,
                ..Account::EMPTY
            })
        };
        sharded.insert_account(addr, acct, false).unwrap();

        let slot = U256::from_u64(i * 31);
        let val = if i % 4 == 0 {
            U256::ZERO
        } else {
            U256::from_u64(i + 1000)
        };
        sharded.insert_slot(addr, slot, val, false).unwrap();
    }

    for i in 1u64..=128 {
        let addr = Address::from_u64(i);
        let expected_acct = if i % 3 == 0 {
            HotLookup::Absent
        } else {
            HotLookup::Present(Account {
                nonce: i,
                ..Account::EMPTY
            })
        };
        assert_eq!(sharded.get_account(&addr), expected_acct);

        let slot = U256::from_u64(i * 31);
        let expected_slot = if i % 4 == 0 {
            HotLookup::Absent
        } else {
            HotLookup::Present(U256::from_u64(i + 1000))
        };
        assert_eq!(sharded.get_slot(&addr, &slot), expected_slot);
    }

    let stats = sharded.stats();
    assert_eq!(stats.live_accounts, 128);
    assert_eq!(stats.live_slots, 128);
    assert!(stats.hits > 0 && stats.neg_hits > 0);

    for h in &sample_hashes {
        code_cache.insert(*h, &sample_code).unwrap();
        assert_eq!(code_cache.get(h), Some(sample_code.as_slice()));
    }
    assert_eq!(
        code_cache.insert(oversized_hash, &oversized_code),
        Err(Error::Refusal(Refusal::Full {
            resource: "code_cache_arena",
            capacity: 4096,
        }))
    );

    guard.assert_zero();
}
