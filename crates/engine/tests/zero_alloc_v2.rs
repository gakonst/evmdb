#![allow(clippy::expect_used, clippy::unwrap_used)]

use tempodb_engine::{Canary, ShardedDbConfig, ShardedTempoDb, ShardedTxSpec};
use tempodb_io::{FaultConfig, FileId, SimIo};
use tempodb_mvcc::{MvWrite, StateKey};
use tempodb_primitives::{
    Address, AllocGuard, CountingAllocator, EXPIRY_IMMORTAL, ForkPolicy, H256, U256, keccak256,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

fn make_sim_io(cfg: &ShardedDbConfig, seed: u64) -> SimIo {
    let mut sim = SimIo::new(seed, 8, 256 * 1024, FaultConfig::default()).unwrap();
    sim.create_file(FileId::DATA, 1024 * 1024).unwrap();
    sim.create_file(FileId::WAL, cfg.wal_bytes as usize)
        .unwrap();
    sim.create_file(FileId::NDB_CK0, 64 * 1024).unwrap();
    sim.create_file(FileId::NDB_CK1, 64 * 1024).unwrap();
    sim
}

fn tx_hash(b: u64, i: u32) -> H256 {
    let mut buf = [0u8; 12];
    buf[..8].copy_from_slice(&b.to_le_bytes());
    buf[8..12].copy_from_slice(&i.to_le_bytes());
    keccak256(&buf)
}

#[test]
fn sharded_tempo_db_zero_hot_path_allocations_single_thread() {
    // Confirm CountingAllocator is active in this test binary.
    let before = CountingAllocator::snapshot();
    let probe = Box::new(42u64);
    assert_eq!(*probe, 42);
    let after = CountingAllocator::snapshot();
    assert!(
        after.allocs > before.allocs,
        "CountingAllocator must be active"
    );

    // Test both EthMptKeccak (Rung 0) and FlatBinaryBlake3 + EpochDrop + StateExpiry (Rung 4)!
    for policy in [ForkPolicy::mainnet_today(), ForkPolicy::rung4_all_tips()] {
        let mut cfg = ShardedDbConfig::sim_default(policy);
        cfg.threads = 1;
        cfg.l1_flush_threshold = 16;
        cfg.l2_merge_ratio = 2;
        let sim = make_sim_io(&cfg, 7);
        let mut db = ShardedTempoDb::new(cfg, sim).unwrap();

        let fee_key = StateKey::Slot(Address::from_u64(42), U256::from_u64(0));
        let mut txs = [ShardedTxSpec::empty(0, H256::ZERO, 0); 8];

        let guard = AllocGuard::enter("sharded_tempo_db_execute_and_commit_block");
        for b in 1u64..=8 {
            let ts = 1_000 + b * 2;
            for (i, slot) in txs.iter_mut().enumerate() {
                let mut spec = ShardedTxSpec::empty(i as u32, tx_hash(b, i as u32), ts + 15);
                spec.writes[0] = (
                    StateKey::Slot(Address::from_u64(10 + i as u64), U256::from_u64(b)),
                    MvWrite::Value(U256::from_u64(b * 100 + i as u64)),
                    if i == 0 {
                        (b as u32) + 1
                    } else {
                        EXPIRY_IMMORTAL
                    },
                );
                spec.writes[1] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 2;
                *slot = spec;
            }
            let report = db.execute_and_commit_block(b, ts, b as u32, &txs).unwrap();
            assert_eq!(report.accepted_txs, 8);
        }
        guard.assert_zero();
    }

    // Also verify Canary::HotPathHeapAlloc is caught by AllocGuard!
    let mut cfg_canary = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
    cfg_canary.threads = 1;
    cfg_canary.canary = Canary::HotPathHeapAlloc;
    let mut db_canary = ShardedTempoDb::new(cfg_canary, make_sim_io(&cfg_canary, 9)).unwrap();
    let tx = [ShardedTxSpec::empty(0, tx_hash(1, 0), 1_020)];
    let g = AllocGuard::enter("canary_hot_path_heap_alloc");
    let _ = db_canary
        .execute_and_commit_block(1, 1_000, 1, &tx)
        .unwrap();
    assert!(
        g.delta().allocs > 0,
        "Canary::HotPathHeapAlloc must trigger measurable heap allocation"
    );
}
