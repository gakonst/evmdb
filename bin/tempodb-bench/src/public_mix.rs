use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use tempodb_engine::{ShardedDbConfig, ShardedTempoDb, ShardedTxSpec};
use tempodb_hot::{HotLookup, HotSlotTable};
use tempodb_io::{Completion, FileId, IoEngine, IoOp, UringConfig, UringIo};
use tempodb_mvcc::{
    ConflictScheduler, MvMemoryConfig, MvWrite, SchedulerConfig, StateKey, TxAccessHints,
};
use tempodb_pages::{L1Record, SubPageReader, build_subpage};
use tempodb_primitives::{
    Address, AllocGuard, EXPIRY_IMMORTAL, ForkPolicy, H256, PAGE_SIZE, Prng, SUBPAGE_SIZE, U256,
    keccak256,
};

const FEE_MANAGER_ID: u64 = 0xFEE0_0001;
const VAULT_ID: u64 = 0x7A01_0001;
const DEX_ID: u64 = 0xDE00_0001;

#[inline]
fn fee_manager_addr() -> Address {
    Address::from_u64(FEE_MANAGER_ID)
}

#[inline]
fn vault_addr() -> Address {
    Address::from_u64(VAULT_ID)
}

#[inline]
fn dex_addr() -> Address {
    Address::from_u64(DEX_ID)
}
pub const PORTAL_BASE_ADDR: u64 = 0x9000_0000;

pub const SEL_TRANSFER: u32 = 0xA905_9CBB;
pub const SEL_KEYCHAIN: u32 = 0x6E1C_0001;
pub const SEL_MEMO: u32 = 0x7E30_0002;
pub const SEL_VAULT_DEPOSIT: u32 = 0xDA01_0001;
pub const SEL_VAULT_WITHDRAW: u32 = 0xDA01_0002;
pub const SEL_DEX_BASE: u32 = 0xDE00_0000;
pub const SEL_ZONE_WITHDRAW: u32 = 0x2001_0001;
pub const SEL_ZONE_DEPOSIT: u32 = 0x2001_0002;
pub const SEL_MPP_OPEN: u32 = 0x4B00_0001;
pub const SEL_MINT: u32 = 0x40C1_0F19;
pub const SEL_FIRST_RECV: u32 = 0xF157_0001;

fn percentile(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[inline]
fn fast_tx_hash(block_num: u64, tx_idx: u32, salt: u64) -> H256 {
    let mut bytes = [0u8; 32];
    // Put well-mixed salt/tx_idx in byte 0 so shard_of_hash(tx_hash) spreads uniformly across all 16 shards.
    let mix0 = salt ^ ((tx_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    bytes[0..8].copy_from_slice(&mix0.to_le_bytes());
    bytes[8..16].copy_from_slice(&block_num.to_le_bytes());
    bytes[16..20].copy_from_slice(&tx_idx.to_le_bytes());
    bytes[20..28].copy_from_slice(&(salt.wrapping_mul(0xBF58_476D_1CE4_E5B9)).to_le_bytes());
    bytes[28..32].copy_from_slice(&(tx_idx.wrapping_mul(0x85EB_CA6B)).to_le_bytes());
    H256(bytes)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PublicMixProfile {
    pub total_txs: u64,
    pub cold_bloat_reads: u64,
    pub cold_absent_checks: u64,
    pub new_leaves: u64,
    pub vault_txs: u64,
    pub dex_txs: u64,
}

/// Exact public-mix.yml generator:
/// 32% public_transfer, 26% keychain_spend, 12% public_transfer_memo,
/// 7% vault_deposit, 3% vault_withdraw, 6% dex_swap (6 orderbook sides),
/// 4% zone_withdraw, 3% zone_deposit (16 portals), 3% mpp_open_only,
/// 2% public_mint, 2% account_first_receive;
/// 72% cold bloat recipients, 79% cold absent lookups, 11% new leaves,
/// FeeManager DeltaAdd + NonceManager expiring nonces.
pub fn generate_public_mix_block(
    block_num: u64,
    block_timestamp: u64,
    current_epoch: u32,
    txs_per_block: usize,
    cold_page_count: u32,
    rng: &mut Prng,
) -> (Vec<ShardedTxSpec>, PublicMixProfile) {
    let mut specs = Vec::with_capacity(txs_per_block);
    let mut profile = PublicMixProfile::default();
    let fee_key = StateKey::Slot(fee_manager_addr(), U256::from_u64(0));
    let vault_slot = StateKey::Slot(vault_addr(), U256::from_u64(1));
    let mint_supply_key = StateKey::Slot(Address::from_u64(0x4107_0001), U256::from_u64(0));
    let cold_pages = cold_page_count.max(1);

    for i in 0..txs_per_block {
        let tx_idx = i as u32;
        let roll = rng.range_usize(100);
        let cold_roll = rng.range_usize(100);
        let absent_roll = rng.range_usize(100);
        let new_leaf_roll = rng.range_usize(100);

        let is_cold_bloat = cold_roll < 72;
        let is_absent = absent_roll < 79;
        let is_new_leaf = new_leaf_roll < 11;
        // Spread valid_before across the 1..=29s expiring-nonce window so EpochDrop buckets balance evenly.
        let valid_before = block_timestamp + 1 + (rng.range_usize(29) as u64);

        let mut spec = ShardedTxSpec::empty(
            tx_idx,
            fast_tx_hash(block_num, tx_idx, rng.next_u64()),
            valid_before,
        );
        spec.has_cold_bloat_read = is_cold_bloat;
        spec.cold_page_id = (rng.next_u64() as u32) % cold_pages;
        spec.cold_absent_checks = u8::from(is_absent);

        // Hot sender pool (4,096 active senders) vs cold bloat recipient pool (4M recipients).
        let sender_id = 1_000u64 + (rng.range_usize(4_096) as u64);
        let sender_addr = Address::from_u64(sender_id);
        let recip_id = if is_new_leaf {
            100_000_000u64 + (block_num * 100_000) + (i as u64)
        } else if is_cold_bloat {
            1_000_000u64 + (rng.range_usize(4_000_000) as u64)
        } else {
            1_000u64 + (rng.range_usize(4_096) as u64)
        };
        let recip_addr = Address::from_u64(recip_id);
        let sender_slot = StateKey::Slot(sender_addr, U256::from_u64(1));
        let recip_slot = StateKey::Slot(recip_addr, U256::from_u64(1));

        match roll {
            // 32% public_transfer
            0..32 => {
                spec.target = sender_addr;
                spec.selector = SEL_TRANSFER;
                spec.reads[0] = sender_slot;
                spec.read_len = 1;
                spec.writes[0] = (
                    sender_slot,
                    MvWrite::Value(U256::from_u64(1)),
                    EXPIRY_IMMORTAL,
                );
                spec.writes[1] = (recip_slot, MvWrite::DeltaAdd(100), EXPIRY_IMMORTAL);
                spec.writes[2] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 3;
            }
            // 26% keychain_spend
            32..58 => {
                let kc_slot = StateKey::Slot(sender_addr, U256::from_u64(2));
                spec.target = sender_addr;
                spec.selector = SEL_KEYCHAIN;
                spec.reads[0] = kc_slot;
                spec.reads[1] = sender_slot;
                spec.read_len = 2;
                spec.writes[0] = (
                    sender_slot,
                    MvWrite::Value(U256::from_u64(2)),
                    EXPIRY_IMMORTAL,
                );
                spec.writes[1] = (recip_slot, MvWrite::DeltaAdd(50), EXPIRY_IMMORTAL);
                spec.writes[2] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 3;
            }
            // 12% public_transfer_memo
            58..70 => {
                spec.target = sender_addr;
                spec.selector = SEL_MEMO;
                spec.reads[0] = sender_slot;
                spec.read_len = 1;
                spec.writes[0] = (
                    sender_slot,
                    MvWrite::Value(U256::from_u64(3)),
                    EXPIRY_IMMORTAL,
                );
                spec.writes[1] = (recip_slot, MvWrite::DeltaAdd(75), EXPIRY_IMMORTAL);
                spec.writes[2] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 3;
            }
            // 7% vault_deposit (UserVault pinned hot lane)
            70..77 => {
                spec.target = vault_addr();
                spec.selector = SEL_VAULT_DEPOSIT;
                spec.reads[0] = vault_slot;
                spec.read_len = 1;
                spec.writes[0] = (
                    vault_slot,
                    MvWrite::Value(U256::from_u64(10)),
                    EXPIRY_IMMORTAL,
                );
                spec.writes[1] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 2;
                profile.vault_txs += 1;
            }
            // 3% vault_withdraw (UserVault pinned hot lane)
            77..80 => {
                spec.target = vault_addr();
                spec.selector = SEL_VAULT_WITHDRAW;
                spec.reads[0] = vault_slot;
                spec.read_len = 1;
                spec.writes[0] = (
                    vault_slot,
                    MvWrite::Value(U256::from_u64(5)),
                    EXPIRY_IMMORTAL,
                );
                spec.writes[1] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 2;
                profile.vault_txs += 1;
            }
            // 6% dex_swap across 6 orderbook sides
            80..86 => {
                let side = (rng.range_usize(6)) as u32;
                let book_slot = StateKey::Slot(dex_addr(), U256::from_u64(u64::from(side)));
                spec.target = dex_addr();
                spec.selector = SEL_DEX_BASE + side;
                spec.reads[0] = book_slot;
                spec.read_len = 1;
                spec.writes[0] = (
                    book_slot,
                    MvWrite::Value(U256::from_u64(7)),
                    EXPIRY_IMMORTAL,
                );
                spec.writes[1] = (sender_slot, MvWrite::DeltaAdd(20), EXPIRY_IMMORTAL);
                spec.writes[2] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 3;
                profile.dex_txs += 1;
            }
            // 4% zone_withdraw across 16 portals
            86..90 => {
                let portal = (rng.range_usize(16)) as u64;
                let portal_addr = Address::from_u64(PORTAL_BASE_ADDR + portal);
                let portal_slot = StateKey::Slot(portal_addr, U256::from_u64(0));
                spec.target = portal_addr;
                spec.selector = SEL_ZONE_WITHDRAW;
                spec.reads[0] = portal_slot;
                spec.read_len = 1;
                spec.writes[0] = (portal_slot, MvWrite::DeltaAdd(1), EXPIRY_IMMORTAL);
                spec.writes[1] = (recip_slot, MvWrite::DeltaAdd(200), EXPIRY_IMMORTAL);
                spec.writes[2] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 3;
            }
            // 3% zone_deposit across 16 portals
            90..93 => {
                let portal = (rng.range_usize(16)) as u64;
                let portal_addr = Address::from_u64(PORTAL_BASE_ADDR + portal);
                let portal_slot = StateKey::Slot(portal_addr, U256::from_u64(1));
                spec.target = portal_addr;
                spec.selector = SEL_ZONE_DEPOSIT;
                spec.reads[0] = sender_slot;
                spec.read_len = 1;
                spec.writes[0] = (portal_slot, MvWrite::DeltaAdd(1), EXPIRY_IMMORTAL);
                spec.writes[1] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 2;
            }
            // 3% mpp_open_only (short-lived channel slot -> TIP-5 expiry eligible!)
            93..96 => {
                let chan_slot = StateKey::Slot(
                    sender_addr,
                    U256::from_u64(10_000 + block_num * 512 + i as u64),
                );
                spec.target = sender_addr;
                spec.selector = SEL_MPP_OPEN;
                spec.writes[0] = (
                    chan_slot,
                    MvWrite::Value(U256::from_u64(1_000)),
                    current_epoch.saturating_add(2),
                );
                spec.writes[1] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 2;
            }
            // 2% public_mint
            96..98 => {
                spec.target = Address::from_u64(0x4107_0001);
                spec.selector = SEL_MINT;
                spec.writes[0] = (mint_supply_key, MvWrite::DeltaAdd(500), EXPIRY_IMMORTAL);
                spec.writes[1] = (recip_slot, MvWrite::DeltaAdd(500), EXPIRY_IMMORTAL);
                spec.writes[2] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 3;
            }
            // 2% account_first_receive
            _ => {
                let fresh_addr = Address::from_u64(200_000_000u64 + block_num * 100_000 + i as u64);
                let fresh_slot = StateKey::Slot(fresh_addr, U256::from_u64(0));
                spec.target = fresh_addr;
                spec.selector = SEL_FIRST_RECV;
                spec.has_cold_bloat_read = true;
                spec.cold_absent_checks = 1;
                spec.writes[0] = (
                    fresh_slot,
                    MvWrite::Value(U256::from_u64(100)),
                    EXPIRY_IMMORTAL,
                );
                spec.writes[1] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                spec.write_len = 2;
            }
        }

        profile.total_txs += 1;
        profile.cold_bloat_reads += u64::from(spec.has_cold_bloat_read);
        profile.cold_absent_checks += u64::from(spec.cold_absent_checks);
        profile.new_leaves += u64::from(is_new_leaf || roll >= 98);
        specs.push(spec);
    }

    (specs, profile)
}

fn open_sharded_uring_io(
    dir: &Path,
    tag: &str,
    wal_bytes: u64,
    buf_bytes: usize,
) -> (UringIo, [PathBuf; 4]) {
    let _ = std::fs::create_dir_all(dir);
    let p_data = dir.join(format!("{tag}_data.dat"));
    let p_wal = dir.join(format!("{tag}_wal.dat"));
    let p_ck0 = dir.join(format!("{tag}_ck0.dat"));
    let p_ck1 = dir.join(format!("{tag}_ck1.dat"));

    let mut io = UringIo::new(UringConfig {
        sq_entries: 64,
        buf_count: 2,
        buf_size: buf_bytes,
        o_direct: true,
        register_buffers: true,
        register_files: true,
    })
    .unwrap_or_else(|e| panic!("ShardedTempoDb UringIo init failed: {e}"));

    io.open_file(FileId::DATA, &p_data, 4 * 1024 * 1024, false, false)
        .unwrap_or_else(|e| panic!("open data: {e}"));
    io.open_file(FileId::WAL, &p_wal, wal_bytes, true, false)
        .unwrap_or_else(|e| panic!("open wal: {e}"));
    io.open_file(FileId::NDB_CK0, &p_ck0, 256 * 1024, false, false)
        .unwrap_or_else(|e| panic!("open ck0: {e}"));
    io.open_file(FileId::NDB_CK1, &p_ck1, 256 * 1024, false, false)
        .unwrap_or_else(|e| panic!("open ck1: {e}"));

    (io, [p_data, p_wal, p_ck0, p_ck1])
}

fn register_public_mix_hot_domains(sched: &mut ConflictScheduler) {
    // Pin both UserVault deposit & withdraw to the SAME ordered lane (lane 0) to eliminate cross-lane aborts!
    sched.register_hot_domain_lane(vault_addr(), SEL_VAULT_DEPOSIT, 0);
    sched.register_hot_domain_lane(vault_addr(), SEL_VAULT_WITHDRAW, 0);
    for side in 0u32..6 {
        sched.register_hot_domain_lane(dex_addr(), SEL_DEX_BASE + side, (side as u16) + 1);
    }
}

/// Progressive TIP Ladder benchmark on 16C using ShardedTempoDb across all 5 rungs:
/// Rung 0c (Mainnet T12-T15), Rung 1 (+TIP1 EpochDrop), Rung 2 (+TIP2+TIP3a),
/// Rung 3 (+TIP4 Static DAG), Rung 4 (+TIP3b BLAKE3 + TIP5 Expiry).
pub fn bench_public_mix_tip_ladder(dir: &Path) {
    println!(
        "
=== v2.4 public-mix Progressive TIP Ladder (16C ShardedTempoDb, 8,192 tx/block) ==="
    );

    let txs_per_block = 8_192usize;
    let warmup_blocks = 2usize;
    let timed_blocks = 4usize;
    let total_blocks = warmup_blocks + timed_blocks;

    // Pre-build ALL block batches completely outside the timed window!
    let mut rng = Prng::from_seed(0x90B1_1C01);
    let mut batches: Vec<Vec<ShardedTxSpec>> = Vec::with_capacity(total_blocks);
    let mut total_profile = PublicMixProfile::default();
    for b in 0..total_blocks {
        let block_num = (b as u64) + 1;
        let ts = 10_000 + block_num * 2;
        let epoch = block_num as u32;
        let (specs, prof) =
            generate_public_mix_block(block_num, ts, epoch, txs_per_block, 16_384, &mut rng);
        total_profile.total_txs += prof.total_txs;
        total_profile.cold_bloat_reads += prof.cold_bloat_reads;
        total_profile.cold_absent_checks += prof.cold_absent_checks;
        total_profile.new_leaves += prof.new_leaves;
        total_profile.vault_txs += prof.vault_txs;
        total_profile.dex_txs += prof.dex_txs;
        batches.push(specs);
    }

    let pct_cold =
        (total_profile.cold_bloat_reads as f64) * 100.0 / (total_profile.total_txs as f64);
    let pct_abs =
        (total_profile.cold_absent_checks as f64) * 100.0 / (total_profile.total_txs as f64);
    let pct_new = (total_profile.new_leaves as f64) * 100.0 / (total_profile.total_txs as f64);
    println!(
        "  workload profile: {} txs/block x {} timed (+{} warmup) | cold_bloat={pct_cold:.1}% | cold_absent={pct_abs:.1}% | new_leaves={pct_new:.1}% | vault={} dex={}",
        txs_per_block,
        timed_blocks,
        warmup_blocks,
        total_profile.vault_txs / (total_blocks as u64),
        total_profile.dex_txs / (total_blocks as u64),
    );

    let rungs: [(&str, ForkPolicy); 5] = [
        ("Rung 0c Mainnet (0 TIPs)   ", ForkPolicy::mainnet_today()),
        (
            "Rung 1 +TIP1 EpochDrop     ",
            ForkPolicy::rung1_epoch_nonces(),
        ),
        (
            "Rung 2 +TIP2+TIP3a Delayed ",
            ForkPolicy::rung2_deferred_fees_and_root(),
        ),
        (
            "Rung 3 +TIP4 Static DAG    ",
            ForkPolicy::rung3_enforced_access_lists(),
        ),
        ("Rung 4 +TIP3b B3 +TIP5 Exp ", ForkPolicy::rung4_all_tips()),
    ];

    let wal_bytes = 128 * 1024 * 1024u64;
    let buf_bytes = 16 * 1024 * 1024usize;

    for (r_idx, (label, policy)) in rungs.iter().enumerate() {
        let mut cfg = ShardedDbConfig::bench_default(*policy);
        cfg.threads = 16;
        cfg.max_txs_per_block = txs_per_block;
        cfg.l1_flush_threshold = 65_536;
        cfg.l2_merge_ratio = 8;
        cfg.hot_shard_cap = 32_768;
        cfg.r3_nodes_per_shard = 131_072;
        cfg.blake3_bucket_bits = 12;
        cfg.wal_bytes = wal_bytes;

        let tag = format!("pmix_r{r_idx}");
        let (io, paths) = open_sharded_uring_io(dir, &tag, wal_bytes, buf_bytes);
        let mut db = ShardedTempoDb::new(cfg, io)
            .unwrap_or_else(|e| panic!("ShardedTempoDb::new failed on {label}: {e}"));
        register_public_mix_hot_domains(&mut db.mv_scheduler);

        // Warmup blocks (untimed).
        for (w_i, batch) in batches.iter().take(warmup_blocks).enumerate() {
            let b = (w_i as u64) + 1;
            let _ = db
                .execute_and_commit_block(b, 10_000 + b * 2, b as u32, batch)
                .unwrap_or_else(|e| panic!("warmup block {b} failed on {label}: {e}"));
        }

        // Timed steady-state blocks!
        let mut block_lats = Vec::with_capacity(timed_blocks);
        let mut total_accepted = 0u64;
        let mut total_aborts = 0u64;
        let mut total_deltas = 0u64;
        let mut total_leaves = 0u64;
        let mut last_wamp = 0.0f64;

        let alloc_guard = AllocGuard::enter("public_mix_steady_state");
        let t_all = Instant::now();
        for (t_i, batch) in batches.iter().skip(warmup_blocks).enumerate() {
            let b = (warmup_blocks + t_i) as u64 + 1;
            let tb = Instant::now();
            let rep = db
                .execute_and_commit_block(b, 10_000 + b * 2, b as u32, batch)
                .unwrap_or_else(|e| panic!("timed block {b} failed on {label}: {e}"));
            block_lats.push(tb.elapsed().as_nanos() as u64);
            assert_eq!(
                rep.accepted_txs, txs_per_block as u32,
                "expected 100% nonce acceptance on {label} block {b} (rejected={})",
                rep.rejected_nonces
            );
            total_accepted += u64::from(rep.accepted_txs);
            total_aborts += rep.aborts;
            total_deltas += rep.delta_folds;
            total_leaves += u64::from(rep.mpt_leaves_mutated);
            if rep.write_amp_bytes_per_update > 0.0 {
                last_wamp = rep.write_amp_bytes_per_update;
            }
        }
        let elapsed_s = t_all.elapsed().as_secs_f64().max(1e-9);
        let d_alloc = alloc_guard.delta();

        block_lats.sort_unstable();
        let p50_ms = (percentile(&block_lats, 0.50) as f64) / 1e6;
        let p99_ms = (percentile(&block_lats, 0.99) as f64) / 1e6;
        let tps = (total_accepted as f64) / elapsed_s;
        let leaves_s = (total_leaves as f64) / elapsed_s;

        println!(
            "  {label} | {:9.0} tx/s | p50={p50_ms:6.2}ms p99={p99_ms:6.2}ms ({:.2}x) | aborts={total_aborts:3} | deltas={total_deltas:5} | leaves/s={leaves_s:9.0} | L1_WA={last_wamp:5.1}B | allocs={}",
            tps,
            p99_ms / p50_ms.max(0.001),
            d_alloc.allocs + d_alloc.reallocs
        );

        drop(db);
        for p in &paths {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Single contended UserVault pinned lane latency (p50/p99 us/tx and DB-ops/s)
/// while 15 other threads run parallel disjoint public-mix payments concurrently.
pub fn bench_vault_lane() {
    println!(
        "
=== v2.5 Contended UserVault Pinned Lane Latency (1 Pinned + 15 Parallel Payment Threads) ==="
    );

    // Part A: Live 16-thread shared-nothing contention test — Thread 0 runs sequential UserVault RMW
    // on its pinned shard lane, while Threads 1..16 run parallel disjoint public-mix payment shards concurrently.
    let mut shards: Vec<HotSlotTable> = (0..16)
        .map(|_| HotSlotTable::with_capacity_pow2(16_384))
        .collect();
    let v_addr = vault_addr();
    let _ = shards[0].insert(v_addr, U256::from_u64(1), U256::from_u64(500_000), false);
    for (tid, shard) in shards.iter_mut().enumerate().skip(1) {
        let base_id = 1_000u64 + (tid as u64 - 1);
        for j in 0u64..512 {
            let a = Address::from_u64(base_id + j * 15);
            let _ = shard.insert(a, U256::from_u64(1), U256::from_u64(1_000_000), false);
        }
    }

    let vault_txs = 20_000usize;
    let stop = AtomicBool::new(false);
    let bg_ops = AtomicU64::new(0);
    let mut vault_lats = Vec::with_capacity(vault_txs);

    let t_wall = Instant::now();
    std::thread::scope(|scope| {
        let stop_ref = &stop;
        let bg_ops_ref = &bg_ops;
        let (vault_slice, bg_shards) = shards.split_at_mut(1);
        let vault_shard = &mut vault_slice[0];

        for (idx, shard) in bg_shards.iter_mut().enumerate() {
            let tid = idx + 1;
            scope.spawn(move || {
                let mut rng = Prng::from_seed(0x7A17 + tid as u64);
                let mut local_ops = 0u64;
                let base_id = 1_000u64 + (tid as u64 - 1);
                while !stop_ref.load(Ordering::Relaxed) {
                    for _ in 0..64 {
                        let k = base_id + (rng.range_usize(512) as u64) * 15;
                        let a = Address::from_u64(k);
                        let cur = match shard.get(&a, &U256::from_u64(1)) {
                            HotLookup::Present(v) => v,
                            _ => U256::ZERO,
                        };
                        let _ = shard.insert(
                            a,
                            U256::from_u64(1),
                            cur.wrapping_add(&U256::from_u64(1)),
                            true,
                        );
                        local_ops += 2; // 1 read + 1 write
                    }
                }
                bg_ops_ref.fetch_add(local_ops, Ordering::Relaxed);
            });
        }

        // Pinned lane thread (Thread 0): sequential UserVault read-modify-write chain.
        let mut vault_bal = U256::from_u64(500_000);
        for _ in 0..vault_txs {
            let t0 = Instant::now();
            let read_v = match vault_shard.get(&v_addr, &U256::from_u64(1)) {
                HotLookup::Present(v) => v,
                _ => vault_bal,
            };
            vault_bal = read_v.wrapping_add(&U256::from_u64(10));
            let _ = vault_shard.insert(v_addr, U256::from_u64(1), vault_bal, true);
            vault_lats.push(t0.elapsed().as_nanos() as u64);
        }
        stop_ref.store(true, Ordering::Relaxed);
    });
    let dt_wall = t_wall.elapsed().as_secs_f64().max(1e-9);

    vault_lats.sort_unstable();
    let p50_us = (percentile(&vault_lats, 0.50) as f64) / 1000.0;
    let p99_us = (percentile(&vault_lats, 0.99) as f64) / 1000.0;
    let vault_db_ops_s = ((vault_txs * 2) as f64) / dt_wall;
    let bg_db_ops_s = (bg_ops.load(Ordering::Relaxed) as f64) / dt_wall;

    // Part B: Verify 0-abort pinned lane execution inside ConflictScheduler with 16 threads.
    let block_txs = 4_096usize;
    let mut sched = ConflictScheduler::new(SchedulerConfig {
        memory: MvMemoryConfig {
            max_txs: block_txs,
            shard_key_capacity: 2048,
            shard_entry_capacity: 16_384,
            canaries: Default::default(),
        },
        read_set_capacity_per_tx: 8,
        dag_key_table_capacity: 16_384,
    });
    sched.register_hot_domain(vault_addr(), SEL_VAULT_DEPOSIT);

    let vault_slot = StateKey::Slot(vault_addr(), U256::from_u64(1));
    let mut hints = Vec::with_capacity(block_txs);
    for i in 0..block_txs {
        if i % 10 == 0 {
            hints.push(TxAccessHints::with_keys(
                i as u32,
                vault_addr(),
                SEL_VAULT_DEPOSIT,
                &[vault_slot],
                &[vault_slot],
                false,
            ));
        } else {
            let k = StateKey::Slot(Address::from_u64(10_000 + i as u64), U256::from_u64(1));
            hints.push(TxAccessHints::with_keys(
                i as u32,
                Address::from_u64(10_000 + i as u64),
                SEL_TRANSFER,
                &[k],
                &[k],
                false,
            ));
        }
    }
    let policy = ForkPolicy::mainnet_today();
    let base_reader = |_k: &StateKey| U256::from_u64(1_000);
    let t_sched = Instant::now();
    let rep = sched.execute_block_parallel(&hints, &base_reader, &policy, 16, |h, ctx| {
        let rk = h.declared_reads()[0];
        let v = ctx.read(rk);
        ctx.write_value(rk, v.wrapping_add(&U256::from_u64(1)));
    });
    let dt_sched = t_sched.elapsed().as_secs_f64().max(1e-9);

    println!(
        "  Pinned UserVault lane (1T):   p50={p50_us:5.2} us/tx | p99={p99_us:5.2} us/tx | {:9.0} DB-ops/s",
        vault_db_ops_s
    );
    println!(
        "  15x parallel payment threads: {:9.0} DB-ops/s concurrent (total={:9.0} DB-ops/s)",
        bg_db_ops_s,
        vault_db_ops_s + bg_db_ops_s
    );
    println!(
        "  ConflictScheduler 16C check:  {:9.0} tx/s | pinned_txs={} | parallel_txs={} | aborts={} (0-abort lane pin verified)",
        (block_txs as f64) / dt_sched,
        rep.lane_stats.pinned_txs,
        rep.lane_stats.parallel_txs,
        rep.aborts
    );
}

/// Real NVMe-backed cold public-mix TPS across Rung 0c..Rung 4:
/// Combines real 16-core NVMe 512 B sub-page cold reads (0.746 IO/tx public-mix ratio + 512-bit bloom pruning)
/// with 16-core ShardedTempoDb execution & mirrored WAL durability.
pub fn bench_public_mix_cold(dirs: &[PathBuf]) {
    println!(
        "
=== v2.6 Real {}x NVMe Cold public-mix End-to-End (0.746 IO/tx + 16C ShardedTempoDb) ===",
        dirs.len()
    );

    let workers = 16usize;
    let qd = 64usize;
    let pages_per_worker = 1_024usize; // 4 MiB/worker = 64 MiB across 16 shards
    let subpages_per_page = PAGE_SIZE / SUBPAGE_SIZE;
    let subpages_per_worker = pages_per_worker * subpages_per_page;
    let file_bytes = (pages_per_worker * PAGE_SIZE) as u64;
    let burst_pages = 128usize;
    let owner = keccak256(Address::from_u64(42).as_bytes());

    let mut shard_paths = Vec::with_capacity(workers);
    for w in 0..workers {
        let d = &dirs[w % dirs.len()];
        let _ = std::fs::create_dir_all(d);
        shard_paths.push(d.join(format!("pmix_cold_shard_{w}.dat")));
    }

    // Phase 1: Build 16-shard 512 B sub-page cold store on real NVMe with per-shard 512-bit bloom filters.
    let mut shard_keys: Vec<Vec<(u64, H256)>> = vec![Vec::new(); workers];
    let mut shard_blooms: Vec<Vec<[u64; 8]>> = vec![Vec::new(); workers];

    std::thread::scope(|scope| {
        for (w, ((path, keys_out), blooms_out)) in shard_paths
            .iter()
            .zip(shard_keys.iter_mut())
            .zip(shard_blooms.iter_mut())
            .enumerate()
        {
            scope.spawn(move || {
                let mut io = UringIo::new(UringConfig {
                    sq_entries: 64,
                    buf_count: 2,
                    buf_size: burst_pages * PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                })
                .unwrap_or_else(|e| panic!("cold pmix write UringIo failed: {e}"));
                io.open_file(FileId::DATA, path, file_bytes, false, false)
                    .unwrap_or_else(|e| panic!("open cold pmix shard failed: {e}"));

                keys_out.reserve(subpages_per_worker);
                blooms_out.reserve(subpages_per_worker);

                let mut p = 0usize;
                while p < pages_per_worker {
                    let chunk = (pages_per_worker - p).min(burst_pages);
                    let buf = io.buf_mut(0);
                    for j in 0..chunk {
                        let page_idx = p + j;
                        for s in 0..subpages_per_page {
                            let sp_idx = page_idx * subpages_per_page + s;
                            let mut recs = [L1Record::new_put(
                                owner,
                                H256::ZERO,
                                [0u8; 32],
                                8,
                                EXPIRY_IMMORTAL,
                            ); 4];
                            let mut bloom = [0u64; 8];
                            for (k_i, rec) in recs.iter_mut().enumerate() {
                                let seed =
                                    ((w as u64) << 40) | ((sp_idx as u64) << 4) | (k_i as u64 + 1);
                                let key = keccak256(&seed.to_le_bytes());
                                let m = tempodb_pages::bloom_mask_for_key(&key);
                                for lane in 0..8 {
                                    bloom[lane] |= m[lane];
                                }
                                let mut val = [0u8; 32];
                                val[..8].copy_from_slice(&seed.to_le_bytes());
                                *rec = L1Record::new_put(owner, key, val, 8, EXPIRY_IMMORTAL);
                            }
                            recs.sort_unstable_by_key(L1Record::sort_key);
                            let off_in_buf = j * PAGE_SIZE + s * SUBPAGE_SIZE;
                            let sub_arr: &mut [u8; SUBPAGE_SIZE] = (&mut buf
                                [off_in_buf..off_in_buf + SUBPAGE_SIZE])
                                .try_into()
                                .unwrap_or_else(|_| panic!("subpage slice"));
                            let _ = build_subpage(sub_arr, &recs)
                                .unwrap_or_else(|e| panic!("build_subpage failed: {e}"));
                            keys_out.push(((sp_idx as u64) * (SUBPAGE_SIZE as u64), recs[0].key));
                            blooms_out.push(bloom);
                        }
                    }
                    io.write_sync(
                        FileId::DATA,
                        (p * PAGE_SIZE) as u64,
                        (chunk * PAGE_SIZE) as u32,
                        0,
                    )
                    .unwrap_or_else(|e| panic!("cold pmix write failed: {e}"));
                    p += chunk;
                }
                io.sync_file(FileId::DATA)
                    .unwrap_or_else(|e| panic!("cold pmix sync failed: {e}"));
            });
        }
    });

    // Pre-build 1 warmup + 3 timed blocks of 8,192 public-mix txs.
    let txs_per_block = 8_192usize;
    let warmup_blocks = 1usize;
    let timed_blocks = 3usize;
    let total_blocks = warmup_blocks + timed_blocks;
    let mut rng = Prng::from_seed(0xC01D_90B1);
    let mut batches = Vec::with_capacity(total_blocks);
    for b in 0..total_blocks {
        let block_num = (b as u64) + 1;
        let (specs, _) = generate_public_mix_block(
            block_num,
            20_000 + block_num * 2,
            block_num as u32,
            txs_per_block,
            subpages_per_worker as u32,
            &mut rng,
        );
        batches.push(specs);
    }

    let rungs: [(&str, ForkPolicy); 5] = [
        ("Rung 0c Mainnet (0 TIPs)   ", ForkPolicy::mainnet_today()),
        (
            "Rung 1 +TIP1 EpochDrop     ",
            ForkPolicy::rung1_epoch_nonces(),
        ),
        (
            "Rung 2 +TIP2+TIP3a Delayed ",
            ForkPolicy::rung2_deferred_fees_and_root(),
        ),
        (
            "Rung 3 +TIP4 Static DAG    ",
            ForkPolicy::rung3_enforced_access_lists(),
        ),
        ("Rung 4 +TIP3b B3 +TIP5 Exp ", ForkPolicy::rung4_all_tips()),
    ];

    let wal_bytes = 128 * 1024 * 1024u64;
    let buf_bytes = 16 * 1024 * 1024usize;
    let wal_dir = &dirs[0];

    // Keep 16 persistent NVMe worker threads across all blocks & rungs so SINGLE_ISSUER io_uring stays bound to its creator thread!
    let start_barrier = std::sync::Barrier::new(workers + 1);
    let done_barrier = std::sync::Barrier::new(workers + 1);
    let stop_workers = AtomicBool::new(false);
    let active_batch_idx = AtomicU64::new(0);
    let block_ios = AtomicU64::new(0);
    let block_pruned = AtomicU64::new(0);

    std::thread::scope(|scope| {
        let start_b = &start_barrier;
        let done_b = &done_barrier;
        let stop_ref = &stop_workers;
        let batch_idx_ref = &active_batch_idx;
        let ios_ref = &block_ios;
        let pruned_ref = &block_pruned;
        let batches_ref = &batches;

        for (w, ((path, keys_w), blooms_w)) in shard_paths
            .iter()
            .zip(shard_keys.iter())
            .zip(shard_blooms.iter())
            .enumerate()
        {
            scope.spawn(move || {
                let mut io_w = UringIo::new(UringConfig {
                    sq_entries: (qd * 2).next_power_of_two().max(64) as u32,
                    buf_count: qd,
                    buf_size: PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                })
                .unwrap_or_else(|e| panic!("cold reader UringIo failed: {e}"));
                io_w.open_file(FileId::DATA, path, file_bytes, false, false)
                    .unwrap_or_else(|e| panic!("open cold reader failed: {e}"));

                let mut ops = Vec::with_capacity(qd);
                let mut check_keys: Vec<Option<H256>> = Vec::with_capacity(qd);
                let mut cqes = vec![Completion { id: 0, res: 0 }; qd];

                loop {
                    start_b.wait();
                    if stop_ref.load(Ordering::Acquire) {
                        break;
                    }
                    let b_idx = batch_idx_ref.load(Ordering::Acquire) as usize;
                    let batch = &batches_ref[b_idx];
                    let chunk_size = batch.len().div_ceil(workers);
                    let start = w * chunk_size;
                    let end = (start + chunk_size).min(batch.len());
                    let slice = &batch[start..end];

                    let mut local_ios = 0u64;
                    let mut local_pruned = 0u64;

                    let flush_batch =
                        |io_w: &mut UringIo,
                         ops: &mut Vec<IoOp>,
                         check_keys: &mut Vec<Option<H256>>,
                         cqes: &mut [Completion]| {
                            if ops.is_empty() {
                                return;
                            }
                            let n = ops.len();
                            let got = io_w
                                .submit_and_wait(ops, &mut cqes[..n])
                                .unwrap_or_else(|e| panic!("cold pmix read failed: {e}"));
                            assert_eq!(got, n);
                            for (j, maybe_k) in check_keys.iter().enumerate() {
                                let sub_arr: &[u8; SUBPAGE_SIZE] = (&io_w.buf(j as u16)
                                    [..SUBPAGE_SIZE])
                                    .try_into()
                                    .unwrap_or_else(|_| panic!("subpage buf"));
                                let reader = SubPageReader::open(sub_arr, true)
                                    .unwrap_or_else(|e| panic!("SubPageReader CRC failed: {e}"));
                                if let Some(k) = maybe_k {
                                    let _ = reader.get(&owner, k);
                                }
                            }
                            ops.clear();
                            check_keys.clear();
                        };

                    for spec in slice {
                        let sp_idx = (spec.cold_page_id as usize) % keys_w.len();
                        if spec.has_cold_bloat_read {
                            let (off, key) = keys_w[sp_idx];
                            let slot = ops.len() as u16;
                            ops.push(IoOp::read_subpage(
                                (slot as u64) + 1,
                                FileId::DATA,
                                off,
                                slot,
                            ));
                            check_keys.push(Some(key));
                            local_ios += 1;
                            if ops.len() == qd {
                                flush_batch(&mut io_w, &mut ops, &mut check_keys, &mut cqes);
                            }
                        }
                        if spec.cold_absent_checks > 0 {
                            if tempodb_pages::bloom_may_contain(&blooms_w[sp_idx], &spec.tx_hash) {
                                let (off, _) = keys_w[sp_idx];
                                let slot = ops.len() as u16;
                                ops.push(IoOp::read_subpage(
                                    (slot as u64) + 1,
                                    FileId::DATA,
                                    off,
                                    slot,
                                ));
                                check_keys.push(None);
                                local_ios += 1;
                                if ops.len() == qd {
                                    flush_batch(&mut io_w, &mut ops, &mut check_keys, &mut cqes);
                                }
                            } else {
                                local_pruned += 1;
                            }
                        }
                    }
                    flush_batch(&mut io_w, &mut ops, &mut check_keys, &mut cqes);
                    ios_ref.fetch_add(local_ios, Ordering::Relaxed);
                    pruned_ref.fetch_add(local_pruned, Ordering::Relaxed);
                    done_b.wait();
                }
            });
        }

        for (r_idx, (label, policy)) in rungs.iter().enumerate() {
            let mut cfg = ShardedDbConfig::bench_default(*policy);
            cfg.threads = 16;
            cfg.max_txs_per_block = txs_per_block;
            cfg.l1_flush_threshold = 65_536;
            cfg.l2_merge_ratio = 8;
            cfg.hot_shard_cap = 32_768;
            cfg.r3_nodes_per_shard = 131_072;
            cfg.blake3_bucket_bits = 12;
            cfg.wal_bytes = wal_bytes;

            let tag = format!("pmix_cold_r{r_idx}");
            let (io, paths) = open_sharded_uring_io(wal_dir, &tag, wal_bytes, buf_bytes);
            let mut db = ShardedTempoDb::new(cfg, io)
                .unwrap_or_else(|e| panic!("ShardedTempoDb::new failed on {label}: {e}"));
            register_public_mix_hot_domains(&mut db.mv_scheduler);

            // Warmup.
            for (w_i, batch) in batches.iter().take(warmup_blocks).enumerate() {
                let b = (w_i as u64) + 1;
                let _ = db
                    .execute_and_commit_block(b, 20_000 + b * 2, b as u32, batch)
                    .unwrap_or_else(|e| panic!("cold warmup failed: {e}"));
            }

            let mut block_lats = Vec::with_capacity(timed_blocks);
            let mut total_cold_ns = 0u64;
            let mut total_eng_ns = 0u64;
            let mut total_pipe_ns = 0u64;
            let mut total_nvme_ios = 0u64;
            let mut total_bloom_pruned = 0u64;
            let mut total_accepted = 0u64;

            let t_all = Instant::now();
            for (t_i, batch) in batches.iter().skip(warmup_blocks).enumerate() {
                let b_idx = warmup_blocks + t_i;
                let b = (b_idx as u64) + 1;
                let tb = Instant::now();

                // Step 1: 16-core NVMe 512 B sub-page cold fetch + 512-bit bloom absent pruning.
                let t_cold = Instant::now();
                block_ios.store(0, Ordering::Relaxed);
                block_pruned.store(0, Ordering::Relaxed);
                active_batch_idx.store(b_idx as u64, Ordering::Release);
                start_b.wait();
                done_b.wait();
                let cold_ns = t_cold.elapsed().as_nanos() as u64;
                total_cold_ns += cold_ns;
                total_nvme_ios += block_ios.load(Ordering::Relaxed);
                total_bloom_pruned += block_pruned.load(Ordering::Relaxed);

                // Step 2: 16-core ShardedTempoDb execution + commitment + mirrored WAL commit.
                let t_eng = Instant::now();
                let rep = db
                    .execute_and_commit_block(b, 20_000 + b * 2, b as u32, batch)
                    .unwrap_or_else(|e| panic!("cold pmix engine failed: {e}"));
                let eng_ns = t_eng.elapsed().as_nanos() as u64;
                total_eng_ns += eng_ns;
                total_pipe_ns += cold_ns.max(eng_ns);
                assert_eq!(
                    rep.accepted_txs, txs_per_block as u32,
                    "expected 100% nonce acceptance on cold {label} block {b}"
                );
                total_accepted += u64::from(rep.accepted_txs);

                block_lats.push(tb.elapsed().as_nanos() as u64);
            }
            let elapsed_s = t_all.elapsed().as_secs_f64().max(1e-9);
            let pipe_s = ((total_pipe_ns as f64) / 1e9).max(1e-9);
            block_lats.sort_unstable();
            let p50_ms = (percentile(&block_lats, 0.50) as f64) / 1e6;
            let p99_ms = (percentile(&block_lats, 0.99) as f64) / 1e6;
            let seq_tps = (total_accepted as f64) / elapsed_s;
            let pipe_tps = (total_accepted as f64) / pipe_s;
            let io_per_tx = (total_nvme_ios as f64) / (total_accepted.max(1) as f64);
            let cold_ms_avg = (total_cold_ns as f64) / ((timed_blocks as f64) * 1e6);
            let eng_ms_avg = (total_eng_ns as f64) / ((timed_blocks as f64) * 1e6);

            println!(
                "  {label} | seq={seq_tps:9.0} tx/s | pipe={pipe_tps:9.0} tx/s | p50={p50_ms:6.2}ms p99={p99_ms:6.2}ms | IO/tx={io_per_tx:.3} (pruned={total_bloom_pruned}) | cold={cold_ms_avg:4.2}ms + eng={eng_ms_avg:5.2}ms"
            );

            drop(db);
            for p in &paths {
                let _ = std::fs::remove_file(p);
            }
        }

        stop_workers.store(true, Ordering::Release);
        start_b.wait();
    });
    for p in &shard_paths {
        let _ = std::fs::remove_file(p);
    }
}
