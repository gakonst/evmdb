#![allow(clippy::needless_range_loop)]
//! Unified v2 zero-migration, TIP-ready parallel TempoDB engine.
//!
//! Unites 16-shard lock-free hot tables, sharded expiring-nonce validation
//! (T11Ring 2-phase & TIP-1 EpochDrop), Block-STM / TIP-4 static DAG parallel
//! MVCC execution (with DeltaAdd folding, Day-0 rogue SLOAD materialization,
//! TIP-2 deferred fees, and hot-domain lane pinning), 3-tier L0/L1/L2 storage
//! with TIP-5 expiry sweep and CompactDir, unified EthMpt / TIP-3b FlatBinaryBlake3
//! commitment with TIP-3a 1-block delayed root, and mirrored WAL durability.

use tempodb_hot::{CodeCache, HotLookup, HotShard, HotSlotTable, ShardedHotTable};
use tempodb_io::{FileId, IoEngine};
use tempodb_mvcc::{
    ConflictScheduler, MvMemoryConfig, MvWrite, SchedulerConfig, StateKey, TxAccessHints,
};
use tempodb_ndb::{
    ExpiringNonceTx, NonceCheckOutcome, SHARDED_SNAPSHOT_MAGIC, ShardedNonceConfig, ShardedNonceDb,
    t11_ring_slot_key, t11_seen_slot_key,
};
use tempodb_pages::{
    CompactDir, CompactDirEntry, L1Record, L1SortedRun, PAGES_PER_SUPERBLOCK, compact_fence_prefix,
};
use tempodb_primitives::{
    Account, Address, BlockNum, CommitmentMode, EMPTY_ROOT_HASH, EXPIRY_IMMORTAL, Error,
    ForkPolicy, H256, NonceMode, PAGE_SIZE, Refusal, Result, StaticVec, U256, WorkerPool,
    keccak256, keccak256_x8,
};
use tempodb_r3::{
    DeferredRootPipeline, LeafVal, MAX_BUCKET_BITS, MIN_BUCKET_BITS, NoopReveal, UnifiedCommitter,
    empty_blake3_root,
};
use tempodb_wal::{AccountWrite, BlockDelta, MirroredWal, NdbSlotWrite, RecoveryStats, SlotWrite};

use crate::config::Canary;

/// Startup configuration for `ShardedTempoDb`. All backing structures are preallocated
/// once at startup for zero hot-path heap allocations.
#[derive(Debug, Clone, Copy)]
pub struct ShardedDbConfig {
    pub fork_policy: ForkPolicy,
    pub threads: usize,
    pub max_txs_per_block: usize,
    pub l1_flush_threshold: usize,
    pub l2_merge_ratio: usize,
    pub hot_shard_cap: usize,
    pub ndb_capacity: u32,
    pub blake3_bucket_bits: u8,
    pub r3_nodes_per_shard: usize,
    pub wal_bytes: u64,
    pub canary: Canary,
}

impl ShardedDbConfig {
    /// Compact deterministic config tuned for fast simulation and unit tests.
    pub fn sim_default(policy: ForkPolicy) -> Self {
        Self {
            fork_policy: policy,
            threads: 1,
            max_txs_per_block: 512,
            l1_flush_threshold: 64,
            l2_merge_ratio: 4,
            hot_shard_cap: 256,
            ndb_capacity: 1024,
            blake3_bucket_bits: 8,
            r3_nodes_per_shard: 512,
            wal_bytes: 512 * 1024,
            canary: Canary::None,
        }
    }

    /// Production/benchmark config sized for 16-core parallel execution and NVMe runs.
    pub fn bench_default(policy: ForkPolicy) -> Self {
        Self {
            fork_policy: policy,
            threads: 16,
            max_txs_per_block: 4096,
            l1_flush_threshold: 4096,
            l2_merge_ratio: 8,
            hot_shard_cap: 8192,
            ndb_capacity: policy.expiring_nonce_capacity.max(1024),
            blake3_bucket_bits: 12,
            r3_nodes_per_shard: 16_384,
            wal_bytes: 16 * 1024 * 1024,
            canary: Canary::None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.threads == 0 || self.threads > 16 {
            return Err(Error::InvalidConfig("threads must be in 1..=16"));
        }
        if self.max_txs_per_block == 0 {
            return Err(Error::InvalidConfig("max_txs_per_block must be > 0"));
        }
        if self.l1_flush_threshold == 0 || self.l2_merge_ratio == 0 {
            return Err(Error::InvalidConfig(
                "l1_flush_threshold and l2_merge_ratio must be > 0",
            ));
        }
        if self.hot_shard_cap < 64 || !self.hot_shard_cap.is_power_of_two() {
            return Err(Error::InvalidConfig(
                "hot_shard_cap must be power of two >= 64",
            ));
        }
        if self.ndb_capacity < 16 {
            return Err(Error::InvalidConfig("ndb_capacity must be >= 16"));
        }
        let bits = self.blake3_bucket_bits as u32;
        if !(MIN_BUCKET_BITS..=MAX_BUCKET_BITS).contains(&bits) {
            return Err(Error::InvalidConfig(
                "blake3_bucket_bits out of supported range (4..=20)",
            ));
        }
        if self.r3_nodes_per_shard < 64 {
            return Err(Error::InvalidConfig("r3_nodes_per_shard must be >= 64"));
        }
        if self.wal_bytes < 16 * 1024 {
            return Err(Error::InvalidConfig("wal_bytes must be >= 16 KiB"));
        }
        Ok(())
    }
}

/// Zero-allocation fixed-size transaction descriptor for parallel execution & public-mix workloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardedTxSpec {
    pub tx_idx: u32,
    pub tx_hash: H256,
    pub valid_before: u64,
    pub target: Address,
    pub selector: u32,
    pub reads: [StateKey; 4],
    pub read_len: u8,
    pub writes: [(StateKey, MvWrite, u32); 4],
    pub write_len: u8,
    pub is_rogue_fee_reader: bool,
    pub has_cold_bloat_read: bool,
    pub cold_page_id: u32,
    pub cold_absent_checks: u8,
}

impl ShardedTxSpec {
    /// Construct an empty transaction descriptor with zero reads and zero writes.
    #[inline]
    pub const fn empty(tx_idx: u32, tx_hash: H256, valid_before: u64) -> Self {
        let zero_key = StateKey::Account(Address::ZERO);
        Self {
            tx_idx,
            tx_hash,
            valid_before,
            target: Address::ZERO,
            selector: 0,
            reads: [zero_key; 4],
            read_len: 0,
            writes: [(zero_key, MvWrite::Value(U256::ZERO), EXPIRY_IMMORTAL); 4],
            write_len: 0,
            is_rogue_fee_reader: false,
            has_cold_bloat_read: false,
            cold_page_id: 0,
            cold_absent_checks: 0,
        }
    }
}

/// Per-block execution, storage, and commitment telemetry returned by `execute_and_commit_block`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShardedBlockReport {
    pub block_num: BlockNum,
    pub timestamp: u64,
    pub accepted_txs: u32,
    pub rejected_nonces: u32,
    pub state_root: H256,
    pub header_root: H256,
    pub aborts: u64,
    pub re_executions: u64,
    pub delta_folds: u64,
    pub rogue_materializations: u64,
    pub mpt_leaves_mutated: u32,
    pub l1_flushes: u64,
    pub l1_expired_dropped: u64,
    pub l2_merges: u64,
    pub write_amp_bytes_per_update: f64,
    pub wal_bytes_written: u64,
}

#[derive(Debug, Clone, Copy)]
struct ExpiringSlotMeta {
    addr: Address,
    slot: U256,
    expiry_epoch: u32,
}

/// Unified, zero-migration, TIP-ready v2 parallel TempoDB engine.
#[derive(Debug)]
pub struct ShardedTempoDb<E: IoEngine> {
    pub policy: ForkPolicy,
    pub cfg: ShardedDbConfig,
    pub io: E,
    pub hot: ShardedHotTable,
    pub code_cache: CodeCache,
    pub ndb: ShardedNonceDb,
    pub mv_scheduler: ConflictScheduler,
    pub l0_buffer: StaticVec<L1Record>,
    pub l1_run: L1SortedRun,
    pub compact_dir: CompactDir,
    pub committer: UnifiedCommitter,
    pub delayed_root: DeferredRootPipeline,
    pub wal: MirroredWal,
    pool: WorkerPool,
    // Read-only-safe account balance mirror for lock-free Sync base_reader during parallel MVCC.
    hot_accounts_ro: HotSlotTable,
    // Tip tracking.
    last_block_num: BlockNum,
    last_state_root: H256,
    last_header_root: H256,
    total_l1_flushes: u64,
    total_l2_merges: u64,
    // True only if inserting into hot/hot_accounts_ro failed or evicted since last L0->L1 flush.
    hot_evicted_since_l1_flush: bool,
    // Preallocated scratch buffers (zero hot-path heap allocations!).
    ndb_txs_scratch: StaticVec<ExpiringNonceTx>,
    ndb_outcomes_scratch: Box<[NonceCheckOutcome]>,
    ndb_mpt_writes_scratch: StaticVec<NdbSlotWrite>,
    accepted_specs_scratch: StaticVec<ShardedTxSpec>,
    tx_hints_scratch: StaticVec<TxAccessHints>,
    final_writes_scratch: Vec<(StateKey, U256)>,
    write_expiry_scratch: Vec<(StateKey, u32, u32)>,
    l1_merge_scratch: StaticVec<L1Record>,
    expiring_slots: Vec<ExpiringSlotMeta>,
    wal_delta_scratch: BlockDelta,
    recovery_delta_scratch: BlockDelta,
    compact_dir_scratch: StaticVec<CompactDirEntry>,
    // Preallocated 16-shard Phase 3 parallel commit scratch buffers (zero hot-path allocations!).
    commit_shard_batches: [Vec<(H256, LeafVal)>; 16],
    hot_shard_batches: [Vec<(StateKey, U256, u32)>; 16],
    l0_shard_batches: [Vec<L1Record>; 16],
    commit_out_shard_batches: [Vec<(H256, LeafVal)>; 16],
    wal_slot_shard_batches: [Vec<SlotWrite>; 16],
    wal_acct_shard_batches: [Vec<AccountWrite>; 16],
    expiring_shard_batches: [Vec<ExpiringSlotMeta>; 16],
}

#[inline]
fn empty_root_for(mode: CommitmentMode, bucket_bits: u8) -> H256 {
    match mode {
        CommitmentMode::EthMptKeccak => EMPTY_ROOT_HASH,
        CommitmentMode::FlatBinaryBlake3 => empty_blake3_root(bucket_bits as u32),
    }
}

fn build_committer(cfg: &ShardedDbConfig, mode: CommitmentMode) -> UnifiedCommitter {
    let mut committer = match mode {
        CommitmentMode::EthMptKeccak => UnifiedCommitter::new_eth_mpt(cfg.r3_nodes_per_shard),
        CommitmentMode::FlatBinaryBlake3 => UnifiedCommitter::new_binary_blake3(
            cfg.blake3_bucket_bits as u32,
            cfg.r3_nodes_per_shard,
        ),
    };
    apply_committer_canaries(&mut committer, cfg.canary);
    committer
}

fn apply_committer_canaries(committer: &mut UnifiedCommitter, canary: Canary) {
    match committer {
        UnifiedCommitter::EthMpt(r3) => r3.set_canaries(canary.r3_canaries()),
        UnifiedCommitter::BinaryBlake3(b3) => b3.set_canaries(canary.blake3_canaries()),
    }
}

fn build_ndb(cfg: &ShardedDbConfig, policy: ForkPolicy) -> ShardedNonceDb {
    let effective_policy = ForkPolicy {
        expiring_nonce_capacity: cfg.ndb_capacity,
        ..policy
    };
    let mut ndb_cfg = ShardedNonceConfig::default_for_policy(&effective_policy);
    ndb_cfg.max_block_txs = cfg.max_txs_per_block;
    let mut ndb = ShardedNonceDb::with_config(effective_policy, ndb_cfg);
    ndb.set_canaries(cfg.canary.sharded_ndb_canaries());
    ndb
}

#[inline]
fn u256_wrapping_add(a: U256, b: U256) -> U256 {
    if b.is_zero() {
        return a;
    }
    if a.is_zero() {
        return b;
    }
    let ab = &a.0;
    let bb = &b.0;
    let a0 = u64::from_be_bytes([
        ab[24], ab[25], ab[26], ab[27], ab[28], ab[29], ab[30], ab[31],
    ]);
    let a1 = u64::from_be_bytes([
        ab[16], ab[17], ab[18], ab[19], ab[20], ab[21], ab[22], ab[23],
    ]);
    let a2 = u64::from_be_bytes([ab[8], ab[9], ab[10], ab[11], ab[12], ab[13], ab[14], ab[15]]);
    let a3 = u64::from_be_bytes([ab[0], ab[1], ab[2], ab[3], ab[4], ab[5], ab[6], ab[7]]);

    let b0 = u64::from_be_bytes([
        bb[24], bb[25], bb[26], bb[27], bb[28], bb[29], bb[30], bb[31],
    ]);
    let b1 = u64::from_be_bytes([
        bb[16], bb[17], bb[18], bb[19], bb[20], bb[21], bb[22], bb[23],
    ]);
    let b2 = u64::from_be_bytes([bb[8], bb[9], bb[10], bb[11], bb[12], bb[13], bb[14], bb[15]]);
    let b3 = u64::from_be_bytes([bb[0], bb[1], bb[2], bb[3], bb[4], bb[5], bb[6], bb[7]]);

    let (s0, c0) = a0.overflowing_add(b0);
    let (s1a, c1a) = a1.overflowing_add(b1);
    let (s1, c1b) = s1a.overflowing_add(u64::from(c0));
    let c1 = c1a || c1b;
    let (s2a, c2a) = a2.overflowing_add(b2);
    let (s2, c2b) = s2a.overflowing_add(u64::from(c1));
    let c2 = c2a || c2b;
    let s3 = a3.wrapping_add(b3).wrapping_add(u64::from(c2));

    let r3 = s3.to_be_bytes();
    let r2 = s2.to_be_bytes();
    let r1 = s1.to_be_bytes();
    let r0 = s0.to_be_bytes();
    U256([
        r3[0], r3[1], r3[2], r3[3], r3[4], r3[5], r3[6], r3[7], r2[0], r2[1], r2[2], r2[3], r2[4],
        r2[5], r2[6], r2[7], r1[0], r1[1], r1[2], r1[3], r1[4], r1[5], r1[6], r1[7], r0[0], r0[1],
        r0[2], r0[3], r0[4], r0[5], r0[6], r0[7],
    ])
}

#[inline]
fn decode_l1_u256(rec: &L1Record) -> Option<U256> {
    if rec.is_delete || rec.value_len == 0 {
        return None;
    }
    if rec.value_len == 32 {
        let v = U256::from_be_bytes(rec.value);
        return if v.is_zero() { None } else { Some(v) };
    }
    let len = (rec.value_len as usize).min(32);
    let mut bytes = [0u8; 32];
    bytes[32 - len..].copy_from_slice(&rec.value[..len]);
    let v = U256::from_be_bytes(bytes);
    if v.is_zero() { None } else { Some(v) }
}

#[inline]
fn commit_key_for_l1(owner: &H256, key: &H256) -> H256 {
    if *owner == H256::ZERO {
        *key
    } else {
        let mut buf = [0u8; 64];
        buf[..32].copy_from_slice(owner.as_bytes());
        buf[32..64].copy_from_slice(key.as_bytes());
        keccak256(&buf)
    }
}

#[inline]
fn leaf_val_for_u256(val: U256) -> Result<LeafVal> {
    if val.is_zero() {
        Ok(LeafVal::EMPTY)
    } else {
        LeafVal::from_slice(&val.0)
    }
}

#[inline]
fn read_committed_state_key(
    hot: &ShardedHotTable,
    hot_accounts_ro: &HotSlotTable,
    l0_buffer: &StaticVec<L1Record>,
    l1_run: &L1SortedRun,
    bypass_l1_bloom: bool,
    hot_evicted_since_l1_flush: bool,
    key: &StateKey,
) -> U256 {
    match key {
        StateKey::Slot(addr, slot) => {
            let shard_idx = ShardedHotTable::shard_for_slot(addr, slot);
            let mut out = [HotLookup::Miss; 1];
            hot.shard(shard_idx)
                .slots
                .get_batch_ro(&[(*addr, *slot)], &mut out);
            match out[0] {
                HotLookup::Present(v) => return v,
                HotLookup::Absent => return U256::ZERO,
                HotLookup::Miss => {}
            }
            if !hot_evicted_since_l1_flush && l1_run.is_empty() {
                return U256::ZERO;
            }
            let owner = keccak256(addr.as_bytes());
            let hslot = keccak256(&slot.0);
            if hot_evicted_since_l1_flush {
                for rec in l0_buffer.as_slice().iter().rev() {
                    if rec.owner == owner && rec.key == hslot {
                        return decode_l1_u256(rec).unwrap_or(U256::ZERO);
                    }
                }
            }
            l1_lookup(l1_run, &owner, &hslot, bypass_l1_bloom).unwrap_or(U256::ZERO)
        }
        StateKey::Account(addr) => {
            let mut out = [HotLookup::Miss; 1];
            hot_accounts_ro.get_batch_ro(&[(*addr, U256::ZERO)], &mut out);
            match out[0] {
                HotLookup::Present(v) => return v,
                HotLookup::Absent => return U256::ZERO,
                HotLookup::Miss => {}
            }
            if !hot_evicted_since_l1_flush && l1_run.is_empty() {
                return U256::ZERO;
            }
            let haddr = keccak256(addr.as_bytes());
            if hot_evicted_since_l1_flush {
                for rec in l0_buffer.as_slice().iter().rev() {
                    if rec.owner == H256::ZERO && rec.key == haddr {
                        return decode_l1_u256(rec).unwrap_or(U256::ZERO);
                    }
                }
            }
            l1_lookup(l1_run, &H256::ZERO, &haddr, bypass_l1_bloom).unwrap_or(U256::ZERO)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_hot_shard_batch(
    shard: &mut HotShard,
    batch: &[(StateKey, U256, u32)],
    l0_out: &mut Vec<L1Record>,
    commit_out: &mut Vec<(H256, LeafVal)>,
    wal_slot_out: &mut Vec<SlotWrite>,
    wal_acct_out: &mut Vec<AccountWrite>,
    exp_out: &mut Vec<ExpiringSlotMeta>,
) -> Result<bool> {
    let mut evicted_or_failed = false;
    let mut i = 0usize;
    let n = batch.len();

    while i < n {
        // 8-way SIMD keccak256_x8 fast path for contiguous batches of 8 StateKey::Slot writes.
        if i + 8 <= n
            && batch[i..i + 8]
                .iter()
                .all(|(k, _, _)| matches!(k, StateKey::Slot(_, _)))
        {
            let mut addrs = [Address::ZERO; 8];
            let mut slots = [U256::ZERO; 8];
            let mut vals = [U256::ZERO; 8];
            let mut exps = [EXPIRY_IMMORTAL; 8];
            for k in 0..8 {
                if let (StateKey::Slot(addr, slot), val, exp) = batch[i + k] {
                    addrs[k] = addr;
                    slots[k] = slot;
                    vals[k] = val;
                    exps[k] = exp;
                }
            }

            let owners = keccak256_x8([
                addrs[0].as_bytes(),
                addrs[1].as_bytes(),
                addrs[2].as_bytes(),
                addrs[3].as_bytes(),
                addrs[4].as_bytes(),
                addrs[5].as_bytes(),
                addrs[6].as_bytes(),
                addrs[7].as_bytes(),
            ]);
            let hslots = keccak256_x8([
                &slots[0].0,
                &slots[1].0,
                &slots[2].0,
                &slots[3].0,
                &slots[4].0,
                &slots[5].0,
                &slots[6].0,
                &slots[7].0,
            ]);
            let mut ck_bufs = [[0u8; 64]; 8];
            for k in 0..8 {
                ck_bufs[k][..32].copy_from_slice(owners[k].as_bytes());
                ck_bufs[k][32..64].copy_from_slice(hslots[k].as_bytes());
            }
            let cks = keccak256_x8([
                &ck_bufs[0],
                &ck_bufs[1],
                &ck_bufs[2],
                &ck_bufs[3],
                &ck_bufs[4],
                &ck_bufs[5],
                &ck_bufs[6],
                &ck_bufs[7],
            ]);

            for k in 0..8 {
                let addr = addrs[k];
                let slot = slots[k];
                let val = vals[k];
                let expiry_epoch = exps[k];
                if shard.insert_slot(addr, slot, val, true).is_err() {
                    evicted_or_failed = true;
                }
                let owner = owners[k];
                let hslot = hslots[k];
                let rec = if val.is_zero() {
                    L1Record::new_delete(owner, hslot, expiry_epoch)
                } else {
                    L1Record::new_put(owner, hslot, val.0, 32, expiry_epoch)
                };
                l0_out.push(rec);
                if expiry_epoch != EXPIRY_IMMORTAL {
                    exp_out.push(ExpiringSlotMeta {
                        addr,
                        slot,
                        expiry_epoch,
                    });
                }
                wal_slot_out.push(SlotWrite {
                    address: addr,
                    hashed_addr: owner,
                    slot,
                    hashed_slot: hslot,
                    value: val,
                });
                let lv = leaf_val_for_u256(val)?;
                commit_out.push((cks[k], lv));
            }
            i += 8;
            continue;
        }

        let (key, val, expiry_epoch) = batch[i];
        i += 1;
        match key {
            StateKey::Slot(addr, slot) => {
                if shard.insert_slot(addr, slot, val, true).is_err() {
                    evicted_or_failed = true;
                }
                let owner = keccak256(addr.as_bytes());
                let hslot = keccak256(&slot.0);
                let rec = if val.is_zero() {
                    L1Record::new_delete(owner, hslot, expiry_epoch)
                } else {
                    L1Record::new_put(owner, hslot, val.0, 32, expiry_epoch)
                };
                l0_out.push(rec);
                if expiry_epoch != EXPIRY_IMMORTAL {
                    exp_out.push(ExpiringSlotMeta {
                        addr,
                        slot,
                        expiry_epoch,
                    });
                }
                wal_slot_out.push(SlotWrite {
                    address: addr,
                    hashed_addr: owner,
                    slot,
                    hashed_slot: hslot,
                    value: val,
                });
                let ck = commit_key_for_l1(&owner, &hslot);
                let lv = leaf_val_for_u256(val)?;
                commit_out.push((ck, lv));
            }
            StateKey::Account(addr) => {
                let acc = if val.is_zero() {
                    None
                } else {
                    Some(Account {
                        balance: val,
                        ..Account::EMPTY
                    })
                };
                if shard.insert_account(addr, acc, true).is_err() {
                    evicted_or_failed = true;
                }
                let haddr = keccak256(addr.as_bytes());
                let rec = if val.is_zero() {
                    L1Record::new_delete(H256::ZERO, haddr, expiry_epoch)
                } else {
                    L1Record::new_put(H256::ZERO, haddr, val.0, 32, expiry_epoch)
                };
                l0_out.push(rec);
                wal_acct_out.push(AccountWrite {
                    address: addr,
                    hashed_addr: haddr,
                    account: acc,
                });
                let lv = leaf_val_for_u256(val)?;
                commit_out.push((haddr, lv));
            }
        }
    }

    Ok(evicted_or_failed)
}

#[inline]
fn l1_lookup(l1_run: &L1SortedRun, owner: &H256, key: &H256, bypass_bloom: bool) -> Option<U256> {
    if bypass_bloom {
        let target = (*owner, *key);
        return l1_run
            .records()
            .iter()
            .find(|r| r.sort_key() == target)
            .and_then(decode_l1_u256);
    }
    l1_run.get(owner, key).and_then(decode_l1_u256)
}

impl<E: IoEngine> ShardedTempoDb<E> {
    /// Construct a new preallocated `ShardedTempoDb` (all steady-state memory allocated here).
    pub fn new(cfg: ShardedDbConfig, io: E) -> Result<Self> {
        cfg.validate()?;
        if io.buf_count() < 2 {
            return Err(Error::InvalidConfig(
                "IoEngine requires at least 2 fixed buffers",
            ));
        }

        let policy = cfg.fork_policy;
        let hot =
            ShardedHotTable::with_per_shard_capacity_pow2(cfg.hot_shard_cap, cfg.hot_shard_cap);
        let hot_accounts_ro =
            HotSlotTable::with_capacity_pow2((cfg.hot_shard_cap * 4).max(256).next_power_of_two());
        let code_cache = CodeCache::with_capacity(256, 64 * 1024);
        let ndb = build_ndb(&cfg, policy);

        let max_writes_per_block = cfg.max_txs_per_block.saturating_mul(4).max(64);
        let mv_cfg = SchedulerConfig {
            memory: MvMemoryConfig {
                max_txs: cfg.max_txs_per_block,
                shard_key_capacity: (max_writes_per_block / 4).max(128).next_power_of_two(),
                shard_entry_capacity: max_writes_per_block.max(1024),
                canaries: cfg.canary.mv_canaries(),
            },
            read_set_capacity_per_tx: 8,
            dag_key_table_capacity: (max_writes_per_block * 2).max(256).next_power_of_two(),
        };
        let mv_scheduler = ConflictScheduler::new(mv_cfg);

        let l0_cap = cfg
            .l1_flush_threshold
            .saturating_add(max_writes_per_block)
            .max(256);
        let l1_cap = cfg
            .l1_flush_threshold
            .saturating_mul(cfg.l2_merge_ratio.max(4))
            .max(l0_cap)
            .max(2048);

        let l0_buffer = StaticVec::with_capacity(l0_cap, "v2_l0_buffer");
        let l1_run = L1SortedRun::with_capacity(l1_cap);
        let compact_dir_cap = (l1_cap / 16).max(256);
        let compact_dir = CompactDir::with_capacity(compact_dir_cap);

        let committer = build_committer(&cfg, policy.commitment);
        let genesis_root = empty_root_for(policy.commitment, cfg.blake3_bucket_bits);
        let mut delayed_root = DeferredRootPipeline::new(
            genesis_root,
            UnifiedCommitter::new_binary_blake3(MIN_BUCKET_BITS, 64),
        );
        delayed_root.wrong_delay_lag = cfg.canary == Canary::WrongDelayedRootLag;

        let mut wal = MirroredWal::new(FileId::WAL, cfg.wal_bytes, 1, 0);
        wal.canary_skip_mirror_heal = cfg.canary == Canary::SkipMirrorHeal;
        wal.canary_skip_crc = cfg.canary == Canary::IgnoreWalCrc;

        let ndb_mpt_cap = cfg.max_txs_per_block.saturating_mul(3).max(16);
        let wal_delta_scratch =
            BlockDelta::with_capacity(max_writes_per_block, max_writes_per_block, 16, ndb_mpt_cap);
        let recovery_delta_scratch =
            BlockDelta::with_capacity(max_writes_per_block, max_writes_per_block, 16, ndb_mpt_cap);

        Ok(Self {
            policy,
            cfg,
            io,
            hot,
            code_cache,
            ndb,
            mv_scheduler,
            l0_buffer,
            l1_run,
            compact_dir,
            committer,
            delayed_root,
            wal,
            pool: WorkerPool::new(cfg.threads),
            hot_accounts_ro,
            last_block_num: 0,
            last_state_root: genesis_root,
            last_header_root: genesis_root,
            total_l1_flushes: 0,
            total_l2_merges: 0,
            hot_evicted_since_l1_flush: false,
            ndb_txs_scratch: StaticVec::with_capacity(cfg.max_txs_per_block, "v2_ndb_txs"),
            ndb_outcomes_scratch: vec![
                NonceCheckOutcome::RejectedExpiryWindow;
                cfg.max_txs_per_block
            ]
            .into_boxed_slice(),
            ndb_mpt_writes_scratch: StaticVec::with_capacity(ndb_mpt_cap, "v2_ndb_mpt_writes"),
            accepted_specs_scratch: StaticVec::with_capacity(
                cfg.max_txs_per_block,
                "v2_accepted_specs",
            ),
            tx_hints_scratch: StaticVec::with_capacity(cfg.max_txs_per_block, "v2_tx_hints"),
            final_writes_scratch: Vec::with_capacity(max_writes_per_block),
            write_expiry_scratch: Vec::with_capacity(max_writes_per_block),
            l1_merge_scratch: StaticVec::with_capacity(l1_cap, "v2_l1_merge_scratch"),
            expiring_slots: Vec::with_capacity(l1_cap),
            wal_delta_scratch,
            recovery_delta_scratch,
            compact_dir_scratch: StaticVec::with_capacity(
                compact_dir_cap,
                "v2_compact_dir_scratch",
            ),
            commit_shard_batches: {
                let cap = (max_writes_per_block.saturating_add(ndb_mpt_cap) >> 2).max(256);
                core::array::from_fn(|_| Vec::with_capacity(cap))
            },
            hot_shard_batches: {
                let cap = (max_writes_per_block >> 2).max(256);
                core::array::from_fn(|_| Vec::with_capacity(cap))
            },
            l0_shard_batches: {
                let cap = (max_writes_per_block >> 2).max(256);
                core::array::from_fn(|_| Vec::with_capacity(cap))
            },
            commit_out_shard_batches: {
                let cap = (max_writes_per_block >> 2).max(256);
                core::array::from_fn(|_| Vec::with_capacity(cap))
            },
            wal_slot_shard_batches: {
                let cap = (max_writes_per_block >> 2).max(256);
                core::array::from_fn(|_| Vec::with_capacity(cap))
            },
            wal_acct_shard_batches: {
                let cap = (max_writes_per_block >> 4).max(64);
                core::array::from_fn(|_| Vec::with_capacity(cap))
            },
            expiring_shard_batches: {
                let cap = (max_writes_per_block >> 4).max(64);
                core::array::from_fn(|_| Vec::with_capacity(cap))
            },
        })
    }

    #[inline]
    pub fn last_block_num(&self) -> BlockNum {
        self.last_block_num
    }

    #[inline]
    pub fn state_root(&self) -> H256 {
        self.last_state_root
    }

    #[inline]
    pub fn header_root(&self) -> H256 {
        self.last_header_root
    }

    /// Zero-migration runtime fork activation!
    ///
    /// Switches protocol rules (`NonceMode`, `deferred_fees`, `delayed_root`,
    /// `CommitmentMode`, `enforced_access_lists`, `state_expiry`) on a live DB
    /// without touching on-disk flat state. If `CommitmentMode` changes, rebuilds
    /// the in-RAM committer top-of-tree directly from live flat state.
    pub fn set_fork_policy(&mut self, new_policy: ForkPolicy) -> Result<()> {
        let old_policy = self.policy;
        self.policy = new_policy;
        self.cfg.fork_policy = new_policy;

        if new_policy.nonce_mode != old_policy.nonce_mode {
            let mut new_ndb = build_ndb(&self.cfg, new_policy);
            // Carry over unexpired T11Ring entries when upgrading T11Ring -> EpochDrop.
            if old_policy.nonce_mode == NonceMode::T11Ring
                && new_policy.nonce_mode == NonceMode::EpochDrop
            {
                let now = self.ndb.last_now();
                let mut carry_txs =
                    StaticVec::with_capacity(self.cfg.max_txs_per_block, "v2_fork_ndb_carry");
                let mut carry_outcomes =
                    vec![NonceCheckOutcome::RejectedExpiryWindow; self.cfg.max_txs_per_block];
                let mut dummy_mpt = StaticVec::with_capacity(1, "v2_fork_ndb_dummy");
                let mut idx = 0u32;
                for entry in self.ndb.ring_entries() {
                    if entry.occupied && entry.valid_before > now {
                        let _ = carry_txs.push(ExpiringNonceTx {
                            tx_idx: idx,
                            tx_hash: entry.tx_hash,
                            valid_before: entry.valid_before,
                        });
                        idx = idx.saturating_add(1);
                        if carry_txs.len() == self.cfg.max_txs_per_block {
                            let n = carry_txs.len();
                            let _ = new_ndb.process_block(
                                now,
                                carry_txs.as_slice(),
                                &mut carry_outcomes[..n],
                                &mut dummy_mpt,
                            );
                            carry_txs.clear();
                        }
                    }
                }
                if !carry_txs.is_empty() {
                    let n = carry_txs.len();
                    let _ = new_ndb.process_block(
                        now,
                        carry_txs.as_slice(),
                        &mut carry_outcomes[..n],
                        &mut dummy_mpt,
                    );
                }
            }
            self.ndb = new_ndb;
        }

        if new_policy.commitment != old_policy.commitment {
            let mut new_committer = build_committer(&self.cfg, new_policy.commitment);
            let mut noop = NoopReveal;
            let epoch = self.last_block_num;

            // Rebuild in-RAM committer from L1 sorted run + L0 buffer (zero on-disk migration!).
            for rec in self.l1_run.records() {
                let ck = commit_key_for_l1(&rec.owner, &rec.key);
                let lv = match decode_l1_u256(rec) {
                    Some(v) => LeafVal::from_slice(&v.0)?,
                    None => LeafVal::EMPTY,
                };
                new_committer.upsert(&ck, lv, epoch, &mut noop)?;
            }
            for rec in self.l0_buffer.as_slice() {
                let ck = commit_key_for_l1(&rec.owner, &rec.key);
                let lv = match decode_l1_u256(rec) {
                    Some(v) => LeafVal::from_slice(&v.0)?,
                    None => LeafVal::EMPTY,
                };
                new_committer.upsert(&ck, lv, epoch, &mut noop)?;
            }
            if new_policy.nonce_mode == NonceMode::T11Ring {
                for (slot_idx, entry) in self.ndb.ring_entries().iter().enumerate() {
                    if entry.occupied {
                        let seen_k = keccak256(&t11_seen_slot_key(&entry.tx_hash).0);
                        let seen_v = LeafVal::from_slice(&U256::from_u64(entry.valid_before).0)?;
                        new_committer.upsert(&seen_k, seen_v, epoch, &mut noop)?;

                        let ring_k = keccak256(&t11_ring_slot_key(slot_idx as u32).0);
                        let ring_v = LeafVal::from_slice(entry.tx_hash.as_bytes())?;
                        new_committer.upsert(&ring_k, ring_v, epoch, &mut noop)?;
                    }
                }
            }

            let rebuilt_root = new_committer.compute_root(self.cfg.threads)?;
            self.committer = new_committer;
            self.last_state_root = rebuilt_root;
            if !new_policy.delayed_root {
                self.last_header_root = rebuilt_root;
            }
        }

        Ok(())
    }

    /// Execute and commit a block end-to-end with zero steady-state heap allocations:
    /// 1. Phase 1+2 sharded nonce validation (T11Ring or EpochDrop).
    /// 2. Parallel Block-STM or TIP-4 static DAG execution with DeltaAdd folding & lane pinning.
    /// 3. Apply writes to 16-shard HotTable + L0 -> L1 flush (with TIP-5 expiry sweep) -> L2 CompactDir.
    /// 4. State root via UnifiedCommitter (EthMpt or FlatBinaryBlake3) + TIP-3a delayed header root.
    /// 5. Single mirrored WAL append + sync per block.
    pub fn execute_and_commit_block(
        &mut self,
        block_num: BlockNum,
        block_timestamp: u64,
        current_epoch: u32,
        txs: &[ShardedTxSpec],
    ) -> Result<ShardedBlockReport> {
        if txs.len() > self.cfg.max_txs_per_block {
            return Err(Error::Refusal(Refusal::Full {
                resource: "sharded_block_txs",
                capacity: self.cfg.max_txs_per_block,
            }));
        }

        if self.cfg.canary == Canary::HotPathHeapAlloc {
            let mut poison: Vec<u64> = Vec::with_capacity(64);
            poison.push(block_num);
            core::hint::black_box(poison);
        }

        // Clear all preallocated scratch buffers (zero allocations).
        self.ndb_txs_scratch.clear();
        self.ndb_mpt_writes_scratch.clear();
        self.accepted_specs_scratch.clear();
        self.tx_hints_scratch.clear();
        self.final_writes_scratch.clear();
        self.write_expiry_scratch.clear();
        self.wal_delta_scratch.clear();

        // ------------------------------------------------------------------
        // Phase 1: Sharded Nonce Validation (T11Ring 2-phase or EpochDrop)
        // ------------------------------------------------------------------
        for tx in txs {
            self.ndb_txs_scratch.push(ExpiringNonceTx {
                tx_idx: tx.tx_idx,
                tx_hash: tx.tx_hash,
                valid_before: tx.valid_before,
            })?;
        }
        let ndb_stats = self.ndb.process_block_with_pool(
            block_timestamp,
            self.ndb_txs_scratch.as_slice(),
            &mut self.ndb_outcomes_scratch[..txs.len()],
            &mut self.ndb_mpt_writes_scratch,
            &self.pool,
        )?;

        let exact_hints = self.policy.enforced_access_lists;
        let wrong_pin = self.cfg.canary == Canary::WrongLanePinning;
        for (i, tx) in txs.iter().enumerate() {
            if matches!(
                self.ndb_outcomes_scratch[i],
                NonceCheckOutcome::Accepted { .. }
            ) {
                let accepted_pos = self.accepted_specs_scratch.len() as u32;
                self.accepted_specs_scratch.push(*tx)?;
                let rlen = (tx.read_len as usize).min(4);
                let wlen = (tx.write_len as usize).min(4);
                let mut wkeys = [StateKey::default(); 4];
                let mut delta_mask = 0u8;
                for (w_i, (dst, src)) in wkeys
                    .iter_mut()
                    .zip(tx.writes.iter())
                    .take(wlen)
                    .enumerate()
                {
                    *dst = src.0;
                    if matches!(src.1, MvWrite::DeltaAdd(_)) {
                        delta_mask |= 1u8 << w_i;
                    }
                }
                let selector = if wrong_pin {
                    tx.selector ^ 0xFFFF_FFFF
                } else {
                    tx.selector
                };
                self.tx_hints_scratch.push(
                    TxAccessHints::with_keys(
                        accepted_pos,
                        tx.target,
                        selector,
                        &tx.reads[..rlen],
                        &wkeys[..wlen],
                        exact_hints,
                    )
                    .with_delta_mask(delta_mask),
                )?;
            }
        }

        let accepted_txs = ndb_stats.accepted;
        let rejected_nonces = ndb_stats.rejected_replay
            + ndb_stats.rejected_expiry_window
            + ndb_stats.rejected_set_full;

        // ------------------------------------------------------------------
        // Phase 2: Parallel Block-STM / TIP-4 Static DAG Execution
        // ------------------------------------------------------------------
        let accepted_len = self.accepted_specs_scratch.len();
        let bypass_l1_bloom = self.cfg.canary == Canary::BypassL1Bloom;
        let hot_evicted = self.hot_evicted_since_l1_flush;
        let deferred_fees = self.policy.deferred_fees;

        let (aborts, re_executions, delta_folds, rogue_materializations) = if accepted_len == 0 {
            (0u64, 0u64, 0u64, 0u64)
        } else if self.cfg.threads == 1 {
            // Single-threaded zero-allocation path directly through preallocated MvMemory!
            let hot_ref = &self.hot;
            let acct_ro_ref = &self.hot_accounts_ro;
            let l0_ref = &self.l0_buffer;
            let l1_ref = &self.l1_run;
            let base_reader = |k: &StateKey| -> U256 {
                read_committed_state_key(
                    hot_ref,
                    acct_ro_ref,
                    l0_ref,
                    l1_ref,
                    bypass_l1_bloom,
                    hot_evicted,
                    k,
                )
            };

            let mv = self.mv_scheduler.memory();
            mv.reset(accepted_len);
            let specs = self.accepted_specs_scratch.as_slice();
            for (pos, spec) in specs.iter().enumerate() {
                let tx_idx = pos as u32;
                let rlen = (spec.read_len as usize).min(4);
                let mut read_sum = U256::ZERO;
                for r in 0..rlen {
                    let rk = spec.reads[r];
                    let bv = base_reader(&rk);
                    let res = mv.read(tx_idx, rk, bv, deferred_fees);
                    read_sum = u256_wrapping_add(read_sum, res.value);
                }
                let wlen = (spec.write_len as usize).min(4);
                for w in 0..wlen {
                    let (wkey, wop, _exp) = spec.writes[w];
                    match wop {
                        MvWrite::Value(v) => {
                            let out_v = if rlen > 0 {
                                u256_wrapping_add(v, read_sum)
                            } else {
                                v
                            };
                            let _ = mv.write_value(tx_idx, 0, wkey, out_v);
                        }
                        MvWrite::DeltaAdd(d) => {
                            let _ = mv.write_delta_fast(tx_idx, 0, wkey, d, deferred_fees);
                        }
                        MvWrite::SubBounded { amount, floor } => {
                            let _ = mv.write_sub_bounded(tx_idx, 0, wkey, amount, floor);
                        }
                    }
                }
            }
            mv.finalize_writes(base_reader, &mut self.final_writes_scratch);
            (
                0u64,
                0u64,
                mv.delta_fold_count(),
                mv.rogue_materialization_count(),
            )
        } else {
            let hot_ref = &self.hot;
            let acct_ro_ref = &self.hot_accounts_ro;
            let l0_ref = &self.l0_buffer;
            let l1_ref = &self.l1_run;
            let specs = self.accepted_specs_scratch.as_slice();
            let base_reader = |k: &StateKey| -> U256 {
                read_committed_state_key(
                    hot_ref,
                    acct_ro_ref,
                    l0_ref,
                    l1_ref,
                    bypass_l1_bloom,
                    hot_evicted,
                    k,
                )
            };

            let exec_report = self.mv_scheduler.execute_block_parallel_into_with_pool(
                self.tx_hints_scratch.as_slice(),
                &base_reader,
                &self.policy,
                &self.pool,
                |hints, ctx| {
                    let spec = &specs[hints.hint.tx_idx as usize];
                    let rlen = (spec.read_len as usize).min(4);
                    let mut read_sum = U256::ZERO;
                    for r in 0..rlen {
                        let rv = ctx.read(spec.reads[r]);
                        read_sum = u256_wrapping_add(read_sum, rv);
                    }
                    let wlen = (spec.write_len as usize).min(4);
                    for w in 0..wlen {
                        let (wkey, wop, _exp) = spec.writes[w];
                        match wop {
                            MvWrite::Value(v) => {
                                let out_v = if rlen > 0 {
                                    u256_wrapping_add(v, read_sum)
                                } else {
                                    v
                                };
                                ctx.write_value(wkey, out_v);
                            }
                            MvWrite::DeltaAdd(d) => {
                                ctx.write_delta(wkey, d);
                            }
                            MvWrite::SubBounded { amount, floor } => {
                                ctx.write_sub_bounded(wkey, amount, floor);
                            }
                        }
                    }
                },
                &mut self.final_writes_scratch,
            );
            (
                exec_report.aborts,
                exec_report.re_executions,
                exec_report.delta_folds,
                exec_report.rogue_materializations,
            )
        };

        // ------------------------------------------------------------------
        // Phase 3: Apply finalized writes to HotTable + L0/L1/L2 + Committer
        // ------------------------------------------------------------------
        // Skip collecting & sorting write_expiry_scratch when state_expiry is disabled
        // or no tx has a non-immortal expiry (eliminates wasted sort on Rungs 0-3!).
        let mut has_any_expiry = false;
        if self.policy.state_expiry {
            let mut exp_bloom = [0u64; 64]; // 4096-bit stack bloom filter for expiring keys
            let mut seq = 0u32;
            for spec in self.accepted_specs_scratch.as_slice() {
                let wlen = (spec.write_len as usize).min(4);
                for w in 0..wlen {
                    let (wkey, _wop, exp) = spec.writes[w];
                    if exp != EXPIRY_IMMORTAL {
                        has_any_expiry = true;
                        let bit = (tempodb_mvcc::key_hash(&wkey) as usize) & 4095;
                        exp_bloom[bit >> 6] |= 1u64 << (bit & 63);
                        self.write_expiry_scratch.push((wkey, seq, exp));
                    }
                    seq = seq.wrapping_add(1);
                }
            }
            if has_any_expiry {
                // Also record any immortal overwrites whose key hits the bloom filter so last-writer-wins is exact.
                let mut seq2 = 0u32;
                for spec in self.accepted_specs_scratch.as_slice() {
                    let wlen = (spec.write_len as usize).min(4);
                    for w in 0..wlen {
                        let (wkey, _wop, exp) = spec.writes[w];
                        if exp == EXPIRY_IMMORTAL {
                            let bit = (tempodb_mvcc::key_hash(&wkey) as usize) & 4095;
                            if (exp_bloom[bit >> 6] & (1u64 << (bit & 63))) != 0 {
                                self.write_expiry_scratch.push((wkey, seq2, exp));
                            }
                        }
                        seq2 = seq2.wrapping_add(1);
                    }
                }
                // Unstable sort by (StateKey, seq) preserves tx order with ZERO heap allocations!
                self.write_expiry_scratch
                    .sort_unstable_by_key(|&(k, s, _)| (k, s));
            }
        }

        let mut l1_flushes = 0u64;
        let mut l1_expired_dropped = 0u64;
        let mut l2_merges = 0u64;
        let mut write_amp_bytes_per_update = 0.0f64;

        let mut exp_cursor = 0usize;
        let exp_len = self.write_expiry_scratch.len();

        if self.cfg.threads > 1 && self.final_writes_scratch.len() > 1 {
            // Parallel 16-shard Phase 3: lock-free HotTable insert + 8-way SIMD keccak256_x8
            // + parallel 16-shard committer upsert!
            for s in 0..16 {
                self.hot_shard_batches[s].clear();
                self.l0_shard_batches[s].clear();
                self.commit_out_shard_batches[s].clear();
                self.wal_slot_shard_batches[s].clear();
                self.wal_acct_shard_batches[s].clear();
                self.expiring_shard_batches[s].clear();
                self.commit_shard_batches[s].clear();
            }

            let mut acct_ro_evicted = false;
            for idx in 0..self.final_writes_scratch.len() {
                let (key, val) = self.final_writes_scratch[idx];
                let mut expiry_epoch = EXPIRY_IMMORTAL;
                if has_any_expiry {
                    while exp_cursor < exp_len && self.write_expiry_scratch[exp_cursor].0 < key {
                        exp_cursor += 1;
                    }
                    while exp_cursor < exp_len && self.write_expiry_scratch[exp_cursor].0 == key {
                        expiry_epoch = self.write_expiry_scratch[exp_cursor].2;
                        exp_cursor += 1;
                    }
                }
                let shard_idx = match key {
                    StateKey::Slot(ref addr, ref slot) => {
                        ShardedHotTable::shard_for_slot(addr, slot)
                    }
                    StateKey::Account(ref addr) => {
                        if self
                            .hot_accounts_ro
                            .insert(*addr, U256::ZERO, val, true)
                            .is_err()
                        {
                            acct_ro_evicted = true;
                        }
                        ShardedHotTable::shard_for_account(addr)
                    }
                };
                self.hot_shard_batches[shard_idx].push((key, val, expiry_epoch));
            }

            let mut shard_results: [Result<bool>; 16] = core::array::from_fn(|_| Ok(false));
            {
                struct SyncPtr<T>(*mut T);
                // SAFETY: Workers access strictly disjoint shard indices in 0..16.
                unsafe impl<T: Send> Sync for SyncPtr<T> {}
                impl<T> SyncPtr<T> {
                    #[inline]
                    fn ptr(&self) -> *mut T {
                        self.0
                    }
                }

                let hot_ptr = SyncPtr(self.hot.shards_mut().as_mut_ptr());
                let hot_batches = &self.hot_shard_batches;
                let l0_ptr = SyncPtr(self.l0_shard_batches.as_mut_ptr());
                let co_ptr = SyncPtr(self.commit_out_shard_batches.as_mut_ptr());
                let ws_ptr = SyncPtr(self.wal_slot_shard_batches.as_mut_ptr());
                let wa_ptr = SyncPtr(self.wal_acct_shard_batches.as_mut_ptr());
                let ex_ptr = SyncPtr(self.expiring_shard_batches.as_mut_ptr());
                let res_ptr = SyncPtr(shard_results.as_mut_ptr());

                self.pool.execute_n(16, |w, nw| {
                    let chunk = 16usize.div_ceil(nw);
                    let base = w * chunk;
                    let end = (base + chunk).min(16);
                    for (s, hb) in hot_batches.iter().enumerate().take(end).skip(base) {
                        let batch = hb.as_slice();
                        if batch.is_empty() {
                            continue;
                        }
                        // SAFETY: `s` is unique to worker `w` and within `0..16`.
                        let shard = unsafe { &mut *hot_ptr.ptr().add(s) };
                        // SAFETY: `s` is unique to worker `w` and within `0..16`.
                        let l0_out = unsafe { &mut *l0_ptr.ptr().add(s) };
                        // SAFETY: `s` is unique to worker `w` and within `0..16`.
                        let commit_out = unsafe { &mut *co_ptr.ptr().add(s) };
                        // SAFETY: `s` is unique to worker `w` and within `0..16`.
                        let wal_slot_out = unsafe { &mut *ws_ptr.ptr().add(s) };
                        // SAFETY: `s` is unique to worker `w` and within `0..16`.
                        let wal_acct_out = unsafe { &mut *wa_ptr.ptr().add(s) };
                        // SAFETY: `s` is unique to worker `w` and within `0..16`.
                        let exp_out = unsafe { &mut *ex_ptr.ptr().add(s) };
                        // SAFETY: `s` is unique to worker `w` and within `0..16`.
                        let res = unsafe { &mut *res_ptr.ptr().add(s) };
                        *res = process_hot_shard_batch(
                            shard,
                            batch,
                            l0_out,
                            commit_out,
                            wal_slot_out,
                            wal_acct_out,
                            exp_out,
                        );
                    }
                });
            }

            let mut any_hot_evicted = acct_ro_evicted;
            for res in shard_results {
                if res? {
                    any_hot_evicted = true;
                }
            }

            // Drain per-shard L0, expiring slots, WAL deltas (fast slice copies), and route commit keys to 16 nibble shards.
            for s in 0..16 {
                let l0_src = self.l0_shard_batches[s].as_slice();
                if !l0_src.is_empty() {
                    if self.l0_buffer.len() + l0_src.len() <= self.l0_buffer.capacity() {
                        self.l0_buffer.extend_from_slice(l0_src)?;
                    } else {
                        for i in 0..self.l0_shard_batches[s].len() {
                            let rec = self.l0_shard_batches[s][i];
                            if self.l0_buffer.len() >= self.l0_buffer.capacity() {
                                let (flushed, dropped, merged, wamp) =
                                    self.flush_l0_to_l1(current_epoch)?;
                                l1_flushes += flushed;
                                l1_expired_dropped += dropped;
                                l2_merges += merged;
                                if wamp > 0.0 {
                                    write_amp_bytes_per_update = wamp;
                                }
                            }
                            self.l0_buffer.push(rec)?;
                        }
                    }
                }
                let exp_rem = self
                    .expiring_slots
                    .capacity()
                    .saturating_sub(self.expiring_slots.len());
                if exp_rem > 0 && !self.expiring_shard_batches[s].is_empty() {
                    let take = exp_rem.min(self.expiring_shard_batches[s].len());
                    self.expiring_slots
                        .extend_from_slice(&self.expiring_shard_batches[s][..take]);
                }
                let ws_rem = self
                    .wal_delta_scratch
                    .slots
                    .capacity()
                    .saturating_sub(self.wal_delta_scratch.slots.len());
                if ws_rem > 0 && !self.wal_slot_shard_batches[s].is_empty() {
                    let take = ws_rem.min(self.wal_slot_shard_batches[s].len());
                    let _ = self
                        .wal_delta_scratch
                        .slots
                        .extend_from_slice(&self.wal_slot_shard_batches[s][..take]);
                }
                let wa_rem = self
                    .wal_delta_scratch
                    .accounts
                    .capacity()
                    .saturating_sub(self.wal_delta_scratch.accounts.len());
                if wa_rem > 0 && !self.wal_acct_shard_batches[s].is_empty() {
                    let take = wa_rem.min(self.wal_acct_shard_batches[s].len());
                    let _ = self
                        .wal_delta_scratch
                        .accounts
                        .extend_from_slice(&self.wal_acct_shard_batches[s][..take]);
                }
                for &(ck, lv) in &self.commit_out_shard_batches[s] {
                    let c_shard = (ck.0[0] >> 4) as usize;
                    self.commit_shard_batches[c_shard].push((ck, lv));
                }
            }
            if any_hot_evicted {
                self.hot_evicted_since_l1_flush = true;
            }

            // Route NDB MPT leaf mutations (3/tx in T11Ring mode, 0 in EpochDrop mode!) into commit shards.
            let ndb_src = self.ndb_mpt_writes_scratch.as_slice();
            if !ndb_src.is_empty() {
                let ndb_rem = self
                    .wal_delta_scratch
                    .ndb_slots
                    .capacity()
                    .saturating_sub(self.wal_delta_scratch.ndb_slots.len());
                if ndb_rem > 0 {
                    let take = ndb_rem.min(ndb_src.len());
                    let _ = self
                        .wal_delta_scratch
                        .ndb_slots
                        .extend_from_slice(&ndb_src[..take]);
                }
                for &w in ndb_src {
                    let lv = leaf_val_for_u256(w.value)?;
                    let c_shard = (w.hashed_slot.0[0] >> 4) as usize;
                    self.commit_shard_batches[c_shard].push((w.hashed_slot, lv));
                }
            }

            self.committer.upsert_sharded_with_pool(
                &self.commit_shard_batches,
                block_num,
                &self.pool,
            )?;
        } else {
            let mut noop = NoopReveal;

            for idx in 0..self.final_writes_scratch.len() {
                let (key, val) = self.final_writes_scratch[idx];
                let mut expiry_epoch = EXPIRY_IMMORTAL;
                if has_any_expiry {
                    while exp_cursor < exp_len && self.write_expiry_scratch[exp_cursor].0 < key {
                        exp_cursor += 1;
                    }
                    while exp_cursor < exp_len && self.write_expiry_scratch[exp_cursor].0 == key {
                        expiry_epoch = self.write_expiry_scratch[exp_cursor].2;
                        exp_cursor += 1;
                    }
                }

                match key {
                    StateKey::Slot(addr, slot) => {
                        if self.hot.insert_slot(addr, slot, val, true).is_err() {
                            self.hot_evicted_since_l1_flush = true;
                        }
                        let owner = keccak256(addr.as_bytes());
                        let hslot = keccak256(&slot.0);
                        let rec = if val.is_zero() {
                            L1Record::new_delete(owner, hslot, expiry_epoch)
                        } else {
                            L1Record::new_put(owner, hslot, val.0, 32, expiry_epoch)
                        };
                        if self.l0_buffer.len() >= self.l0_buffer.capacity() {
                            let (flushed, dropped, merged, wamp) =
                                self.flush_l0_to_l1(current_epoch)?;
                            l1_flushes += flushed;
                            l1_expired_dropped += dropped;
                            l2_merges += merged;
                            if wamp > 0.0 {
                                write_amp_bytes_per_update = wamp;
                            }
                        }
                        self.l0_buffer.push(rec)?;
                        if expiry_epoch != EXPIRY_IMMORTAL
                            && self.expiring_slots.len() < self.expiring_slots.capacity()
                        {
                            self.expiring_slots.push(ExpiringSlotMeta {
                                addr,
                                slot,
                                expiry_epoch,
                            });
                        }
                        if self.wal_delta_scratch.slots.len()
                            < self.wal_delta_scratch.slots.capacity()
                        {
                            let _ = self.wal_delta_scratch.slots.push(SlotWrite {
                                address: addr,
                                hashed_addr: owner,
                                slot,
                                hashed_slot: hslot,
                                value: val,
                            });
                        }
                        let ck = commit_key_for_l1(&owner, &hslot);
                        let lv = leaf_val_for_u256(val)?;
                        self.committer.upsert(&ck, lv, block_num, &mut noop)?;
                    }
                    StateKey::Account(addr) => {
                        let acc = if val.is_zero() {
                            None
                        } else {
                            Some(Account {
                                balance: val,
                                ..Account::EMPTY
                            })
                        };
                        if self.hot.insert_account(addr, acc, true).is_err()
                            || self
                                .hot_accounts_ro
                                .insert(addr, U256::ZERO, val, true)
                                .is_err()
                        {
                            self.hot_evicted_since_l1_flush = true;
                        }
                        let haddr = keccak256(addr.as_bytes());
                        let rec = if val.is_zero() {
                            L1Record::new_delete(H256::ZERO, haddr, expiry_epoch)
                        } else {
                            L1Record::new_put(H256::ZERO, haddr, val.0, 32, expiry_epoch)
                        };
                        if self.l0_buffer.len() >= self.l0_buffer.capacity() {
                            let (flushed, dropped, merged, wamp) =
                                self.flush_l0_to_l1(current_epoch)?;
                            l1_flushes += flushed;
                            l1_expired_dropped += dropped;
                            l2_merges += merged;
                            if wamp > 0.0 {
                                write_amp_bytes_per_update = wamp;
                            }
                        }
                        self.l0_buffer.push(rec)?;
                        if self.wal_delta_scratch.accounts.len()
                            < self.wal_delta_scratch.accounts.capacity()
                        {
                            let _ = self.wal_delta_scratch.accounts.push(AccountWrite {
                                address: addr,
                                hashed_addr: haddr,
                                account: acc,
                            });
                        }
                        let lv = leaf_val_for_u256(val)?;
                        self.committer.upsert(&haddr, lv, block_num, &mut noop)?;
                    }
                }
            }

            // Apply NDB MPT leaf mutations (3/tx in T11Ring mode, 0 in EpochDrop mode!).
            for &w in self.ndb_mpt_writes_scratch.as_slice() {
                if self.wal_delta_scratch.ndb_slots.len()
                    < self.wal_delta_scratch.ndb_slots.capacity()
                {
                    let _ = self.wal_delta_scratch.ndb_slots.push(w);
                }
                let lv = leaf_val_for_u256(w.value)?;
                self.committer
                    .upsert(&w.hashed_slot, lv, block_num, &mut noop)?;
            }
        }

        let mpt_leaves_mutated = ndb_stats
            .mpt_writes
            .saturating_add(self.final_writes_scratch.len() as u32);

        // Flush L0 -> L1 when threshold reached (applying TIP-5 expiry sweep!).

        if self.l0_buffer.len() >= self.cfg.l1_flush_threshold {
            let (flushed, dropped, merged, wamp) = self.flush_l0_to_l1(current_epoch)?;
            l1_flushes += flushed;
            l1_expired_dropped += dropped;
            l2_merges += merged;
            write_amp_bytes_per_update = wamp;
        }

        // ------------------------------------------------------------------
        // Phase 4: State Root (EthMpt or BinaryBlake3) + TIP-3a Delayed Root
        // ------------------------------------------------------------------
        let parent_root = self.last_state_root;
        let post_root = self.committer.compute_root_with_pool(&self.pool)?;
        let header_root = if self.policy.delayed_root && !self.delayed_root.wrong_delay_lag {
            parent_root
        } else {
            post_root
        };
        self.last_state_root = post_root;
        self.last_header_root = header_root;
        self.last_block_num = block_num;

        // ------------------------------------------------------------------
        // Phase 5: Single Mirrored WAL Append + Sync per Block
        // ------------------------------------------------------------------
        self.wal_delta_scratch.block_num = block_num;
        self.wal_delta_scratch.parent_root = parent_root;
        self.wal_delta_scratch.state_root = post_root;
        self.wal_delta_scratch.ndb_root = H256::ZERO;

        let off_before = self.wal.write_offset();
        let (_seq, off_after) = self
            .wal
            .append(&mut self.io, 0, &self.wal_delta_scratch, true)?;
        let wal_bytes_written = if off_after >= off_before {
            off_after - off_before
        } else {
            (self.wal.half_bytes() - off_before) + off_after
        };

        Ok(ShardedBlockReport {
            block_num,
            timestamp: block_timestamp,
            accepted_txs,
            rejected_nonces,
            state_root: post_root,
            header_root,
            aborts,
            re_executions,
            delta_folds,
            rogue_materializations,
            mpt_leaves_mutated,
            l1_flushes,
            l1_expired_dropped,
            l2_merges,
            write_amp_bytes_per_update,
            wal_bytes_written,
        })
    }

    /// Force an L0 -> L1 sorted run flush (applying TIP-5 expiry sweep when enabled).
    /// Returns `(l1_flushes, expired_dropped, l2_merges, write_amp_bytes_per_update)`.
    pub fn flush_l0_to_l1(&mut self, current_epoch: u32) -> Result<(u64, u64, u64, f64)> {
        if self.l0_buffer.is_empty() {
            return Ok((0, 0, 0, 0.0));
        }

        self.l1_merge_scratch.clear();
        let existing_len = self.l1_run.len();
        let incoming_len = self.l0_buffer.len();
        let can_merge_existing =
            existing_len.saturating_add(incoming_len) <= self.l1_merge_scratch.capacity();
        if can_merge_existing {
            for &rec in self.l1_run.records() {
                self.l1_merge_scratch.push(rec)?;
            }
        }
        for &rec in self.l0_buffer.as_slice() {
            if self.l1_merge_scratch.len() < self.l1_merge_scratch.capacity() {
                self.l1_merge_scratch.push(rec)?;
            }
        }

        let enforce_expiry =
            self.policy.state_expiry && self.cfg.canary != Canary::SkipTip5ExpirySweep;
        let stats = self.l1_run.build_from_unsorted(
            self.l1_merge_scratch.as_mut_slice(),
            current_epoch,
            enforce_expiry,
        )?;

        if enforce_expiry && !self.expiring_slots.is_empty() {
            let mut keep = 0usize;
            let total = self.expiring_slots.len();
            for i in 0..total {
                let meta = self.expiring_slots[i];
                if meta.expiry_epoch != EXPIRY_IMMORTAL && meta.expiry_epoch <= current_epoch {
                    // Evict expired slot from HotTable so get_slot reflects TIP-5 expiry!
                    let owner = keccak256(meta.addr.as_bytes());
                    let hslot = keccak256(&meta.slot.0);
                    if self.l1_run.get(&owner, &hslot).is_none() {
                        let _ = self
                            .hot
                            .insert_slot(meta.addr, meta.slot, U256::ZERO, false);
                    }
                } else {
                    self.expiring_slots[keep] = meta;
                    keep += 1;
                }
            }
            self.expiring_slots.truncate(keep);
        }

        self.l0_buffer.clear();
        self.hot.mark_all_clean();
        self.hot_accounts_ro.mark_all_clean();
        self.hot_evicted_since_l1_flush = false;
        self.total_l1_flushes += 1;

        let mut l2_merges = 0u64;
        if self
            .total_l1_flushes
            .is_multiple_of(self.cfg.l2_merge_ratio as u64)
        {
            self.rebuild_compact_dir_from_l1()?;
            self.total_l2_merges += 1;
            l2_merges = 1;
        }

        Ok((
            1,
            stats.expired_dropped as u64,
            l2_merges,
            stats.write_amp_bytes_per_update,
        ))
    }

    fn rebuild_compact_dir_from_l1(&mut self) -> Result<()> {
        self.compact_dir.clear();
        self.compact_dir_scratch.clear();
        let records = self.l1_run.records();
        if records.is_empty() {
            return Ok(());
        }

        const RECS_PER_PAGE: usize = 32;
        let mut page_idx = 0usize;
        let mut pos = 0usize;
        while pos < records.len()
            && self.compact_dir_scratch.len() < self.compact_dir_scratch.capacity()
        {
            let chunk_end = (pos + RECS_PER_PAGE).min(records.len());
            let first = &records[pos];
            let mut fence = compact_fence_prefix(&first.owner, &first.key);
            if self.cfg.canary == Canary::WrongCompactDirLookup {
                fence ^= 0xFFFF_FFFF_FFFF_FFFF;
            }
            self.compact_dir_scratch.push(CompactDirEntry {
                fence_prefix: fence,
                page_id: page_idx as u32,
                superblock_id: (page_idx / PAGES_PER_SUPERBLOCK) as u16,
                key_count: (chunk_end - pos) as u16,
            })?;
            page_idx += 1;
            pos = chunk_end;
        }
        self.compact_dir_scratch
            .as_mut_slice()
            .sort_unstable_by_key(|e| e.fence_prefix);
        for &entry in self.compact_dir_scratch.as_slice() {
            self.compact_dir.insert_sorted(entry)?;
        }
        Ok(())
    }

    /// Read-only storage slot lookup across HotTable -> L0 buffer -> bloom-guarded L1 sorted run.
    pub fn get_slot(&self, addr: &Address, slot: &U256) -> Option<U256> {
        let shard_idx = ShardedHotTable::shard_for_slot(addr, slot);
        let mut out = [HotLookup::Miss; 1];
        self.hot
            .shard(shard_idx)
            .slots
            .get_batch_ro(&[(*addr, *slot)], &mut out);
        match out[0] {
            HotLookup::Present(v) => return if v.is_zero() { None } else { Some(v) },
            HotLookup::Absent => return None,
            HotLookup::Miss => {}
        }

        if !self.hot_evicted_since_l1_flush && self.l1_run.is_empty() {
            return None;
        }
        let owner = keccak256(addr.as_bytes());
        let hslot = keccak256(&slot.0);
        if self.hot_evicted_since_l1_flush {
            for rec in self.l0_buffer.as_slice().iter().rev() {
                if rec.owner == owner && rec.key == hslot {
                    return decode_l1_u256(rec);
                }
            }
        }
        let bypass_bloom = self.cfg.canary == Canary::BypassL1Bloom;
        l1_lookup(&self.l1_run, &owner, &hslot, bypass_bloom)
    }

    /// Persist a CRC32C-verified `ShardedNonceDb` snapshot to `FileId::NDB_CK0` (zero allocations).
    pub fn checkpoint_ndb_snapshot(&mut self) -> Result<usize> {
        let needed = self.ndb.snapshot_size_bytes();
        let aligned = needed.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        if aligned > self.io.buf_size() {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: aligned,
            });
        }
        let written = {
            let buf = self.io.buf_mut(1);
            buf[..aligned].fill(0);
            self.ndb.serialize_snapshot(&mut buf[..needed])?
        };
        self.io.write_sync(FileId::NDB_CK0, 0, aligned as u32, 1)?;
        self.io.sync_file(FileId::NDB_CK0)?;
        Ok(written)
    }

    /// Recover `ShardedNonceDb` snapshot (from `FileId::NDB_CK0` if present) and replay
    /// all committed WAL blocks from `FileId::WAL`, restoring hot state, L0, and state root.
    pub fn recover_snapshot(&mut self) -> Result<RecoveryStats> {
        // 1. Restore NDB snapshot if present on NDB_CK0.
        let ck_len = self.io.buf_size().min(64 * 1024);
        if self
            .io
            .read_sync(FileId::NDB_CK0, 0, ck_len as u32, 1)
            .is_ok()
        {
            let has_magic = self.io.buf(1).len() >= SHARDED_SNAPSHOT_MAGIC.len()
                && self.io.buf(1)[..SHARDED_SNAPSHOT_MAGIC.len()] == SHARDED_SNAPSHOT_MAGIC;
            if has_magic {
                self.ndb.restore_snapshot(&self.io.buf(1)[..ck_len])?;
            }
        }

        // 2. Replay MirroredWal from seq=1, offset=0.
        self.hot.clear();
        self.hot_accounts_ro.clear();
        self.l0_buffer.clear();
        self.l1_run.clear();
        self.committer.clear();

        let mut replayed_block = 0u64;
        let mut expected_root = empty_root_for(self.policy.commitment, self.cfg.blake3_bucket_bits);
        let mut prev_root = expected_root;
        let mut noop = NoopReveal;

        let hot = &mut self.hot;
        let hot_accounts_ro = &mut self.hot_accounts_ro;
        let l0_buffer = &mut self.l0_buffer;
        let committer = &mut self.committer;
        let recovery_scratch = &mut self.recovery_delta_scratch;
        let threads = self.cfg.threads;

        let stats = self.wal.recover(
            &mut self.io,
            0,
            1,
            1,
            0,
            recovery_scratch,
            |hdr, _off, delta| {
                prev_root = expected_root;
                for &aw in delta.accounts.as_slice() {
                    let val = aw.account.map_or(U256::ZERO, |a| a.balance);
                    let _ = hot.insert_account(aw.address, aw.account, false);
                    let _ = hot_accounts_ro.insert(aw.address, U256::ZERO, val, false);
                    let rec = if val.is_zero() {
                        L1Record::new_delete(H256::ZERO, aw.hashed_addr, EXPIRY_IMMORTAL)
                    } else {
                        L1Record::new_put(H256::ZERO, aw.hashed_addr, val.0, 32, EXPIRY_IMMORTAL)
                    };
                    if l0_buffer.len() < l0_buffer.capacity() {
                        let _ = l0_buffer.push(rec);
                    }
                    let lv = leaf_val_for_u256(val)?;
                    committer.upsert(&aw.hashed_addr, lv, hdr.block_num, &mut noop)?;
                }
                for &sw in delta.slots.as_slice() {
                    let _ = hot.insert_slot(sw.address, sw.slot, sw.value, false);
                    let rec = if sw.value.is_zero() {
                        L1Record::new_delete(sw.hashed_addr, sw.hashed_slot, EXPIRY_IMMORTAL)
                    } else {
                        L1Record::new_put(
                            sw.hashed_addr,
                            sw.hashed_slot,
                            sw.value.0,
                            32,
                            EXPIRY_IMMORTAL,
                        )
                    };
                    if l0_buffer.len() < l0_buffer.capacity() {
                        let _ = l0_buffer.push(rec);
                    }
                    let ck = commit_key_for_l1(&sw.hashed_addr, &sw.hashed_slot);
                    let lv = leaf_val_for_u256(sw.value)?;
                    committer.upsert(&ck, lv, hdr.block_num, &mut noop)?;
                }
                for &nw in delta.ndb_slots.as_slice() {
                    let lv = leaf_val_for_u256(nw.value)?;
                    committer.upsert(&nw.hashed_slot, lv, hdr.block_num, &mut noop)?;
                }
                let computed = committer.compute_root(threads)?;
                if computed != hdr.state_root {
                    return Err(Error::Corrupt(
                        "v2 WAL recovery state_root mismatch against header",
                    ));
                }
                replayed_block = hdr.block_num;
                expected_root = hdr.state_root;
                Ok(())
            },
        )?;

        self.hot_evicted_since_l1_flush = !self.l0_buffer.is_empty();
        self.last_block_num = replayed_block;
        self.last_state_root = expected_root;
        self.last_header_root = if self.policy.delayed_root && !self.delayed_root.wrong_delay_lag {
            prev_root
        } else {
            expected_root
        };
        Ok(stats)
    }

    /// Open and recover a `ShardedTempoDb` instance after crash / power loss.
    pub fn open_and_recover(cfg: ShardedDbConfig, io: E) -> Result<Self> {
        let mut db = Self::new(cfg, io)?;
        let _ = db.recover_snapshot()?;
        Ok(db)
    }

    /// Verify all internal structural invariants across HotTable, ShardedNonceDb,
    /// UnifiedCommitter, L1SortedRun, and CompactDir.
    pub fn check_invariants(&self) {
        let hot_stats = self.hot.stats();
        assert!(hot_stats.live_accounts <= hot_stats.account_capacity);
        assert!(hot_stats.live_slots <= hot_stats.slot_capacity);

        self.ndb.check_invariants();
        self.committer.check_invariants();

        // L1SortedRun strictly ascending key order.
        let recs = self.l1_run.records();
        for w in recs.windows(2) {
            assert!(
                w[0].sort_key() < w[1].sort_key(),
                "L1SortedRun records must be strictly sorted"
            );
        }

        // CompactDir non-decreasing fence_prefix order.
        let dir_entries = self.compact_dir.entries();
        for w in dir_entries.windows(2) {
            assert!(
                w[0].fence_prefix <= w[1].fence_prefix,
                "CompactDir entries must be in non-decreasing fence_prefix order"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_io::{FaultConfig, SimIo};

    fn make_v2_sim_io(cfg: &ShardedDbConfig, seed: u64) -> SimIo {
        let mut sim = SimIo::new(seed, 8, 256 * 1024, FaultConfig::default()).unwrap();
        sim.create_file(FileId::DATA, 1024 * 1024).unwrap();
        sim.create_file(FileId::WAL, cfg.wal_bytes as usize)
            .unwrap();
        sim.create_file(FileId::NDB_CK0, 64 * 1024).unwrap();
        sim.create_file(FileId::NDB_CK1, 64 * 1024).unwrap();
        sim
    }

    fn tx_hash_for(block: u64, idx: u32) -> H256 {
        let mut buf = [0u8; 12];
        buf[..8].copy_from_slice(&block.to_le_bytes());
        buf[8..12].copy_from_slice(&idx.to_le_bytes());
        keccak256(&buf)
    }

    /// Build a mixed workload containing:
    /// - Disjoint slot writes
    /// - Commutative DeltaAdd writes to a shared FeeManager vault
    /// - Contended read-modify-write chain (forces Block-STM aborts & re-executions)
    /// - Pinned UserVault hot-domain transactions
    /// - A rogue mid-block FeeManager SLOAD reader
    fn build_mixed_block(
        block_num: u64,
        timestamp: u64,
        vault_addr: Address,
        vault_selector: u32,
        fee_key: StateKey,
        audit_key: StateKey,
    ) -> Vec<ShardedTxSpec> {
        let mut txs = Vec::with_capacity(32);
        let valid_before = timestamp + 15;

        // 0..10: parallel transfers + FeeManager DeltaAdd(+10)
        for i in 0u32..10 {
            let mut spec = ShardedTxSpec::empty(i, tx_hash_for(block_num, i), valid_before);
            spec.target = Address::from_u64(100 + u64::from(i));
            spec.selector = 0xA905_9CBB;
            let user_slot =
                StateKey::Slot(Address::from_u64(100 + u64::from(i)), U256::from_u64(1));
            spec.writes[0] = (
                user_slot,
                MvWrite::Value(U256::from_u64(block_num * 100 + u64::from(i) + 1)),
                EXPIRY_IMMORTAL,
            );
            spec.writes[1] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
            spec.write_len = 2;
            txs.push(spec);
        }

        // 10: Rogue mid-block FeeManager SLOAD reader!
        {
            let mut rogue = ShardedTxSpec::empty(10, tx_hash_for(block_num, 10), valid_before);
            rogue.target = Address::from_u64(999);
            rogue.selector = 0xDEAD_BEEF;
            rogue.reads[0] = fee_key;
            rogue.read_len = 1;
            rogue.writes[0] = (audit_key, MvWrite::Value(U256::ZERO), EXPIRY_IMMORTAL);
            rogue.write_len = 1;
            rogue.is_rogue_fee_reader = true;
            txs.push(rogue);
        }

        // 11..19: Pinned UserVault hot-domain sequential read-modify-write chain
        let vault_slot = StateKey::Slot(vault_addr, U256::from_u64(7));
        for k in 0u32..8 {
            let idx = 11 + k;
            let mut spec = ShardedTxSpec::empty(idx, tx_hash_for(block_num, idx), valid_before);
            spec.target = vault_addr;
            spec.selector = vault_selector;
            spec.reads[0] = vault_slot;
            spec.read_len = 1;
            spec.writes[0] = (
                vault_slot,
                MvWrite::Value(U256::from_u64(3)),
                EXPIRY_IMMORTAL,
            );
            spec.write_len = 1;
            txs.push(spec);
        }

        // 19..27: Unpinned contended read-modify-write chain (triggers Block-STM aborts on T=16!)
        let hot_slot = StateKey::Slot(Address::from_u64(555), U256::from_u64(9));
        for k in 0u32..8 {
            let idx = 19 + k;
            let mut spec = ShardedTxSpec::empty(idx, tx_hash_for(block_num, idx), valid_before);
            spec.target = Address::from_u64(555);
            spec.selector = 0x1234_0000 + k;
            spec.reads[0] = hot_slot;
            spec.read_len = 1;
            spec.writes[0] = (hot_slot, MvWrite::Value(U256::from_u64(5)), EXPIRY_IMMORTAL);
            spec.write_len = 1;
            txs.push(spec);
        }

        // 27..32: More FeeManager DeltaAdd(+10) after rogue reader
        for k in 0u32..5 {
            let idx = 27 + k;
            let mut spec = ShardedTxSpec::empty(idx, tx_hash_for(block_num, idx), valid_before);
            spec.target = Address::from_u64(200 + u64::from(k));
            spec.selector = 0xA905_9CBB;
            spec.writes[0] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
            spec.write_len = 1;
            txs.push(spec);
        }

        txs
    }

    #[test]
    fn all_five_fork_policy_rungs_end_to_end() {
        let vault_addr = Address::from_u64(777);
        let vault_sel = 0xCAFE_BABE;
        let fee_key = StateKey::Slot(Address::from_u64(42), U256::from_u64(0));
        let audit_key = StateKey::Slot(Address::from_u64(42), U256::from_u64(1));

        for (rung_name, policy) in ForkPolicy::ALL_RUNGS {
            let mut cfg = ShardedDbConfig::sim_default(*policy);
            cfg.threads = 4;
            let sim = make_v2_sim_io(&cfg, 101);
            let mut db = ShardedTempoDb::new(cfg, sim).unwrap();
            db.mv_scheduler.register_hot_domain(vault_addr, vault_sel);

            let mut prev_state_root = db.state_root();
            for b in 1u64..=4 {
                let ts = 1_000 + b * 2;
                let txs = build_mixed_block(b, ts, vault_addr, vault_sel, fee_key, audit_key);
                let report = db.execute_and_commit_block(b, ts, b as u32, &txs).unwrap();
                assert_eq!(report.accepted_txs, 32, "rung {rung_name} block {b}");
                assert_eq!(report.rejected_nonces, 0, "rung {rung_name} block {b}");
                assert!(report.wal_bytes_written > 0, "rung {rung_name} block {b}");

                if policy.delayed_root {
                    assert_eq!(
                        report.header_root, prev_state_root,
                        "rung {rung_name} block {b} must emit 1-block delayed header_root"
                    );
                } else {
                    assert_eq!(
                        report.header_root, report.state_root,
                        "rung {rung_name} block {b} must emit synchronous header_root"
                    );
                }

                // T11Ring emits 3 MPT leaves/tx; EpochDrop emits 0 NDB MPT leaves!
                if policy.nonce_mode == NonceMode::T11Ring {
                    assert!(
                        report.mpt_leaves_mutated >= 32 * 3,
                        "rung {rung_name} T11Ring must mutate >= 3*txs MPT leaves"
                    );
                }

                // Day-0 rogue SLOAD materializes prefix sum (100 per block); TIP-2 sees base_val!
                let audit_val = db
                    .get_slot(&Address::from_u64(42), &U256::from_u64(1))
                    .unwrap_or(U256::ZERO);
                if policy.deferred_fees {
                    assert_eq!(report.rogue_materializations, 0, "rung {rung_name}");
                    let expected_base = U256::from_u64((b - 1) * 150);
                    assert_eq!(audit_val, expected_base, "rung {rung_name} TIP-2 audit");
                } else {
                    assert!(report.rogue_materializations >= 1, "rung {rung_name}");
                    let expected_prefix = U256::from_u64((b - 1) * 150 + 100);
                    assert_eq!(audit_val, expected_prefix, "rung {rung_name} Day-0 audit");
                }

                prev_state_root = report.state_root;
                db.check_invariants();
            }

            // Final fee balance must be 4 blocks * 15 DeltaAdd(10) = 600 across ALL rungs!
            assert_eq!(
                db.get_slot(&Address::from_u64(42), &U256::from_u64(0)),
                Some(U256::from_u64(600)),
                "rung {rung_name} fee balance mismatch"
            );
            // Vault slot: 4 blocks * 8 txs * +3 = 96 across ALL rungs!
            assert_eq!(
                db.get_slot(&vault_addr, &U256::from_u64(7)),
                Some(U256::from_u64(96)),
                "rung {rung_name} vault balance mismatch"
            );
        }
    }

    #[test]
    fn bit_exact_t1_vs_t16_eth_mpt_and_flat_binary_blake3() {
        let vault_addr = Address::from_u64(777);
        let vault_sel = 0xCAFE_BABE;
        let fee_key = StateKey::Slot(Address::from_u64(42), U256::from_u64(0));
        let audit_key = StateKey::Slot(Address::from_u64(42), U256::from_u64(1));

        let policies = [
            ("day0_eth_mpt", ForkPolicy::mainnet_today()),
            (
                "day0_blake3",
                ForkPolicy {
                    commitment: CommitmentMode::FlatBinaryBlake3,
                    ..ForkPolicy::mainnet_today()
                },
            ),
            ("rung4_blake3_dag", ForkPolicy::rung4_all_tips()),
        ];

        for (label, policy) in policies {
            let mut cfg1 = ShardedDbConfig::sim_default(policy);
            cfg1.threads = 1;
            let mut cfg16 = ShardedDbConfig::sim_default(policy);
            cfg16.threads = 16;

            let mut db1 = ShardedTempoDb::new(cfg1, make_v2_sim_io(&cfg1, 55)).unwrap();
            let mut db16 = ShardedTempoDb::new(cfg16, make_v2_sim_io(&cfg16, 55)).unwrap();
            db1.mv_scheduler.register_hot_domain(vault_addr, vault_sel);
            db16.mv_scheduler.register_hot_domain(vault_addr, vault_sel);

            for b in 1u64..=5 {
                let ts = 2_000 + b * 2;
                let txs = build_mixed_block(b, ts, vault_addr, vault_sel, fee_key, audit_key);
                let r1 = db1.execute_and_commit_block(b, ts, b as u32, &txs).unwrap();
                let r16 = db16
                    .execute_and_commit_block(b, ts, b as u32, &txs)
                    .unwrap();

                assert_eq!(
                    r1.state_root, r16.state_root,
                    "{label} block {b}: T=1 vs T=16 state_root mismatch"
                );
                assert_eq!(
                    r1.header_root, r16.header_root,
                    "{label} block {b}: T=1 vs T=16 header_root mismatch"
                );
                assert_eq!(r1.accepted_txs, r16.accepted_txs, "{label} block {b}");
                assert_eq!(
                    db1.get_slot(&Address::from_u64(42), &U256::from_u64(0)),
                    db16.get_slot(&Address::from_u64(42), &U256::from_u64(0)),
                    "{label} block {b}: fee slot mismatch"
                );
                assert_eq!(
                    db1.get_slot(&Address::from_u64(42), &U256::from_u64(1)),
                    db16.get_slot(&Address::from_u64(42), &U256::from_u64(1)),
                    "{label} block {b}: audit slot mismatch"
                );
                assert_eq!(
                    db1.get_slot(&vault_addr, &U256::from_u64(7)),
                    db16.get_slot(&vault_addr, &U256::from_u64(7)),
                    "{label} block {b}: vault slot mismatch"
                );
                assert_eq!(
                    db1.get_slot(&Address::from_u64(555), &U256::from_u64(9)),
                    db16.get_slot(&Address::from_u64(555), &U256::from_u64(9)),
                    "{label} block {b}: hot contended slot mismatch"
                );
            }
            db1.check_invariants();
            db16.check_invariants();
        }
    }

    #[test]
    fn runtime_zero_migration_fork_switch_rung0_through_rung4() {
        let vault_addr = Address::from_u64(777);
        let vault_sel = 0xCAFE_BABE;
        let fee_key = StateKey::Slot(Address::from_u64(42), U256::from_u64(0));
        let audit_key = StateKey::Slot(Address::from_u64(42), U256::from_u64(1));

        let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
        cfg.threads = 4;
        let mut db = ShardedTempoDb::new(cfg, make_v2_sim_io(&cfg, 99)).unwrap();
        db.mv_scheduler.register_hot_domain(vault_addr, vault_sel);

        let rungs = [
            ForkPolicy::mainnet_today(),
            ForkPolicy::rung1_epoch_nonces(),
            ForkPolicy::rung2_deferred_fees_and_root(),
            ForkPolicy::rung3_enforced_access_lists(),
            ForkPolicy::rung4_all_tips(),
        ];

        for (step, &policy) in rungs.iter().enumerate() {
            if step > 0 {
                db.set_fork_policy(policy).unwrap();
            }
            assert_eq!(db.policy, policy);
            assert_eq!(db.committer.mode(), policy.commitment);
            assert_eq!(db.ndb.mode(), policy.nonce_mode);

            let b = (step as u64) + 1;
            let ts = 5_000 + b * 2;
            let txs = build_mixed_block(b, ts, vault_addr, vault_sel, fee_key, audit_key);
            let prev_root = db.state_root();
            let report = db.execute_and_commit_block(b, ts, b as u32, &txs).unwrap();
            assert_eq!(report.accepted_txs, 32);
            if policy.delayed_root {
                assert_eq!(report.header_root, prev_root);
            } else {
                assert_eq!(report.header_root, report.state_root);
            }
            db.check_invariants();
        }

        // State accumulated continuously across all 5 live fork transitions without migration!
        assert_eq!(
            db.get_slot(&Address::from_u64(42), &U256::from_u64(0)),
            Some(U256::from_u64(5 * 150))
        );
        assert_eq!(
            db.get_slot(&vault_addr, &U256::from_u64(7)),
            Some(U256::from_u64(5 * 24))
        );
    }

    #[test]
    fn tip5_expiry_sweep_drops_expired_and_preserves_immortal_and_future() {
        let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::rung4_all_tips());
        cfg.threads = 1;
        cfg.l1_flush_threshold = 4; // Force immediate L0->L1 flush!
        let mut db = ShardedTempoDb::new(cfg, make_v2_sim_io(&cfg, 33)).unwrap();

        let addr = Address::from_u64(88);
        let expired_slot = U256::from_u64(1);
        let immortal_slot = U256::from_u64(2);
        let future_slot = U256::from_u64(3);
        let boundary_slot = U256::from_u64(4);

        let mut tx = ShardedTxSpec::empty(0, tx_hash_for(1, 0), 1_020);
        tx.writes[0] = (
            StateKey::Slot(addr, expired_slot),
            MvWrite::Value(U256::from_u64(111)),
            5, // expires at epoch <= 5
        );
        tx.writes[1] = (
            StateKey::Slot(addr, immortal_slot),
            MvWrite::Value(U256::from_u64(222)),
            EXPIRY_IMMORTAL, // 0 = immortal
        );
        tx.writes[2] = (
            StateKey::Slot(addr, future_slot),
            MvWrite::Value(U256::from_u64(333)),
            20, // future epoch > 10
        );
        tx.writes[3] = (
            StateKey::Slot(addr, boundary_slot),
            MvWrite::Value(U256::from_u64(444)),
            10, // expires at epoch <= 10
        );
        tx.write_len = 4;

        let report = db.execute_and_commit_block(1, 1_000, 10, &[tx]).unwrap();
        assert_eq!(report.l1_flushes, 1);
        assert_eq!(report.l1_expired_dropped, 2);

        // Expired records dropped from both L1 and HotTable!
        assert_eq!(db.get_slot(&addr, &expired_slot), None);
        assert_eq!(db.get_slot(&addr, &boundary_slot), None);
        // Immortal and future records preserved!
        assert_eq!(
            db.get_slot(&addr, &immortal_slot),
            Some(U256::from_u64(222))
        );
        assert_eq!(db.get_slot(&addr, &future_slot), Some(U256::from_u64(333)));
        db.check_invariants();
    }

    #[test]
    fn wal_and_ndb_snapshot_crash_recovery() {
        let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
        cfg.threads = 1;
        let sim = make_v2_sim_io(&cfg, 123);
        let mut db = ShardedTempoDb::new(cfg, sim).unwrap();

        let addr = Address::from_u64(50);
        let slot = U256::from_u64(7);
        let mut tx1 = ShardedTxSpec::empty(0, tx_hash_for(1, 0), 1_020);
        tx1.writes[0] = (
            StateKey::Slot(addr, slot),
            MvWrite::Value(U256::from_u64(9_999)),
            EXPIRY_IMMORTAL,
        );
        tx1.write_len = 1;

        let r1 = db.execute_and_commit_block(1, 1_000, 1, &[tx1]).unwrap();
        let snap_bytes = db.checkpoint_ndb_snapshot().unwrap();
        assert!(snap_bytes > 0);

        let mut sim_after = db.io;
        sim_after.power_loss_reboot();

        let db2 = ShardedTempoDb::open_and_recover(cfg, sim_after).unwrap();
        assert_eq!(db2.last_block_num(), 1);
        assert_eq!(db2.state_root(), r1.state_root);
        assert_eq!(db2.get_slot(&addr, &slot), Some(U256::from_u64(9_999)));
        assert!(db2.ndb.is_seen(&tx1.tx_hash, tx1.valid_before));
        db2.check_invariants();
    }

    #[test]
    fn canary_v1_and_v2_catalog_and_helpers() {
        assert_eq!(Canary::V1_ALL.len(), 25);
        assert_eq!(Canary::ALL.len(), 40);
        for &c in Canary::ALL {
            assert_eq!(Canary::from_name(c.name()), Some(c));
        }
        assert!(
            Canary::SkipReadValidation
                .mv_canaries()
                .skip_read_validation
        );
        assert!(
            Canary::SkipRogueSloadMaterialize
                .mv_canaries()
                .skip_rogue_sload_materialize
        );
        assert!(Canary::DropDeltaFold.mv_canaries().drop_delta_fold);
        assert!(
            Canary::EpochDropEarly
                .sharded_ndb_canaries()
                .epoch_drop_early
        );
        assert!(
            Canary::SkipShardedReplayCheck
                .sharded_ndb_canaries()
                .skip_replay_check
        );
        assert!(
            Canary::BreakRingPtrOrder
                .sharded_ndb_canaries()
                .break_ring_ptr_order
        );
        assert!(
            Canary::WrongBlake3LeafOrder
                .blake3_canaries()
                .wrong_leaf_order
        );
        assert!(
            Canary::SkipBlake3ParentRehash
                .blake3_canaries()
                .skip_parent_rehash
        );
    }
}
