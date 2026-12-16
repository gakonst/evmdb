use tempodb_primitives::{
    Error, ForkPolicy, H256, NonceMode, Refusal, Result, SlotKey, StaticVec, U256, WorkerPool,
    crc32c_update, fast_hash64, keccak256,
};
use tempodb_wal::NdbSlotWrite;

pub const NDB_SHARDS: usize = 16;
pub const DEFAULT_EPOCH_BUCKETS: usize = 512;
pub const SHARDED_SNAPSHOT_MAGIC: [u8; 8] = *b"TMPO_SND";
pub const SHARDED_SNAPSHOT_VERSION: u32 = 1;

const SNAPSHOT_HDR_LEN: usize = 40;
const SNAPSHOT_T11_ENTRY_LEN: usize = 44;
const SNAPSHOT_EPOCH_ENTRY_LEN: usize = 40;
const MODE_T11_RING: u8 = 0;
const MODE_EPOCH_DROP: u8 = 1;

/// Storage slot holding the T11 expiring-nonce ring pointer.
pub const T11_RING_PTR_SLOT: SlotKey = U256::ZERO;

/// Deterministic shard index for a transaction hash (low 4 bits of byte 0).
#[inline]
pub const fn shard_of_hash(tx_hash: &H256) -> usize {
    (tx_hash.as_bytes()[0] & 0x0F) as usize
}

/// Storage slot key for `ring[ring_idx]` in T11Ring mode.
/// Uses domain prefix byte `0x01` so it never collides with `T11_RING_PTR_SLOT`.
#[inline]
pub fn t11_ring_slot_key(ring_idx: u32) -> SlotKey {
    let mut b = [0u8; 32];
    b[0] = 0x01;
    let idx_be = ring_idx.to_be_bytes();
    b[28] = idx_be[0];
    b[29] = idx_be[1];
    b[30] = idx_be[2];
    b[31] = idx_be[3];
    U256::from_be_bytes(b)
}

/// Storage slot key for `seen[tx_hash]` in T11Ring mode.
/// Derived as `keccak256(tx_hash || 0x02)`.
#[inline]
pub fn t11_seen_slot_key(tx_hash: &H256) -> SlotKey {
    let mut preimage = [0u8; 33];
    preimage[..32].copy_from_slice(tx_hash.as_bytes());
    preimage[32] = 0x02;
    U256::from_be_bytes(*keccak256(&preimage).as_bytes())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpiringNonceTx {
    pub tx_idx: u32,
    pub tx_hash: H256,
    pub valid_before: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonceCheckOutcome {
    Accepted {
        ring_slot: Option<u32>,
        evicted_hash: Option<H256>,
    },
    RejectedReplay,
    RejectedExpiryWindow,
    RejectedSetFull,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShardedNonceCanaries {
    pub epoch_drop_early: bool,
    pub skip_replay_check: bool,
    pub break_ring_ptr_order: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockNonceStats {
    pub accepted: u32,
    pub rejected_replay: u32,
    pub rejected_expiry_window: u32,
    pub rejected_set_full: u32,
    pub evicted: u32,
    pub buckets_dropped: u32,
    pub mpt_writes: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct T11RingEntry {
    pub occupied: bool,
    pub tx_hash: H256,
    pub valid_before: u64,
}

impl T11RingEntry {
    pub const EMPTY: Self = Self {
        occupied: false,
        tx_hash: H256::ZERO,
        valid_before: 0,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardedNonceConfig {
    /// Power-of-two capacity per shard for T11Ring `seen` table.
    pub seen_shard_cap_pow2: usize,
    /// Power-of-two number of rotating second-buckets for EpochDrop mode.
    pub epoch_buckets: usize,
    /// Power-of-two capacity per (bucket, shard) for EpochDrop mode.
    pub epoch_bucket_shard_cap_pow2: usize,
    /// Maximum transactions per block for preallocated scratch buffers.
    pub max_block_txs: usize,
}

impl ShardedNonceConfig {
    pub fn default_for_policy(policy: &ForkPolicy) -> Self {
        let ring_cap = (policy.expiring_nonce_capacity as usize).max(1);
        let seen_shard_cap_pow2 = if ring_cap <= 256 {
            (ring_cap * 2).next_power_of_two().max(64)
        } else {
            ((ring_cap / NDB_SHARDS).saturating_mul(4))
                .next_power_of_two()
                .max(64)
        };
        let min_buckets = ((policy.expiring_nonce_max_expiry_secs as usize) + 2)
            .next_power_of_two()
            .max(DEFAULT_EPOCH_BUCKETS);
        Self {
            seen_shard_cap_pow2,
            epoch_buckets: min_buckets,
            epoch_bucket_shard_cap_pow2: 256,
            max_block_txs: 4096,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SeenSlot {
    occupied: bool,
    valid_before: u64,
    tx_hash: H256,
}

impl SeenSlot {
    const EMPTY: Self = Self {
        occupied: false,
        valid_before: 0,
        tx_hash: H256::ZERO,
    };
}

/// Open-addressed backward-shift hash table (zero tombstones, zero hot-path allocs).
#[derive(Debug)]
struct SeenShard {
    slots: Box<[SeenSlot]>,
    mask: usize,
    live: usize,
}

impl SeenShard {
    fn with_capacity_pow2(cap: usize) -> Self {
        assert!(cap >= 16 && cap.is_power_of_two());
        Self {
            slots: vec![SeenSlot::EMPTY; cap].into_boxed_slice(),
            mask: cap - 1,
            live: 0,
        }
    }

    fn empty() -> Self {
        Self {
            slots: Box::new([]),
            mask: 0,
            live: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.live
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn home_bucket(&self, tx_hash: &H256) -> usize {
        (fast_hash64(0x517c_c1b7_2722_0a95, tx_hash.as_bytes()) as usize) & self.mask
    }

    #[inline]
    fn probe_dist(&self, home: usize, pos: usize) -> usize {
        pos.wrapping_sub(home) & self.mask
    }

    fn clear(&mut self) {
        self.slots.fill(SeenSlot::EMPTY);
        self.live = 0;
    }

    #[inline]
    fn get(&self, tx_hash: &H256) -> Option<u64> {
        let cap = self.slots.len();
        let mut idx = self.home_bucket(tx_hash);
        for _ in 0..cap {
            let s = &self.slots[idx];
            if !s.occupied {
                return None;
            }
            if s.tx_hash == *tx_hash {
                return Some(s.valid_before);
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }

    #[inline]
    fn contains(&self, tx_hash: &H256) -> bool {
        self.get(tx_hash).is_some()
    }

    fn insert(&mut self, tx_hash: H256, valid_before: u64) -> Result<()> {
        let cap = self.slots.len();
        let max_load = (cap * 3) / 4;
        let mut idx = self.home_bucket(&tx_hash);
        for _ in 0..cap {
            if !self.slots[idx].occupied {
                if self.live >= max_load {
                    return Err(Error::Refusal(Refusal::Full {
                        resource: "sharded_ndb_seen_shard",
                        capacity: max_load,
                    }));
                }
                self.slots[idx] = SeenSlot {
                    occupied: true,
                    valid_before,
                    tx_hash,
                };
                self.live += 1;
                return Ok(());
            }
            if self.slots[idx].tx_hash == tx_hash {
                self.slots[idx].valid_before = valid_before;
                return Ok(());
            }
            idx = (idx + 1) & self.mask;
        }
        Err(Error::Refusal(Refusal::Full {
            resource: "sharded_ndb_seen_shard",
            capacity: max_load,
        }))
    }

    fn delete_backward_shift(&mut self, tx_hash: &H256) -> Option<u64> {
        let cap = self.slots.len();
        let mask = self.mask;
        let mut hole = self.home_bucket(tx_hash);
        let mut found = false;
        for _ in 0..cap {
            if !self.slots[hole].occupied {
                return None;
            }
            if self.slots[hole].tx_hash == *tx_hash {
                found = true;
                break;
            }
            hole = (hole + 1) & mask;
        }
        if !found {
            return None;
        }

        let removed_vb = self.slots[hole].valid_before;
        self.live -= 1;
        self.slots[hole] = SeenSlot::EMPTY;

        let mut cur = (hole + 1) & mask;
        for _ in 0..cap {
            let entry = self.slots[cur];
            if !entry.occupied {
                break;
            }
            let home = self.home_bucket(&entry.tx_hash);
            if self.probe_dist(home, hole) < self.probe_dist(home, cur) {
                self.slots[hole] = entry;
                self.slots[cur] = SeenSlot::EMPTY;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        Some(removed_vb)
    }

    fn check_invariants(&self, expected_shard: usize) {
        let mut count = 0usize;
        for slot in &self.slots {
            if slot.occupied {
                count += 1;
                assert_eq!(
                    shard_of_hash(&slot.tx_hash),
                    expected_shard,
                    "seen shard contains hash belonging to another shard"
                );
                assert_eq!(
                    self.get(&slot.tx_hash),
                    Some(slot.valid_before),
                    "seen shard backward-shift chain broken"
                );
            }
        }
        assert_eq!(count, self.live, "seen shard live count mismatch");
    }
}

/// Generation-cleared open-addressed set for intra-block duplicate detection (O(1) reset, 0 allocs).
#[derive(Debug)]
struct IntraBlockSet {
    slots: Box<[IntraSlot]>,
    mask: usize,
    generation: u64,
}

#[derive(Debug, Clone, Copy)]
struct IntraSlot {
    generation: u64,
    first_pos: u32,
    tx_hash: H256,
}

impl IntraSlot {
    const EMPTY: Self = Self {
        generation: 0,
        first_pos: 0,
        tx_hash: H256::ZERO,
    };
}

impl IntraBlockSet {
    fn with_capacity_pow2(cap: usize) -> Self {
        assert!(cap >= 16 && cap.is_power_of_two());
        Self {
            slots: vec![IntraSlot::EMPTY; cap].into_boxed_slice(),
            mask: cap - 1,
            generation: 1,
        }
    }

    fn empty() -> Self {
        Self {
            slots: Box::new([]),
            mask: 0,
            generation: 1,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.slots.fill(IntraSlot::EMPTY);
            self.generation = 1;
        }
    }

    /// Returns `Some(first_pos)` if `tx_hash` was already recorded in this block;
    /// otherwise inserts `(tx_hash, pos)` and returns `None`.
    #[inline]
    fn check_or_insert(&mut self, tx_hash: H256, pos: u32) -> Option<u32> {
        let cap = self.slots.len();
        let cur_gen = self.generation;
        let mut idx = (fast_hash64(0x9e37_79b9_7f4a_7c15, tx_hash.as_bytes()) as usize) & self.mask;
        for _ in 0..cap {
            let s = &mut self.slots[idx];
            if s.generation != cur_gen {
                s.generation = cur_gen;
                s.first_pos = pos;
                s.tx_hash = tx_hash;
                return None;
            }
            if s.tx_hash == tx_hash {
                return Some(s.first_pos);
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase1Flag {
    Candidate,
    ExpiryWindow,
    ReplayDefinite,
    SeenExpired,
    IntraBlockDup(u32),
}

#[derive(Debug, Clone, Copy)]
struct Phase1Entry {
    tx_pos: u32,
    flag: Phase1Flag,
}

#[derive(Debug, Clone, Copy)]
struct ShardOutcomeEntry {
    tx_pos: u32,
    outcome: NonceCheckOutcome,
}

#[derive(Debug, Clone, Copy)]
struct EpochSlot {
    generation: u64,
    tx_hash: H256,
}

impl EpochSlot {
    const EMPTY: Self = Self {
        generation: 0,
        tx_hash: H256::ZERO,
    };
}

/// One rotating second-bucket within a single shard (O(1) generation-bump drop).
#[derive(Debug)]
struct EpochBucketShard {
    bucket_ts: u64,
    generation: u64,
    live: usize,
    mask: usize,
    slots: Box<[EpochSlot]>,
}

impl EpochBucketShard {
    fn with_capacity_pow2(cap: usize) -> Self {
        assert!(cap >= 16 && cap.is_power_of_two());
        Self {
            bucket_ts: 0,
            generation: 1,
            live: 0,
            mask: cap - 1,
            slots: vec![EpochSlot::EMPTY; cap].into_boxed_slice(),
        }
    }

    #[inline]
    fn drop_o1(&mut self) -> bool {
        let was_active = self.bucket_ts != 0;
        self.bucket_ts = 0;
        self.live = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.slots.fill(EpochSlot::EMPTY);
            self.generation = 1;
        }
        was_active
    }

    #[inline]
    fn home(&self, tx_hash: &H256) -> usize {
        (fast_hash64(0x243f_6a88_85a3_08d3, tx_hash.as_bytes()) as usize) & self.mask
    }

    #[inline]
    fn contains(&self, tx_hash: &H256) -> bool {
        if self.bucket_ts == 0 || self.live == 0 {
            return false;
        }
        let cap = self.slots.len();
        let cur_gen = self.generation;
        let mut idx = self.home(tx_hash);
        for _ in 0..cap {
            let s = &self.slots[idx];
            if s.generation != cur_gen {
                return false;
            }
            if s.tx_hash == *tx_hash {
                return true;
            }
            idx = (idx + 1) & self.mask;
        }
        false
    }

    /// Returns:
    /// - `Ok(true)` if newly inserted
    /// - `Ok(false)` if already present (replay)
    /// - `Err(())` if bucket shard is full
    #[inline]
    fn lookup_and_insert(
        &mut self,
        valid_before: u64,
        tx_hash: H256,
        skip_replay_check: bool,
    ) -> core::result::Result<bool, ()> {
        if self.bucket_ts != valid_before {
            let _ = self.drop_o1();
            self.bucket_ts = valid_before;
        }
        let cap = self.slots.len();
        let max_load = (cap * 3) / 4;
        let cur_gen = self.generation;
        let mut idx = self.home(&tx_hash);
        for _ in 0..cap {
            let s = &mut self.slots[idx];
            if s.generation != cur_gen {
                if self.live >= max_load {
                    return Err(());
                }
                s.generation = cur_gen;
                s.tx_hash = tx_hash;
                self.live += 1;
                return Ok(true);
            }
            if s.tx_hash == tx_hash {
                if skip_replay_check {
                    return Ok(true);
                }
                return Ok(false);
            }
            idx = (idx + 1) & self.mask;
        }
        Err(())
    }
}

/// Independent per-shard bank of rotating epoch buckets (zero cross-shard contention).
#[derive(Debug)]
struct EpochShardBank {
    buckets: Box<[EpochBucketShard]>,
    bucket_mask: usize,
    last_dropped_ts: u64,
    live_count: usize,
}

impl EpochShardBank {
    fn new(num_buckets: usize, bucket_cap_pow2: usize) -> Self {
        assert!(num_buckets >= 16 && num_buckets.is_power_of_two());
        let mut v = Vec::with_capacity(num_buckets);
        for _ in 0..num_buckets {
            v.push(EpochBucketShard::with_capacity_pow2(bucket_cap_pow2));
        }
        Self {
            buckets: v.into_boxed_slice(),
            bucket_mask: num_buckets - 1,
            last_dropped_ts: 0,
            live_count: 0,
        }
    }

    fn empty() -> Self {
        Self {
            buckets: Box::new([]),
            bucket_mask: 0,
            last_dropped_ts: 0,
            live_count: 0,
        }
    }

    fn clear(&mut self) {
        for b in &mut self.buckets {
            let _ = b.drop_o1();
        }
        self.last_dropped_ts = 0;
        self.live_count = 0;
    }

    /// Drops all buckets with `bucket_ts <= cutoff` in O(1) amortized time.
    fn drop_expired(&mut self, cutoff: u64) -> u32 {
        let num_buckets = self.buckets.len();
        if num_buckets == 0 || cutoff < self.last_dropped_ts {
            return 0;
        }
        let mut dropped = 0u32;
        let delta = cutoff - self.last_dropped_ts;
        if delta == 0 {
            let idx = (cutoff as usize) & self.bucket_mask;
            let b = &mut self.buckets[idx];
            if b.bucket_ts != 0 && b.bucket_ts <= cutoff {
                self.live_count -= b.live;
                if b.drop_o1() {
                    dropped += 1;
                }
            }
        } else if delta >= num_buckets as u64 {
            for b in &mut self.buckets {
                if b.bucket_ts != 0 && b.bucket_ts <= cutoff {
                    self.live_count -= b.live;
                    if b.drop_o1() {
                        dropped += 1;
                    }
                }
            }
        } else {
            let base = self.last_dropped_ts;
            for step in 1..=delta {
                let ts = base + step;
                let idx = (ts as usize) & self.bucket_mask;
                let b = &mut self.buckets[idx];
                if b.bucket_ts != 0 && b.bucket_ts <= cutoff {
                    self.live_count -= b.live;
                    if b.drop_o1() {
                        dropped += 1;
                    }
                }
            }
        }
        self.last_dropped_ts = cutoff;
        dropped
    }

    #[inline]
    fn contains(&self, valid_before: u64, tx_hash: &H256) -> bool {
        if self.buckets.is_empty() {
            return false;
        }
        let idx = (valid_before as usize) & self.bucket_mask;
        let b = &self.buckets[idx];
        b.bucket_ts == valid_before && b.contains(tx_hash)
    }

    fn check_invariants(&self, expected_shard: usize, expected_last_dropped: u64) {
        assert_eq!(self.last_dropped_ts, expected_last_dropped);
        let mut total = 0usize;
        for (b_idx, b) in self.buckets.iter().enumerate() {
            if b.bucket_ts == 0 {
                assert_eq!(b.live, 0, "inactive epoch bucket has nonzero live count");
            } else {
                assert_eq!(
                    (b.bucket_ts as usize) & self.bucket_mask,
                    b_idx,
                    "epoch bucket timestamp does not match rotating slot"
                );
                assert!(
                    b.bucket_ts > self.last_dropped_ts,
                    "expired epoch bucket was not dropped"
                );
                let mut count = 0usize;
                for s in &b.slots {
                    if s.generation == b.generation {
                        count += 1;
                        assert_eq!(
                            shard_of_hash(&s.tx_hash),
                            expected_shard,
                            "epoch bucket contains hash for wrong shard"
                        );
                        assert!(
                            b.contains(&s.tx_hash),
                            "epoch bucket occupied entry unreachable"
                        );
                    }
                }
                assert_eq!(count, b.live, "epoch bucket live count mismatch");
                total += count;
            }
        }
        assert_eq!(
            total, self.live_count,
            "epoch shard bank live count mismatch"
        );
    }
}

/// 16-sharded open-addressed expiring-nonce engine supporting both
/// `NonceMode::T11Ring` (TIP-1093) and `NonceMode::EpochDrop` (TIP-1).
/// All memory is preallocated at construction time (zero hot-path allocations).
#[derive(Debug)]
pub struct ShardedNonceDb {
    policy: ForkPolicy,
    config: ShardedNonceConfig,
    // T11Ring state
    ring: Box<[T11RingEntry]>,
    ring_ptr: u32,
    ring_live: usize,
    seen_shards: [SeenShard; NDB_SHARDS],
    // EpochDrop state
    epoch_shards: [EpochShardBank; NDB_SHARDS],
    last_dropped_ts: u64,
    // Preallocated scratch buffers (zero hot-path allocs)
    shard_tx_indices: [StaticVec<u32>; NDB_SHARDS],
    shard_phase1_out: [StaticVec<Phase1Entry>; NDB_SHARDS],
    shard_outcomes_out: [StaticVec<ShardOutcomeEntry>; NDB_SHARDS],
    intra_block_sets: [IntraBlockSet; NDB_SHARDS],
    phase1_flags: Box<[Phase1Flag]>,
    // Tracking & fault-injection canaries
    last_now: u64,
    pub canaries: ShardedNonceCanaries,
}

impl ShardedNonceDb {
    pub fn new(policy: ForkPolicy) -> Self {
        let config = ShardedNonceConfig::default_for_policy(&policy);
        Self::with_config(policy, config)
    }

    pub fn with_config(policy: ForkPolicy, config: ShardedNonceConfig) -> Self {
        assert!(config.max_block_txs > 0, "max_block_txs must be > 0");
        let (ring, seen_shards, epoch_shards, intra_block_sets) = match policy.nonce_mode {
            NonceMode::T11Ring => {
                let ring_cap = policy.expiring_nonce_capacity as usize;
                assert!(ring_cap > 0, "T11Ring capacity must be > 0");
                let intra_cap = (config.max_block_txs * 2).next_power_of_two().max(16);
                (
                    vec![T11RingEntry::EMPTY; ring_cap].into_boxed_slice(),
                    core::array::from_fn(|_| {
                        SeenShard::with_capacity_pow2(config.seen_shard_cap_pow2)
                    }),
                    core::array::from_fn(|_| EpochShardBank::empty()),
                    core::array::from_fn(|_| IntraBlockSet::with_capacity_pow2(intra_cap)),
                )
            }
            NonceMode::EpochDrop => {
                assert!(
                    config.epoch_buckets >= 16 && config.epoch_buckets.is_power_of_two(),
                    "epoch_buckets must be power of two >= 16"
                );
                assert!(
                    (policy.expiring_nonce_max_expiry_secs as usize) < config.epoch_buckets,
                    "epoch_buckets must exceed expiring_nonce_max_expiry_secs"
                );
                (
                    Vec::new().into_boxed_slice(),
                    core::array::from_fn(|_| SeenShard::empty()),
                    core::array::from_fn(|_| {
                        EpochShardBank::new(
                            config.epoch_buckets,
                            config.epoch_bucket_shard_cap_pow2,
                        )
                    }),
                    core::array::from_fn(|_| IntraBlockSet::empty()),
                )
            }
        };

        let max_txs = config.max_block_txs;
        Self {
            policy,
            config,
            ring,
            ring_ptr: 0,
            ring_live: 0,
            seen_shards,
            epoch_shards,
            last_dropped_ts: 0,
            shard_tx_indices: core::array::from_fn(|_| {
                StaticVec::with_capacity(max_txs, "ndb_shard_tx_indices")
            }),
            shard_phase1_out: core::array::from_fn(|_| {
                StaticVec::with_capacity(max_txs, "ndb_shard_phase1_out")
            }),
            shard_outcomes_out: core::array::from_fn(|_| {
                StaticVec::with_capacity(max_txs, "ndb_shard_outcomes_out")
            }),
            intra_block_sets,
            phase1_flags: vec![Phase1Flag::Candidate; max_txs].into_boxed_slice(),
            last_now: 0,
            canaries: ShardedNonceCanaries::default(),
        }
    }

    #[inline]
    pub fn policy(&self) -> ForkPolicy {
        self.policy
    }

    #[inline]
    pub fn mode(&self) -> NonceMode {
        self.policy.nonce_mode
    }

    #[inline]
    pub fn config(&self) -> ShardedNonceConfig {
        self.config
    }

    #[inline]
    pub fn set_canaries(&mut self, canaries: ShardedNonceCanaries) {
        self.canaries = canaries;
    }

    #[inline]
    pub fn ring_ptr(&self) -> u32 {
        self.ring_ptr
    }

    #[inline]
    pub fn ring_capacity(&self) -> u32 {
        self.ring.len() as u32
    }

    #[inline]
    pub fn ring_entries(&self) -> &[T11RingEntry] {
        &self.ring
    }

    #[inline]
    pub fn last_now(&self) -> u64 {
        self.last_now
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        match self.policy.nonce_mode {
            NonceMode::T11Ring => self.ring_live,
            NonceMode::EpochDrop => self.epoch_shards.iter().map(|b| b.live_count).sum(),
        }
    }

    /// Read-only lookup for `tx_hash` (in T11Ring mode checks `seen`;
    /// in EpochDrop mode checks bucket `valid_before`).
    #[inline]
    pub fn is_seen(&self, tx_hash: &H256, valid_before: u64) -> bool {
        let s = shard_of_hash(tx_hash);
        match self.policy.nonce_mode {
            NonceMode::T11Ring => self.seen_shards[s].contains(tx_hash),
            NonceMode::EpochDrop => self.epoch_shards[s].contains(valid_before, tx_hash),
        }
    }

    /// Returns the `NdbSlotWrite` for the current `ring_ptr` in T11Ring mode.
    #[inline]
    pub fn ring_ptr_write(&self) -> NdbSlotWrite {
        make_slot_write(T11_RING_PTR_SLOT, U256::from_u64(self.ring_ptr as u64))
    }

    pub fn clear(&mut self) {
        self.ring.fill(T11RingEntry::EMPTY);
        self.ring_ptr = 0;
        self.ring_live = 0;
        for s in &mut self.seen_shards {
            s.clear();
        }
        for b in &mut self.epoch_shards {
            b.clear();
        }
        self.last_dropped_ts = 0;
        self.last_now = 0;
    }

    /// Process a block of expiring-nonce transactions using 1 thread (no thread spawn overhead).
    pub fn process_block(
        &mut self,
        now: u64,
        txs: &[ExpiringNonceTx],
        outcomes: &mut [NonceCheckOutcome],
        mpt_writes: &mut StaticVec<NdbSlotWrite>,
    ) -> Result<BlockNonceStats> {
        self.process_block_parallel(now, txs, outcomes, mpt_writes, 1)
    }

    /// Process a block of expiring-nonce transactions across up to `threads` worker threads
    /// (clamped to `1..=NDB_SHARDS`), with zero hot-path heap allocations.
    pub fn process_block_parallel(
        &mut self,
        now: u64,
        txs: &[ExpiringNonceTx],
        outcomes: &mut [NonceCheckOutcome],
        mpt_writes: &mut StaticVec<NdbSlotWrite>,
        threads: usize,
    ) -> Result<BlockNonceStats> {
        self.process_block_inner(now, txs, outcomes, mpt_writes, threads, None)
    }

    /// Process a block of expiring-nonce transactions using a persistent [WorkerPool]
    /// (zero OS thread spawns and zero hot-path heap allocations).
    pub fn process_block_with_pool(
        &mut self,
        now: u64,
        txs: &[ExpiringNonceTx],
        outcomes: &mut [NonceCheckOutcome],
        mpt_writes: &mut StaticVec<NdbSlotWrite>,
        pool: &WorkerPool,
    ) -> Result<BlockNonceStats> {
        self.process_block_inner(
            now,
            txs,
            outcomes,
            mpt_writes,
            pool.num_threads(),
            Some(pool),
        )
    }

    fn process_block_inner(
        &mut self,
        now: u64,
        txs: &[ExpiringNonceTx],
        outcomes: &mut [NonceCheckOutcome],
        mpt_writes: &mut StaticVec<NdbSlotWrite>,
        threads: usize,
        pool: Option<&WorkerPool>,
    ) -> Result<BlockNonceStats> {
        if txs.len() > self.config.max_block_txs {
            return Err(Error::Refusal(Refusal::Full {
                resource: "sharded_ndb_block_txs",
                capacity: self.config.max_block_txs,
            }));
        }
        if outcomes.len() < txs.len() {
            return Err(Error::InvalidInput("outcomes slice shorter than txs"));
        }
        self.last_now = now;
        let worker_count = threads.clamp(1, NDB_SHARDS);

        match self.policy.nonce_mode {
            NonceMode::T11Ring => {
                self.process_t11_ring(now, txs, outcomes, mpt_writes, worker_count, pool)
            }
            NonceMode::EpochDrop => self.process_epoch_drop(now, txs, outcomes, worker_count, pool),
        }
    }

    fn scatter_to_shards(&mut self, txs: &[ExpiringNonceTx]) {
        for v in &mut self.shard_tx_indices {
            v.clear();
        }
        for (pos, tx) in txs.iter().enumerate() {
            let s = shard_of_hash(&tx.tx_hash);
            let _ = self.shard_tx_indices[s].push(pos as u32);
        }
    }

    fn process_t11_ring(
        &mut self,
        now: u64,
        txs: &[ExpiringNonceTx],
        outcomes: &mut [NonceCheckOutcome],
        mpt_writes: &mut StaticVec<NdbSlotWrite>,
        worker_count: usize,
        pool: Option<&WorkerPool>,
    ) -> Result<BlockNonceStats> {
        self.scatter_to_shards(txs);

        let max_expiry = self.policy.expiring_nonce_max_expiry_secs;
        let skip_replay = self.canaries.skip_replay_check;

        // Phase 1: Parallel read-only validation + intra-block duplicate detection across 16 shards.
        if worker_count <= 1 {
            for s in 0..NDB_SHARDS {
                run_t11_phase1_shard(
                    now,
                    max_expiry,
                    skip_replay,
                    txs,
                    &self.seen_shards[s],
                    &self.shard_tx_indices[s],
                    &mut self.intra_block_sets[s],
                    &mut self.shard_phase1_out[s],
                );
            }
        } else if let Some(pool) = pool {
            struct SyncPtr<T>(*mut T);
            // SAFETY: Workers access strictly disjoint shard indices.
            unsafe impl<T: Send> Sync for SyncPtr<T> {}
            impl<T> SyncPtr<T> {
                #[inline]
                fn ptr(&self) -> *mut T {
                    self.0
                }
            }

            let seen_ref = &self.seen_shards;
            let indices_ref = &self.shard_tx_indices;
            let intra_ptr = SyncPtr(self.intra_block_sets.as_mut_ptr());
            let out_ptr = SyncPtr(self.shard_phase1_out.as_mut_ptr());

            pool.execute_n(worker_count, |w, nw| {
                let chunk = NDB_SHARDS.div_ceil(nw);
                let base = w * chunk;
                let end = (base + chunk).min(NDB_SHARDS);
                for s in base..end {
                    // SAFETY: `s` is unique to worker `w` and within `0..NDB_SHARDS`.
                    let intra = unsafe { &mut *intra_ptr.ptr().add(s) };
                    // SAFETY: `s` is unique to worker `w` and within `0..NDB_SHARDS`.
                    let out = unsafe { &mut *out_ptr.ptr().add(s) };
                    run_t11_phase1_shard(
                        now,
                        max_expiry,
                        skip_replay,
                        txs,
                        &seen_ref[s],
                        &indices_ref[s],
                        intra,
                        out,
                    );
                }
            });
        } else {
            let seen_ref = &self.seen_shards;
            let indices_ref = &self.shard_tx_indices;
            let intra_mut = &mut self.intra_block_sets;
            let out_mut = &mut self.shard_phase1_out;
            let chunk = NDB_SHARDS.div_ceil(worker_count);

            std::thread::scope(|scope| {
                let mut intra_rest: &mut [IntraBlockSet] = intra_mut.as_mut_slice();
                let mut out_rest: &mut [StaticVec<Phase1Entry>] = out_mut.as_mut_slice();
                let mut start_shard = 0usize;

                while start_shard < NDB_SHARDS {
                    let take = chunk.min(NDB_SHARDS - start_shard);
                    let (intra_chunk, next_intra) = intra_rest.split_at_mut(take);
                    let (out_chunk, next_out) = out_rest.split_at_mut(take);
                    intra_rest = next_intra;
                    out_rest = next_out;
                    let base = start_shard;
                    start_shard += take;

                    scope.spawn(move || {
                        for local in 0..take {
                            let s = base + local;
                            run_t11_phase1_shard(
                                now,
                                max_expiry,
                                skip_replay,
                                txs,
                                &seen_ref[s],
                                &indices_ref[s],
                                &mut intra_chunk[local],
                                &mut out_chunk[local],
                            );
                        }
                    });
                }
            });
        }

        for s in 0..NDB_SHARDS {
            for entry in self.shard_phase1_out[s].as_slice() {
                self.phase1_flags[entry.tx_pos as usize] = entry.flag;
            }
        }

        // Phase 2: Deterministic block-index ring reservation, eviction, insert, and exact 3 MPT writes.
        let capacity = self.ring.len() as u32;
        let start_ptr = self.ring_ptr;
        let mut valid_rank = 0u32;
        let mut stats = BlockNonceStats::default();
        let break_order = self.canaries.break_ring_ptr_order;

        let n = txs.len();
        for step in 0..n {
            let i = if break_order { n - 1 - step } else { step };
            let tx = &txs[i];
            let flag = self.phase1_flags[i];

            let is_candidate = match flag {
                Phase1Flag::ExpiryWindow => {
                    outcomes[i] = NonceCheckOutcome::RejectedExpiryWindow;
                    stats.rejected_expiry_window += 1;
                    false
                }
                Phase1Flag::ReplayDefinite => {
                    outcomes[i] = NonceCheckOutcome::RejectedReplay;
                    stats.rejected_replay += 1;
                    false
                }
                Phase1Flag::IntraBlockDup(first_pos) => {
                    let first_accepted = !break_order
                        && matches!(
                            outcomes[first_pos as usize],
                            NonceCheckOutcome::Accepted { .. }
                        );
                    if !skip_replay && first_accepted {
                        outcomes[i] = NonceCheckOutcome::RejectedReplay;
                        stats.rejected_replay += 1;
                        false
                    } else {
                        true
                    }
                }
                Phase1Flag::SeenExpired => {
                    let s = shard_of_hash(&tx.tx_hash);
                    if !skip_replay && self.seen_shards[s].contains(&tx.tx_hash) {
                        outcomes[i] = NonceCheckOutcome::RejectedReplay;
                        stats.rejected_replay += 1;
                        false
                    } else {
                        true
                    }
                }
                Phase1Flag::Candidate => true,
            };

            if !is_candidate {
                continue;
            }

            let slot = ((start_ptr as u64 + valid_rank as u64) % capacity as u64) as u32;
            let old = self.ring[slot as usize];
            if old.occupied && old.valid_before > now {
                outcomes[i] = NonceCheckOutcome::RejectedSetFull;
                stats.rejected_set_full += 1;
                continue;
            }

            let evicted_hash = if old.occupied {
                let old_shard = shard_of_hash(&old.tx_hash);
                let _ = self.seen_shards[old_shard].delete_backward_shift(&old.tx_hash);
                self.ring_live -= 1;
                stats.evicted += 1;
                Some(old.tx_hash)
            } else {
                None
            };

            let new_shard = shard_of_hash(&tx.tx_hash);
            self.seen_shards[new_shard].insert(tx.tx_hash, tx.valid_before)?;
            self.ring[slot as usize] = T11RingEntry {
                occupied: true,
                tx_hash: tx.tx_hash,
                valid_before: tx.valid_before,
            };
            self.ring_live += 1;
            valid_rank += 1;

            let next_ptr = ((start_ptr as u64 + valid_rank as u64) % capacity as u64) as u32;

            // Emit exact 3 MPT leaf writes per accepted transaction into caller-provided buffer.
            if let Some(evicted) = evicted_hash {
                mpt_writes.push(make_slot_write(t11_seen_slot_key(&evicted), U256::ZERO))?;
                mpt_writes.push(make_slot_write(
                    t11_seen_slot_key(&tx.tx_hash),
                    U256::from_u64(tx.valid_before),
                ))?;
                mpt_writes.push(make_slot_write(
                    t11_ring_slot_key(slot),
                    U256::from_be_bytes(*tx.tx_hash.as_bytes()),
                ))?;
            } else {
                mpt_writes.push(make_slot_write(
                    t11_seen_slot_key(&tx.tx_hash),
                    U256::from_u64(tx.valid_before),
                ))?;
                mpt_writes.push(make_slot_write(
                    t11_ring_slot_key(slot),
                    U256::from_be_bytes(*tx.tx_hash.as_bytes()),
                ))?;
                mpt_writes.push(make_slot_write(
                    T11_RING_PTR_SLOT,
                    U256::from_u64(next_ptr as u64),
                ))?;
            }
            stats.mpt_writes += 3;
            stats.accepted += 1;

            outcomes[i] = NonceCheckOutcome::Accepted {
                ring_slot: Some(slot),
                evicted_hash,
            };
        }

        self.ring_ptr = ((start_ptr as u64 + valid_rank as u64) % capacity as u64) as u32;
        Ok(stats)
    }

    fn process_epoch_drop(
        &mut self,
        now: u64,
        txs: &[ExpiringNonceTx],
        outcomes: &mut [NonceCheckOutcome],
        worker_count: usize,
        pool: Option<&WorkerPool>,
    ) -> Result<BlockNonceStats> {
        self.scatter_to_shards(txs);

        let drop_cutoff = if self.canaries.epoch_drop_early {
            now.saturating_add(1)
        } else {
            now
        };
        let max_expiry = self.policy.expiring_nonce_max_expiry_secs;
        let skip_replay = self.canaries.skip_replay_check;
        let mut shard_stats = [BlockNonceStats::default(); NDB_SHARDS];

        if worker_count <= 1 {
            for (s, st) in shard_stats.iter_mut().enumerate() {
                *st = run_epoch_drop_shard(
                    now,
                    drop_cutoff,
                    max_expiry,
                    skip_replay,
                    txs,
                    &self.shard_tx_indices[s],
                    &mut self.epoch_shards[s],
                    &mut self.shard_outcomes_out[s],
                );
            }
        } else if let Some(pool) = pool {
            struct SyncPtr<T>(*mut T);
            // SAFETY: Workers access strictly disjoint shard indices.
            unsafe impl<T: Send> Sync for SyncPtr<T> {}
            impl<T> SyncPtr<T> {
                #[inline]
                fn ptr(&self) -> *mut T {
                    self.0
                }
            }

            let indices_ref = &self.shard_tx_indices;
            let banks_ptr = SyncPtr(self.epoch_shards.as_mut_ptr());
            let out_ptr = SyncPtr(self.shard_outcomes_out.as_mut_ptr());
            let stats_ptr = SyncPtr(shard_stats.as_mut_ptr());

            pool.execute_n(worker_count, |w, nw| {
                let chunk = NDB_SHARDS.div_ceil(nw);
                let base = w * chunk;
                let end = (base + chunk).min(NDB_SHARDS);
                for (s, shard_indices) in indices_ref.iter().enumerate().take(end).skip(base) {
                    // SAFETY: `s` is unique to worker `w` and within `0..NDB_SHARDS`.
                    let bank = unsafe { &mut *banks_ptr.ptr().add(s) };
                    // SAFETY: `s` is unique to worker `w` and within `0..NDB_SHARDS`.
                    let out = unsafe { &mut *out_ptr.ptr().add(s) };
                    // SAFETY: `s` is unique to worker `w` and within `0..NDB_SHARDS`.
                    let st = unsafe { &mut *stats_ptr.ptr().add(s) };
                    *st = run_epoch_drop_shard(
                        now,
                        drop_cutoff,
                        max_expiry,
                        skip_replay,
                        txs,
                        shard_indices,
                        bank,
                        out,
                    );
                }
            });
        } else {
            let indices_ref = &self.shard_tx_indices;
            let banks_mut = &mut self.epoch_shards;
            let out_mut = &mut self.shard_outcomes_out;
            let stats_mut = &mut shard_stats;
            let chunk = NDB_SHARDS.div_ceil(worker_count);

            std::thread::scope(|scope| {
                let mut banks_rest: &mut [EpochShardBank] = banks_mut.as_mut_slice();
                let mut out_rest: &mut [StaticVec<ShardOutcomeEntry>] = out_mut.as_mut_slice();
                let mut stats_rest: &mut [BlockNonceStats] = stats_mut.as_mut_slice();
                let mut start_shard = 0usize;

                while start_shard < NDB_SHARDS {
                    let take = chunk.min(NDB_SHARDS - start_shard);
                    let (banks_chunk, next_banks) = banks_rest.split_at_mut(take);
                    let (out_chunk, next_out) = out_rest.split_at_mut(take);
                    let (stats_chunk, next_stats) = stats_rest.split_at_mut(take);
                    banks_rest = next_banks;
                    out_rest = next_out;
                    stats_rest = next_stats;
                    let base = start_shard;
                    start_shard += take;

                    scope.spawn(move || {
                        for local in 0..take {
                            let s = base + local;
                            stats_chunk[local] = run_epoch_drop_shard(
                                now,
                                drop_cutoff,
                                max_expiry,
                                skip_replay,
                                txs,
                                &indices_ref[s],
                                &mut banks_chunk[local],
                                &mut out_chunk[local],
                            );
                        }
                    });
                }
            });
        }

        if drop_cutoff >= self.last_dropped_ts {
            self.last_dropped_ts = drop_cutoff;
        }

        let mut total = BlockNonceStats::default();
        for (s, &st) in shard_stats.iter().enumerate() {
            for entry in self.shard_outcomes_out[s].as_slice() {
                outcomes[entry.tx_pos as usize] = entry.outcome;
            }
            total.accepted += st.accepted;
            total.rejected_replay += st.rejected_replay;
            total.rejected_expiry_window += st.rejected_expiry_window;
            total.rejected_set_full += st.rejected_set_full;
            total.buckets_dropped += st.buckets_dropped;
        }
        // Zero MPT leaf mutations emitted in EpochDrop mode!
        total.mpt_writes = 0;
        Ok(total)
    }

    /// Exact serialized byte length of the current state snapshot.
    pub fn snapshot_size_bytes(&self) -> usize {
        match self.policy.nonce_mode {
            NonceMode::T11Ring => SNAPSHOT_HDR_LEN + self.ring_live * SNAPSHOT_T11_ENTRY_LEN,
            NonceMode::EpochDrop => SNAPSHOT_HDR_LEN + self.live_count() * SNAPSHOT_EPOCH_ENTRY_LEN,
        }
    }

    /// Serialize full state into caller-provided buffer (zero heap allocations).
    pub fn serialize_snapshot(&self, out: &mut [u8]) -> Result<usize> {
        let needed = self.snapshot_size_bytes();
        if out.len() < needed {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: needed,
            });
        }

        let (mode_byte, ring_cap, ring_ptr, ts_field, entry_count) = match self.policy.nonce_mode {
            NonceMode::T11Ring => (
                MODE_T11_RING,
                self.ring.len() as u32,
                self.ring_ptr,
                self.last_now,
                self.ring_live as u32,
            ),
            NonceMode::EpochDrop => (
                MODE_EPOCH_DROP,
                self.config.epoch_buckets as u32,
                0u32,
                self.last_dropped_ts,
                self.live_count() as u32,
            ),
        };

        out[0..8].copy_from_slice(&SHARDED_SNAPSHOT_MAGIC);
        write_u32_le(out, 8, SHARDED_SNAPSHOT_VERSION);
        out[12] = mode_byte;
        out[13] = 0;
        out[14] = 0;
        out[15] = 0;
        write_u32_le(out, 16, ring_cap);
        write_u32_le(out, 20, ring_ptr);
        write_u64_le(out, 24, ts_field);
        write_u32_le(out, 32, entry_count);
        write_u32_le(out, 36, 0);

        let mut o = SNAPSHOT_HDR_LEN;
        match self.policy.nonce_mode {
            NonceMode::T11Ring => {
                for (idx, e) in self.ring.iter().enumerate() {
                    if e.occupied {
                        write_u32_le(out, o, idx as u32);
                        write_u64_le(out, o + 4, e.valid_before);
                        out[o + 12..o + 44].copy_from_slice(e.tx_hash.as_bytes());
                        o += SNAPSHOT_T11_ENTRY_LEN;
                    }
                }
            }
            NonceMode::EpochDrop => {
                for bank in &self.epoch_shards {
                    for b in &bank.buckets {
                        if b.bucket_ts != 0 {
                            for s in &b.slots {
                                if s.generation == b.generation {
                                    write_u64_le(out, o, b.bucket_ts);
                                    out[o + 8..o + 40].copy_from_slice(s.tx_hash.as_bytes());
                                    o += SNAPSHOT_EPOCH_ENTRY_LEN;
                                }
                            }
                        }
                    }
                }
            }
        }

        let crc = crc32c_update(0, &out[..o]);
        write_u32_le(out, 36, crc);
        Ok(o)
    }

    /// Restore full state from a serialized snapshot buffer, verifying magic, version, mode, and CRC32C.
    pub fn restore_snapshot(&mut self, data: &[u8]) -> Result<()> {
        if data.len() < SNAPSHOT_HDR_LEN {
            return Err(Error::Corrupt("sharded nonce snapshot truncated header"));
        }
        if data[0..8] != SHARDED_SNAPSHOT_MAGIC {
            return Err(Error::Corrupt("invalid sharded nonce snapshot magic"));
        }
        let version = read_u32_le(data, 8);
        if version != SHARDED_SNAPSHOT_VERSION {
            return Err(Error::Corrupt("unsupported sharded nonce snapshot version"));
        }
        let mode_byte = data[12];
        let expected_mode = match self.policy.nonce_mode {
            NonceMode::T11Ring => MODE_T11_RING,
            NonceMode::EpochDrop => MODE_EPOCH_DROP,
        };
        if mode_byte != expected_mode {
            return Err(Error::Corrupt("sharded nonce snapshot mode mismatch"));
        }

        let cap_field = read_u32_le(data, 16);
        let ring_ptr = read_u32_le(data, 20);
        let ts_field = read_u64_le(data, 24);
        let entry_count = read_u32_le(data, 32) as usize;
        let stored_crc = read_u32_le(data, 36);

        let entry_len = match self.policy.nonce_mode {
            NonceMode::T11Ring => SNAPSHOT_T11_ENTRY_LEN,
            NonceMode::EpochDrop => SNAPSHOT_EPOCH_ENTRY_LEN,
        };
        let expected_len = SNAPSHOT_HDR_LEN
            .checked_add(
                entry_count
                    .checked_mul(entry_len)
                    .ok_or(Error::Corrupt("snapshot length overflow"))?,
            )
            .ok_or(Error::Corrupt("snapshot length overflow"))?;
        if data.len() < expected_len {
            return Err(Error::Corrupt("sharded nonce snapshot truncated payload"));
        }

        let mut c = crc32c_update(0, &data[0..36]);
        c = crc32c_update(c, &[0u8; 4]);
        let actual_crc = crc32c_update(c, &data[SNAPSHOT_HDR_LEN..expected_len]);
        if actual_crc != stored_crc {
            return Err(Error::ChecksumMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }

        match self.policy.nonce_mode {
            NonceMode::T11Ring => {
                if cap_field as usize != self.ring.len() {
                    return Err(Error::Corrupt("T11Ring snapshot capacity mismatch"));
                }
                if ring_ptr >= cap_field {
                    return Err(Error::Corrupt("T11Ring snapshot ring_ptr out of bounds"));
                }
                self.clear();
                self.ring_ptr = ring_ptr;
                self.last_now = ts_field;
                let mut o = SNAPSHOT_HDR_LEN;
                for _ in 0..entry_count {
                    let slot_idx = read_u32_le(data, o) as usize;
                    let valid_before = read_u64_le(data, o + 4);
                    let mut h = [0u8; 32];
                    h.copy_from_slice(&data[o + 12..o + 44]);
                    let tx_hash = H256::new(h);
                    o += SNAPSHOT_T11_ENTRY_LEN;

                    if slot_idx >= self.ring.len() || self.ring[slot_idx].occupied {
                        self.clear();
                        return Err(Error::Corrupt("invalid or duplicate T11Ring snapshot slot"));
                    }
                    let s = shard_of_hash(&tx_hash);
                    self.seen_shards[s].insert(tx_hash, valid_before)?;
                    self.ring[slot_idx] = T11RingEntry {
                        occupied: true,
                        tx_hash,
                        valid_before,
                    };
                    self.ring_live += 1;
                }
            }
            NonceMode::EpochDrop => {
                if cap_field as usize != self.config.epoch_buckets {
                    return Err(Error::Corrupt("EpochDrop snapshot bucket count mismatch"));
                }
                self.clear();
                self.last_dropped_ts = ts_field;
                self.last_now = ts_field;
                for bank in &mut self.epoch_shards {
                    bank.last_dropped_ts = ts_field;
                }
                let mut o = SNAPSHOT_HDR_LEN;
                for _ in 0..entry_count {
                    let valid_before = read_u64_le(data, o);
                    let mut h = [0u8; 32];
                    h.copy_from_slice(&data[o + 8..o + 40]);
                    let tx_hash = H256::new(h);
                    o += SNAPSHOT_EPOCH_ENTRY_LEN;

                    let s = shard_of_hash(&tx_hash);
                    let bank = &mut self.epoch_shards[s];
                    let b_idx = (valid_before as usize) & bank.bucket_mask;
                    match bank.buckets[b_idx].lookup_and_insert(valid_before, tx_hash, false) {
                        Ok(true) => bank.live_count += 1,
                        Ok(false) => {
                            self.clear();
                            return Err(Error::Corrupt("duplicate entry in EpochDrop snapshot"));
                        }
                        Err(()) => {
                            self.clear();
                            return Err(Error::Refusal(Refusal::Full {
                                resource: "sharded_ndb_epoch_bucket",
                                capacity: self.config.epoch_bucket_shard_cap_pow2,
                            }));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Verifies all internal data structure invariants for the active mode.
    pub fn check_invariants(&self) {
        match self.policy.nonce_mode {
            NonceMode::T11Ring => {
                assert!(
                    !self.ring.is_empty() && (self.ring_ptr as usize) < self.ring.len(),
                    "ring_ptr out of bounds"
                );
                let mut seen_total = 0usize;
                for (s, shard) in self.seen_shards.iter().enumerate() {
                    assert!(shard.capacity() > 0);
                    shard.check_invariants(s);
                    seen_total += shard.len();
                }
                let mut ring_count = 0usize;
                for e in &self.ring {
                    if e.occupied {
                        ring_count += 1;
                        let s = shard_of_hash(&e.tx_hash);
                        assert_eq!(
                            self.seen_shards[s].get(&e.tx_hash),
                            Some(e.valid_before),
                            "ring entry missing or mismatched in seen_shards"
                        );
                    }
                }
                assert_eq!(ring_count, self.ring_live, "ring_live count mismatch");
                assert_eq!(
                    ring_count, seen_total,
                    "ring occupied count diverges from seen_shards total"
                );
            }
            NonceMode::EpochDrop => {
                for (s, bank) in self.epoch_shards.iter().enumerate() {
                    bank.check_invariants(s, self.last_dropped_ts);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_t11_phase1_shard(
    now: u64,
    max_expiry: u64,
    skip_replay: bool,
    txs: &[ExpiringNonceTx],
    seen: &SeenShard,
    indices: &StaticVec<u32>,
    intra: &mut IntraBlockSet,
    out: &mut StaticVec<Phase1Entry>,
) {
    out.clear();
    intra.reset();
    let max_vb = now.saturating_add(max_expiry);

    for &pos in indices.as_slice() {
        let tx = &txs[pos as usize];
        let flag = if tx.valid_before <= now || tx.valid_before > max_vb {
            Phase1Flag::ExpiryWindow
        } else if skip_replay {
            Phase1Flag::Candidate
        } else if let Some(existing_vb) = seen.get(&tx.tx_hash) {
            if existing_vb > now {
                Phase1Flag::ReplayDefinite
            } else {
                Phase1Flag::SeenExpired
            }
        } else if let Some(first_pos) = intra.check_or_insert(tx.tx_hash, pos) {
            Phase1Flag::IntraBlockDup(first_pos)
        } else {
            Phase1Flag::Candidate
        };
        let _ = out.push(Phase1Entry { tx_pos: pos, flag });
    }
}

#[allow(clippy::too_many_arguments)]
fn run_epoch_drop_shard(
    now: u64,
    drop_cutoff: u64,
    max_expiry: u64,
    skip_replay: bool,
    txs: &[ExpiringNonceTx],
    indices: &StaticVec<u32>,
    bank: &mut EpochShardBank,
    out: &mut StaticVec<ShardOutcomeEntry>,
) -> BlockNonceStats {
    out.clear();
    let mut stats = BlockNonceStats {
        buckets_dropped: bank.drop_expired(drop_cutoff),
        ..BlockNonceStats::default()
    };
    let max_vb = now.saturating_add(max_expiry);

    for &pos in indices.as_slice() {
        let tx = &txs[pos as usize];
        let outcome = if tx.valid_before <= now || tx.valid_before > max_vb {
            stats.rejected_expiry_window += 1;
            NonceCheckOutcome::RejectedExpiryWindow
        } else {
            let b_idx = (tx.valid_before as usize) & bank.bucket_mask;
            match bank.buckets[b_idx].lookup_and_insert(tx.valid_before, tx.tx_hash, skip_replay) {
                Ok(true) => {
                    bank.live_count += 1;
                    stats.accepted += 1;
                    NonceCheckOutcome::Accepted {
                        ring_slot: None,
                        evicted_hash: None,
                    }
                }
                Ok(false) => {
                    stats.rejected_replay += 1;
                    NonceCheckOutcome::RejectedReplay
                }
                Err(()) => {
                    stats.rejected_set_full += 1;
                    NonceCheckOutcome::RejectedSetFull
                }
            }
        };
        let _ = out.push(ShardOutcomeEntry {
            tx_pos: pos,
            outcome,
        });
    }
    stats
}

#[inline]
fn make_slot_write(slot: SlotKey, value: U256) -> NdbSlotWrite {
    NdbSlotWrite {
        slot,
        hashed_slot: keccak256(slot.as_be_bytes()),
        value,
    }
}

/// Explicitly unrolled little-endian u32 encode (avoids small-loop optimizer issues).
#[inline]
fn write_u32_le(buf: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

/// Explicitly unrolled little-endian u32 decode.
#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Explicitly unrolled little-endian u64 encode.
#[inline]
fn write_u64_le(buf: &mut [u8], off: usize, v: u64) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
    buf[off + 4] = b[4];
    buf[off + 5] = b[5];
    buf[off + 6] = b[6];
    buf[off + 7] = b[7];
}

/// Explicitly unrolled little-endian u64 decode.
#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use tempodb_primitives::Prng;

    use super::*;

    /// Sequential TIP-1093 reference oracle for bit-exact equivalence verification.
    struct SequentialT11Oracle {
        ring: Vec<T11RingEntry>,
        ring_ptr: u32,
        seen: HashMap<H256, u64>,
        max_expiry: u64,
    }

    impl SequentialT11Oracle {
        fn new(capacity: u32, max_expiry: u64) -> Self {
            Self {
                ring: vec![T11RingEntry::EMPTY; capacity as usize],
                ring_ptr: 0,
                seen: HashMap::new(),
                max_expiry,
            }
        }

        fn process_block(
            &mut self,
            now: u64,
            txs: &[ExpiringNonceTx],
        ) -> (Vec<NonceCheckOutcome>, Vec<NdbSlotWrite>) {
            let cap = self.ring.len() as u32;
            let mut outcomes = Vec::with_capacity(txs.len());
            let mut writes = Vec::new();
            for tx in txs {
                if tx.valid_before <= now || tx.valid_before > now.saturating_add(self.max_expiry) {
                    outcomes.push(NonceCheckOutcome::RejectedExpiryWindow);
                    continue;
                }
                if self.seen.contains_key(&tx.tx_hash) {
                    outcomes.push(NonceCheckOutcome::RejectedReplay);
                    continue;
                }
                let slot = self.ring_ptr;
                let old = self.ring[slot as usize];
                if old.occupied && old.valid_before > now {
                    outcomes.push(NonceCheckOutcome::RejectedSetFull);
                    continue;
                }
                let evicted_hash = if old.occupied {
                    self.seen.remove(&old.tx_hash);
                    Some(old.tx_hash)
                } else {
                    None
                };
                self.seen.insert(tx.tx_hash, tx.valid_before);
                self.ring[slot as usize] = T11RingEntry {
                    occupied: true,
                    tx_hash: tx.tx_hash,
                    valid_before: tx.valid_before,
                };
                self.ring_ptr = (slot + 1) % cap;

                if let Some(evicted) = evicted_hash {
                    writes.push(make_slot_write(t11_seen_slot_key(&evicted), U256::ZERO));
                    writes.push(make_slot_write(
                        t11_seen_slot_key(&tx.tx_hash),
                        U256::from_u64(tx.valid_before),
                    ));
                    writes.push(make_slot_write(
                        t11_ring_slot_key(slot),
                        U256::from_be_bytes(*tx.tx_hash.as_bytes()),
                    ));
                } else {
                    writes.push(make_slot_write(
                        t11_seen_slot_key(&tx.tx_hash),
                        U256::from_u64(tx.valid_before),
                    ));
                    writes.push(make_slot_write(
                        t11_ring_slot_key(slot),
                        U256::from_be_bytes(*tx.tx_hash.as_bytes()),
                    ));
                    writes.push(make_slot_write(
                        T11_RING_PTR_SLOT,
                        U256::from_u64(self.ring_ptr as u64),
                    ));
                }

                outcomes.push(NonceCheckOutcome::Accepted {
                    ring_slot: Some(slot),
                    evicted_hash,
                });
            }
            (outcomes, writes)
        }
    }

    fn make_hash(seed: u64) -> H256 {
        keccak256(&seed.to_le_bytes())
    }

    fn t11_policy(capacity: u32, max_expiry: u64) -> ForkPolicy {
        ForkPolicy {
            nonce_mode: NonceMode::T11Ring,
            expiring_nonce_capacity: capacity,
            expiring_nonce_max_expiry_secs: max_expiry,
            ..ForkPolicy::mainnet_today()
        }
    }

    fn epoch_policy(max_expiry: u64) -> ForkPolicy {
        ForkPolicy {
            nonce_mode: NonceMode::EpochDrop,
            expiring_nonce_max_expiry_secs: max_expiry,
            ..ForkPolicy::rung1_epoch_nonces()
        }
    }

    #[test]
    fn t11_ring_2phase_bit_exact_vs_sequential_oracle() {
        let cap = 32u32;
        let max_expiry = 15u64;
        let policy = t11_policy(cap, max_expiry);
        let mut db = ShardedNonceDb::new(policy);
        let mut oracle = SequentialT11Oracle::new(cap, max_expiry);
        let mut rng = Prng::from_seed(0x5eed_cafe_1093);

        let mut pool: Vec<H256> = (0..120u64).map(make_hash).collect();
        let mut outcomes = vec![NonceCheckOutcome::RejectedReplay; 256];
        let mut mpt_writes = StaticVec::with_capacity(256 * 3, "test_mpt_writes");

        // Exercise: warm-up, replays, expired window, too-far window, ring wrap,
        // set-full, intra-block duplicates (both accepted & set-full first copies),
        // and eviction + same-block reuse of evicted expired hash!
        for block in 0..80u64 {
            let now = 100 + block * 2;
            let batch_len = (rng.next_u64() % 40 + 5) as usize;
            let mut txs: Vec<ExpiringNonceTx> = Vec::with_capacity(batch_len);
            for i in 0..batch_len {
                let kind = rng.next_u64() % 10;
                let tx_hash = if kind < 4 {
                    // Pick from existing pool to trigger replays & evicted-hash reuse
                    let idx = (rng.next_u64() as usize) % pool.len();
                    pool[idx]
                } else if kind == 4 && !txs.is_empty() {
                    // Intra-block duplicate
                    txs[(rng.next_u64() as usize) % txs.len()].tx_hash
                } else {
                    let h = make_hash(block * 1000 + i as u64 + 10_000);
                    pool.push(h);
                    h
                };

                let valid_before = match rng.next_u64() % 8 {
                    0 => now,                                     // expired (== now)
                    1 => now.saturating_sub(3),                   // expired (< now)
                    2 => now + max_expiry + 1,                    // past max_expiry
                    _ => now + 1 + (rng.next_u64() % max_expiry), // valid
                };
                txs.push(ExpiringNonceTx {
                    tx_idx: i as u32,
                    tx_hash,
                    valid_before,
                });
            }

            mpt_writes.clear();
            let threads = if block % 2 == 0 { 1 } else { 16 };
            let stats = db
                .process_block_parallel(
                    now,
                    &txs,
                    &mut outcomes[..txs.len()],
                    &mut mpt_writes,
                    threads,
                )
                .unwrap();
            let (exp_outcomes, exp_writes) = oracle.process_block(now, &txs);

            assert_eq!(
                &outcomes[..txs.len()],
                exp_outcomes.as_slice(),
                "block {block} outcomes"
            );
            assert_eq!(
                mpt_writes.as_slice(),
                exp_writes.as_slice(),
                "block {block} mpt writes"
            );
            assert_eq!(stats.mpt_writes as usize, stats.accepted as usize * 3);
            assert_eq!(db.ring_ptr(), oracle.ring_ptr, "block {block} ring_ptr");
            assert_eq!(
                db.ring_entries(),
                oracle.ring.as_slice(),
                "block {block} ring[]"
            );
            assert_eq!(db.live_count(), oracle.seen.len(), "block {block} seen len");
            for (h, &vb) in &oracle.seen {
                assert!(db.is_seen(h, vb), "block {block} missing seen hash");
            }
            db.check_invariants();
        }
    }

    #[test]
    fn t11_ring_edge_cases_set_full_and_intra_block_dup_after_full() {
        let policy = t11_policy(4, 10);
        let mut db = ShardedNonceDb::new(policy);
        let mut oracle = SequentialT11Oracle::new(4, 10);
        let mut outcomes = [NonceCheckOutcome::RejectedReplay; 10];
        let mut writes = StaticVec::with_capacity(30, "writes");

        // Block 1 (now = 100): fill 4 slots, 5th & 6th (same hash!) must BOTH be RejectedSetFull,
        // and 7th (dup of accepted slot 0) must be RejectedReplay.
        let h0 = make_hash(1);
        let h1 = make_hash(2);
        let h2 = make_hash(3);
        let h3 = make_hash(4);
        let h4 = make_hash(5);
        let txs = [
            ExpiringNonceTx {
                tx_idx: 0,
                tx_hash: h0,
                valid_before: 105,
            },
            ExpiringNonceTx {
                tx_idx: 1,
                tx_hash: h1,
                valid_before: 105,
            },
            ExpiringNonceTx {
                tx_idx: 2,
                tx_hash: h2,
                valid_before: 105,
            },
            ExpiringNonceTx {
                tx_idx: 3,
                tx_hash: h3,
                valid_before: 105,
            },
            ExpiringNonceTx {
                tx_idx: 4,
                tx_hash: h4,
                valid_before: 105,
            },
            ExpiringNonceTx {
                tx_idx: 5,
                tx_hash: h4,
                valid_before: 105,
            },
            ExpiringNonceTx {
                tx_idx: 6,
                tx_hash: h0,
                valid_before: 105,
            },
        ];
        let stats = db
            .process_block_parallel(100, &txs, &mut outcomes[..7], &mut writes, 16)
            .unwrap();
        let (exp_out, exp_writes) = oracle.process_block(100, &txs);
        assert_eq!(&outcomes[..7], exp_out.as_slice());
        assert_eq!(writes.as_slice(), exp_writes.as_slice());
        assert_eq!(outcomes[4], NonceCheckOutcome::RejectedSetFull);
        assert_eq!(outcomes[5], NonceCheckOutcome::RejectedSetFull);
        assert_eq!(outcomes[6], NonceCheckOutcome::RejectedReplay);
        assert_eq!(stats.accepted, 4);
        assert_eq!(stats.rejected_set_full, 2);
        assert_eq!(stats.rejected_replay, 1);
        assert_eq!(stats.mpt_writes, 12);
        db.check_invariants();

        // Block 2 (now = 105): all 4 entries are now expired (valid_before <= 105).
        // tx 0 evicts h0 from slot 0; tx 1 re-submits h0 with fresh valid_before = 110!
        writes.clear();
        let txs2 = [
            ExpiringNonceTx {
                tx_idx: 0,
                tx_hash: h4,
                valid_before: 110,
            },
            ExpiringNonceTx {
                tx_idx: 1,
                tx_hash: h0,
                valid_before: 110,
            },
        ];
        let _ = db
            .process_block_parallel(105, &txs2, &mut outcomes[..2], &mut writes, 16)
            .unwrap();
        let (exp_out2, exp_writes2) = oracle.process_block(105, &txs2);
        assert_eq!(&outcomes[..2], exp_out2.as_slice());
        assert_eq!(writes.as_slice(), exp_writes2.as_slice());
        assert_eq!(
            outcomes[0],
            NonceCheckOutcome::Accepted {
                ring_slot: Some(0),
                evicted_hash: Some(h0),
            }
        );
        assert_eq!(
            outcomes[1],
            NonceCheckOutcome::Accepted {
                ring_slot: Some(1),
                evicted_hash: Some(h1),
            }
        );
        db.check_invariants();
    }

    #[test]
    fn epoch_drop_o1_drop_replay_rejection_and_zero_mpt_leaves() {
        let policy = epoch_policy(30);
        let mut db = ShardedNonceDb::new(policy);
        let mut writes = StaticVec::with_capacity(64, "unused_writes");
        let mut outcomes = vec![NonceCheckOutcome::RejectedReplay; 64];

        // Block 1 at now = 1000: insert txs expiring at 1001, 1002, 1010, plus invalid window & dup.
        let h_a = make_hash(101);
        let h_b = make_hash(102);
        let h_c = make_hash(103);
        let txs1 = [
            ExpiringNonceTx {
                tx_idx: 0,
                tx_hash: h_a,
                valid_before: 1001,
            },
            ExpiringNonceTx {
                tx_idx: 1,
                tx_hash: h_b,
                valid_before: 1002,
            },
            ExpiringNonceTx {
                tx_idx: 2,
                tx_hash: h_c,
                valid_before: 1010,
            },
            ExpiringNonceTx {
                tx_idx: 3,
                tx_hash: h_a,
                valid_before: 1001,
            }, // intra-block replay
            ExpiringNonceTx {
                tx_idx: 4,
                tx_hash: make_hash(104),
                valid_before: 1000,
            }, // expired
            ExpiringNonceTx {
                tx_idx: 5,
                tx_hash: make_hash(105),
                valid_before: 1031,
            }, // > max_expiry
        ];
        let st1 = db
            .process_block(1000, &txs1, &mut outcomes[..6], &mut writes)
            .unwrap();
        assert_eq!(st1.accepted, 3);
        assert_eq!(st1.rejected_replay, 1);
        assert_eq!(st1.rejected_expiry_window, 2);
        assert_eq!(st1.mpt_writes, 0);
        assert!(
            writes.is_empty(),
            "EpochDrop must emit ZERO MPT leaf writes"
        );
        assert_eq!(
            outcomes[0],
            NonceCheckOutcome::Accepted {
                ring_slot: None,
                evicted_hash: None,
            }
        );
        assert_eq!(outcomes[3], NonceCheckOutcome::RejectedReplay);
        assert_eq!(outcomes[4], NonceCheckOutcome::RejectedExpiryWindow);
        assert_eq!(outcomes[5], NonceCheckOutcome::RejectedExpiryWindow);
        assert_eq!(db.live_count(), 3);
        db.check_invariants();

        // Block 2 at same timestamp now = 1000 (sub-second block): h_a must still be rejected!
        let txs2 = [ExpiringNonceTx {
            tx_idx: 0,
            tx_hash: h_a,
            valid_before: 1001,
        }];
        let st2 = db
            .process_block(1000, &txs2, &mut outcomes[..1], &mut writes)
            .unwrap();
        assert_eq!(st2.rejected_replay, 1);
        assert_eq!(outcomes[0], NonceCheckOutcome::RejectedReplay);
        assert!(writes.is_empty());
        db.check_invariants();

        // Block 3 at now = 1001: bucket 1001 drops in O(1); bucket 1002 & 1010 survive!
        let txs3 = [
            ExpiringNonceTx {
                tx_idx: 0,
                tx_hash: h_b,
                valid_before: 1002,
            },
            ExpiringNonceTx {
                tx_idx: 1,
                tx_hash: h_c,
                valid_before: 1010,
            },
        ];
        let st3 = db
            .process_block(1001, &txs3, &mut outcomes[..2], &mut writes)
            .unwrap();
        assert!(st3.buckets_dropped >= 1);
        assert_eq!(st3.rejected_replay, 2);
        assert_eq!(db.live_count(), 2);
        assert!(!db.is_seen(&h_a, 1001));
        assert!(db.is_seen(&h_b, 1002));
        assert!(db.is_seen(&h_c, 1010));
        assert!(writes.is_empty());
        db.check_invariants();

        // Block 4 at now = 1010: all remaining buckets drop in O(1).
        let st4 = db
            .process_block(1010, &[], &mut outcomes[..0], &mut writes)
            .unwrap();
        assert!(st4.buckets_dropped >= 2);
        assert_eq!(db.live_count(), 0);
        assert!(writes.is_empty());
        db.check_invariants();
    }

    #[test]
    fn sixteen_thread_parallel_matches_single_thread_both_modes() {
        let mut rng = Prng::from_seed(0x1616_7777);
        let mut txs: Vec<ExpiringNonceTx> = Vec::with_capacity(512);
        for i in 0..512u32 {
            let h = if i % 11 == 0 && i > 0 {
                txs[(i - 1) as usize].tx_hash
            } else {
                make_hash(rng.next_u64())
            };
            let vb = 500 + 1 + (rng.next_u64() % 25);
            txs.push(ExpiringNonceTx {
                tx_idx: i,
                tx_hash: h,
                valid_before: vb,
            });
        }

        // T11Ring: 1 thread vs 16 threads
        let t11_pol = t11_policy(1024, 30);
        let mut db_seq = ShardedNonceDb::new(t11_pol);
        let mut db_par = ShardedNonceDb::new(t11_pol);
        let mut out_seq = vec![NonceCheckOutcome::RejectedReplay; txs.len()];
        let mut out_par = vec![NonceCheckOutcome::RejectedReplay; txs.len()];
        let mut w_seq = StaticVec::with_capacity(txs.len() * 3, "w_seq");
        let mut w_par = StaticVec::with_capacity(txs.len() * 3, "w_par");

        let s1 = db_seq
            .process_block_parallel(500, &txs, &mut out_seq, &mut w_seq, 1)
            .unwrap();
        let s16 = db_par
            .process_block_parallel(500, &txs, &mut out_par, &mut w_par, 16)
            .unwrap();
        assert_eq!(s1, s16);
        assert_eq!(out_seq, out_par);
        assert_eq!(w_seq.as_slice(), w_par.as_slice());
        assert_eq!(db_seq.ring_ptr(), db_par.ring_ptr());
        assert_eq!(db_seq.ring_entries(), db_par.ring_entries());
        db_seq.check_invariants();
        db_par.check_invariants();

        // EpochDrop: 1 thread vs 16 threads
        let ep_pol = epoch_policy(30);
        let mut ep_seq = ShardedNonceDb::new(ep_pol);
        let mut ep_par = ShardedNonceDb::new(ep_pol);
        w_seq.clear();
        w_par.clear();

        let e1 = ep_seq
            .process_block_parallel(500, &txs, &mut out_seq, &mut w_seq, 1)
            .unwrap();
        let e16 = ep_par
            .process_block_parallel(500, &txs, &mut out_par, &mut w_par, 16)
            .unwrap();
        assert_eq!(e1, e16);
        assert_eq!(out_seq, out_par);
        assert!(w_seq.is_empty() && w_par.is_empty());
        assert_eq!(ep_seq.live_count(), ep_par.live_count());
        ep_seq.check_invariants();
        ep_par.check_invariants();
    }

    #[test]
    fn canaries_trigger_expected_faults() {
        // 1. epoch_drop_early drops valid_before == now + 1 prematurely, allowing replay!
        let mut ep = ShardedNonceDb::new(epoch_policy(30));
        ep.set_canaries(ShardedNonceCanaries {
            epoch_drop_early: true,
            ..Default::default()
        });
        let h = make_hash(9001);
        let tx = [ExpiringNonceTx {
            tx_idx: 0,
            tx_hash: h,
            valid_before: 1001,
        }];
        let mut out = [NonceCheckOutcome::RejectedReplay; 1];
        let mut writes = StaticVec::with_capacity(8, "w");
        let _ = ep.process_block(1000, &tx, &mut out, &mut writes).unwrap();
        assert!(matches!(out[0], NonceCheckOutcome::Accepted { .. }));
        // Second block at same now=1000: canary drops bucket 1001 early so replay is ACCEPTED!
        let _ = ep.process_block(1000, &tx, &mut out, &mut writes).unwrap();
        assert!(
            matches!(out[0], NonceCheckOutcome::Accepted { .. }),
            "epoch_drop_early canary must allow premature replay"
        );

        // 2. skip_replay_check allows duplicate tx in T11Ring and EpochDrop
        let mut t11_skip = ShardedNonceDb::new(t11_policy(16, 30));
        t11_skip.set_canaries(ShardedNonceCanaries {
            skip_replay_check: true,
            ..Default::default()
        });
        let dup_txs = [
            ExpiringNonceTx {
                tx_idx: 0,
                tx_hash: h,
                valid_before: 1010,
            },
            ExpiringNonceTx {
                tx_idx: 1,
                tx_hash: h,
                valid_before: 1010,
            },
        ];
        let mut out2 = [NonceCheckOutcome::RejectedReplay; 2];
        let _ = t11_skip
            .process_block(1000, &dup_txs, &mut out2, &mut writes)
            .unwrap();
        assert!(matches!(out2[0], NonceCheckOutcome::Accepted { .. }));
        assert!(matches!(out2[1], NonceCheckOutcome::Accepted { .. }));

        // 3. break_ring_ptr_order diverges from sequential oracle ring slot assignment
        let mut t11_ord = ShardedNonceDb::new(t11_policy(16, 30));
        t11_ord.set_canaries(ShardedNonceCanaries {
            break_ring_ptr_order: true,
            ..Default::default()
        });
        let mut oracle = SequentialT11Oracle::new(16, 30);
        let pair = [
            ExpiringNonceTx {
                tx_idx: 0,
                tx_hash: make_hash(11),
                valid_before: 1010,
            },
            ExpiringNonceTx {
                tx_idx: 1,
                tx_hash: make_hash(22),
                valid_before: 1010,
            },
        ];
        writes.clear();
        let _ = t11_ord
            .process_block(1000, &pair, &mut out2, &mut writes)
            .unwrap();
        let (exp_out, _) = oracle.process_block(1000, &pair);
        assert_ne!(
            &out2[..],
            exp_out.as_slice(),
            "break_ring_ptr_order canary must diverge from oracle"
        );
    }

    #[test]
    fn snapshot_serialize_restore_and_corruption_detection_both_modes() {
        // T11Ring snapshot round-trip
        let pol_t11 = t11_policy(64, 30);
        let mut db1 = ShardedNonceDb::new(pol_t11);
        let txs: Vec<ExpiringNonceTx> = (0..50u32)
            .map(|i| ExpiringNonceTx {
                tx_idx: i,
                tx_hash: make_hash(i as u64 + 777),
                valid_before: 2000 + 1 + (i as u64 % 20),
            })
            .collect();
        let mut out = vec![NonceCheckOutcome::RejectedReplay; txs.len()];
        let mut writes = StaticVec::with_capacity(txs.len() * 3, "w");
        let _ = db1
            .process_block(2000, &txs, &mut out, &mut writes)
            .unwrap();

        let mut snap = vec![0u8; db1.snapshot_size_bytes()];
        let written = db1.serialize_snapshot(&mut snap).unwrap();
        assert_eq!(written, snap.len());

        let mut db2 = ShardedNonceDb::new(pol_t11);
        db2.restore_snapshot(&snap).unwrap();
        db2.check_invariants();
        assert_eq!(db2.ring_ptr(), db1.ring_ptr());
        assert_eq!(db2.ring_entries(), db1.ring_entries());
        assert_eq!(db2.live_count(), db1.live_count());

        // Replaying any tx after restore must be rejected!
        writes.clear();
        let st = db2
            .process_block(2000, &txs[..5], &mut out[..5], &mut writes)
            .unwrap();
        assert_eq!(st.rejected_replay, 5);

        // Corrupt a payload byte -> must fail CRC32C!
        let mut bad_snap = snap.clone();
        bad_snap[SNAPSHOT_HDR_LEN + 5] ^= 0x01;
        let err = db2.restore_snapshot(&bad_snap).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }));

        // EpochDrop snapshot round-trip
        let pol_ep = epoch_policy(30);
        let mut ep1 = ShardedNonceDb::new(pol_ep);
        writes.clear();
        let _ = ep1
            .process_block(2000, &txs, &mut out, &mut writes)
            .unwrap();

        let mut ep_snap = vec![0u8; ep1.snapshot_size_bytes()];
        let ep_written = ep1.serialize_snapshot(&mut ep_snap).unwrap();
        assert_eq!(ep_written, ep_snap.len());

        let mut ep2 = ShardedNonceDb::new(pol_ep);
        ep2.restore_snapshot(&ep_snap).unwrap();
        ep2.check_invariants();
        assert_eq!(ep2.live_count(), ep1.live_count());
        for tx in &txs {
            assert!(ep2.is_seen(&tx.tx_hash, tx.valid_before));
        }

        // Cross-mode restore must fail cleanly
        let mode_err = db2.restore_snapshot(&ep_snap).unwrap_err();
        assert!(matches!(mode_err, Error::Corrupt(_)));
    }
}
