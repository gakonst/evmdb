//! Sharded Block-STM multi-version memory with first-class commutative deltas.

use core::cell::UnsafeCell;
use core::fmt;
use core::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use tempodb_primitives::checksum::mix64;
use tempodb_primitives::types::U256;

use crate::key::{NUM_SHARDS, StateKey, key_hash, shard_of};

const NO_ENTRY: u32 = u32::MAX;

/// A versioned write recorded in [MvMemory].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MvWrite {
    /// Absolute replacement of the key's value.
    Value(U256),
    /// Commutative signed 128-bit delta applied modulo 2^256.
    DeltaAdd(i128),
    /// Bounded subtraction: subtracts amount iff current >= floor + amount.
    SubBounded { amount: u128, floor: u128 },
}

/// Fault-injection canaries used to prove test coverage of MVCC safety invariants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MvCanaries {
    /// When true, validate_read_set always returns true, allowing stale reads to commit.
    pub skip_read_validation: bool,
    /// When true, mid-block reads of delta-only keys with deferred_fees == false return base_val.
    pub skip_rogue_sload_materialize: bool,
    /// When true, finalize_writes drops all DeltaAdd entries instead of folding them.
    pub drop_delta_fold: bool,
}

impl MvCanaries {
    pub const NONE: Self = Self {
        skip_read_validation: false,
        skip_rogue_sload_materialize: false,
        drop_delta_fold: false,
    };
}

/// Provenance of a value returned by [MvMemory::read], used for read-set validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MvReadOrigin {
    /// No active write with tx_idx < reader existed; served pre-block base value.
    Base,
    /// Served directly from a prior transaction's MvWrite::Value.
    Tx { tx_idx: u32, incarnation: u32 },
    /// Materialized by folding one or more deltas / bounded writes up to reader.
    Materialized {
        last_tx_idx: u32,
        last_incarnation: u32,
        version_hash: u64,
    },
    /// Served pre-block base value under TIP-2 (deferred_fees == true) with zero barrier.
    DeferredBase,
}

/// Result of reading a key from [MvMemory].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MvReadResult {
    pub value: U256,
    pub origin: MvReadOrigin,
    /// True when a mid-block read forced materialization of commutative deltas (deferred_fees == false).
    pub materialized_rogue: bool,
}

/// Recorded read-set entry for Block-STM post-execution validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadEntry {
    pub key: StateKey,
    pub origin: MvReadOrigin,
    pub deferred_fees: bool,
}

/// Preallocation configuration for [MvMemory].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MvMemoryConfig {
    /// Maximum transactions per block.
    pub max_txs: usize,
    /// Per-shard open-addressed key table capacity (rounded up to power of two).
    pub shard_key_capacity: usize,
    /// Per-shard version entry pool capacity.
    pub shard_entry_capacity: usize,
    /// Fault-injection canaries (all false in production).
    pub canaries: MvCanaries,
}

impl Default for MvMemoryConfig {
    fn default() -> Self {
        Self {
            max_txs: 4096,
            shard_key_capacity: 2048,
            shard_entry_capacity: 16_384,
            canaries: MvCanaries::NONE,
        }
    }
}

/// Explicitly unrolled big-endian U256 -> 4 little-endian u64 limbs.
#[inline]
fn u256_to_limbs(v: &U256) -> [u64; 4] {
    let b = &v.0;
    let l0 = u64::from_be_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
    let l1 = u64::from_be_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let l2 = u64::from_be_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let l3 = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    [l0, l1, l2, l3]
}

/// Explicitly unrolled 4 little-endian u64 limbs -> big-endian U256.
#[inline]
fn limbs_to_u256(l: [u64; 4]) -> U256 {
    let b3 = l[3].to_be_bytes();
    let b2 = l[2].to_be_bytes();
    let b1 = l[1].to_be_bytes();
    let b0 = l[0].to_be_bytes();
    U256([
        b3[0], b3[1], b3[2], b3[3], b3[4], b3[5], b3[6], b3[7], b2[0], b2[1], b2[2], b2[3], b2[4],
        b2[5], b2[6], b2[7], b1[0], b1[1], b1[2], b1[3], b1[4], b1[5], b1[6], b1[7], b0[0], b0[1],
        b0[2], b0[3], b0[4], b0[5], b0[6], b0[7],
    ])
}

/// Explicitly unrolled 256-bit wrapping addition of a u128.
#[inline]
pub fn u256_wrapping_add_u128(v: U256, rhs: u128) -> U256 {
    let [l0, l1, l2, l3] = u256_to_limbs(&v);
    let r0 = rhs as u64;
    let r1 = (rhs >> 64) as u64;

    let (s0, c0) = l0.overflowing_add(r0);
    let (s1a, c1a) = l1.overflowing_add(r1);
    let (s1, c1b) = s1a.overflowing_add(u64::from(c0));
    let c1 = c1a || c1b;
    let (s2, c2) = l2.overflowing_add(u64::from(c1));
    let s3 = l3.wrapping_add(u64::from(c2));
    limbs_to_u256([s0, s1, s2, s3])
}

/// Explicitly unrolled 256-bit wrapping subtraction of a u128.
#[inline]
pub fn u256_wrapping_sub_u128(v: U256, rhs: u128) -> U256 {
    let [l0, l1, l2, l3] = u256_to_limbs(&v);
    let r0 = rhs as u64;
    let r1 = (rhs >> 64) as u64;

    let (d0, b0) = l0.overflowing_sub(r0);
    let (d1a, b1a) = l1.overflowing_sub(r1);
    let (d1, b1b) = d1a.overflowing_sub(u64::from(b0));
    let b1 = b1a || b1b;
    let (d2, b2) = l2.overflowing_sub(u64::from(b1));
    let d3 = l3.wrapping_sub(u64::from(b2));
    limbs_to_u256([d0, d1, d2, d3])
}

/// Apply a single [MvWrite] deterministically to current.
#[inline]
pub fn apply_mv_write(current: U256, write: MvWrite) -> U256 {
    match write {
        MvWrite::Value(v) => v,
        MvWrite::DeltaAdd(delta) => {
            if delta >= 0 {
                u256_wrapping_add_u128(current, delta as u128)
            } else {
                u256_wrapping_sub_u128(current, delta.unsigned_abs())
            }
        }
        MvWrite::SubBounded { amount, floor } => {
            let threshold = u256_wrapping_add_u128(U256::from_u128(floor), amount);
            if current >= threshold {
                u256_wrapping_sub_u128(current, amount)
            } else {
                current
            }
        }
    }
}

#[derive(Clone, Copy)]
struct KeySlot {
    generation: u32,
    key: StateKey,
    hash: u64,
    head: u32,
    delta_only_sum: i128,
    delta_only_count: u32,
    min_delta_tx: u32,
    max_delta_tx: u32,
    has_non_delta: bool,
}

impl Default for KeySlot {
    fn default() -> Self {
        Self {
            generation: 0,
            key: StateKey::default(),
            hash: 0,
            head: NO_ENTRY,
            delta_only_sum: 0,
            delta_only_count: 0,
            min_delta_tx: u32::MAX,
            max_delta_tx: 0,
            has_non_delta: false,
        }
    }
}

#[derive(Clone, Copy)]
struct VersionEntry {
    tx_idx: u32,
    incarnation: u32,
    write: MvWrite,
    active: bool,
    next: u32,
}

impl Default for VersionEntry {
    fn default() -> Self {
        Self {
            tx_idx: 0,
            incarnation: 0,
            write: MvWrite::Value(U256::ZERO),
            active: false,
            next: NO_ENTRY,
        }
    }
}

#[inline]
fn entry_tag(w: MvWrite) -> u64 {
    match w {
        MvWrite::Value(_) => 1,
        MvWrite::DeltaAdd(_) => 2,
        MvWrite::SubBounded { .. } => 3,
    }
}

#[inline]
fn entry_version_token(tx_idx: u32, incarnation: u32, write: MvWrite) -> u64 {
    let packed = ((tx_idx as u64) << 32) | (incarnation as u64);
    mix64(packed ^ entry_tag(write).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

struct ShardInner {
    generation: u32,
    key_slots: Box<[KeySlot]>,
    key_mask: usize,
    active_keys: Box<[u32]>,
    active_keys_len: usize,
    entries: Box<[VersionEntry]>,
    entry_len: usize,
    scratch: Box<[VersionEntry]>,
    delta_fold_count: u64,
}

impl ShardInner {
    fn new(key_cap: usize, entry_cap: usize) -> Self {
        let cap = key_cap.max(16).next_power_of_two();
        let ecap = entry_cap.max(64);
        Self {
            generation: 1,
            key_slots: vec![KeySlot::default(); cap].into_boxed_slice(),
            key_mask: cap - 1,
            active_keys: vec![0u32; cap].into_boxed_slice(),
            active_keys_len: 0,
            entries: vec![VersionEntry::default(); ecap].into_boxed_slice(),
            entry_len: 0,
            scratch: vec![VersionEntry::default(); ecap.min(4096)].into_boxed_slice(),
            delta_fold_count: 0,
        }
    }

    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1;
            for slot in &mut self.key_slots {
                slot.generation = 0;
            }
        }
        self.active_keys_len = 0;
        self.entry_len = 0;
        self.delta_fold_count = 0;
    }

    #[inline]
    fn find_slot(&self, key: &StateKey, hash: u64) -> Option<usize> {
        let cur_gen = self.generation;
        let mask = self.key_mask;
        let mut idx = (hash as usize) & mask;
        for _ in 0..self.key_slots.len() {
            let slot = &self.key_slots[idx];
            if slot.generation != cur_gen {
                return None;
            }
            if slot.hash == hash && slot.key == *key {
                return Some(idx);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    #[inline]
    fn find_or_insert_slot(&mut self, key: StateKey, hash: u64) -> Option<usize> {
        let cur_gen = self.generation;
        let mask = self.key_mask;
        let mut idx = (hash as usize) & mask;
        for _ in 0..self.key_slots.len() {
            let slot = &mut self.key_slots[idx];
            if slot.generation != cur_gen {
                slot.generation = cur_gen;
                slot.key = key;
                slot.hash = hash;
                slot.head = NO_ENTRY;
                slot.delta_only_sum = 0;
                slot.delta_only_count = 0;
                slot.min_delta_tx = u32::MAX;
                slot.max_delta_tx = 0;
                slot.has_non_delta = false;
                if self.active_keys_len < self.active_keys.len() {
                    self.active_keys[self.active_keys_len] = idx as u32;
                    self.active_keys_len += 1;
                }
                return Some(idx);
            }
            if slot.hash == hash && slot.key == key {
                return Some(idx);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    #[inline]
    fn materialize_skipped_delta_entry(&mut self, slot_idx: usize) -> bool {
        let slot = self.key_slots[slot_idx];
        if slot.head != NO_ENTRY || slot.delta_only_count == 0 {
            return true;
        }
        if self.entry_len >= self.entries.len() {
            return false;
        }
        let new_idx = self.entry_len as u32;
        self.entry_len += 1;
        self.entries[new_idx as usize] = VersionEntry {
            tx_idx: slot.min_delta_tx,
            incarnation: 0,
            write: MvWrite::DeltaAdd(slot.delta_only_sum),
            active: true,
            next: NO_ENTRY,
        };
        self.key_slots[slot_idx].head = new_idx;
        true
    }

    fn record_write(
        &mut self,
        tx_idx: u32,
        incarnation: u32,
        key: StateKey,
        write: MvWrite,
        skip_delta_entry: bool,
    ) -> bool {
        let hash = key_hash(&key);
        let Some(slot_idx) = self.find_or_insert_slot(key, hash) else {
            return false;
        };

        let is_value = matches!(write, MvWrite::Value(_));
        let is_delta = matches!(write, MvWrite::DeltaAdd(_));

        match write {
            MvWrite::DeltaAdd(delta) => {
                if incarnation == 0 && !self.key_slots[slot_idx].has_non_delta {
                    if let Some(new_sum) =
                        self.key_slots[slot_idx].delta_only_sum.checked_add(delta)
                    {
                        let slot = &mut self.key_slots[slot_idx];
                        slot.delta_only_sum = new_sum;
                        slot.delta_only_count = slot.delta_only_count.saturating_add(1);
                        if tx_idx < slot.min_delta_tx {
                            slot.min_delta_tx = tx_idx;
                        }
                        if tx_idx > slot.max_delta_tx {
                            slot.max_delta_tx = tx_idx;
                        }
                        if skip_delta_entry {
                            return true;
                        }
                    } else {
                        if !self.materialize_skipped_delta_entry(slot_idx) {
                            return false;
                        }
                        self.key_slots[slot_idx].has_non_delta = true;
                    }
                } else {
                    if !self.materialize_skipped_delta_entry(slot_idx) {
                        return false;
                    }
                    self.key_slots[slot_idx].has_non_delta = true;
                }
            }
            MvWrite::SubBounded { .. } => {
                if !self.materialize_skipped_delta_entry(slot_idx) {
                    return false;
                }
                self.key_slots[slot_idx].has_non_delta = true;
            }
            MvWrite::Value(_) => {
                self.key_slots[slot_idx].has_non_delta = true;
            }
        }

        if incarnation > 0 || is_value || !is_delta {
            let mut cur = self.key_slots[slot_idx].head;
            let mut reused = false;
            while cur != NO_ENTRY {
                let entry = &mut self.entries[cur as usize];
                if entry.tx_idx == tx_idx {
                    if !reused {
                        entry.incarnation = incarnation;
                        entry.write = write;
                        entry.active = true;
                        reused = true;
                    } else {
                        entry.active = false;
                    }
                }
                cur = entry.next;
            }
            if reused {
                return true;
            }
        }

        if self.entry_len >= self.entries.len() {
            return false;
        }
        let new_idx = self.entry_len as u32;
        self.entry_len += 1;
        let prev_head = self.key_slots[slot_idx].head;
        self.entries[new_idx as usize] = VersionEntry {
            tx_idx,
            incarnation,
            write,
            active: true,
            next: prev_head,
        };
        self.key_slots[slot_idx].head = new_idx;
        true
    }
}

/// Cache-line-aligned TTAS spinlock avoiding Linux futex syscalls on 20ns shard critical sections.
#[repr(align(64))]
struct SpinLock<T> {
    locked: AtomicBool,
    data: UnsafeCell<T>,
}

// SAFETY: SpinLock enforces mutually exclusive access via Acquire/Release atomic lock.
unsafe impl<T: Send> Send for SpinLock<T> {}
// SAFETY: SpinLock enforces mutually exclusive access via Acquire/Release atomic lock.
unsafe impl<T: Send> Sync for SpinLock<T> {}

struct SpinGuard<'a, T> {
    lock: &'a SpinLock<T>,
}

impl<T> SpinLock<T> {
    fn new(val: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            data: UnsafeCell::new(val),
        }
    }

    #[inline]
    fn lock(&self) -> SpinGuard<'_, T> {
        loop {
            if self
                .locked
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return SpinGuard { lock: self };
            }
            while self.locked.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
    }
}

impl<T> Deref for SpinGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: Lock is held exclusively by this guard.
        unsafe { &*self.lock.data.get() }
    }
}

impl<T> DerefMut for SpinGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: Lock is held exclusively by this guard.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T> Drop for SpinGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
    }
}

#[repr(align(64))]
struct AlignedShard {
    inner: SpinLock<ShardInner>,
}

/// Preallocated 16-shard Block-STM multi-version memory table.
///
/// Zero heap allocations occur on the hot path after construction and [MvMemory::reset].
pub struct MvMemory {
    shards: Box<[AlignedShard]>,
    tx_incarnations: Box<[AtomicU32]>,
    block_tx_count: AtomicU32,
    any_reexec: AtomicBool,
    canaries: MvCanaries,
    rogue_materialization_count: AtomicU64,
}

impl fmt::Debug for MvMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MvMemory")
            .field("num_shards", &self.shards.len())
            .field("max_txs", &self.tx_incarnations.len())
            .field(
                "block_tx_count",
                &self.block_tx_count.load(Ordering::Relaxed),
            )
            .field("canaries", &self.canaries)
            .finish()
    }
}

impl MvMemory {
    /// Allocate a fixed-capacity sharded MVCC table.
    pub fn new(config: MvMemoryConfig) -> Self {
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(AlignedShard {
                inner: SpinLock::new(ShardInner::new(
                    config.shard_key_capacity,
                    config.shard_entry_capacity,
                )),
            });
        }
        let max_txs = config.max_txs.max(1);
        let mut incs = Vec::with_capacity(max_txs);
        for _ in 0..max_txs {
            incs.push(AtomicU32::new(0));
        }
        Self {
            shards: shards.into_boxed_slice(),
            tx_incarnations: incs.into_boxed_slice(),
            block_tx_count: AtomicU32::new(0),
            any_reexec: AtomicBool::new(false),
            canaries: config.canaries,
            rogue_materialization_count: AtomicU64::new(0),
        }
    }

    /// Return the configured fault-injection canaries.
    #[inline]
    pub fn canaries(&self) -> MvCanaries {
        self.canaries
    }

    /// Update fault-injection canaries between blocks.
    #[inline]
    pub fn set_canaries(&mut self, canaries: MvCanaries) {
        self.canaries = canaries;
    }

    /// Maximum number of transactions supported without reallocation.
    #[inline]
    pub fn max_txs(&self) -> usize {
        self.tx_incarnations.len()
    }

    /// Reset all 16 shards for a new block of block_tx_count transactions (zero allocations).
    pub fn reset(&self, block_tx_count: usize) {
        let count = block_tx_count.min(self.tx_incarnations.len());
        self.block_tx_count.store(count as u32, Ordering::Release);
        for i in 0..count {
            self.tx_incarnations[i].store(0, Ordering::Release);
        }
        self.any_reexec.store(false, Ordering::Release);
        self.rogue_materialization_count.store(0, Ordering::Relaxed);
        for shard in &self.shards {
            let mut guard = shard.inner.lock();
            guard.reset();
        }
    }

    /// Publish the active incarnation for tx_idx.
    #[inline]
    pub fn begin_incarnation(&self, tx_idx: u32, incarnation: u32) {
        if incarnation > 0 {
            self.any_reexec.store(true, Ordering::Release);
        }
        if let Some(slot) = self.tx_incarnations.get(tx_idx as usize) {
            slot.store(incarnation, Ordering::Release);
        }
    }

    #[inline]
    fn is_entry_live(&self, entry: &VersionEntry, limit_tx: u32) -> bool {
        if !entry.active || entry.tx_idx >= limit_tx {
            return false;
        }
        match self.tx_incarnations.get(entry.tx_idx as usize) {
            Some(slot) => slot.load(Ordering::Acquire) == entry.incarnation,
            None => false,
        }
    }

    /// Write an absolute value for (tx_idx, incarnation, key).
    pub fn write_value(&self, tx_idx: u32, incarnation: u32, key: StateKey, val: U256) -> bool {
        let shard_idx = shard_of(&key);
        let mut guard = self.shards[shard_idx].inner.lock();
        guard.record_write(tx_idx, incarnation, key, MvWrite::Value(val), false)
    }

    /// Write a commutative DeltaAdd for (tx_idx, incarnation, key).
    pub fn write_delta(&self, tx_idx: u32, incarnation: u32, key: StateKey, delta: i128) -> bool {
        self.write_delta_fast(tx_idx, incarnation, key, delta, false)
    }

    /// Write a commutative DeltaAdd, optionally skipping per-tx version-entry allocation
    /// when `skip_entry` is true (safe under TIP-2 `deferred_fees` with no aborts).
    pub fn write_delta_fast(
        &self,
        tx_idx: u32,
        incarnation: u32,
        key: StateKey,
        delta: i128,
        skip_entry: bool,
    ) -> bool {
        let shard_idx = shard_of(&key);
        let mut guard = self.shards[shard_idx].inner.lock();
        guard.delta_fold_count += 1;
        guard.record_write(
            tx_idx,
            incarnation,
            key,
            MvWrite::DeltaAdd(delta),
            skip_entry,
        )
    }

    /// Write a bounded subtraction SubBounded for (tx_idx, incarnation, key).
    pub fn write_sub_bounded(
        &self,
        tx_idx: u32,
        incarnation: u32,
        key: StateKey,
        amount: u128,
        floor: u128,
    ) -> bool {
        let shard_idx = shard_of(&key);
        let mut guard = self.shards[shard_idx].inner.lock();
        guard.record_write(
            tx_idx,
            incarnation,
            key,
            MvWrite::SubBounded { amount, floor },
            false,
        )
    }

    /// Write any [MvWrite] variant for (tx_idx, incarnation, key).
    pub fn write(&self, tx_idx: u32, incarnation: u32, key: StateKey, write: MvWrite) -> bool {
        match write {
            MvWrite::Value(v) => self.write_value(tx_idx, incarnation, key, v),
            MvWrite::DeltaAdd(d) => self.write_delta(tx_idx, incarnation, key, d),
            MvWrite::SubBounded { amount, floor } => {
                self.write_sub_bounded(tx_idx, incarnation, key, amount, floor)
            }
        }
    }

    /// Read the visible value of key for tx_idx.
    pub fn read(
        &self,
        tx_idx: u32,
        key: StateKey,
        base_val: U256,
        deferred_fees: bool,
    ) -> MvReadResult {
        let shard_idx = shard_of(&key);
        let hash = key_hash(&key);
        let mut guard = self.shards[shard_idx].inner.lock();

        let Some(slot_idx) = guard.find_slot(&key, hash) else {
            return MvReadResult {
                value: base_val,
                origin: MvReadOrigin::Base,
                materialized_rogue: false,
            };
        };

        let slot = guard.key_slots[slot_idx];
        if !slot.has_non_delta
            && slot.delta_only_count > 0
            && deferred_fees
            && !self.any_reexec.load(Ordering::Acquire)
        {
            let origin = if slot.min_delta_tx < tx_idx {
                MvReadOrigin::DeferredBase
            } else {
                MvReadOrigin::Base
            };
            return MvReadResult {
                value: base_val,
                origin,
                materialized_rogue: false,
            };
        }

        let head = slot.head;
        let mut best_val: Option<(u32, u32, U256)> = None;
        let mut any_live = false;
        let mut any_sub_bounded = false;

        let mut cur = head;
        while cur != NO_ENTRY {
            let e = guard.entries[cur as usize];
            if self.is_entry_live(&e, tx_idx) {
                any_live = true;
                match e.write {
                    MvWrite::Value(v) => {
                        let replace = match best_val {
                            None => true,
                            Some((prev_tx, _, _)) => e.tx_idx >= prev_tx,
                        };
                        if replace {
                            best_val = Some((e.tx_idx, e.incarnation, v));
                        }
                    }
                    MvWrite::DeltaAdd(_) => {}
                    MvWrite::SubBounded { .. } => {
                        any_sub_bounded = true;
                    }
                }
            }
            cur = e.next;
        }

        if !any_live {
            return MvReadResult {
                value: base_val,
                origin: MvReadOrigin::Base,
                materialized_rogue: false,
            };
        }

        let val_cutoff = best_val.map_or(0, |(t, _, _)| t.saturating_add(1));
        let mut has_post_val_delta = false;
        let mut has_post_val_sub = false;
        let mut last_tx = best_val.map_or(0, |(t, _, _)| t);
        let mut last_inc = best_val.map_or(0, |(_, inc, _)| inc);
        let mut version_hash = match best_val {
            Some((t, inc, v)) => entry_version_token(t, inc, MvWrite::Value(v)),
            None => 0u64,
        };

        cur = head;
        while cur != NO_ENTRY {
            let e = guard.entries[cur as usize];
            if self.is_entry_live(&e, tx_idx) && e.tx_idx >= val_cutoff {
                match e.write {
                    MvWrite::Value(_) => {}
                    MvWrite::DeltaAdd(_) => {
                        has_post_val_delta = true;
                        version_hash = version_hash.wrapping_add(entry_version_token(
                            e.tx_idx,
                            e.incarnation,
                            e.write,
                        ));
                        if e.tx_idx >= last_tx {
                            last_tx = e.tx_idx;
                            last_inc = e.incarnation;
                        }
                    }
                    MvWrite::SubBounded { .. } => {
                        has_post_val_sub = true;
                        version_hash = version_hash.wrapping_add(entry_version_token(
                            e.tx_idx,
                            e.incarnation,
                            e.write,
                        ));
                        if e.tx_idx >= last_tx {
                            last_tx = e.tx_idx;
                            last_inc = e.incarnation;
                        }
                    }
                }
            }
            cur = e.next;
        }

        if let Some((v_tx, v_inc, v_val)) = best_val
            && !has_post_val_delta
            && !has_post_val_sub
        {
            return MvReadResult {
                value: v_val,
                origin: MvReadOrigin::Tx {
                    tx_idx: v_tx,
                    incarnation: v_inc,
                },
                materialized_rogue: false,
            };
        }

        if best_val.is_none() && !any_sub_bounded && deferred_fees {
            return MvReadResult {
                value: base_val,
                origin: MvReadOrigin::DeferredBase,
                materialized_rogue: false,
            };
        }

        let is_rogue_delta = has_post_val_delta;
        if is_rogue_delta {
            self.rogue_materialization_count
                .fetch_add(1, Ordering::Relaxed);
        }

        let origin = MvReadOrigin::Materialized {
            last_tx_idx: last_tx,
            last_incarnation: last_inc,
            version_hash,
        };

        if self.canaries.skip_rogue_sload_materialize && best_val.is_none() && !any_sub_bounded {
            return MvReadResult {
                value: base_val,
                origin,
                materialized_rogue: is_rogue_delta,
            };
        }

        let start_val = best_val.map_or(base_val, |(_, _, v)| v);

        if !has_post_val_sub {
            let mut acc = start_val;
            cur = head;
            while cur != NO_ENTRY {
                let e = guard.entries[cur as usize];
                if self.is_entry_live(&e, tx_idx)
                    && e.tx_idx >= val_cutoff
                    && let MvWrite::DeltaAdd(_) = e.write
                {
                    acc = apply_mv_write(acc, e.write);
                }
                cur = e.next;
            }
            return MvReadResult {
                value: acc,
                origin,
                materialized_rogue: is_rogue_delta,
            };
        }

        let mut n = 0usize;
        let scratch_cap = guard.scratch.len();
        cur = head;
        while cur != NO_ENTRY {
            let e = guard.entries[cur as usize];
            if self.is_entry_live(&e, tx_idx)
                && e.tx_idx >= val_cutoff
                && !matches!(e.write, MvWrite::Value(_))
                && n < scratch_cap
            {
                guard.scratch[n] = e;
                n += 1;
            }
            cur = e.next;
        }
        guard.scratch[..n].sort_unstable_by_key(|e| e.tx_idx);
        let mut acc = start_val;
        for i in 0..n {
            acc = apply_mv_write(acc, guard.scratch[i].write);
        }
        MvReadResult {
            value: acc,
            origin,
            materialized_rogue: is_rogue_delta,
        }
    }

    fn probe_origin(&self, tx_idx: u32, key: StateKey, deferred_fees: bool) -> MvReadOrigin {
        let shard_idx = shard_of(&key);
        let hash = key_hash(&key);
        let guard = self.shards[shard_idx].inner.lock();

        let Some(slot_idx) = guard.find_slot(&key, hash) else {
            return MvReadOrigin::Base;
        };

        let slot = guard.key_slots[slot_idx];
        if !slot.has_non_delta
            && slot.delta_only_count > 0
            && deferred_fees
            && !self.any_reexec.load(Ordering::Acquire)
        {
            return if slot.min_delta_tx < tx_idx {
                MvReadOrigin::DeferredBase
            } else {
                MvReadOrigin::Base
            };
        }

        let head = slot.head;
        let mut best_val: Option<(u32, u32)> = None;
        let mut any_live = false;
        let mut any_sub_bounded = false;

        let mut cur = head;
        while cur != NO_ENTRY {
            let e = guard.entries[cur as usize];
            if self.is_entry_live(&e, tx_idx) {
                any_live = true;
                match e.write {
                    MvWrite::Value(_) => {
                        let replace = match best_val {
                            None => true,
                            Some((prev_tx, _)) => e.tx_idx >= prev_tx,
                        };
                        if replace {
                            best_val = Some((e.tx_idx, e.incarnation));
                        }
                    }
                    MvWrite::DeltaAdd(_) => {}
                    MvWrite::SubBounded { .. } => {
                        any_sub_bounded = true;
                    }
                }
            }
            cur = e.next;
        }

        if !any_live {
            return MvReadOrigin::Base;
        }

        let val_cutoff = best_val.map_or(0, |(t, _)| t.saturating_add(1));
        let mut has_post_val_op = false;
        let mut last_tx = best_val.map_or(0, |(t, _)| t);
        let mut last_inc = best_val.map_or(0, |(_, inc)| inc);
        let mut version_hash = match best_val {
            Some((t, inc)) => entry_version_token(t, inc, MvWrite::Value(U256::ZERO)),
            None => 0u64,
        };

        cur = head;
        while cur != NO_ENTRY {
            let e = guard.entries[cur as usize];
            if self.is_entry_live(&e, tx_idx)
                && e.tx_idx >= val_cutoff
                && !matches!(e.write, MvWrite::Value(_))
            {
                has_post_val_op = true;
                version_hash = version_hash.wrapping_add(entry_version_token(
                    e.tx_idx,
                    e.incarnation,
                    e.write,
                ));
                if e.tx_idx >= last_tx {
                    last_tx = e.tx_idx;
                    last_inc = e.incarnation;
                }
            }
            cur = e.next;
        }

        if let Some((v_tx, v_inc)) = best_val
            && !has_post_val_op
        {
            return MvReadOrigin::Tx {
                tx_idx: v_tx,
                incarnation: v_inc,
            };
        }

        if best_val.is_none() && !any_sub_bounded && deferred_fees {
            return MvReadOrigin::DeferredBase;
        }

        MvReadOrigin::Materialized {
            last_tx_idx: last_tx,
            last_incarnation: last_inc,
            version_hash,
        }
    }

    /// Validate that every entry in reads for tx_idx still resolves to the exact same origin.
    pub fn validate_read_set(&self, tx_idx: u32, reads: &[ReadEntry]) -> bool {
        if self.canaries.skip_read_validation {
            return true;
        }
        for r in reads {
            let current = self.probe_origin(tx_idx, r.key, r.deferred_fees);
            if current != r.origin {
                return false;
            }
        }
        true
    }

    fn finalize_shard<F>(
        &self,
        shard_idx: usize,
        limit_tx: u32,
        drop_deltas: bool,
        any_reexec: bool,
        base_reader: &F,
        out_writes: &mut Vec<(StateKey, U256)>,
    ) where
        F: Fn(&StateKey) -> U256,
    {
        let mut guard = self.shards[shard_idx].inner.lock();
        let active_count = guard.active_keys_len;

        for i in 0..active_count {
            let slot_idx = guard.active_keys[i] as usize;
            let slot = guard.key_slots[slot_idx];
            let key = slot.key;

            // O(1) fast path for pure commutative DeltaAdd keys with zero re-executions.
            if !any_reexec
                && !slot.has_non_delta
                && slot.delta_only_count > 0
                && slot.max_delta_tx < limit_tx
            {
                if drop_deltas {
                    continue;
                }
                let acc = apply_mv_write(base_reader(&key), MvWrite::DeltaAdd(slot.delta_only_sum));
                out_writes.push((key, acc));
                continue;
            }

            let head = slot.head;
            let mut n = 0usize;
            let scratch_cap = guard.scratch.len();
            let mut cur = head;
            while cur != NO_ENTRY {
                let e = guard.entries[cur as usize];
                if self.is_entry_live(&e, limit_tx) {
                    if drop_deltas && matches!(e.write, MvWrite::DeltaAdd(_)) {
                        cur = e.next;
                        continue;
                    }
                    if n < scratch_cap {
                        guard.scratch[n] = e;
                        n += 1;
                    }
                }
                cur = e.next;
            }

            if n == 0 {
                continue;
            }

            if n > 1 {
                guard.scratch[..n].sort_unstable_by_key(|e| e.tx_idx);
            }

            let mut acc = match guard.scratch[0].write {
                MvWrite::Value(v) => v,
                _ => apply_mv_write(base_reader(&key), guard.scratch[0].write),
            };
            for j in 1..n {
                acc = apply_mv_write(acc, guard.scratch[j].write);
            }
            out_writes.push((key, acc));
        }
    }

    /// Deterministically fold all committed values and DeltaAdd/SubBounded operations
    /// in tx_idx order into out_writes, sorted by [StateKey].
    pub fn finalize_writes<F>(&self, base_reader: F, out_writes: &mut Vec<(StateKey, U256)>)
    where
        F: Fn(&StateKey) -> U256,
    {
        out_writes.clear();
        let limit_tx = self.block_tx_count.load(Ordering::Acquire);
        let drop_deltas = self.canaries.drop_delta_fold;
        let any_reexec = self.any_reexec.load(Ordering::Acquire);

        for shard_idx in 0..NUM_SHARDS {
            self.finalize_shard(
                shard_idx,
                limit_tx,
                drop_deltas,
                any_reexec,
                &base_reader,
                out_writes,
            );
        }

        out_writes.sort_unstable_by_key(|(k, _)| *k);
    }

    /// Finalize all 16 shards in parallel directly into per-shard output buffers
    /// with zero cross-shard merging or sorting.
    pub fn finalize_writes_sharded<B>(
        &self,
        base_reader: B,
        shard_outs: &mut [Vec<(StateKey, U256)>; NUM_SHARDS],
    ) where
        B: Fn(&StateKey) -> U256 + Sync,
    {
        let limit_tx = self.block_tx_count.load(Ordering::Acquire);
        let drop_deltas = self.canaries.drop_delta_fold;
        let any_reexec = self.any_reexec.load(Ordering::Acquire);
        let base_ref = &base_reader;

        std::thread::scope(|s| {
            let (first_out, rest_outs) = shard_outs.split_at_mut(1);
            for (idx, out) in rest_outs.iter_mut().enumerate() {
                let shard_idx = idx + 1;
                s.spawn(move || {
                    out.clear();
                    self.finalize_shard(
                        shard_idx,
                        limit_tx,
                        drop_deltas,
                        any_reexec,
                        base_ref,
                        out,
                    );
                });
            }
            first_out[0].clear();
            self.finalize_shard(
                0,
                limit_tx,
                drop_deltas,
                any_reexec,
                base_ref,
                &mut first_out[0],
            );
        });
    }

    /// Total DeltaAdd writes recorded since the last [MvMemory::reset].
    #[inline]
    pub fn delta_fold_count(&self) -> u64 {
        let mut total = 0u64;
        for shard in &self.shards {
            total += shard.inner.lock().delta_fold_count;
        }
        total
    }

    /// Total rogue mid-block delta materializations since the last [MvMemory::reset].
    #[inline]
    pub fn rogue_materialization_count(&self) -> u64 {
        self.rogue_materialization_count.load(Ordering::Relaxed)
    }
}
