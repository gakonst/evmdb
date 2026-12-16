//! Conflict-aware lane pinning and unified Day-0 Block-STM / TIP-4 Static DAG scheduler.

use core::cell::UnsafeCell;
use core::fmt;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use tempodb_primitives::WorkerPool;
use tempodb_primitives::checksum::mix64;
use tempodb_primitives::fork::ForkPolicy;
use tempodb_primitives::types::{Address, U256};

use crate::key::{StateKey, key_hash};
use crate::memory::{MvCanaries, MvMemory, MvMemoryConfig, MvReadResult, ReadEntry};

/// Maximum inline declared read or write keys per transaction hint (zero hot-path allocs).
pub const MAX_HINT_KEYS: usize = 8;

/// Maximum number of concurrently pinned contention lanes.
pub const MAX_PINNED_LANES: usize = 32;

const STATUS_PENDING: u8 = 0;
const STATUS_NEEDS_REEXEC: u8 = 1;
const STATUS_VALID: u8 = 2;

/// Compact transaction hint for lane pinning and TIP-4 static DAG scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxHint {
    pub tx_idx: u32,
    pub target: Address,
    pub selector: u32,
    pub read_count: u8,
    pub write_count: u8,
    pub exact: bool,
}

impl TxHint {
    #[inline]
    pub const fn new(
        tx_idx: u32,
        target: Address,
        selector: u32,
        read_count: u8,
        write_count: u8,
        exact: bool,
    ) -> Self {
        Self {
            tx_idx,
            target,
            selector,
            read_count,
            write_count,
            exact,
        }
    }
}

/// Transaction hint paired with inline fixed-size declared read/write key arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxAccessHints {
    pub hint: TxHint,
    pub reads: [StateKey; MAX_HINT_KEYS],
    pub writes: [StateKey; MAX_HINT_KEYS],
    /// Bitmask of declared write indices (`0..write_count`) that are commutative `DeltaAdd` writes.
    pub delta_write_mask: u8,
}

impl TxAccessHints {
    /// Construct a hint with no declared keys (Day-0 speculative mode).
    #[inline]
    pub fn from_hint(hint: TxHint) -> Self {
        Self {
            hint,
            reads: [StateKey::default(); MAX_HINT_KEYS],
            writes: [StateKey::default(); MAX_HINT_KEYS],
            delta_write_mask: 0,
        }
    }

    /// Construct a hint with declared read and write key slices (up to [MAX_HINT_KEYS] each).
    pub fn with_keys(
        tx_idx: u32,
        target: Address,
        selector: u32,
        reads: &[StateKey],
        writes: &[StateKey],
        exact: bool,
    ) -> Self {
        let rc = reads.len().min(MAX_HINT_KEYS);
        let wc = writes.len().min(MAX_HINT_KEYS);
        let mut r_arr = [StateKey::default(); MAX_HINT_KEYS];
        let mut w_arr = [StateKey::default(); MAX_HINT_KEYS];
        r_arr[..rc].copy_from_slice(&reads[..rc]);
        w_arr[..wc].copy_from_slice(&writes[..wc]);
        Self {
            hint: TxHint {
                tx_idx,
                target,
                selector,
                read_count: rc as u8,
                write_count: wc as u8,
                exact,
            },
            reads: r_arr,
            writes: w_arr,
            delta_write_mask: 0,
        }
    }

    /// Mark which declared write positions are commutative `DeltaAdd` writes.
    #[inline]
    pub const fn with_delta_mask(mut self, mask: u8) -> Self {
        self.delta_write_mask = mask;
        self
    }

    #[inline]
    pub fn declared_reads(&self) -> &[StateKey] {
        let n = (self.hint.read_count as usize).min(MAX_HINT_KEYS);
        &self.reads[..n]
    }

    #[inline]
    pub fn declared_writes(&self) -> &[StateKey] {
        let n = (self.hint.write_count as usize).min(MAX_HINT_KEYS);
        &self.writes[..n]
    }
}

/// Contention domain key (target, selector) used for lane pinning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentionDomain {
    pub target: Address,
    pub selector: u32,
}

/// Routing classification for a transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneKind {
    /// Pinned ordered lane (zero aborts within the contention domain).
    Pinned { lane_id: u16 },
    /// Parallel worker pool for disjoint transactions.
    Parallel,
}

/// Lane and DAG scheduling statistics returned in [BlockExecReport].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LaneStats {
    pub pinned_lanes: usize,
    pub pinned_txs: usize,
    pub parallel_txs: usize,
    pub dag_waves: usize,
}

/// Execution telemetry and deterministic final write set for a block.
#[derive(Debug, Clone, Default)]
pub struct BlockExecReport {
    pub final_writes: Vec<(StateKey, U256)>,
    pub aborts: u64,
    pub re_executions: u64,
    pub validation_checks: u64,
    pub delta_folds: u64,
    pub rogue_materializations: u64,
    pub lane_stats: LaneStats,
    pub used_static_dag: bool,
}

/// Per-transaction execution context passed to the user's execution closure.
pub struct TxContext<'a, B: Fn(&StateKey) -> U256 + Sync> {
    tx_idx: u32,
    incarnation: u32,
    deferred_fees: bool,
    record_reads: bool,
    mv: &'a MvMemory,
    base_reader: &'a B,
    read_set: &'a mut Vec<ReadEntry>,
}

impl<B: Fn(&StateKey) -> U256 + Sync> fmt::Debug for TxContext<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TxContext")
            .field("tx_idx", &self.tx_idx)
            .field("incarnation", &self.incarnation)
            .field("deferred_fees", &self.deferred_fees)
            .field("record_reads", &self.record_reads)
            .finish()
    }
}

impl<'a, B: Fn(&StateKey) -> U256 + Sync> TxContext<'a, B> {
    #[inline]
    pub fn tx_idx(&self) -> u32 {
        self.tx_idx
    }

    #[inline]
    pub fn incarnation(&self) -> u32 {
        self.incarnation
    }

    /// Read a key, recording it in the read set when running optimistic Block-STM.
    #[inline]
    pub fn read(&mut self, key: StateKey) -> U256 {
        self.read_result(key).value
    }

    /// Read a key and return the full [MvReadResult].
    #[inline]
    pub fn read_result(&mut self, key: StateKey) -> MvReadResult {
        let base_val = (self.base_reader)(&key);
        let res = self.mv.read(self.tx_idx, key, base_val, self.deferred_fees);
        if self.record_reads {
            self.read_set.push(ReadEntry {
                key,
                origin: res.origin,
                deferred_fees: self.deferred_fees,
            });
        }
        res
    }

    /// Write an absolute value to key.
    #[inline]
    pub fn write_value(&mut self, key: StateKey, val: U256) {
        let _ = self.mv.write_value(self.tx_idx, self.incarnation, key, val);
    }

    /// Write a commutative DeltaAdd to key.
    #[inline]
    pub fn write_delta(&mut self, key: StateKey, delta: i128) {
        let skip_entry = self.deferred_fees && !self.record_reads;
        let _ = self
            .mv
            .write_delta_fast(self.tx_idx, self.incarnation, key, delta, skip_entry);
    }

    /// Write a bounded subtraction SubBounded to key.
    #[inline]
    pub fn write_sub_bounded(&mut self, key: StateKey, amount: u128, floor: u128) {
        let _ = self
            .mv
            .write_sub_bounded(self.tx_idx, self.incarnation, key, amount, floor);
    }
}

#[derive(Clone, Copy, Default)]
struct DagKeySlot {
    generation: u32,
    key: StateKey,
    hash: u64,
    last_writer_wave: u32,
    has_writer: bool,
    last_delta_wave: u32,
    has_delta: bool,
    last_reader_wave: u32,
    has_reader: bool,
}

struct DagKeyTable {
    generation: u32,
    slots: Box<[DagKeySlot]>,
    mask: usize,
}

impl DagKeyTable {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(64).next_power_of_two();
        Self {
            generation: 1,
            slots: vec![DagKeySlot::default(); cap].into_boxed_slice(),
            mask: cap - 1,
        }
    }

    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1;
            for s in &mut self.slots {
                s.generation = 0;
            }
        }
    }

    #[inline]
    fn get(&self, key: &StateKey, hash: u64) -> Option<&DagKeySlot> {
        let cur_gen = self.generation;
        let mask = self.mask;
        let mut idx = (hash as usize) & mask;
        for _ in 0..self.slots.len() {
            let s = &self.slots[idx];
            if s.generation != cur_gen {
                return None;
            }
            if s.hash == hash && s.key == *key {
                return Some(s);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    #[inline]
    fn get_or_insert_mut(&mut self, key: StateKey, hash: u64) -> Option<&mut DagKeySlot> {
        let cur_gen = self.generation;
        let mask = self.mask;
        let mut idx = (hash as usize) & mask;
        for _ in 0..self.slots.len() {
            if self.slots[idx].generation != cur_gen {
                self.slots[idx] = DagKeySlot {
                    generation: cur_gen,
                    key,
                    hash,
                    last_writer_wave: 0,
                    has_writer: false,
                    last_delta_wave: 0,
                    has_delta: false,
                    last_reader_wave: 0,
                    has_reader: false,
                };
                return Some(&mut self.slots[idx]);
            }
            if self.slots[idx].hash == hash && self.slots[idx].key == key {
                return Some(&mut self.slots[idx]);
            }
            idx = (idx + 1) & mask;
        }
        None
    }
}

/// Configuration for [ConflictScheduler].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub memory: MvMemoryConfig,
    pub read_set_capacity_per_tx: usize,
    pub dag_key_table_capacity: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            memory: MvMemoryConfig::default(),
            read_set_capacity_per_tx: 64,
            dag_key_table_capacity: 16_384,
        }
    }
}

/// Lock-free per-tx read-set slot.
///
/// Safety invariant: during execution phases each slot `pos` is owned exclusively by a single
/// worker; during validation phases all slots are accessed read-only across workers; phases are
/// separated by a full Release-Acquire barrier.
struct ReadSetSlot(UnsafeCell<Vec<ReadEntry>>);

// SAFETY: Accesses to disjoint indices or read-only validation phases are synchronized via
// SpinBarrier / thread::scope boundaries.
unsafe impl Sync for ReadSetSlot {}

impl ReadSetSlot {
    #[inline]
    fn with_capacity(cap: usize) -> Self {
        Self(UnsafeCell::new(Vec::with_capacity(cap)))
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut_unchecked(&self) -> &mut Vec<ReadEntry> {
        unsafe { &mut *self.0.get() }
    }

    #[inline]
    unsafe fn get_ref_unchecked(&self) -> &[ReadEntry] {
        unsafe { &*self.0.get() }
    }
}

/// Fast atomic generation spin-yield barrier for single-scope wave / round synchronization.
struct SpinBarrier {
    total: usize,
    arrived: AtomicUsize,
    generation: AtomicUsize,
    cancelled: AtomicBool,
}

impl SpinBarrier {
    #[inline]
    fn new(total: usize) -> Self {
        Self {
            total,
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
        }
    }

    #[inline]
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Wait until all `total` workers arrive. The last arriving worker executes `on_last`
    /// before releasing the generation. Returns `false` if cancelled due to a worker panic.
    #[inline]
    fn wait<F: FnOnce()>(&self, on_last: F) -> bool {
        if self.total <= 1 {
            on_last();
            return !self.cancelled.load(Ordering::Acquire);
        }
        let cur_gen = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.total {
            self.arrived.store(0, Ordering::Relaxed);
            on_last();
            self.generation
                .store(cur_gen.wrapping_add(1), Ordering::Release);
            !self.cancelled.load(Ordering::Acquire)
        } else {
            let mut spins = 0u32;
            while self.generation.load(Ordering::Acquire) == cur_gen {
                if self.cancelled.load(Ordering::Acquire) {
                    return false;
                }
                if spins < 64 {
                    core::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
                spins = spins.wrapping_add(1);
            }
            !self.cancelled.load(Ordering::Acquire)
        }
    }
}

struct BarrierCancelGuard<'a> {
    barrier: &'a SpinBarrier,
    armed: bool,
}

impl<'a> BarrierCancelGuard<'a> {
    #[inline]
    fn new(barrier: &'a SpinBarrier) -> Self {
        Self {
            barrier,
            armed: true,
        }
    }

    #[inline]
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for BarrierCancelGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.barrier.cancel();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HotDomainMapping {
    domain: ContentionDomain,
    lane_id: u16,
}

/// Conflict-aware parallel block scheduler supporting both Day-0 optimistic Block-STM
/// (with hot-domain lane pinning) and TIP-4 enforced static DAG execution.
pub struct ConflictScheduler {
    mv: MvMemory,
    hot_domains: Vec<HotDomainMapping>,
    read_sets: Box<[ReadSetSlot]>,
    tx_incarnations: Box<[AtomicU32]>,
    tx_status: Box<[AtomicU8]>,
    pinned_lanes: Vec<Vec<u32>>,
    parallel_txs: Vec<u32>,
    dag_tx_wave: Box<[u32]>,
    dag_wave_counts: Box<[u32]>,
    dag_wave_offsets: Box<[u32]>,
    dag_wave_txs: Box<[u32]>,
    dag_max_wave_len: usize,
    dag_table: DagKeyTable,
    reexec_queue: Vec<u32>,
    lane_stats: LaneStats,
    use_static_dag: bool,
}

impl fmt::Debug for ConflictScheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConflictScheduler")
            .field("mv", &self.mv)
            .field("hot_domains", &self.hot_domains.len())
            .field("lane_stats", &self.lane_stats)
            .field("use_static_dag", &self.use_static_dag)
            .finish()
    }
}

impl ConflictScheduler {
    /// Create a new preallocated [ConflictScheduler].
    pub fn new(config: SchedulerConfig) -> Self {
        let max_txs = config.memory.max_txs.max(1);
        let mut read_sets = Vec::with_capacity(max_txs);
        let mut tx_incarnations = Vec::with_capacity(max_txs);
        let mut tx_status = Vec::with_capacity(max_txs);
        for _ in 0..max_txs {
            read_sets.push(ReadSetSlot::with_capacity(config.read_set_capacity_per_tx));
            tx_incarnations.push(AtomicU32::new(0));
            tx_status.push(AtomicU8::new(STATUS_PENDING));
        }

        let mut pinned_lanes = Vec::with_capacity(MAX_PINNED_LANES);
        for _ in 0..MAX_PINNED_LANES {
            pinned_lanes.push(Vec::with_capacity(max_txs / 4));
        }

        Self {
            mv: MvMemory::new(config.memory),
            hot_domains: Vec::with_capacity(MAX_PINNED_LANES),
            read_sets: read_sets.into_boxed_slice(),
            tx_incarnations: tx_incarnations.into_boxed_slice(),
            tx_status: tx_status.into_boxed_slice(),
            pinned_lanes,
            parallel_txs: Vec::with_capacity(max_txs),
            dag_tx_wave: vec![0u32; max_txs].into_boxed_slice(),
            dag_wave_counts: vec![0u32; max_txs].into_boxed_slice(),
            dag_wave_offsets: vec![0u32; max_txs + 1].into_boxed_slice(),
            dag_wave_txs: vec![0u32; max_txs].into_boxed_slice(),
            dag_max_wave_len: 0,
            dag_table: DagKeyTable::new(config.dag_key_table_capacity),
            reexec_queue: Vec::with_capacity(max_txs),
            lane_stats: LaneStats::default(),
            use_static_dag: false,
        }
    }

    /// Borrow the underlying [MvMemory].
    #[inline]
    pub fn memory(&self) -> &MvMemory {
        &self.mv
    }

    /// Update fault-injection canaries on the underlying [MvMemory].
    #[inline]
    pub fn set_canaries(&mut self, canaries: MvCanaries) {
        self.mv.set_canaries(canaries);
    }

    /// Register a hot contention domain (target, selector) to pin to a dedicated ordered lane.
    pub fn register_hot_domain(&mut self, target: Address, selector: u32) -> Option<u16> {
        let domain = ContentionDomain { target, selector };
        if let Some(existing) = self.hot_domains.iter().find(|m| m.domain == domain) {
            return Some(existing.lane_id);
        }
        let mut chosen: Option<u16> = None;
        for id in 0..(MAX_PINNED_LANES as u16) {
            if !self.hot_domains.iter().any(|m| m.lane_id == id) {
                chosen = Some(id);
                break;
            }
        }
        let id = chosen?;
        self.hot_domains.push(HotDomainMapping {
            domain,
            lane_id: id,
        });
        Some(id)
    }

    /// Register a hot contention domain (target, selector) pinned to an explicit `lane_id`.
    ///
    /// Multiple selectors touching the same contract (e.g., UserVault deposit + withdraw) can be
    /// pinned to the same ordered `lane_id` so they execute sequentially with zero cross-lane aborts.
    pub fn register_hot_domain_lane(
        &mut self,
        target: Address,
        selector: u32,
        lane_id: u16,
    ) -> Option<u16> {
        if (lane_id as usize) >= MAX_PINNED_LANES {
            return None;
        }
        let domain = ContentionDomain { target, selector };
        if let Some(existing) = self.hot_domains.iter_mut().find(|m| m.domain == domain) {
            existing.lane_id = lane_id;
            return Some(lane_id);
        }
        self.hot_domains.push(HotDomainMapping { domain, lane_id });
        Some(lane_id)
    }

    /// Classify a (target, selector) pair into a pinned lane or the parallel worker pool.
    #[inline]
    pub fn classify_domain(&self, target: Address, selector: u32) -> LaneKind {
        for m in &self.hot_domains {
            if m.domain.target == target && m.domain.selector == selector {
                return LaneKind::Pinned { lane_id: m.lane_id };
            }
        }
        LaneKind::Parallel
    }

    /// Submit transaction hints for the upcoming block.
    pub fn submit_hints(&mut self, hints: &[TxAccessHints], policy: &ForkPolicy) -> LaneStats {
        let n = hints.len().min(self.mv.max_txs());
        for lane in &mut self.pinned_lanes {
            lane.clear();
        }
        self.parallel_txs.clear();
        self.dag_max_wave_len = 0;

        let all_exact = n > 0 && hints[..n].iter().all(|h| h.hint.exact);
        self.use_static_dag = all_exact || (policy.enforced_access_lists && n > 0);

        if self.use_static_dag {
            self.dag_table.reset();
            let mut max_wave = 0usize;

            let deferred_fees = policy.deferred_fees;
            for (pos, item) in hints[..n].iter().enumerate() {
                let mut wave = 0u32;

                for key in item.declared_reads() {
                    let h = key_hash(key);
                    if let Some(slot) = self.dag_table.get(key, h) {
                        if slot.has_writer {
                            wave = wave.max(slot.last_writer_wave.saturating_add(1));
                        }
                        if slot.has_delta && !deferred_fees {
                            wave = wave.max(slot.last_delta_wave.saturating_add(1));
                        }
                    }
                }

                for (w_i, key) in item.declared_writes().iter().enumerate() {
                    let is_delta = (item.delta_write_mask & (1u8 << w_i)) != 0;
                    let h = key_hash(key);
                    if let Some(slot) = self.dag_table.get(key, h) {
                        if slot.has_writer {
                            wave = wave.max(slot.last_writer_wave.saturating_add(1));
                        }
                        if !is_delta && slot.has_delta {
                            wave = wave.max(slot.last_delta_wave.saturating_add(1));
                        }
                        if slot.has_reader && (!is_delta || !deferred_fees) {
                            wave = wave.max(slot.last_reader_wave.saturating_add(1));
                        }
                    }
                }

                let w_usize = wave as usize;
                self.dag_tx_wave[pos] = wave;
                self.dag_wave_counts[w_usize] += 1;
                if w_usize + 1 > max_wave {
                    max_wave = w_usize + 1;
                }

                for &key in item.declared_reads() {
                    let h = key_hash(&key);
                    if let Some(slot) = self.dag_table.get_or_insert_mut(key, h)
                        && (!slot.has_reader || wave > slot.last_reader_wave)
                    {
                        slot.last_reader_wave = wave;
                        slot.has_reader = true;
                    }
                }
                for (w_i, &key) in item.declared_writes().iter().enumerate() {
                    let is_delta = (item.delta_write_mask & (1u8 << w_i)) != 0;
                    let h = key_hash(&key);
                    if let Some(slot) = self.dag_table.get_or_insert_mut(key, h) {
                        if is_delta {
                            if !slot.has_delta || wave > slot.last_delta_wave {
                                slot.last_delta_wave = wave;
                                slot.has_delta = true;
                            }
                        } else if !slot.has_writer || wave > slot.last_writer_wave {
                            slot.last_writer_wave = wave;
                            slot.has_writer = true;
                        }
                    }
                }
            }

            let mut offset = 0u32;
            let mut max_wave_len = 0usize;
            for w in 0..max_wave {
                let count = self.dag_wave_counts[w];
                if (count as usize) > max_wave_len {
                    max_wave_len = count as usize;
                }
                self.dag_wave_offsets[w] = offset;
                self.dag_wave_counts[w] = offset;
                offset += count;
            }
            self.dag_wave_offsets[max_wave] = offset;
            for pos in 0..n {
                let w = self.dag_tx_wave[pos] as usize;
                let dst = self.dag_wave_counts[w] as usize;
                self.dag_wave_txs[dst] = pos as u32;
                self.dag_wave_counts[w] = (dst + 1) as u32;
            }
            self.dag_wave_counts[..max_wave].fill(0);
            self.dag_max_wave_len = max_wave_len;

            self.lane_stats = LaneStats {
                pinned_lanes: 0,
                pinned_txs: 0,
                parallel_txs: n,
                dag_waves: max_wave,
            };
            return self.lane_stats;
        }

        let mut pinned_txs = 0usize;
        for (pos, item) in hints[..n].iter().enumerate() {
            match self.classify_domain(item.hint.target, item.hint.selector) {
                LaneKind::Pinned { lane_id } => {
                    self.pinned_lanes[lane_id as usize].push(pos as u32);
                    pinned_txs += 1;
                }
                LaneKind::Parallel => {
                    self.parallel_txs.push(pos as u32);
                }
            }
        }

        let active_pinned_lanes = self.pinned_lanes.iter().filter(|l| !l.is_empty()).count();

        self.lane_stats = LaneStats {
            pinned_lanes: active_pinned_lanes,
            pinned_txs,
            parallel_txs: self.parallel_txs.len(),
            dag_waves: 0,
        };
        self.lane_stats
    }

    /// Execute a block of transactions in parallel using either TIP-4 static DAG scheduling
    /// or Day-0 optimistic Block-STM with hot-domain lane pinning.
    pub fn execute_block_parallel<B, F>(
        &mut self,
        txs: &[TxAccessHints],
        base_reader: B,
        policy: &ForkPolicy,
        threads: usize,
        exec_fn: F,
    ) -> BlockExecReport
    where
        B: Fn(&StateKey) -> U256 + Sync,
        F: Fn(&TxAccessHints, &mut TxContext<'_, B>) + Sync,
    {
        let mut final_writes = Vec::new();
        let mut report = self.execute_block_parallel_into(
            txs,
            base_reader,
            policy,
            threads,
            exec_fn,
            &mut final_writes,
        );
        report.final_writes = final_writes;
        report
    }

    /// Execute a block of transactions in parallel and finalize writes directly into
    /// caller-owned `out_writes` (zero hot-path heap allocation when `out_writes` is reused).
    ///
    /// The returned [BlockExecReport] has an empty `final_writes` Vec; the writes are in `out_writes`.
    pub fn execute_block_parallel_into<B, F>(
        &mut self,
        txs: &[TxAccessHints],
        base_reader: B,
        policy: &ForkPolicy,
        threads: usize,
        exec_fn: F,
        out_writes: &mut Vec<(StateKey, U256)>,
    ) -> BlockExecReport
    where
        B: Fn(&StateKey) -> U256 + Sync,
        F: Fn(&TxAccessHints, &mut TxContext<'_, B>) + Sync,
    {
        self.execute_block_parallel_inner(
            txs,
            base_reader,
            policy,
            threads,
            None,
            exec_fn,
            out_writes,
        )
    }

    /// Execute a block of transactions in parallel using a persistent [WorkerPool]
    /// (zero OS thread spawns and zero hot-path heap allocations).
    pub fn execute_block_parallel_into_with_pool<B, F>(
        &mut self,
        txs: &[TxAccessHints],
        base_reader: B,
        policy: &ForkPolicy,
        pool: &WorkerPool,
        exec_fn: F,
        out_writes: &mut Vec<(StateKey, U256)>,
    ) -> BlockExecReport
    where
        B: Fn(&StateKey) -> U256 + Sync,
        F: Fn(&TxAccessHints, &mut TxContext<'_, B>) + Sync,
    {
        self.execute_block_parallel_inner(
            txs,
            base_reader,
            policy,
            pool.num_threads(),
            Some(pool),
            exec_fn,
            out_writes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_block_parallel_inner<B, F>(
        &mut self,
        txs: &[TxAccessHints],
        base_reader: B,
        policy: &ForkPolicy,
        threads: usize,
        pool: Option<&WorkerPool>,
        exec_fn: F,
        out_writes: &mut Vec<(StateKey, U256)>,
    ) -> BlockExecReport
    where
        B: Fn(&StateKey) -> U256 + Sync,
        F: Fn(&TxAccessHints, &mut TxContext<'_, B>) + Sync,
    {
        out_writes.clear();
        let n = txs.len().min(self.mv.max_txs());
        let threads = threads.max(1);
        let lane_stats = self.submit_hints(&txs[..n], policy);
        self.mv.reset(n);

        for i in 0..n {
            self.tx_incarnations[i].store(0, Ordering::Relaxed);
            self.tx_status[i].store(STATUS_PENDING, Ordering::Relaxed);
        }

        if n == 0 {
            return BlockExecReport {
                final_writes: Vec::new(),
                aborts: 0,
                re_executions: 0,
                validation_checks: 0,
                delta_folds: 0,
                rogue_materializations: 0,
                lane_stats,
                used_static_dag: self.use_static_dag,
            };
        }

        let deferred_fees = policy.deferred_fees;

        if threads == 1 || n == 1 {
            let mut empty_rs = Vec::new();
            for (pos, tx) in txs[..n].iter().enumerate() {
                let mut ctx = TxContext {
                    tx_idx: pos as u32,
                    incarnation: 0,
                    deferred_fees,
                    record_reads: false,
                    mv: &self.mv,
                    base_reader: &base_reader,
                    read_set: &mut empty_rs,
                };
                exec_fn(tx, &mut ctx);
            }
            self.mv.finalize_writes(&base_reader, out_writes);
            return BlockExecReport {
                final_writes: Vec::new(),
                aborts: 0,
                re_executions: 0,
                validation_checks: 0,
                delta_folds: self.mv.delta_fold_count(),
                rogue_materializations: self.mv.rogue_materialization_count(),
                lane_stats,
                used_static_dag: self.use_static_dag,
            };
        }

        if self.use_static_dag {
            let num_waves = lane_stats.dag_waves;
            let wave_offsets = &self.dag_wave_offsets[..=num_waves];
            let wave_txs = &self.dag_wave_txs;
            let max_wave_len = self.dag_max_wave_len;

            if max_wave_len < 32 {
                let mut empty_rs = Vec::new();
                for wave_idx in 0..num_waves {
                    let wave = &wave_txs
                        [wave_offsets[wave_idx] as usize..wave_offsets[wave_idx + 1] as usize];
                    for &pos_u32 in wave {
                        let pos = pos_u32 as usize;
                        let mut ctx = TxContext {
                            tx_idx: pos_u32,
                            incarnation: 0,
                            deferred_fees,
                            record_reads: false,
                            mv: &self.mv,
                            base_reader: &base_reader,
                            read_set: &mut empty_rs,
                        };
                        exec_fn(&txs[pos], &mut ctx);
                    }
                }
            } else {
                let worker_count = threads.min(max_wave_len);
                let barrier = SpinBarrier::new(worker_count);
                let cursor = AtomicUsize::new(0);
                let mv = &self.mv;
                let base_ref = &base_reader;
                let exec_ref = &exec_fn;
                let barrier_ref = &barrier;
                let cursor_ref = &cursor;

                let run_worker = |worker_id: usize| {
                    let guard = BarrierCancelGuard::new(barrier_ref);
                    let mut empty_rs = Vec::new();
                    for wave_idx in 0..num_waves {
                        let wave = &wave_txs
                            [wave_offsets[wave_idx] as usize..wave_offsets[wave_idx + 1] as usize];
                        let wlen = wave.len();
                        if wlen == 0 {
                            continue;
                        }
                        if wlen < 32 {
                            if worker_id == 0 {
                                for &pos_u32 in wave {
                                    let pos = pos_u32 as usize;
                                    let mut ctx = TxContext {
                                        tx_idx: pos_u32,
                                        incarnation: 0,
                                        deferred_fees,
                                        record_reads: false,
                                        mv,
                                        base_reader: base_ref,
                                        read_set: &mut empty_rs,
                                    };
                                    exec_ref(&txs[pos], &mut ctx);
                                }
                            }
                        } else {
                            let chunk = if wlen >= worker_count * 8 { 4 } else { 1 };
                            loop {
                                let start = cursor_ref.fetch_add(chunk, Ordering::Relaxed);
                                if start >= wlen {
                                    break;
                                }
                                let end = (start + chunk).min(wlen);
                                for &pos_u32 in &wave[start..end] {
                                    let pos = pos_u32 as usize;
                                    let mut ctx = TxContext {
                                        tx_idx: pos_u32,
                                        incarnation: 0,
                                        deferred_fees,
                                        record_reads: false,
                                        mv,
                                        base_reader: base_ref,
                                        read_set: &mut empty_rs,
                                    };
                                    exec_ref(&txs[pos], &mut ctx);
                                }
                            }
                        }
                        let next_wlen = if wave_idx + 1 < num_waves {
                            (wave_offsets[wave_idx + 2] - wave_offsets[wave_idx + 1]) as usize
                        } else {
                            0
                        };
                        let need_barrier =
                            wave_idx + 1 < num_waves && (wlen >= 32 || next_wlen >= 32);
                        if need_barrier
                            && !barrier_ref.wait(|| cursor_ref.store(0, Ordering::Relaxed))
                        {
                            break;
                        }
                    }
                    guard.disarm();
                };

                if let Some(pool) = pool {
                    pool.execute_n(worker_count, |worker_id, _| run_worker(worker_id));
                } else {
                    std::thread::scope(|s| {
                        for worker_id in 1..worker_count {
                            s.spawn(move || run_worker(worker_id));
                        }
                        run_worker(0);
                    });
                }
            }

            self.mv.finalize_writes(&base_reader, out_writes);
            return BlockExecReport {
                final_writes: Vec::new(),
                aborts: 0,
                re_executions: 0,
                validation_checks: 0,
                delta_folds: self.mv.delta_fold_count(),
                rogue_materializations: self.mv.rogue_materialization_count(),
                lane_stats,
                used_static_dag: true,
            };
        }

        // Day-0 Block-STM with hot-domain lane pinning in a single persistent thread scope.
        let aborts = AtomicU64::new(0);
        let re_executions = AtomicU64::new(0);
        let validation_checks = AtomicU64::new(0);

        {
            let mv = &self.mv;
            let read_sets = &self.read_sets;
            let tx_incarnations = &self.tx_incarnations;
            let tx_status = &self.tx_status;
            let base_ref = &base_reader;
            let exec_ref = &exec_fn;
            let parallel_txs = &self.parallel_txs;
            let pinned_lanes = &self.pinned_lanes;
            let reexec_queue = &mut self.reexec_queue;

            let mut active_lane_ids = [0usize; MAX_PINNED_LANES];
            let mut active_lane_count = 0usize;
            for (i, l) in pinned_lanes.iter().enumerate() {
                if !l.is_empty() && active_lane_count < MAX_PINNED_LANES {
                    active_lane_ids[active_lane_count] = i;
                    active_lane_count += 1;
                }
            }

            let num_workers = threads.min(n);
            let pinned_workers = active_lane_count.min(num_workers);
            let active_lane_ids_ref = &active_lane_ids[..active_lane_count];

            let barrier = SpinBarrier::new(num_workers);
            let lane_cursor = AtomicUsize::new(0);
            let par_cursor = AtomicUsize::new(0);
            let val_cursor = AtomicUsize::new(0);
            let validate_from_atomic = AtomicUsize::new(0);
            let done = AtomicBool::new(false);

            let barrier_ref = &barrier;
            let lane_cursor_ref = &lane_cursor;
            let par_cursor_ref = &par_cursor;
            let val_cursor_ref = &val_cursor;
            let validate_from_ref = &validate_from_atomic;
            let done_ref = &done;
            let aborts_ref = &aborts;
            let reexecs_ref = &re_executions;
            let val_checks_ref = &validation_checks;

            let par_chunk = if parallel_txs.len() >= num_workers * 8 {
                4
            } else {
                1
            };

            let run_phase1 = |worker_id: usize| {
                if worker_id < pinned_workers {
                    loop {
                        let l_idx = lane_cursor_ref.fetch_add(1, Ordering::Relaxed);
                        if l_idx >= active_lane_ids_ref.len() {
                            break;
                        }
                        let lane = &pinned_lanes[active_lane_ids_ref[l_idx]];
                        for &pos_u32 in lane {
                            let pos = pos_u32 as usize;
                            // SAFETY: Each tx index belongs to at most one lane/pool in Phase 1.
                            let rs = unsafe { read_sets[pos].get_mut_unchecked() };
                            rs.clear();
                            let mut ctx = TxContext {
                                tx_idx: pos_u32,
                                incarnation: 0,
                                deferred_fees,
                                record_reads: true,
                                mv,
                                base_reader: base_ref,
                                read_set: rs,
                            };
                            exec_ref(&txs[pos], &mut ctx);
                        }
                    }
                }

                loop {
                    let start = par_cursor_ref.fetch_add(par_chunk, Ordering::Relaxed);
                    if start >= parallel_txs.len() {
                        break;
                    }
                    let end = (start + par_chunk).min(parallel_txs.len());
                    for &pos_u32 in &parallel_txs[start..end] {
                        let pos = pos_u32 as usize;
                        // SAFETY: Each tx index in parallel_txs is unique and disjoint from pinned lanes.
                        let rs = unsafe { read_sets[pos].get_mut_unchecked() };
                        rs.clear();
                        let mut ctx = TxContext {
                            tx_idx: pos_u32,
                            incarnation: 0,
                            deferred_fees,
                            record_reads: true,
                            mv,
                            base_reader: base_ref,
                            read_set: rs,
                        };
                        exec_ref(&txs[pos], &mut ctx);
                    }
                }
            };

            let run_validate = || {
                let cur_val_from = validate_from_ref.load(Ordering::Relaxed);
                let remaining = n.saturating_sub(cur_val_from);
                let val_chunk = if remaining >= num_workers * 16 { 8 } else { 1 };
                let mut local_checks = 0u64;
                loop {
                    let start = val_cursor_ref.fetch_add(val_chunk, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + val_chunk).min(n);
                    for pos in start..end {
                        // SAFETY: All writes to read_sets finished before the barrier; read-only here.
                        let rs = unsafe { read_sets[pos].get_ref_unchecked() };
                        local_checks += 1;
                        let ok = mv.validate_read_set(pos as u32, rs);
                        tx_status[pos].store(
                            if ok {
                                STATUS_VALID
                            } else {
                                STATUS_NEEDS_REEXEC
                            },
                            Ordering::Release,
                        );
                    }
                }
                if local_checks > 0 {
                    val_checks_ref.fetch_add(local_checks, Ordering::Relaxed);
                }
            };

            struct Worker0Queue(*mut Vec<u32>);
            // SAFETY: Accessed exclusively by worker_id == 0 between barriers.
            unsafe impl Sync for Worker0Queue {}
            impl Worker0Queue {
                #[inline]
                fn ptr(&self) -> *mut Vec<u32> {
                    self.0
                }
            }
            let reexec_ptr = Worker0Queue(core::ptr::from_mut(reexec_queue));

            let run_stm_worker = |worker_id: usize| {
                if worker_id != 0 {
                    let guard = BarrierCancelGuard::new(barrier_ref);
                    run_phase1(worker_id);
                    if !barrier_ref.wait(|| val_cursor_ref.store(0, Ordering::Relaxed)) {
                        guard.disarm();
                        return;
                    }
                    loop {
                        run_validate();
                        if !barrier_ref.wait(|| {}) {
                            break;
                        }
                        if !barrier_ref.wait(|| {}) {
                            break;
                        }
                        if done_ref.load(Ordering::Acquire) {
                            break;
                        }
                    }
                    guard.disarm();
                    return;
                }

                // Main thread runs as worker 0 and coordinates re-execution between barriers.
                let guard = BarrierCancelGuard::new(barrier_ref);
                run_phase1(0);
                if barrier_ref.wait(|| val_cursor_ref.store(0, Ordering::Relaxed)) {
                    // SAFETY: Only worker_id == 0 ever accesses `reexec_ptr`.
                    let rq = unsafe { &mut *reexec_ptr.ptr() };
                    let mut round = 0usize;
                    loop {
                        run_validate();
                        if !barrier_ref.wait(|| {}) {
                            break;
                        }

                        let cur_val_from = validate_from_ref.load(Ordering::Relaxed);
                        rq.clear();
                        for pos in cur_val_from..n {
                            if tx_status[pos].load(Ordering::Acquire) == STATUS_NEEDS_REEXEC {
                                rq.push(pos as u32);
                            }
                        }

                        if rq.is_empty() {
                            done_ref.store(true, Ordering::Release);
                        } else {
                            let first_failed = rq[0] as usize;
                            let high_contention = rq.len() > n / 8 || round >= 2;

                            if high_contention {
                                let mut sweep_aborts = 0u64;
                                let mut sweep_checks = 0u64;
                                let mut empty_rs = Vec::new();
                                for pos in first_failed..n {
                                    let must_reexec = if pos == first_failed
                                        || tx_status[pos].load(Ordering::Acquire)
                                            == STATUS_NEEDS_REEXEC
                                    {
                                        true
                                    } else {
                                        // SAFETY: Worker 0 has exclusive access between Barrier 2 and Barrier 3.
                                        let rs = unsafe { read_sets[pos].get_ref_unchecked() };
                                        sweep_checks += 1;
                                        !mv.validate_read_set(pos as u32, rs)
                                    };
                                    if must_reexec {
                                        let pos_u32 = pos as u32;
                                        let next_inc =
                                            tx_incarnations[pos].fetch_add(1, Ordering::AcqRel) + 1;
                                        mv.begin_incarnation(pos_u32, next_inc);
                                        sweep_aborts += 1;
                                        let mut ctx = TxContext {
                                            tx_idx: pos_u32,
                                            incarnation: next_inc,
                                            deferred_fees,
                                            record_reads: false,
                                            mv,
                                            base_reader: base_ref,
                                            read_set: &mut empty_rs,
                                        };
                                        exec_ref(&txs[pos], &mut ctx);
                                    }
                                }
                                aborts_ref.fetch_add(sweep_aborts, Ordering::Relaxed);
                                reexecs_ref.fetch_add(sweep_aborts, Ordering::Relaxed);
                                if sweep_checks > 0 {
                                    val_checks_ref.fetch_add(sweep_checks, Ordering::Relaxed);
                                }
                                done_ref.store(true, Ordering::Release);
                            } else {
                                let count = rq.len() as u64;
                                aborts_ref.fetch_add(count, Ordering::Relaxed);
                                reexecs_ref.fetch_add(count, Ordering::Relaxed);
                                for &pos_u32 in rq.iter() {
                                    let pos = pos_u32 as usize;
                                    let next_inc =
                                        tx_incarnations[pos].fetch_add(1, Ordering::AcqRel) + 1;
                                    mv.begin_incarnation(pos_u32, next_inc);
                                }
                                for &pos_u32 in rq.iter() {
                                    let pos = pos_u32 as usize;
                                    let inc = tx_incarnations[pos].load(Ordering::Acquire);
                                    // SAFETY: Worker 0 has exclusive access between Barrier 2 and Barrier 3.
                                    let rs = unsafe { read_sets[pos].get_mut_unchecked() };
                                    rs.clear();
                                    let mut ctx = TxContext {
                                        tx_idx: pos_u32,
                                        incarnation: inc,
                                        deferred_fees,
                                        record_reads: true,
                                        mv,
                                        base_reader: base_ref,
                                        read_set: rs,
                                    };
                                    exec_ref(&txs[pos], &mut ctx);
                                }
                                let next_val_from = first_failed + 1;
                                if next_val_from >= n {
                                    done_ref.store(true, Ordering::Release);
                                } else {
                                    validate_from_ref.store(next_val_from, Ordering::Relaxed);
                                    val_cursor_ref.store(next_val_from, Ordering::Relaxed);
                                }
                            }
                        }

                        if !barrier_ref.wait(|| {}) {
                            break;
                        }
                        if done_ref.load(Ordering::Acquire) {
                            break;
                        }
                        round += 1;
                    }
                }
                guard.disarm();
            };

            if let Some(pool) = pool {
                pool.execute_n(num_workers, |worker_id, _| run_stm_worker(worker_id));
            } else {
                std::thread::scope(|s| {
                    for worker_id in 1..num_workers {
                        s.spawn(move || run_stm_worker(worker_id));
                    }
                    run_stm_worker(0);
                });
            }
        }

        self.mv.finalize_writes(&base_reader, out_writes);

        BlockExecReport {
            final_writes: Vec::new(),
            aborts: aborts.load(Ordering::Relaxed),
            re_executions: re_executions.load(Ordering::Relaxed),
            validation_checks: validation_checks.load(Ordering::Relaxed),
            delta_folds: self.mv.delta_fold_count(),
            rogue_materializations: self.mv.rogue_materialization_count(),
            lane_stats,
            used_static_dag: false,
        }
    }

    /// Deterministic hash of a finalized write set for quick bit-exact comparisons.
    pub fn hash_write_set(writes: &[(StateKey, U256)]) -> u64 {
        let mut h = 0x517c_c1b7_2722_0a95u64 ^ (writes.len() as u64);
        for (k, v) in writes {
            let kh = key_hash(k);
            let b = &v.0;
            let w0 = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            let w1 = u64::from_be_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
            let w2 = u64::from_be_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
            let w3 = u64::from_be_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
            h = mix64(h ^ kh ^ mix64(w0 ^ w1) ^ mix64(w2 ^ w3));
        }
        h
    }
}
