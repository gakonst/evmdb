//! Unified StateCommitter, TIP-3a 1-Block Delayed Root Pipeline, and LeafHashCache.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use tempodb_primitives::{
    BlockNum, CommitmentMode, Epoch, Error, H256, Result, StaticVec, WorkerPool, blake3_hash_leaf,
    fast_hash64,
};

use crate::blake3_tree::{DEFAULT_BUCKET_BITS, FlatBinaryBlake3Committer};
use crate::trie::{LeafVal, NoopReveal, ParallelR3, RevealProvider};

const LEAF_CACHE_MAX_PROBE: usize = 8;

/// Statistics for `LeafHashCache`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LeafHashCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub invalidations: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct CacheSlot {
    key: H256,
    hash: H256,
    occupied: bool,
}

/// Fixed-capacity preallocated open-addressed cache of `(H256 -> H256)` leaf hashes
/// for churn-hot tries. Uses bounded linear probing with zero hot-path allocations.
#[derive(Debug)]
pub struct LeafHashCache {
    slots: Box<[CacheSlot]>,
    mask: usize,
    len: usize,
    stats: LeafHashCacheStats,
}

impl LeafHashCache {
    pub fn with_capacity_pow2(cap: usize) -> Self {
        assert!(
            cap > 0 && cap.is_power_of_two(),
            "LeafHashCache requires non-zero power-of-two capacity"
        );
        Self {
            slots: vec![CacheSlot::default(); cap].into_boxed_slice(),
            mask: cap - 1,
            len: 0,
            stats: LeafHashCacheStats::default(),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn stats(&self) -> LeafHashCacheStats {
        self.stats
    }

    pub fn clear(&mut self) {
        self.slots.fill(CacheSlot::default());
        self.len = 0;
    }

    #[inline]
    fn home(&self, key: &H256) -> usize {
        (fast_hash64(0x9E37_79B9_7F4A_7C15, &key.0) as usize) & self.mask
    }

    #[inline]
    pub fn peek(&self, key: &H256) -> Option<H256> {
        let base = self.home(key);
        let probe_limit = LEAF_CACHE_MAX_PROBE.min(self.slots.len());
        for d in 0..probe_limit {
            let slot = &self.slots[(base + d) & self.mask];
            if slot.occupied && slot.key == *key {
                return Some(slot.hash);
            }
        }
        None
    }

    #[inline]
    pub fn get(&mut self, key: &H256) -> Option<H256> {
        if let Some(h) = self.peek(key) {
            self.stats.hits += 1;
            Some(h)
        } else {
            self.stats.misses += 1;
            None
        }
    }

    #[inline]
    pub fn put(&mut self, key: H256, hash: H256) {
        let base = self.home(&key);
        let probe_limit = LEAF_CACHE_MAX_PROBE.min(self.slots.len());
        let mut first_empty: Option<usize> = None;

        for d in 0..probe_limit {
            let idx = (base + d) & self.mask;
            let slot = &mut self.slots[idx];
            if slot.occupied {
                if slot.key == key {
                    slot.hash = hash;
                    self.stats.inserts += 1;
                    return;
                }
            } else if first_empty.is_none() {
                first_empty = Some(idx);
            }
        }

        if let Some(idx) = first_empty {
            self.slots[idx] = CacheSlot {
                key,
                hash,
                occupied: true,
            };
            self.len += 1;
            self.stats.inserts += 1;
        } else {
            // Bounded O(1) eviction at the home slot.
            self.slots[base] = CacheSlot {
                key,
                hash,
                occupied: true,
            };
            self.stats.evictions += 1;
            self.stats.inserts += 1;
        }
    }

    #[inline]
    pub fn invalidate(&mut self, key: &H256) -> bool {
        let base = self.home(key);
        let probe_limit = LEAF_CACHE_MAX_PROBE.min(self.slots.len());
        for d in 0..probe_limit {
            let idx = (base + d) & self.mask;
            let slot = &mut self.slots[idx];
            if slot.occupied && slot.key == *key {
                slot.occupied = false;
                self.len -= 1;
                self.stats.invalidations += 1;
                return true;
            }
        }
        false
    }

    /// Returns cached leaf hash if present, otherwise computes `blake3_hash_leaf(key, val)`,
    /// stores it in the cache, and returns it.
    #[inline]
    pub fn get_or_compute(&mut self, key: &H256, val: &LeafVal) -> H256 {
        if let Some(h) = self.get(key) {
            return h;
        }
        let h = blake3_hash_leaf(key, val.as_slice());
        self.put(*key, h);
        h
    }
}

/// Unified state commitment backend supporting Ethereum MPT (Keccak-256)
/// and TIP-3b Flat-Bucketed Binary BLAKE3.
#[derive(Debug)]
pub enum UnifiedCommitter {
    EthMpt(ParallelR3),
    BinaryBlake3(FlatBinaryBlake3Committer),
}

impl UnifiedCommitter {
    pub fn new_eth_mpt(nodes_per_shard: usize) -> Self {
        Self::EthMpt(ParallelR3::new(nodes_per_shard))
    }

    pub fn new_binary_blake3(bucket_bits: u32, max_entries_per_shard: usize) -> Self {
        Self::BinaryBlake3(FlatBinaryBlake3Committer::new(
            bucket_bits,
            max_entries_per_shard,
        ))
    }

    pub fn from_mode(mode: CommitmentMode, capacity_per_shard: usize) -> Self {
        match mode {
            CommitmentMode::EthMptKeccak => Self::new_eth_mpt(capacity_per_shard),
            CommitmentMode::FlatBinaryBlake3 => {
                Self::new_binary_blake3(DEFAULT_BUCKET_BITS, capacity_per_shard)
            }
        }
    }

    #[inline]
    pub fn mode(&self) -> CommitmentMode {
        match self {
            Self::EthMpt(_) => CommitmentMode::EthMptKeccak,
            Self::BinaryBlake3(_) => CommitmentMode::FlatBinaryBlake3,
        }
    }

    pub fn upsert<P: RevealProvider>(
        &mut self,
        key: &H256,
        val: LeafVal,
        epoch: Epoch,
        reveal: &mut P,
    ) -> Result<()> {
        match self {
            Self::EthMpt(r3) => r3.upsert(key, val, epoch, reveal),
            Self::BinaryBlake3(b3) => b3.upsert(key, val),
        }
    }

    pub fn upsert_with_cache<P: RevealProvider>(
        &mut self,
        key: &H256,
        val: LeafVal,
        epoch: Epoch,
        reveal: &mut P,
        cache: &mut LeafHashCache,
    ) -> Result<()> {
        match self {
            Self::EthMpt(r3) => r3.upsert(key, val, epoch, reveal),
            Self::BinaryBlake3(b3) => {
                if val.is_empty() {
                    let _ = cache.invalidate(key);
                    b3.upsert_with_hash(key, LeafVal::EMPTY, H256::ZERO)
                } else {
                    let lh = blake3_hash_leaf(key, val.as_slice());
                    cache.put(*key, lh);
                    b3.upsert_with_hash(key, val, lh)
                }
            }
        }
    }

    /// Upsert pre-sharded batches (partitioned by top nibble `key.0[0] >> 4`) across all 16 shards in parallel.
    pub fn upsert_sharded_parallel(
        &mut self,
        shard_batches: &[Vec<(H256, LeafVal)>; 16],
        epoch: u64,
    ) -> Result<()> {
        match self {
            Self::EthMpt(r3) => r3.upsert_sharded_parallel(shard_batches, epoch),
            Self::BinaryBlake3(b3) => b3.upsert_sharded_parallel(shard_batches),
        }
    }

    pub fn upsert_sharded_with_pool(
        &mut self,
        shard_batches: &[Vec<(H256, LeafVal)>; 16],
        epoch: u64,
        pool: &WorkerPool,
    ) -> Result<()> {
        match self {
            Self::EthMpt(r3) => r3.upsert_sharded_with_pool(shard_batches, epoch, pool),
            Self::BinaryBlake3(b3) => b3.upsert_sharded_with_pool(shard_batches, pool),
        }
    }

    pub fn compute_root(&mut self, threads: usize) -> Result<H256> {
        match self {
            Self::EthMpt(r3) => r3.compute_root(threads),
            Self::BinaryBlake3(b3) => b3.compute_root(threads),
        }
    }

    pub fn compute_root_with_pool(&mut self, pool: &WorkerPool) -> Result<H256> {
        match self {
            Self::EthMpt(r3) => r3.compute_root_with_pool(pool),
            Self::BinaryBlake3(b3) => b3.compute_root_with_pool(pool),
        }
    }

    pub fn clear(&mut self) {
        match self {
            Self::EthMpt(r3) => r3.clear(),
            Self::BinaryBlake3(b3) => b3.clear(),
        }
    }

    pub fn evict_all(&mut self, min_reader_epoch: Epoch) -> u64 {
        match self {
            Self::EthMpt(r3) => r3.evict_all(min_reader_epoch),
            Self::BinaryBlake3(_) => 0,
        }
    }

    pub fn check_invariants(&self) {
        match self {
            Self::EthMpt(r3) => r3.check_invariants(),
            Self::BinaryBlake3(b3) => b3.check_invariants(),
        }
    }
}

/// Output of a single synchronous step in `DeferredRootPipeline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockRootStep {
    pub block_num: BlockNum,
    /// State root embedded in `header[block_num]` (= `post_state_root(block_num - 1)` under TIP-3a).
    pub header_state_root: H256,
    /// Post-execution state root after applying `block_num`'s writes.
    pub post_state_root: H256,
}

struct BgState {
    pending_batch: StaticVec<(H256, LeafVal)>,
    pending_block: BlockNum,
    pending_threads: usize,
    has_job: bool,
    shutdown: bool,
    last_result: Option<Result<H256>>,
}

struct BgWorker {
    shared: Arc<(Mutex<BgState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl core::fmt::Debug for BgWorker {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BgWorker")
            .field("active", &self.handle.is_some())
            .finish()
    }
}

impl BgWorker {
    fn spawn(mut committer: UnifiedCommitter, max_batch_len: usize) -> Self {
        assert!(max_batch_len > 0, "max_batch_len must be > 0");
        let shared = Arc::new((
            Mutex::new(BgState {
                pending_batch: StaticVec::with_capacity(max_batch_len, "deferred_root_batch_a"),
                pending_block: 0,
                pending_threads: 1,
                has_job: false,
                shutdown: false,
                last_result: None,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            let mut work_batch: StaticVec<(H256, LeafVal)> =
                StaticVec::with_capacity(max_batch_len, "deferred_root_batch_b");
            let mut noop = NoopReveal;
            let (lock, cvar) = &*worker_shared;

            loop {
                let (block_num, threads) = {
                    let mut st = match lock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    while !st.has_job && !st.shutdown {
                        st = match cvar.wait(st) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                    }
                    if st.shutdown && !st.has_job {
                        break;
                    }
                    work_batch.clear();
                    core::mem::swap(&mut st.pending_batch, &mut work_batch);
                    (st.pending_block, st.pending_threads)
                };

                let res = (|| -> Result<H256> {
                    for &(k, v) in work_batch.as_slice() {
                        committer.upsert(&k, v, block_num, &mut noop)?;
                    }
                    committer.compute_root(threads)
                })();

                let mut st = match lock.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                st.last_result = Some(res);
                st.has_job = false;
                cvar.notify_all();
            }
        });

        Self {
            shared,
            handle: Some(handle),
        }
    }

    fn wait_idle(&self) -> Result<Option<H256>> {
        let (lock, cvar) = &*self.shared;
        let mut st = lock
            .lock()
            .map_err(|_| Error::Corrupt("deferred root pipeline mutex poisoned"))?;
        while st.has_job {
            st = cvar
                .wait(st)
                .map_err(|_| Error::Corrupt("deferred root pipeline condvar poisoned"))?;
        }
        match st.last_result.take() {
            Some(Ok(r)) => Ok(Some(r)),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }

    fn enqueue(
        &self,
        block_num: BlockNum,
        batch: &[(H256, LeafVal)],
        threads: usize,
    ) -> Result<()> {
        let (lock, cvar) = &*self.shared;
        let mut st = lock
            .lock()
            .map_err(|_| Error::Corrupt("deferred root pipeline mutex poisoned"))?;
        debug_assert!(!st.has_job, "wait_idle must be called before enqueue");
        st.pending_batch.clear();
        for &item in batch {
            st.pending_batch.push(item)?;
        }
        st.pending_block = block_num;
        st.pending_threads = threads;
        st.has_job = true;
        cvar.notify_one();
        Ok(())
    }
}

impl Drop for BgWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut st = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            st.shutdown = true;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Debug)]
enum PipelineInner {
    Sync(UnifiedCommitter),
    Async(BgWorker),
}

/// TIP-3a 1-Block Delayed State Root Pipeline.
///
/// Enforces `header[N].state_root == post_state_root(N - 1)` across both
/// deterministic synchronous stepping (for DST) and background-thread overlap.
#[derive(Debug)]
pub struct DeferredRootPipeline {
    inner: PipelineInner,
    last_block: BlockNum,
    last_post_root: H256,
    /// Fault-injection canary: when `true`, emits `post_state_root(N)` (0-block lag)
    /// instead of `post_state_root(N - 1)`.
    pub wrong_delay_lag: bool,
}

impl DeferredRootPipeline {
    /// Creates a deterministic synchronous pipeline (zero background threads, ideal for DST).
    pub fn new(genesis_root: H256, committer: UnifiedCommitter) -> Self {
        Self {
            inner: PipelineInner::Sync(committer),
            last_block: 0,
            last_post_root: genesis_root,
            wrong_delay_lag: false,
        }
    }

    /// Creates a pipeline with a persistent background worker thread for overlapping
    /// block `N - 1` root computation with block `N` execution.
    pub fn new_background(
        genesis_root: H256,
        committer: UnifiedCommitter,
        max_batch_len: usize,
    ) -> Self {
        Self {
            inner: PipelineInner::Async(BgWorker::spawn(committer, max_batch_len)),
            last_block: 0,
            last_post_root: genesis_root,
            wrong_delay_lag: false,
        }
    }

    #[inline]
    pub fn last_block(&self) -> BlockNum {
        self.last_block
    }

    /// Latest finalized post-state root (in async mode, call `flush_async` first to
    /// ensure the most recently submitted block has finished).
    #[inline]
    pub fn last_post_root(&self) -> H256 {
        self.last_post_root
    }

    /// Deterministic synchronous step for block `block_num`.
    pub fn step_sync(
        &mut self,
        block_num: BlockNum,
        batch: &[(H256, LeafVal)],
        threads: usize,
    ) -> Result<BlockRootStep> {
        let mut noop = NoopReveal;
        self.step_sync_with_reveal(block_num, batch, threads, &mut noop)
    }

    /// Deterministic synchronous step with a custom `RevealProvider` for blinded EthMpt tries.
    pub fn step_sync_with_reveal<P: RevealProvider>(
        &mut self,
        block_num: BlockNum,
        batch: &[(H256, LeafVal)],
        threads: usize,
        reveal: &mut P,
    ) -> Result<BlockRootStep> {
        if block_num != self.last_block + 1 {
            return Err(Error::InvalidInput(
                "DeferredRootPipeline requires strictly sequential block numbers",
            ));
        }
        let prev_post_root = self.last_post_root;
        let post_root = match &mut self.inner {
            PipelineInner::Sync(committer) => {
                for &(k, v) in batch {
                    committer.upsert(&k, v, block_num, reveal)?;
                }
                committer.compute_root(threads)?
            }
            PipelineInner::Async(worker) => {
                if let Some(r) = worker.wait_idle()? {
                    self.last_post_root = r;
                }
                let prev = self.last_post_root;
                worker.enqueue(block_num, batch, threads)?;
                let post = worker.wait_idle()?.unwrap_or(prev);
                self.last_block = block_num;
                self.last_post_root = post;
                let header_state_root = if self.wrong_delay_lag { post } else { prev };
                return Ok(BlockRootStep {
                    block_num,
                    header_state_root,
                    post_state_root: post,
                });
            }
        };

        self.last_block = block_num;
        self.last_post_root = post_root;
        let header_state_root = if self.wrong_delay_lag {
            post_root
        } else {
            prev_post_root
        };
        Ok(BlockRootStep {
            block_num,
            header_state_root,
            post_state_root: post_root,
        })
    }

    /// Submits block `block_num` to the background worker and immediately returns
    /// `header[block_num].state_root` (`= post_state_root(block_num - 1)`) while
    /// block `block_num`'s root is computed concurrently.
    pub fn submit_async(
        &mut self,
        block_num: BlockNum,
        batch: &[(H256, LeafVal)],
        threads: usize,
    ) -> Result<H256> {
        if block_num != self.last_block + 1 {
            return Err(Error::InvalidInput(
                "DeferredRootPipeline requires strictly sequential block numbers",
            ));
        }
        match &mut self.inner {
            PipelineInner::Async(worker) => {
                if let Some(prev_done) = worker.wait_idle()? {
                    self.last_post_root = prev_done;
                }
                let header_root = self.last_post_root;
                worker.enqueue(block_num, batch, threads)?;
                self.last_block = block_num;
                if self.wrong_delay_lag {
                    let post = worker.wait_idle()?.unwrap_or(header_root);
                    self.last_post_root = post;
                    Ok(post)
                } else {
                    Ok(header_root)
                }
            }
            PipelineInner::Sync(_) => {
                let step = self.step_sync(block_num, batch, threads)?;
                Ok(step.header_state_root)
            }
        }
    }

    /// Waits for any in-flight background root computation to complete and returns
    /// `post_state_root(last_block)`.
    pub fn flush_async(&mut self) -> Result<H256> {
        if let PipelineInner::Async(worker) = &self.inner
            && let Some(r) = worker.wait_idle()?
        {
            self.last_post_root = r;
        }
        Ok(self.last_post_root)
    }

    /// Direct reference to the underlying committer when running in synchronous mode.
    pub fn committer_sync(&self) -> Option<&UnifiedCommitter> {
        match &self.inner {
            PipelineInner::Sync(c) => Some(c),
            PipelineInner::Async(_) => None,
        }
    }

    /// Mutable reference to the underlying committer when running in synchronous mode.
    pub fn committer_sync_mut(&mut self) -> Option<&mut UnifiedCommitter> {
        match &mut self.inner {
            PipelineInner::Sync(c) => Some(c),
            PipelineInner::Async(_) => None,
        }
    }
}
