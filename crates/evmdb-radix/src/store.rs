//! 256-Partition Shared-Nothing Radix Store (`EvmdbRadixStore`) and zero-alloc `EvmdbStateView`.

use crate::bytecode::BytecodeStore;
use crate::io_pool::{
    PageReadReq, PartitionFdSlot, WORKER_RING_DEPTH, evict_thread_ring, next_store_id,
    read_pages_on_current_thread,
};
use crate::overlay::{ForkDiff, ForkId, ForkOverlay};
use crate::page::{
    PageKind, PageRevealHint, extract_reveal_hint, reveal_storage_leaves_for_r3,
    search_account_page_verified, search_storage_page_verified, verify_page,
};
use crate::partition::{
    BuiltPartitionImage, PartitionState, load_partition_state, merge_accounts_drop_tombstones,
    merge_storage_drop_tombstones, partition_file_path, scan_partition_l2, write_partition_image,
};
use crate::record::{
    AccountWithRoot, DiskAccountRecord, DiskStorageRecord, PARTITIONS, StateKey, account_partition,
    hash_address, hash_slot, storage_partition,
};
use crate::superblock::{Superblock, SuperblockFile};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};
use tempodb_primitives::{
    Address, BlockNum, Error, H256, PAGE_SIZE, Result, StaticVec, U256, WorkerPool,
};
use tempodb_r3::{LeafVal, RevealProvider};

/// Configuration for `EvmdbRadixStore`.
#[derive(Debug, Clone)]
pub struct RadixConfig {
    /// Directory storing `superblock.rdx`, `bytecodes.slab`, and `part_XXX_gYYYYYYYY.rdx`.
    pub dir: PathBuf,
    /// Number of persistent worker threads for parallel bulk ingest, reopen, and batched reads.
    pub num_workers: usize,
    /// Prefer Linux `io_uring` with 256 fixed files & fixed 4 KiB buffers (falls back to `pread`).
    pub prefer_uring: bool,
    /// Per-worker `io_uring` submission queue / fixed buffer depth.
    pub ring_depth: usize,
    /// Optional bounded 4 KiB page cache entries per partition (0 = strictly cold O_DIRECT reads).
    pub page_cache_pages_per_partition: usize,
}

impl RadixConfig {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            dir: dir.into(),
            num_workers: avail.clamp(1, 16),
            prefer_uring: true,
            ring_depth: WORKER_RING_DEPTH,
            page_cache_pages_per_partition: 0,
        }
    }
}

/// Statistics returned by `prefetch_batch`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefetchStats {
    pub requested: usize,
    pub ram_hits: usize,
    pub bloom_skips: usize,
    pub nvme_pages_read: usize,
}

/// Summary returned by `flush_partition` / `compact_partition`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompactionReport {
    pub part_id: u8,
    pub new_generation: u64,
    pub l0_writes_coalesced: u64,
    pub l0_unique_keys: usize,
    pub coalescing_ratio: f64,
    pub live_accounts: u64,
    pub live_storage_slots: u64,
    pub bytes_written: u64,
}

/// Summary returned by `bulk_ingest_accounts_and_storage`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BulkIngestReport {
    pub accounts_ingested: u64,
    pub storage_slots_ingested: u64,
    pub acct_pages_written: u64,
    pub stor_pages_written: u64,
    pub total_bytes_written: u64,
    pub superblock_seq: u64,
}

/// Exact RAM accounting of the store's in-memory structures.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RamFootprint {
    pub bloom_bytes: usize,
    pub fence_bytes: usize,
    pub l0_bytes: usize,
    pub page_cache_bytes: usize,
    pub bytecode_index_bytes: usize,
    pub total_accounts: u64,
    pub total_storage_slots: u64,
}

impl RamFootprint {
    /// Total persistent L2 index RAM (10-bit blocked Blooms + 2-level sparse fence directories).
    #[inline]
    pub fn total_index_bytes(&self) -> usize {
        self.bloom_bytes + self.fence_bytes
    }

    #[inline]
    pub fn total_keys(&self) -> u64 {
        self.total_accounts + self.total_storage_slots
    }

    /// Persistent L2 index RAM in bytes per live key (target: ~1.8-2.0 B/key vs 20 B/key!).
    #[inline]
    pub fn index_bytes_per_key(&self) -> f64 {
        let keys = self.total_keys();
        if keys == 0 {
            0.0
        } else {
            (self.total_index_bytes() as f64) / (keys as f64)
        }
    }
}

/// Snapshot of runtime read/IO counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreStatsSnapshot {
    pub fork_hits: u64,
    pub l0_hits: u64,
    pub cache_hits: u64,
    pub bloom_skips: u64,
    pub nvme_pages_read: u64,
    pub nvme_batches: u64,
}

#[derive(Debug, Default)]
struct StoreStatsAtomic {
    fork_hits: AtomicU64,
    l0_hits: AtomicU64,
    cache_hits: AtomicU64,
    bloom_skips: AtomicU64,
    nvme_pages_read: AtomicU64,
    nvme_batches: AtomicU64,
}

impl StoreStatsAtomic {
    fn snapshot(&self) -> StoreStatsSnapshot {
        StoreStatsSnapshot {
            fork_hits: self.fork_hits.load(Ordering::Relaxed),
            l0_hits: self.l0_hits.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            bloom_skips: self.bloom_skips.load(Ordering::Relaxed),
            nvme_pages_read: self.nvme_pages_read.load(Ordering::Relaxed),
            nvme_batches: self.nvme_batches.load(Ordering::Relaxed),
        }
    }
}

type AccountHintPair = (Option<AccountWithRoot>, Option<PageRevealHint>);
type StorageHintPair = (Option<U256>, Option<PageRevealHint>);
type PartitionedStorageWorkerOut = (Vec<(u32, U256)>, Vec<(H256, PageRevealHint)>);
type FlushedPartitionItem = (u64, u64, u64, BuiltPartitionImage);

/// Direct zero-alloc state view API exposed by `EvmdbRadixStore`.
pub trait EvmdbStateView {
    fn get_account_hashed(&self, hashed_addr: &H256) -> Result<Option<AccountWithRoot>>;
    fn get_account(&self, addr: &Address) -> Result<Option<AccountWithRoot>>;
    fn get_storage_hashed(&self, hashed_addr: &H256, hashed_slot: &H256) -> Result<Option<U256>>;
    fn get_storage(&self, addr: &Address, slot: &H256) -> Result<Option<U256>>;
    fn get_code(&self, code_hash: &H256) -> Result<Option<Vec<u8>>>;
    fn get_batch_accounts(&self, keys: &[H256]) -> Result<Vec<Option<AccountWithRoot>>>;
    fn get_batch_storage(&self, keys: &[(H256, H256)]) -> Result<Vec<Option<U256>>>;
    fn prefetch_batch(&self, keys: &[StateKey]) -> Result<PrefetchStats>;
}

/// 256-Partition Shared-Nothing Radix State Engine (evmdb v2).
///
/// - Zero global data lock: each partition `0..256` has its own `RwLock<PartitionState>`.
/// - Native fixed-size binary records (144 B accounts, 96 B storage, zero RLP on disk).
/// - Co-located 4 KiB state + inline Merkle summary pages (1 NVMe I/O instead of 2).
/// - Bounded RAM (~1.9 B/key via 10-bit cache-line blocked Bloom + 24 B/page 2-level sparse fence).
/// - Dual-slot CRC32C superblock (Option B: `static_file_tip >= checkpoint_block`, zero state WAL).
#[derive(Debug)]
pub struct EvmdbRadixStore {
    store_id: u64,
    config: RadixConfig,
    partitions: Box<[RwLock<PartitionState>; PARTITIONS]>,
    live_gens: Box<[AtomicU64; PARTITIONS]>,
    forks: RwLock<ForkOverlay>,
    has_active_forks: AtomicBool,
    bytecodes: BytecodeStore,
    superblock_file: Mutex<SuperblockFile>,
    superblock: RwLock<Superblock>,
    workers: WorkerPool,
    stats: StoreStatsAtomic,
}

impl EvmdbRadixStore {
    /// Open an existing store or create a new one in `config.dir`.
    ///
    /// Loads all 256 partition trailers in parallel across `config.num_workers` threads
    /// and cleans up any orphaned partition files from interrupted compactions.
    pub fn open(config: RadixConfig) -> Result<Self> {
        std::fs::create_dir_all(&config.dir).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "EvmdbRadixStore::create_dir_all",
        })?;

        let (sb_file, sb) = SuperblockFile::open(&config.dir)?;
        let bytecodes = BytecodeStore::open(&config.dir)?;
        let workers = WorkerPool::new(config.num_workers.max(1));
        let cache_cap = config.page_cache_pages_per_partition;

        // Load all 256 partition trailers in parallel.
        let loaded_slots: Vec<Mutex<Option<Result<PartitionState>>>> =
            (0..PARTITIONS).map(|_| Mutex::new(None)).collect();

        workers.execute(|wid, nworkers| {
            let mut p = wid;
            while p < PARTITIONS {
                let res = load_partition_state(
                    &config.dir,
                    p as u8,
                    sb.partition_gens[p],
                    cache_cap,
                );
                if let Ok(mut guard) = loaded_slots[p].lock() {
                    *guard = Some(res);
                }
                p += nworkers;
            }
        });

        let mut parts_vec = Vec::with_capacity(PARTITIONS);
        let mut gens_vec = Vec::with_capacity(PARTITIONS);
        for (p, slot) in loaded_slots.into_iter().enumerate() {
            let res = slot
                .into_inner()
                .map_err(|_| Error::Closed)?
                .ok_or(Error::Corrupt("partition load missing"))??;
            gens_vec.push(AtomicU64::new(sb.partition_gens[p]));
            parts_vec.push(RwLock::new(res));
        }

        let partitions: Box<[RwLock<PartitionState>; PARTITIONS]> = parts_vec
            .into_boxed_slice()
            .try_into()
            .map_err(|_| Error::Corrupt("partition count mismatch"))?;
        let live_gens: Box<[AtomicU64; PARTITIONS]> = gens_vec
            .into_boxed_slice()
            .try_into()
            .map_err(|_| Error::Corrupt("live_gens count mismatch"))?;

        // Best-effort cleanup of orphan partition files not referenced by the recovered superblock.
        cleanup_orphan_partition_files(&config.dir, &sb.partition_gens);

        Ok(Self {
            store_id: next_store_id(),
            config,
            partitions,
            live_gens,
            forks: RwLock::new(ForkOverlay::new()),
            has_active_forks: AtomicBool::new(false),
            bytecodes,
            superblock_file: Mutex::new(sb_file),
            superblock: RwLock::new(sb),
            workers,
            stats: StoreStatsAtomic::default(),
        })
    }

    #[inline]
    pub fn config(&self) -> &RadixConfig {
        &self.config
    }

    /// Return a clone of the current durable superblock.
    pub fn superblock(&self) -> Superblock {
        self.superblock
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Return cumulative read / Bloom / NVMe stats.
    pub fn stats(&self) -> StoreStatsSnapshot {
        self.stats.snapshot()
    }

    /// Reset runtime read / Bloom / NVMe counters (useful between benchmark phases).
    pub fn reset_stats(&self) {
        self.stats.fork_hits.store(0, Ordering::Relaxed);
        self.stats.l0_hits.store(0, Ordering::Relaxed);
        self.stats.cache_hits.store(0, Ordering::Relaxed);
        self.stats.bloom_skips.store(0, Ordering::Relaxed);
        self.stats.nvme_pages_read.store(0, Ordering::Relaxed);
        self.stats.nvme_batches.store(0, Ordering::Relaxed);
    }

    /// Compute exact in-RAM footprint across all 256 partitions and the bytecode index.
    pub fn ram_footprint(&self) -> RamFootprint {
        let mut fp = RamFootprint {
            bytecode_index_bytes: self.bytecodes.ram_bytes(),
            ..Default::default()
        };
        for p in 0..PARTITIONS {
            if let Ok(guard) = self.partitions[p].read() {
                fp.bloom_bytes += guard.acct_bloom.ram_bytes() + guard.stor_bloom.ram_bytes();
                fp.fence_bytes += guard.acct_fences.ram_bytes() + guard.stor_fences.ram_bytes();
                fp.l0_bytes += guard.l0.ram_bytes();
                fp.page_cache_bytes += guard.page_cache.ram_bytes();
                fp.total_accounts += guard.acct_key_count;
                fp.total_storage_slots += guard.stor_key_count;
            }
        }
        fp
    }

    #[inline]
    fn get_partition_slot(&self, part_id: usize) -> Option<PartitionFdSlot> {
        self.partitions[part_id]
            .read()
            .ok()
            .and_then(|g| g.fd_slot())
    }

    // -----------------------------------------------------------------------
    // Canonical L0 writes (per-partition lock only, zero global data lock)
    // -----------------------------------------------------------------------

    /// Upsert or delete (`None`) an account in its partition's L0 coalescing memtable.
    pub fn put_account_hashed(
        &self,
        hashed_addr: H256,
        acct: Option<AccountWithRoot>,
    ) -> Result<()> {
        let p = account_partition(&hashed_addr);
        let rec = match acct {
            Some(a) => DiskAccountRecord::present(hashed_addr, a),
            None => DiskAccountRecord::tombstone(hashed_addr),
        };
        let mut guard = self.partitions[p].write().map_err(|_| Error::Closed)?;
        guard.l0.put_account(rec);
        Ok(())
    }

    pub fn put_account(&self, addr: &Address, acct: Option<AccountWithRoot>) -> Result<()> {
        self.put_account_hashed(hash_address(addr), acct)
    }

    /// Upsert or delete (`U256::ZERO`) a storage slot in partition `hashed_slot[0]`'s L0 memtable.
    pub fn put_storage_hashed(
        &self,
        hashed_addr: H256,
        hashed_slot: H256,
        value: U256,
    ) -> Result<()> {
        let p = storage_partition(&hashed_slot);
        let mut guard = self.partitions[p].write().map_err(|_| Error::Closed)?;
        guard
            .l0
            .put_storage(DiskStorageRecord::new(hashed_addr, hashed_slot, value));
        Ok(())
    }

    pub fn put_storage(&self, addr: &Address, slot: &H256, value: U256) -> Result<()> {
        self.put_storage_hashed(hash_address(addr), hash_slot(slot), value)
    }

    /// Append immutable bytecode into the content-addressed CRC32C slab.
    pub fn put_code(&self, code: &[u8]) -> Result<H256> {
        self.bytecodes.put_code(code)
    }

    // -----------------------------------------------------------------------
    // EngineTree ForkOverlay API
    // -----------------------------------------------------------------------

    pub fn active_fork(&self) -> ForkId {
        if !self.has_active_forks.load(Ordering::Acquire) {
            return ForkId::CANONICAL;
        }
        self.forks
            .read()
            .map(|f| f.active_fork())
            .unwrap_or(ForkId::CANONICAL)
    }

    pub fn apply_fork_diff(&self, parent: ForkId, diff: ForkDiff) -> Result<ForkId> {
        let mut guard = self.forks.write().map_err(|_| Error::Closed)?;
        let id = guard.apply_fork_diff(parent, diff)?;
        self.has_active_forks
            .store(!guard.is_empty(), Ordering::Release);
        Ok(id)
    }

    pub fn set_active_fork(&self, fork_id: ForkId) -> Result<()> {
        let mut guard = self.forks.write().map_err(|_| Error::Closed)?;
        guard.set_active_fork(fork_id)
    }

    /// Commit `fork_id` and its uncommitted ancestors into per-partition L0 memtables
    /// and the bytecode slab, pruning abandoned sibling branches.
    pub fn commit_fork(&self, fork_id: ForkId) -> Result<()> {
        let committed = {
            let mut guard = self.forks.write().map_err(|_| Error::Closed)?;
            let batch = guard.commit_fork(fork_id)?;
            self.has_active_forks
                .store(!guard.is_empty(), Ordering::Release);
            batch
        };

        for (code_hash, code) in &committed.bytecodes {
            self.bytecodes.put_code_with_hash(*code_hash, code)?;
        }

        // Apply accounts grouped by partition to minimize lock acquisitions.
        for rec in committed.accounts {
            let p = account_partition(&H256(rec.hashed_addr));
            let mut guard = self.partitions[p].write().map_err(|_| Error::Closed)?;
            guard.l0.put_account(rec);
        }
        for rec in committed.storage {
            let p = storage_partition(&H256(rec.hashed_slot));
            let mut guard = self.partitions[p].write().map_err(|_| Error::Closed)?;
            guard.l0.put_storage(rec);
        }
        Ok(())
    }

    pub fn drop_fork(&self, fork_id: ForkId) -> Result<usize> {
        let mut guard = self.forks.write().map_err(|_| Error::Closed)?;
        let removed = guard.drop_fork(fork_id)?;
        self.has_active_forks
            .store(!guard.is_empty(), Ordering::Release);
        Ok(removed)
    }

    pub fn reorg_to(&self, target_fork: ForkId) -> Result<usize> {
        let mut guard = self.forks.write().map_err(|_| Error::Closed)?;
        let pruned = guard.reorg_to(target_fork)?;
        self.has_active_forks
            .store(!guard.is_empty(), Ordering::Release);
        Ok(pruned)
    }

    // -----------------------------------------------------------------------
    // Single-key reads with co-located Merkle reveal hints (1 NVMe I/O!)
    // -----------------------------------------------------------------------

    pub fn get_account_hashed_with_hint(
        &self,
        hashed_addr: &H256,
    ) -> Result<(Option<AccountWithRoot>, Option<PageRevealHint>)> {
        self.get_account_at_fork_with_hint(self.active_fork(), hashed_addr)
    }

    pub fn get_account_at_fork(
        &self,
        fork_id: ForkId,
        hashed_addr: &H256,
    ) -> Result<Option<AccountWithRoot>> {
        Ok(self.get_account_at_fork_with_hint(fork_id, hashed_addr)?.0)
    }

    pub fn get_account_at_fork_with_hint(
        &self,
        fork_id: ForkId,
        hashed_addr: &H256,
    ) -> Result<(Option<AccountWithRoot>, Option<PageRevealHint>)> {
        if fork_id != ForkId::CANONICAL && self.has_active_forks.load(Ordering::Acquire) {
            let guard = self.forks.read().map_err(|_| Error::Closed)?;
            if let Some(rec) = guard.get_account(fork_id, hashed_addr) {
                self.stats.fork_hits.fetch_add(1, Ordering::Relaxed);
                return Ok((rec.to_account(), None));
            }
        }
        let res = self.get_batch_accounts_local_with_hints_no_fork(&[*hashed_addr])?;
        Ok(res[0])
    }

    pub fn get_storage_hashed_with_hint(
        &self,
        hashed_addr: &H256,
        hashed_slot: &H256,
    ) -> Result<(Option<U256>, Option<PageRevealHint>)> {
        self.get_storage_at_fork_with_hint(self.active_fork(), hashed_addr, hashed_slot)
    }

    pub fn get_storage_at_fork(
        &self,
        fork_id: ForkId,
        hashed_addr: &H256,
        hashed_slot: &H256,
    ) -> Result<Option<U256>> {
        Ok(self
            .get_storage_at_fork_with_hint(fork_id, hashed_addr, hashed_slot)?
            .0)
    }

    pub fn get_storage_at_fork_with_hint(
        &self,
        fork_id: ForkId,
        hashed_addr: &H256,
        hashed_slot: &H256,
    ) -> Result<(Option<U256>, Option<PageRevealHint>)> {
        if fork_id != ForkId::CANONICAL && self.has_active_forks.load(Ordering::Acquire) {
            let guard = self.forks.read().map_err(|_| Error::Closed)?;
            if let Some(rec) = guard.get_storage(fork_id, hashed_addr, hashed_slot) {
                self.stats.fork_hits.fetch_add(1, Ordering::Relaxed);
                return Ok((rec.to_value(), None));
            }
        }
        let res =
            self.get_batch_storage_local_with_hints_no_fork(&[(*hashed_addr, *hashed_slot)])?;
        Ok(res[0])
    }

    // -----------------------------------------------------------------------
    // Batched O_DIRECT io_uring reads (single-thread local + multi-worker fanout)
    // -----------------------------------------------------------------------

    /// Execute a batched account read strictly on the calling thread's pinned `io_uring` ring.
    /// Ideal when external threads (e.g. 1/4/16/32 execution or benchmark threads) drive parallel I/O.
    pub fn get_batch_accounts_local_with_hints(
        &self,
        keys: &[H256],
    ) -> Result<Vec<(Option<AccountWithRoot>, Option<PageRevealHint>)>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        if !self.has_active_forks.load(Ordering::Acquire) {
            return self.get_batch_accounts_local_with_hints_no_fork(keys);
        }
        let mut results = vec![(None, None); keys.len()];
        let mut remaining_indices = Vec::new();
        let mut remaining_keys = Vec::new();
        {
            let guard = self.forks.read().map_err(|_| Error::Closed)?;
            let active = guard.active_fork();
            for (i, k) in keys.iter().enumerate() {
                if let Some(rec) = guard.get_account(active, k) {
                    results[i] = (rec.to_account(), None);
                    self.stats.fork_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    remaining_indices.push(i);
                    remaining_keys.push(*k);
                }
            }
        }
        if !remaining_keys.is_empty() {
            let sub = self.get_batch_accounts_local_with_hints_no_fork(&remaining_keys)?;
            for (slot_idx, val) in remaining_indices.into_iter().zip(sub) {
                results[slot_idx] = val;
            }
        }
        Ok(results)
    }

    fn get_batch_accounts_local_with_hints_no_fork(
        &self,
        keys: &[H256],
    ) -> Result<Vec<(Option<AccountWithRoot>, Option<PageRevealHint>)>> {
        let mut results: Vec<(Option<AccountWithRoot>, Option<PageRevealHint>)> =
            vec![(None, None); keys.len()];
        let mut l0_hits = 0u64;
        let mut cache_hits = 0u64;
        let mut bloom_skips = 0u64;

        // Flat (part_id, page_idx, key_idx) list: sort & deduplicate in place with zero HashMap
        // and zero per-request inner Vec allocations!
        let mut misses: Vec<(u8, u32, usize)> = Vec::new();

        for (i, key) in keys.iter().enumerate() {
            let p = account_partition(key);
            let guard = self.partitions[p].read().map_err(|_| Error::Closed)?;
            if let Some(rec) = guard.l0.get_account(key) {
                results[i] = (rec.to_account(), None);
                l0_hits += 1;
                continue;
            }
            if !guard.acct_bloom.may_contain_account(key) {
                bloom_skips += 1;
                continue;
            }
            let mut prefix16 = [0u8; 16];
            prefix16.copy_from_slice(&key.0[0..16]);
            let Some((first_page, last_page)) = guard.acct_fences.lookup_page_range(&prefix16)
            else {
                bloom_skips += 1;
                continue;
            };

            let mut resolved_from_cache = false;
            if guard.page_cache.capacity() > 0 {
                for page_idx in first_page..=last_page {
                    if let Some(cached) = guard.page_cache.get(page_idx) {
                        let hdr = verify_page(cached, PageKind::AccountL2, p as u8, page_idx)?;
                        if let Some(rec) = search_account_page_verified(cached, &hdr, key) {
                            let hint = extract_reveal_hint(cached, &hdr);
                            results[i] = (rec.to_account(), Some(hint));
                            cache_hits += 1;
                            resolved_from_cache = true;
                            break;
                        }
                    }
                }
            }
            if resolved_from_cache {
                continue;
            }

            for page_idx in first_page..=last_page {
                misses.push((p as u8, page_idx, i));
            }
        }

        if l0_hits > 0 {
            self.stats.l0_hits.fetch_add(l0_hits, Ordering::Relaxed);
        }
        if cache_hits > 0 {
            self.stats
                .cache_hits
                .fetch_add(cache_hits, Ordering::Relaxed);
        }
        if bloom_skips > 0 {
            self.stats
                .bloom_skips
                .fetch_add(bloom_skips, Ordering::Relaxed);
        }

        if !misses.is_empty() {
            misses.sort_unstable_by_key(|&(p, pg, _)| ((p as u64) << 32) | (pg as u64));
            let mut reqs: Vec<PageReadReq> = Vec::with_capacity(misses.len());
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(misses.len());
            let mut idx = 0usize;
            while idx < misses.len() {
                let (p, pg, _) = misses[idx];
                let start = idx;
                idx += 1;
                while idx < misses.len() && misses[idx].0 == p && misses[idx].1 == pg {
                    idx += 1;
                }
                let tag = reqs.len();
                reqs.push(PageReadReq {
                    part_id: p,
                    page_idx: pg,
                    user_tag: tag,
                });
                ranges.push((start, idx));
            }

            self.stats
                .nvme_pages_read
                .fetch_add(reqs.len() as u64, Ordering::Relaxed);
            self.stats.nvme_batches.fetch_add(1, Ordering::Relaxed);

            read_pages_on_current_thread(
                self.store_id,
                self.config.prefer_uring,
                self.config.ring_depth,
                &self.live_gens,
                |p| self.get_partition_slot(p),
                &reqs,
                |req_idx, page_bytes| {
                    let req = reqs[req_idx];
                    let hdr = verify_page(
                        page_bytes,
                        PageKind::AccountL2,
                        req.part_id,
                        req.page_idx,
                    )?;
                    let hint = extract_reveal_hint(page_bytes, &hdr);
                    let (lo, hi) = ranges[req_idx];
                    for &(_, _, key_idx) in &misses[lo..hi] {
                        if let Some(rec) =
                            search_account_page_verified(page_bytes, &hdr, &keys[key_idx])
                        {
                            results[key_idx] = (rec.to_account(), Some(hint));
                        } else if results[key_idx].1.is_none() {
                            results[key_idx].1 = Some(hint);
                        }
                    }
                    Ok(())
                },
            )?;
        }

        Ok(results)
    }

    /// Execute a batched storage read strictly on the calling thread's pinned `io_uring` ring.
    pub fn get_batch_storage_local_with_hints(
        &self,
        keys: &[(H256, H256)],
    ) -> Result<Vec<(Option<U256>, Option<PageRevealHint>)>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        if !self.has_active_forks.load(Ordering::Acquire) {
            return self.get_batch_storage_local_with_hints_no_fork(keys);
        }
        let mut results = vec![(None, None); keys.len()];
        let mut remaining_indices = Vec::new();
        let mut remaining_keys = Vec::new();
        {
            let guard = self.forks.read().map_err(|_| Error::Closed)?;
            let active = guard.active_fork();
            for (i, &(h_addr, h_slot)) in keys.iter().enumerate() {
                if let Some(rec) = guard.get_storage(active, &h_addr, &h_slot) {
                    results[i] = (rec.to_value(), None);
                    self.stats.fork_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    remaining_indices.push(i);
                    remaining_keys.push((h_addr, h_slot));
                }
            }
        }
        if !remaining_keys.is_empty() {
            let sub = self.get_batch_storage_local_with_hints_no_fork(&remaining_keys)?;
            for (slot_idx, val) in remaining_indices.into_iter().zip(sub) {
                results[slot_idx] = val;
            }
        }
        Ok(results)
    }

    fn get_batch_storage_local_with_hints_no_fork(
        &self,
        keys: &[(H256, H256)],
    ) -> Result<Vec<(Option<U256>, Option<PageRevealHint>)>> {
        let mut results: Vec<(Option<U256>, Option<PageRevealHint>)> =
            vec![(None, None); keys.len()];
        let mut l0_hits = 0u64;
        let mut cache_hits = 0u64;
        let mut bloom_skips = 0u64;

        let mut misses: Vec<(u8, u32, usize)> = Vec::new();

        for (i, (h_addr, h_slot)) in keys.iter().enumerate() {
            let p = storage_partition(h_slot);
            let guard = self.partitions[p].read().map_err(|_| Error::Closed)?;
            if let Some(rec) = guard.l0.get_storage(h_addr, h_slot) {
                results[i] = (rec.to_value(), None);
                l0_hits += 1;
                continue;
            }
            if !guard.stor_bloom.may_contain_storage(h_addr, h_slot) {
                bloom_skips += 1;
                continue;
            }
            let mut prefix16 = [0u8; 16];
            prefix16.copy_from_slice(&h_slot.0[0..16]);
            let Some((first_page, last_page)) = guard.stor_fences.lookup_page_range(&prefix16)
            else {
                bloom_skips += 1;
                continue;
            };

            let mut resolved_from_cache = false;
            if guard.page_cache.capacity() > 0 {
                for page_idx in first_page..=last_page {
                    if let Some(cached) = guard.page_cache.get(page_idx) {
                        let hdr = verify_page(cached, PageKind::StorageL2, p as u8, page_idx)?;
                        if let Some(rec) =
                            search_storage_page_verified(cached, &hdr, h_addr, h_slot)
                        {
                            let hint = extract_reveal_hint(cached, &hdr);
                            results[i] = (rec.to_value(), Some(hint));
                            cache_hits += 1;
                            resolved_from_cache = true;
                            break;
                        }
                    }
                }
            }
            if resolved_from_cache {
                continue;
            }

            for page_idx in first_page..=last_page {
                misses.push((p as u8, page_idx, i));
            }
        }

        if l0_hits > 0 {
            self.stats.l0_hits.fetch_add(l0_hits, Ordering::Relaxed);
        }
        if cache_hits > 0 {
            self.stats
                .cache_hits
                .fetch_add(cache_hits, Ordering::Relaxed);
        }
        if bloom_skips > 0 {
            self.stats
                .bloom_skips
                .fetch_add(bloom_skips, Ordering::Relaxed);
        }

        if !misses.is_empty() {
            misses.sort_unstable_by_key(|&(p, pg, _)| ((p as u64) << 32) | (pg as u64));
            let mut reqs: Vec<PageReadReq> = Vec::with_capacity(misses.len());
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(misses.len());
            let mut idx = 0usize;
            while idx < misses.len() {
                let (p, pg, _) = misses[idx];
                let start = idx;
                idx += 1;
                while idx < misses.len() && misses[idx].0 == p && misses[idx].1 == pg {
                    idx += 1;
                }
                let tag = reqs.len();
                reqs.push(PageReadReq {
                    part_id: p,
                    page_idx: pg,
                    user_tag: tag,
                });
                ranges.push((start, idx));
            }

            self.stats
                .nvme_pages_read
                .fetch_add(reqs.len() as u64, Ordering::Relaxed);
            self.stats.nvme_batches.fetch_add(1, Ordering::Relaxed);

            read_pages_on_current_thread(
                self.store_id,
                self.config.prefer_uring,
                self.config.ring_depth,
                &self.live_gens,
                |p| self.get_partition_slot(p),
                &reqs,
                |req_idx, page_bytes| {
                    let req = reqs[req_idx];
                    let hdr = verify_page(
                        page_bytes,
                        PageKind::StorageL2,
                        req.part_id,
                        req.page_idx,
                    )?;
                    let hint = extract_reveal_hint(page_bytes, &hdr);
                    let (lo, hi) = ranges[req_idx];
                    for &(_, _, key_idx) in &misses[lo..hi] {
                        let (h_addr, h_slot) = keys[key_idx];
                        if let Some(rec) =
                            search_storage_page_verified(page_bytes, &hdr, &h_addr, &h_slot)
                        {
                            results[key_idx] = (rec.to_value(), Some(hint));
                        } else if results[key_idx].1.is_none() {
                            results[key_idx].1 = Some(hint);
                        }
                    }
                    Ok(())
                },
            )?;
        }

        Ok(results)
    }

    /// Parallel multi-worker batched account lookup returning both records and inline Merkle hints.
    pub fn get_batch_accounts_with_hints(
        &self,
        keys: &[H256],
    ) -> Result<Vec<(Option<AccountWithRoot>, Option<PageRevealHint>)>> {
        let nworkers = self.workers.num_threads();
        if keys.len() < 256 || nworkers <= 1 {
            return self.get_batch_accounts_local_with_hints(keys);
        }
        let active = nworkers.min(keys.len().div_ceil(64));
        let chunk_size = keys.len().div_ceil(active);
        let outputs: Vec<Mutex<Option<Result<Vec<AccountHintPair>>>>> =
            (0..active).map(|_| Mutex::new(None)).collect();

        self.workers.execute_n(active, |wid, _| {
            let start = wid * chunk_size;
            if start >= keys.len() {
                return;
            }
            let end = (start + chunk_size).min(keys.len());
            let res = self.get_batch_accounts_local_with_hints(&keys[start..end]);
            if let Ok(mut g) = outputs[wid].lock() {
                *g = Some(res);
            }
        });

        let mut merged = Vec::with_capacity(keys.len());
        for slot in outputs {
            if let Some(res) = slot.into_inner().map_err(|_| Error::Closed)? {
                merged.extend(res?);
            }
        }
        Ok(merged)
    }

    /// Parallel multi-worker batched storage lookup returning both values and inline Merkle hints.
    pub fn get_batch_storage_with_hints(
        &self,
        keys: &[(H256, H256)],
    ) -> Result<Vec<(Option<U256>, Option<PageRevealHint>)>> {
        let nworkers = self.workers.num_threads();
        if keys.len() < 256 || nworkers <= 1 {
            return self.get_batch_storage_local_with_hints(keys);
        }
        let active = nworkers.min(keys.len().div_ceil(64));
        let chunk_size = keys.len().div_ceil(active);
        let outputs: Vec<Mutex<Option<Result<Vec<StorageHintPair>>>>> =
            (0..active).map(|_| Mutex::new(None)).collect();

        self.workers.execute_n(active, |wid, _| {
            let start = wid * chunk_size;
            if start >= keys.len() {
                return;
            }
            let end = (start + chunk_size).min(keys.len());
            let res = self.get_batch_storage_local_with_hints(&keys[start..end]);
            if let Ok(mut g) = outputs[wid].lock() {
                *g = Some(res);
            }
        });

        let mut merged = Vec::with_capacity(keys.len());
        for slot in outputs {
            if let Some(res) = slot.into_inner().map_err(|_| Error::Closed)? {
                merged.extend(res?);
            }
        }
        Ok(merged)
    }

    /// Partition-owned parallel batched storage lookup eliminating cross-worker `RwLock`
    /// contention, cross-worker duplicate 4 KiB page reads, and unnecessary `PageRevealHint`
    /// zeroing/copying.
    ///
    /// - Partitions input keys across `0..256` via a 2-pass CSR counting sort (1 `Vec<u32>` alloc).
    /// - Dispatches up to `min(num_workers, 16)` persistent `io_uring` workers where each worker
    ///   exclusively owns contiguous partitions `p_start..p_end`.
    /// - Acquires each partition's `RwLock::read()` once for all keys in that partition, issues
    ///   one deduplicated pipelined `io_uring` batch across all cold misses for its partitions,
    ///   and only calls `extract_reveal_hint` once per unique cold page when `collect_hints` is
    ///   `true`.
    pub fn get_batch_storage_partitioned(
        &self,
        keys: &[(H256, H256)],
        collect_hints: bool,
    ) -> Result<(Vec<Option<U256>>, Vec<(H256, PageRevealHint)>)> {
        if keys.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.has_active_forks.load(Ordering::Acquire) || keys.len() > u32::MAX as usize {
            let pairs = self.get_batch_storage_with_hints(keys)?;
            let mut values = Vec::with_capacity(pairs.len());
            let mut hints = Vec::new();
            for (&(h_addr, _), (val, hint_opt)) in keys.iter().zip(pairs) {
                values.push(val);
                if collect_hints
                    && let Some(hint) = hint_opt
                {
                    hints.push((h_addr, hint));
                }
            }
            return Ok((values, hints));
        }

        // 1. 2-pass CSR counting sort over all 256 partitions (single Vec<u32> allocation).
        let mut counts = [0u32; PARTITIONS];
        for &(_, h_slot) in keys {
            counts[storage_partition(&h_slot)] += 1;
        }
        let mut offsets = [0u32; PARTITIONS + 1];
        let mut running = 0u32;
        for p in 0..PARTITIONS {
            offsets[p] = running;
            running += counts[p];
        }
        offsets[PARTITIONS] = running;

        let mut cursors = [0u32; PARTITIONS];
        cursors.copy_from_slice(&offsets[..PARTITIONS]);
        let mut sorted_indices = vec![0u32; keys.len()];
        for (i, &(_, h_slot)) in keys.iter().enumerate() {
            let p = storage_partition(&h_slot);
            let dst = cursors[p] as usize;
            sorted_indices[dst] = i as u32;
            cursors[p] = (dst + 1) as u32;
        }

        // 2. Dispatch across up to 16 persistent io_uring workers with disjoint partition ranges.
        let active = self.workers.num_threads().clamp(1, 16);
        let outputs: Vec<Mutex<Option<Result<PartitionedStorageWorkerOut>>>> =
            (0..active).map(|_| Mutex::new(None)).collect();

        self.workers.execute_n(active, |wid, _| {
            let p_start = wid * PARTITIONS / active;
            let p_end = (wid + 1) * PARTITIONS / active;
            let worker_start = offsets[p_start] as usize;
            let worker_end = offsets[p_end] as usize;
            if worker_start == worker_end {
                return;
            }

            let res: Result<PartitionedStorageWorkerOut> = (|| {
                let worker_keys = worker_end - worker_start;
                let mut local_hits: Vec<(u32, U256)> =
                    Vec::with_capacity((worker_keys / 4).max(16));
                let mut local_hints: Vec<(H256, PageRevealHint)> = if collect_hints {
                    Vec::with_capacity((worker_keys / 8).max(8))
                } else {
                    Vec::new()
                };
                let mut misses: Vec<(u8, u32, u32)> =
                    Vec::with_capacity((worker_keys / 4).max(16));
                let mut l0_hits = 0u64;
                let mut cache_hits = 0u64;
                let mut bloom_skips = 0u64;

                for p in p_start..p_end {
                    let lo = offsets[p] as usize;
                    let hi = offsets[p + 1] as usize;
                    if lo == hi {
                        continue;
                    }

                    let guard = self.partitions[p].read().map_err(|_| Error::Closed)?;
                    let has_l0_storage = guard.l0.storage_len() > 0;
                    let has_cache = guard.page_cache.capacity() > 0;

                    for &orig_idx in &sorted_indices[lo..hi] {
                        let (h_addr, h_slot) = &keys[orig_idx as usize];
                        if has_l0_storage
                            && let Some(rec) = guard.l0.get_storage(h_addr, h_slot)
                        {
                            if let Some(val) = rec.to_value() {
                                local_hits.push((orig_idx, val));
                            }
                            l0_hits += 1;
                            continue;
                        }
                        if !guard.stor_bloom.may_contain_storage(h_addr, h_slot) {
                            bloom_skips += 1;
                            continue;
                        }
                        let mut prefix16 = [0u8; 16];
                        prefix16.copy_from_slice(&h_slot.0[0..16]);
                        let Some((first_page, last_page)) =
                            guard.stor_fences.lookup_page_range(&prefix16)
                        else {
                            bloom_skips += 1;
                            continue;
                        };

                        let mut resolved_from_cache = false;
                        if has_cache {
                            for page_idx in first_page..=last_page {
                                if let Some(cached) = guard.page_cache.get(page_idx) {
                                    let hdr =
                                        verify_page(cached, PageKind::StorageL2, p as u8, page_idx)?;
                                    if let Some(rec) = search_storage_page_verified(
                                        cached, &hdr, h_addr, h_slot,
                                    ) {
                                        if let Some(val) = rec.to_value() {
                                            local_hits.push((orig_idx, val));
                                        }
                                        if collect_hints {
                                            local_hints.push((
                                                *h_addr,
                                                extract_reveal_hint(cached, &hdr),
                                            ));
                                        }
                                        cache_hits += 1;
                                        resolved_from_cache = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if resolved_from_cache {
                            continue;
                        }

                        for page_idx in first_page..=last_page {
                            misses.push((p as u8, page_idx, orig_idx));
                        }
                    }
                }

                if l0_hits > 0 {
                    self.stats.l0_hits.fetch_add(l0_hits, Ordering::Relaxed);
                }
                if cache_hits > 0 {
                    self.stats
                        .cache_hits
                        .fetch_add(cache_hits, Ordering::Relaxed);
                }
                if bloom_skips > 0 {
                    self.stats
                        .bloom_skips
                        .fetch_add(bloom_skips, Ordering::Relaxed);
                }

                if !misses.is_empty() {
                    misses.sort_unstable_by_key(|&(p, pg, _)| ((p as u64) << 32) | (pg as u64));
                    let mut reqs: Vec<PageReadReq> = Vec::with_capacity(misses.len());
                    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(misses.len());
                    let mut idx = 0usize;
                    while idx < misses.len() {
                        let (p, pg, _) = misses[idx];
                        let start = idx;
                        idx += 1;
                        while idx < misses.len() && misses[idx].0 == p && misses[idx].1 == pg {
                            idx += 1;
                        }
                        let tag = reqs.len();
                        reqs.push(PageReadReq {
                            part_id: p,
                            page_idx: pg,
                            user_tag: tag,
                        });
                        ranges.push((start, idx));
                    }

                    self.stats
                        .nvme_pages_read
                        .fetch_add(reqs.len() as u64, Ordering::Relaxed);
                    self.stats.nvme_batches.fetch_add(1, Ordering::Relaxed);

                    read_pages_on_current_thread(
                        self.store_id,
                        self.config.prefer_uring,
                        self.config.ring_depth.max(WORKER_RING_DEPTH),
                        &self.live_gens,
                        |p| self.get_partition_slot(p),
                        &reqs,
                        |req_idx, page_bytes| {
                            let req = reqs[req_idx];
                            let hdr = verify_page(
                                page_bytes,
                                PageKind::StorageL2,
                                req.part_id,
                                req.page_idx,
                            )?;
                            let (lo, hi) = ranges[req_idx];
                            if collect_hints {
                                let hint = extract_reveal_hint(page_bytes, &hdr);
                                let (first_h_addr, _) = keys[misses[lo].2 as usize];
                                local_hints.push((first_h_addr, hint));
                            }
                            for &(_, _, orig_idx) in &misses[lo..hi] {
                                let (h_addr, h_slot) = &keys[orig_idx as usize];
                                if let Some(rec) = search_storage_page_verified(
                                    page_bytes, &hdr, h_addr, h_slot,
                                ) && let Some(val) = rec.to_value()
                                {
                                    local_hits.push((orig_idx, val));
                                }
                            }
                            Ok(())
                        },
                    )?;
                }

                Ok((local_hits, local_hints))
            })();

            if let Ok(mut g) = outputs[wid].lock() {
                *g = Some(res);
            }
        });

        // 3. Scatter only Some(val) hits into the flat output vector.
        let mut values: Vec<Option<U256>> = vec![None; keys.len()];
        let mut hints: Vec<(H256, PageRevealHint)> = Vec::new();
        for slot in outputs {
            if let Some(res) = slot.into_inner().map_err(|_| Error::Closed)? {
                let (worker_hits, worker_hints) = res?;
                for (orig_idx, val) in worker_hits {
                    values[orig_idx as usize] = Some(val);
                }
                if collect_hints {
                    hints.extend(worker_hints);
                }
            }
        }

        Ok((values, hints))
    }

    // -----------------------------------------------------------------------
    // Per-Partition Sliced Compaction & Direct Streaming Sorted Bulk-Ingest
    // -----------------------------------------------------------------------

    /// Flush / compact ONLY partition `part_id` (1/256th of the keyspace) in sequential 512 KiB
    /// MDTS bursts, dropping tombstones, rebuilding Bloom + sparse fence directory, and
    /// atomically flipping the dual-slot CRC32C superblock.
    pub fn flush_partition(&self, part_id: u8) -> Result<CompactionReport> {
        self.compact_partition(part_id)
    }

    /// Alias for `flush_partition` preserving current checkpoint metadata in the superblock.
    pub fn compact_partition(&self, part_id: u8) -> Result<CompactionReport> {
        let sb = self.superblock();
        self.compact_partition_with_checkpoint(
            part_id,
            sb.checkpoint_block,
            sb.checkpoint_hash,
            sb.state_root,
            sb.static_file_tip,
        )
    }

    /// Compact ONLY partition `part_id` and update the dual-slot superblock with Option B
    /// checkpoint metadata (`static_file_tip >= checkpoint_block`).
    pub fn compact_partition_with_checkpoint(
        &self,
        part_id: u8,
        checkpoint_block: BlockNum,
        checkpoint_hash: H256,
        state_root: H256,
        static_file_tip: BlockNum,
    ) -> Result<CompactionReport> {
        if static_file_tip < checkpoint_block {
            return Err(Error::InvalidInput(
                "Option B invariant violated: static_file_tip < checkpoint_block",
            ));
        }
        let p = part_id as usize;

        // 1. Drain L0 and capture current L2 file metadata under partition write lock.
        let (
            old_gen,
            old_file,
            old_acct_pages,
            old_stor_pages,
            old_acct_keys,
            old_stor_keys,
            l0_writes,
            l0_unique,
            coalescing_ratio,
            l0_accounts,
            l0_storage,
        ) = {
            let mut guard = self.partitions[p].write().map_err(|_| Error::Closed)?;
            let l0_writes = guard.l0.total_writes();
            let l0_unique = guard.l0.total_len();
            let ratio = guard.l0.coalescing_ratio();
            let l0_accounts = guard.l0.drain_sorted_accounts();
            let l0_storage = guard.l0.drain_sorted_storage();
            (
                guard.generation,
                guard.file.clone(),
                guard.acct_page_count,
                guard.stor_page_count,
                guard.acct_key_count,
                guard.stor_key_count,
                l0_writes,
                l0_unique,
                ratio,
                l0_accounts,
                l0_storage,
            )
        };

        // 2. Sequentially scan existing L2 pages of ONLY partition `part_id` in 512 KiB bursts.
        let (l2_accounts, l2_storage) = if let Some(ref f) = old_file {
            scan_partition_l2(
                f,
                part_id,
                old_acct_pages,
                old_stor_pages,
                old_acct_keys as usize,
                old_stor_keys as usize,
            )?
        } else {
            (Vec::new(), Vec::new())
        };

        // 3. Merge L2 + L0, dropping tombstones.
        let merged_accounts = merge_accounts_drop_tombstones(&l2_accounts, &l0_accounts);
        let merged_storage = merge_storage_drop_tombstones(&l2_storage, &l0_storage);

        // 4. Write new generation partition file in 512 KiB MDTS bursts + fdatasync.
        let new_gen = old_gen.saturating_add(1);
        let built = write_partition_image(
            &self.config.dir,
            part_id,
            new_gen,
            &merged_accounts,
            &merged_storage,
        )?;

        self.bytecodes.sync()?;

        // 5. Atomically flip the dual-slot CRC32C superblock BEFORE installing/unlinking old file.
        {
            let mut sb_file = self.superblock_file.lock().map_err(|_| Error::Closed)?;
            let mut sb = self.superblock.write().map_err(|_| Error::Closed)?;
            sb.checkpoint_block = checkpoint_block;
            sb.static_file_tip = static_file_tip;
            sb.checkpoint_hash = checkpoint_hash;
            sb.state_root = state_root;
            sb.total_accounts = sb
                .total_accounts
                .saturating_sub(old_acct_keys)
                .saturating_add(built.acct_key_count);
            sb.total_storage_slots = sb
                .total_storage_slots
                .saturating_sub(old_stor_keys)
                .saturating_add(built.stor_key_count);
            sb.bytecode_slab_len = self.bytecodes.slab_len();
            sb.partition_gens[p] = new_gen;
            sb_file.commit(&mut sb)?;
        }

        let report = CompactionReport {
            part_id,
            new_generation: new_gen,
            l0_writes_coalesced: l0_writes,
            l0_unique_keys: l0_unique,
            coalescing_ratio,
            live_accounts: built.acct_key_count,
            live_storage_slots: built.stor_key_count,
            bytes_written: built.bytes_written,
        };

        // 6. Install new partition image (preserving any concurrent L0 writes that arrived during I/O!).
        {
            let mut guard = self.partitions[p].write().map_err(|_| Error::Closed)?;
            guard.generation = built.generation;
            guard.file = Some(built.file);
            guard.acct_page_count = built.acct_page_count;
            guard.stor_page_count = built.stor_page_count;
            guard.acct_key_count = built.acct_key_count;
            guard.stor_key_count = built.stor_key_count;
            guard.acct_bloom = built.acct_bloom;
            guard.stor_bloom = built.stor_bloom;
            guard.acct_fences = built.acct_fences;
            guard.stor_fences = built.stor_fences;
            guard.page_cache.clear();
            self.live_gens[p].store(new_gen, Ordering::Release);
        }

        // 7. Unlink superseded generation file (open fds remain valid on POSIX until closed).
        if old_gen > 0 {
            let old_path = partition_file_path(&self.config.dir, part_id, old_gen);
            let _ = std::fs::remove_file(old_path);
        }

        Ok(report)
    }

    /// Flush all partitions with non-empty L0 in parallel, performing ONE dual-slot superblock flip.
    pub fn flush_all(
        &self,
        checkpoint_block: BlockNum,
        checkpoint_hash: H256,
        state_root: H256,
        static_file_tip: BlockNum,
    ) -> Result<u64> {
        if static_file_tip < checkpoint_block {
            return Err(Error::InvalidInput(
                "Option B invariant violated: static_file_tip < checkpoint_block",
            ));
        }

        let dirty: Vec<usize> = (0..PARTITIONS)
            .filter(|&p| {
                self.partitions[p]
                    .read()
                    .map(|g| !g.l0.is_empty())
                    .unwrap_or(false)
            })
            .collect();

        if dirty.is_empty() {
            self.bytecodes.sync()?;
            let mut sb_file = self.superblock_file.lock().map_err(|_| Error::Closed)?;
            let mut sb = self.superblock.write().map_err(|_| Error::Closed)?;
            sb.checkpoint_block = checkpoint_block;
            sb.static_file_tip = static_file_tip;
            sb.checkpoint_hash = checkpoint_hash;
            sb.state_root = state_root;
            sb.bytecode_slab_len = self.bytecodes.slab_len();
            sb_file.commit(&mut sb)?;
            return Ok(0);
        }

        let built_slots: Vec<Mutex<Option<Result<FlushedPartitionItem>>>> =
            (0..dirty.len()).map(|_| Mutex::new(None)).collect();

        self.workers.execute(|wid, nworkers| {
            let mut idx = wid;
            while idx < dirty.len() {
                let p = dirty[idx];
                let res = (|| -> Result<(u64, u64, u64, BuiltPartitionImage)> {
                    let (old_gen, old_file, old_ap, old_sp, old_ak, old_sk, l0_a, l0_s) = {
                        let mut g = self.partitions[p].write().map_err(|_| Error::Closed)?;
                        (
                            g.generation,
                            g.file.clone(),
                            g.acct_page_count,
                            g.stor_page_count,
                            g.acct_key_count,
                            g.stor_key_count,
                            g.l0.drain_sorted_accounts(),
                            g.l0.drain_sorted_storage(),
                        )
                    };
                    let (l2_a, l2_s) = if let Some(ref f) = old_file {
                        scan_partition_l2(f, p as u8, old_ap, old_sp, old_ak as usize, old_sk as usize)?
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    let ma = merge_accounts_drop_tombstones(&l2_a, &l0_a);
                    let ms = merge_storage_drop_tombstones(&l2_s, &l0_s);
                    let new_gen = old_gen.saturating_add(1);
                    let img = write_partition_image(&self.config.dir, p as u8, new_gen, &ma, &ms)?;
                    Ok((old_gen, old_ak, old_sk, img))
                })();
                if let Ok(mut g) = built_slots[idx].lock() {
                    *g = Some(res);
                }
                idx += nworkers;
            }
        });

        let mut finished = Vec::with_capacity(dirty.len());
        let mut total_bytes = 0u64;
        for slot in built_slots {
            let item = slot
                .into_inner()
                .map_err(|_| Error::Closed)?
                .ok_or(Error::Corrupt("missing flush_all worker output"))??;
            total_bytes += item.3.bytes_written;
            finished.push(item);
        }

        self.bytecodes.sync()?;

        {
            let mut sb_file = self.superblock_file.lock().map_err(|_| Error::Closed)?;
            let mut sb = self.superblock.write().map_err(|_| Error::Closed)?;
            sb.checkpoint_block = checkpoint_block;
            sb.static_file_tip = static_file_tip;
            sb.checkpoint_hash = checkpoint_hash;
            sb.state_root = state_root;
            sb.bytecode_slab_len = self.bytecodes.slab_len();
            for &(_, old_ak, old_sk, ref img) in &finished {
                let p = img.part_id as usize;
                sb.total_accounts = sb
                    .total_accounts
                    .saturating_sub(old_ak)
                    .saturating_add(img.acct_key_count);
                sb.total_storage_slots = sb
                    .total_storage_slots
                    .saturating_sub(old_sk)
                    .saturating_add(img.stor_key_count);
                sb.partition_gens[p] = img.generation;
            }
            sb_file.commit(&mut sb)?;
        }

        for (old_gen, _, _, img) in finished {
            let p = img.part_id as usize;
            let new_gen = img.generation;
            {
                let mut g = self.partitions[p].write().map_err(|_| Error::Closed)?;
                g.generation = new_gen;
                g.file = Some(img.file);
                g.acct_page_count = img.acct_page_count;
                g.stor_page_count = img.stor_page_count;
                g.acct_key_count = img.acct_key_count;
                g.stor_key_count = img.stor_key_count;
                g.acct_bloom = img.acct_bloom;
                g.stor_bloom = img.stor_bloom;
                g.acct_fences = img.acct_fences;
                g.stor_fences = img.stor_fences;
                g.page_cache.clear();
                self.live_gens[p].store(new_gen, Ordering::Release);
            }
            if old_gen > 0 {
                let _ = std::fs::remove_file(partition_file_path(&self.config.dir, p as u8, old_gen));
            }
        }

        Ok(total_bytes)
    }

    /// Direct streaming sorted bulk-ingest across all 256 partitions in parallel!
    ///
    /// Partitions accounts by `hashed_addr[0]` and storage slots by `hashed_slot[0]`, sorts
    /// and writes all 256 L2 partition files directly in 512 KiB MDTS bursts (zero L0 spill,
    /// zero intermediate compaction), writes Bloom + 2-level sparse fence trailers, and performs
    /// ONE final atomic dual-slot CRC32C superblock flip.
    pub fn bulk_ingest_accounts_and_storage<A, S>(
        &self,
        accounts_iter: A,
        storage_iter: S,
        checkpoint_block: BlockNum,
        checkpoint_hash: H256,
        state_root: H256,
        static_file_tip: BlockNum,
    ) -> Result<BulkIngestReport>
    where
        A: IntoIterator<Item = DiskAccountRecord>,
        S: IntoIterator<Item = DiskStorageRecord>,
    {
        if static_file_tip < checkpoint_block {
            return Err(Error::InvalidInput(
                "Option B invariant violated: static_file_tip < checkpoint_block",
            ));
        }

        // 1. Partition incoming streams directly into 256 flat buckets (zero L0 memtable spill).
        let mut acct_buckets: Vec<Vec<DiskAccountRecord>> =
            (0..PARTITIONS).map(|_| Vec::new()).collect();
        for rec in accounts_iter {
            let p = rec.hashed_addr[0] as usize;
            acct_buckets[p].push(rec);
        }

        let mut stor_buckets: Vec<Vec<DiskStorageRecord>> =
            (0..PARTITIONS).map(|_| Vec::new()).collect();
        for rec in storage_iter {
            let p = rec.hashed_slot[0] as usize;
            stor_buckets[p].push(rec);
        }

        let cur_gens: [u64; PARTITIONS] = {
            let sb = self.superblock.read().map_err(|_| Error::Closed)?;
            sb.partition_gens
        };

        let acct_cells: Vec<Mutex<Vec<DiskAccountRecord>>> =
            acct_buckets.into_iter().map(Mutex::new).collect();
        let stor_cells: Vec<Mutex<Vec<DiskStorageRecord>>> =
            stor_buckets.into_iter().map(Mutex::new).collect();
        let out_cells: Vec<Mutex<Option<Result<Option<BuiltPartitionImage>>>>> =
            (0..PARTITIONS).map(|_| Mutex::new(None)).collect();

        // 2. Sort, deduplicate (latest wins), drop tombstones, and write all 256 partition files in parallel!
        self.workers.execute(|wid, nworkers| {
            let mut p = wid;
            while p < PARTITIONS {
                let res = (|| -> Result<Option<BuiltPartitionImage>> {
                    let mut accts = acct_cells[p]
                        .lock()
                        .map_err(|_| Error::Closed)
                        .map(|mut g| core::mem::take(&mut *g))?;
                    let mut stors = stor_cells[p]
                        .lock()
                        .map_err(|_| Error::Closed)
                        .map(|mut g| core::mem::take(&mut *g))?;

                    // Stable sort so duplicate keys preserve last-write-wins semantics.
                    accts.sort_by_key(|a| a.hashed_addr);
                    dedup_last_live_accounts(&mut accts);

                    stors.sort_by(|a, b| a.cmp_key(b));
                    dedup_last_live_storage(&mut stors);

                    if accts.is_empty() && stors.is_empty() {
                        return Ok(None);
                    }
                    let new_gen = cur_gens[p].saturating_add(1);
                    let img =
                        write_partition_image(&self.config.dir, p as u8, new_gen, &accts, &stors)?;
                    Ok(Some(img))
                })();
                if let Ok(mut g) = out_cells[p].lock() {
                    *g = Some(res);
                }
                p += nworkers;
            }
        });

        let mut built: Vec<Option<BuiltPartitionImage>> = Vec::with_capacity(PARTITIONS);
        let mut total_accounts = 0u64;
        let mut total_storage = 0u64;
        let mut total_acct_pages = 0u64;
        let mut total_stor_pages = 0u64;
        let mut total_bytes = 0u64;
        let mut new_gens = [0u64; PARTITIONS];

        for (p, cell) in out_cells.into_iter().enumerate() {
            let img_opt = cell
                .into_inner()
                .map_err(|_| Error::Closed)?
                .ok_or(Error::Corrupt("missing bulk_ingest partition output"))??;
            if let Some(ref img) = img_opt {
                total_accounts += img.acct_key_count;
                total_storage += img.stor_key_count;
                total_acct_pages += img.acct_page_count as u64;
                total_stor_pages += img.stor_page_count as u64;
                total_bytes += img.bytes_written;
                new_gens[p] = img.generation;
            } else {
                new_gens[p] = 0;
            }
            built.push(img_opt);
        }

        self.bytecodes.sync()?;

        // 3. Perform ONE final atomic dual-slot CRC32C superblock flip!
        let sb_seq = {
            let mut sb_file = self.superblock_file.lock().map_err(|_| Error::Closed)?;
            let mut sb = self.superblock.write().map_err(|_| Error::Closed)?;
            sb.checkpoint_block = checkpoint_block;
            sb.static_file_tip = static_file_tip;
            sb.checkpoint_hash = checkpoint_hash;
            sb.state_root = state_root;
            sb.total_accounts = total_accounts;
            sb.total_storage_slots = total_storage;
            sb.bytecode_slab_len = self.bytecodes.slab_len();
            sb.partition_gens = new_gens;
            sb_file.commit(&mut sb)?;
            sb.seq
        };

        // 4. Install all 256 new partition states and remove superseded files.
        for (p, img_opt) in built.into_iter().enumerate() {
            let old_gen = cur_gens[p];
            {
                let mut g = self.partitions[p].write().map_err(|_| Error::Closed)?;
                if let Some(img) = img_opt {
                    g.generation = img.generation;
                    g.file = Some(img.file);
                    g.acct_page_count = img.acct_page_count;
                    g.stor_page_count = img.stor_page_count;
                    g.acct_key_count = img.acct_key_count;
                    g.stor_key_count = img.stor_key_count;
                    g.acct_bloom = img.acct_bloom;
                    g.stor_bloom = img.stor_bloom;
                    g.acct_fences = img.acct_fences;
                    g.stor_fences = img.stor_fences;
                } else {
                    g.generation = 0;
                    g.file = None;
                    g.acct_page_count = 0;
                    g.stor_page_count = 0;
                    g.acct_key_count = 0;
                    g.stor_key_count = 0;
                    g.acct_bloom = crate::bloom::BlockedBloomFilter::empty();
                    g.stor_bloom = crate::bloom::BlockedBloomFilter::empty();
                    g.acct_fences = crate::fence::SparseFenceDir::empty();
                    g.stor_fences = crate::fence::SparseFenceDir::empty();
                }
                g.l0 = crate::memtable::PartitionMemtable::new();
                g.page_cache.clear();
                self.live_gens[p].store(new_gens[p], Ordering::Release);
            }
            if old_gen > 0 && old_gen != new_gens[p] {
                let _ = std::fs::remove_file(partition_file_path(&self.config.dir, p as u8, old_gen));
            }
        }

        Ok(BulkIngestReport {
            accounts_ingested: total_accounts,
            storage_slots_ingested: total_storage,
            acct_pages_written: total_acct_pages,
            stor_pages_written: total_stor_pages,
            total_bytes_written: total_bytes,
            superblock_seq: sb_seq,
        })
    }
}

impl EvmdbStateView for EvmdbRadixStore {
    fn get_account_hashed(&self, hashed_addr: &H256) -> Result<Option<AccountWithRoot>> {
        Ok(self.get_account_hashed_with_hint(hashed_addr)?.0)
    }

    fn get_account(&self, addr: &Address) -> Result<Option<AccountWithRoot>> {
        self.get_account_hashed(&hash_address(addr))
    }

    fn get_storage_hashed(&self, hashed_addr: &H256, hashed_slot: &H256) -> Result<Option<U256>> {
        Ok(self
            .get_storage_hashed_with_hint(hashed_addr, hashed_slot)?
            .0)
    }

    fn get_storage(&self, addr: &Address, slot: &H256) -> Result<Option<U256>> {
        self.get_storage_hashed(&hash_address(addr), &hash_slot(slot))
    }

    fn get_code(&self, code_hash: &H256) -> Result<Option<Vec<u8>>> {
        if self.has_active_forks.load(Ordering::Acquire) {
            let guard = self.forks.read().map_err(|_| Error::Closed)?;
            if let Some(code) = guard.get_code(guard.active_fork(), code_hash) {
                return Ok(Some(code));
            }
        }
        self.bytecodes.get_code(code_hash)
    }

    fn get_batch_accounts(&self, keys: &[H256]) -> Result<Vec<Option<AccountWithRoot>>> {
        Ok(self
            .get_batch_accounts_with_hints(keys)?
            .into_iter()
            .map(|(a, _)| a)
            .collect())
    }

    fn get_batch_storage(&self, keys: &[(H256, H256)]) -> Result<Vec<Option<U256>>> {
        Ok(self.get_batch_storage_partitioned(keys, false)?.0)
    }

    fn prefetch_batch(&self, keys: &[StateKey]) -> Result<PrefetchStats> {
        let mut stats = PrefetchStats {
            requested: keys.len(),
            ..Default::default()
        };
        if keys.is_empty() {
            return Ok(stats);
        }

        let active_fork = self.active_fork();
        let mut reqs: Vec<(PageReadReq, PageKind)> = Vec::new();
        let mut dedup: HashMap<(u8, u32), ()> = HashMap::new();

        for &key in keys {
            match key {
                StateKey::Account(addr) => {
                    let h = hash_address(&addr);
                    self.plan_account_prefetch(active_fork, &h, &mut stats, &mut reqs, &mut dedup)?;
                }
                StateKey::AccountHashed(h) => {
                    self.plan_account_prefetch(active_fork, &h, &mut stats, &mut reqs, &mut dedup)?;
                }
                StateKey::Storage { addr, slot } => {
                    let ha = hash_address(&addr);
                    let hs = hash_slot(&slot);
                    self.plan_storage_prefetch(
                        active_fork,
                        &ha,
                        &hs,
                        &mut stats,
                        &mut reqs,
                        &mut dedup,
                    )?;
                }
                StateKey::StorageHashed {
                    hashed_addr,
                    hashed_slot,
                } => {
                    self.plan_storage_prefetch(
                        active_fork,
                        &hashed_addr,
                        &hashed_slot,
                        &mut stats,
                        &mut reqs,
                        &mut dedup,
                    )?;
                }
            }
        }

        if reqs.is_empty() {
            return Ok(stats);
        }

        let raw_reqs: Vec<PageReadReq> = reqs.iter().map(|(r, _)| *r).collect();
        let kinds: Vec<PageKind> = reqs.iter().map(|(_, k)| *k).collect();
        stats.nvme_pages_read = raw_reqs.len();
        self.stats
            .nvme_pages_read
            .fetch_add(raw_reqs.len() as u64, Ordering::Relaxed);
        self.stats.nvme_batches.fetch_add(1, Ordering::Relaxed);

        let cache_enabled = self.config.page_cache_pages_per_partition > 0;
        let mut fetched: Vec<(u8, u32, [u8; PAGE_SIZE])> = if cache_enabled {
            Vec::with_capacity(raw_reqs.len())
        } else {
            Vec::new()
        };

        read_pages_on_current_thread(
            self.store_id,
            self.config.prefer_uring,
            self.config.ring_depth,
            &self.live_gens,
            |p| self.get_partition_slot(p),
            &raw_reqs,
            |tag, page_bytes| {
                let req = raw_reqs[tag];
                let _ = verify_page(page_bytes, kinds[tag], req.part_id, req.page_idx)?;
                if cache_enabled {
                    fetched.push((req.part_id, req.page_idx, *page_bytes));
                }
                Ok(())
            },
        )?;

        if cache_enabled {
            for (part_id, page_idx, data) in fetched {
                let mut g = self.partitions[part_id as usize]
                    .write()
                    .map_err(|_| Error::Closed)?;
                g.page_cache.insert(page_idx, &data);
            }
        }

        Ok(stats)
    }
}

impl EvmdbRadixStore {
    fn plan_account_prefetch(
        &self,
        active_fork: ForkId,
        h: &H256,
        stats: &mut PrefetchStats,
        reqs: &mut Vec<(PageReadReq, PageKind)>,
        dedup: &mut HashMap<(u8, u32), ()>,
    ) -> Result<()> {
        if active_fork != ForkId::CANONICAL && self.has_active_forks.load(Ordering::Acquire) {
            let fg = self.forks.read().map_err(|_| Error::Closed)?;
            if fg.get_account(active_fork, h).is_some() {
                stats.ram_hits += 1;
                return Ok(());
            }
        }
        let p = account_partition(h);
        let g = self.partitions[p].read().map_err(|_| Error::Closed)?;
        if g.l0.get_account(h).is_some() {
            stats.ram_hits += 1;
            return Ok(());
        }
        if !g.acct_bloom.may_contain_account(h) {
            stats.bloom_skips += 1;
            return Ok(());
        }
        let mut p16 = [0u8; 16];
        p16.copy_from_slice(&h.0[0..16]);
        let Some((lo, hi)) = g.acct_fences.lookup_page_range(&p16) else {
            stats.bloom_skips += 1;
            return Ok(());
        };
        for page_idx in lo..=hi {
            if g.page_cache.get(page_idx).is_some() {
                stats.ram_hits += 1;
                continue;
            }
            if dedup.insert((p as u8, page_idx), ()).is_none() {
                let tag = reqs.len();
                reqs.push((
                    PageReadReq {
                        part_id: p as u8,
                        page_idx,
                        user_tag: tag,
                    },
                    PageKind::AccountL2,
                ));
            }
        }
        Ok(())
    }

    fn plan_storage_prefetch(
        &self,
        active_fork: ForkId,
        ha: &H256,
        hs: &H256,
        stats: &mut PrefetchStats,
        reqs: &mut Vec<(PageReadReq, PageKind)>,
        dedup: &mut HashMap<(u8, u32), ()>,
    ) -> Result<()> {
        if active_fork != ForkId::CANONICAL && self.has_active_forks.load(Ordering::Acquire) {
            let fg = self.forks.read().map_err(|_| Error::Closed)?;
            if fg.get_storage(active_fork, ha, hs).is_some() {
                stats.ram_hits += 1;
                return Ok(());
            }
        }
        let p = storage_partition(hs);
        let g = self.partitions[p].read().map_err(|_| Error::Closed)?;
        if g.l0.get_storage(ha, hs).is_some() {
            stats.ram_hits += 1;
            return Ok(());
        }
        if !g.stor_bloom.may_contain_storage(ha, hs) {
            stats.bloom_skips += 1;
            return Ok(());
        }
        let mut p16 = [0u8; 16];
        p16.copy_from_slice(&hs.0[0..16]);
        let Some((lo, hi)) = g.stor_fences.lookup_page_range(&p16) else {
            stats.bloom_skips += 1;
            return Ok(());
        };
        for page_idx in lo..=hi {
            if g.page_cache.get(page_idx).is_some() {
                stats.ram_hits += 1;
                continue;
            }
            if dedup.insert((p as u8, page_idx), ()).is_none() {
                let tag = reqs.len();
                reqs.push((
                    PageReadReq {
                        part_id: p as u8,
                        page_idx,
                        user_tag: tag,
                    },
                    PageKind::StorageL2,
                ));
            }
        }
        Ok(())
    }
}

impl Drop for EvmdbRadixStore {
    fn drop(&mut self) {
        let id = self.store_id;
        evict_thread_ring(id);
        self.workers.execute(|_, _| {
            evict_thread_ring(id);
        });
    }
}

/// `tempodb_r3::RevealProvider` adapter reading co-located 4 KiB radix storage pages
/// straight from `EvmdbRadixStore` for `ParallelR3` blinded-stub reveals.
#[derive(Debug)]
pub struct RadixStorageReveal<'a> {
    store: &'a EvmdbRadixStore,
}

impl<'a> RadixStorageReveal<'a> {
    pub fn new(store: &'a EvmdbRadixStore) -> Self {
        Self { store }
    }
}

impl RevealProvider for RadixStorageReveal<'_> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        // Determine matching partitions from the first 0..=2 nibbles of `prefix`.
        let (p_start, p_end) = match prefix.len() {
            0 => (0usize, PARTITIONS),
            1 => {
                let hi = (prefix[0] as usize) << 4;
                (hi, hi + 16)
            }
            _ => {
                let byte = ((prefix[0] as usize) << 4) | (prefix[1] as usize);
                (byte, byte + 1)
            }
        };

        let mut reqs = Vec::new();
        for p in p_start..p_end {
            let g = self.store.partitions[p].read().map_err(|_| Error::Closed)?;
            for entry in g.stor_fences.entries() {
                let tag = reqs.len();
                reqs.push(PageReadReq {
                    part_id: p as u8,
                    page_idx: entry.page_idx,
                    user_tag: tag,
                });
            }
        }
        if reqs.is_empty() {
            return Ok(());
        }
        read_pages_on_current_thread(
            self.store.store_id,
            self.store.config.prefer_uring,
            self.store.config.ring_depth,
            &self.store.live_gens,
            |p| self.store.get_partition_slot(p),
            &reqs,
            |tag, page_bytes| {
                let req = reqs[tag];
                let hdr = verify_page(page_bytes, PageKind::StorageL2, req.part_id, req.page_idx)?;
                reveal_storage_leaves_for_r3(page_bytes, &hdr, prefix, out)
            },
        )
    }
}

fn dedup_last_live_accounts(sorted: &mut Vec<DiskAccountRecord>) {
    if sorted.is_empty() {
        return;
    }
    let mut write_idx = 0usize;
    let mut i = 0usize;
    while i < sorted.len() {
        let mut j = i + 1;
        while j < sorted.len() && sorted[j].hashed_addr == sorted[i].hashed_addr {
            j += 1;
        }
        let last = sorted[j - 1];
        if last.is_present() {
            sorted[write_idx] = last;
            write_idx += 1;
        }
        i = j;
    }
    sorted.truncate(write_idx);
}

fn dedup_last_live_storage(sorted: &mut Vec<DiskStorageRecord>) {
    if sorted.is_empty() {
        return;
    }
    let mut write_idx = 0usize;
    let mut i = 0usize;
    while i < sorted.len() {
        let mut j = i + 1;
        while j < sorted.len()
            && sorted[j].hashed_slot == sorted[i].hashed_slot
            && sorted[j].hashed_addr == sorted[i].hashed_addr
        {
            j += 1;
        }
        let last = sorted[j - 1];
        if last.is_present() {
            sorted[write_idx] = last;
            write_idx += 1;
        }
        i = j;
    }
    sorted.truncate(write_idx);
}

fn cleanup_orphan_partition_files(dir: &Path, active_gens: &[u64; PARTITIONS]) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if !s.starts_with("part_") || !s.ends_with(".rdx") {
            continue;
        }
        // Expected format: part_{part_id:03}_g{gen:08}.rdx
        let body = &s[5..s.len() - 4];
        let Some((p_str, g_str)) = body.split_once("_g") else {
            continue;
        };
        if let (Ok(p), Ok(g)) = (p_str.parse::<usize>(), g_str.parse::<u64>())
            && p < PARTITIONS
            && active_gens[p] != g
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_primitives::keccak256;

    struct TempStoreDir(PathBuf);

    impl TempStoreDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(1);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "evmdb_radix_store_{tag}_{}_{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp store dir");
            Self(dir)
        }
    }

    impl Drop for TempStoreDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn slot_in_partition(part: u8, salt: u64) -> H256 {
        let mut h = keccak256(&[&[part], &salt.to_le_bytes()[..]].concat());
        h.0[0] = part;
        h
    }

    #[test]
    fn partitioned_batch_storage_matches_with_hints_across_all_256_partitions() {
        let tmp = TempStoreDir::new("partitioned_storage");
        let mut cfg = RadixConfig::new(&tmp.0);
        cfg.num_workers = 8;
        let store = EvmdbRadixStore::open(cfg).expect("open store");

        let addr_a = keccak256(b"contract_a");
        let addr_b = keccak256(b"contract_b");

        let mut l2_storage = Vec::with_capacity(PARTITIONS * 3);
        let mut query_keys = Vec::with_capacity(PARTITIONS * 5 + 64);
        let mut expected = Vec::with_capacity(PARTITIONS * 5 + 64);

        // Populate present, L0-overwritten, and L0-tombstoned L2 keys across all 256 partitions.
        for p in 0..PARTITIONS {
            let part = p as u8;
            let s_present = slot_in_partition(part, 1);
            let s_overwritten = slot_in_partition(part, 2);
            let s_tombstoned = slot_in_partition(part, 3);

            l2_storage.push(DiskStorageRecord::new(
                addr_a,
                s_present,
                U256::from_u64(10_000 + p as u64),
            ));
            l2_storage.push(DiskStorageRecord::new(
                addr_a,
                s_overwritten,
                U256::from_u64(20_000 + p as u64),
            ));
            l2_storage.push(DiskStorageRecord::new(
                addr_b,
                s_tombstoned,
                U256::from_u64(30_000 + p as u64),
            ));
        }

        store
            .bulk_ingest_accounts_and_storage(
                core::iter::empty(),
                l2_storage,
                100,
                keccak256(b"ckpt_100"),
                keccak256(b"root_100"),
                100,
            )
            .expect("bulk ingest");

        // Apply L0 overwrites, L0 tombstones, and L0-only inserts across all 256 partitions.
        for p in 0..PARTITIONS {
            let part = p as u8;
            let s_overwritten = slot_in_partition(part, 2);
            let s_tombstoned = slot_in_partition(part, 3);
            let s_l0_only = slot_in_partition(part, 5);

            store
                .put_storage_hashed(addr_a, s_overwritten, U256::from_u64(90_000 + p as u64))
                .expect("put l0 overwrite");
            store
                .put_storage_hashed(addr_b, s_tombstoned, U256::ZERO)
                .expect("put l0 tombstone");
            store
                .put_storage_hashed(addr_b, s_l0_only, U256::from_u64(50_000 + p as u64))
                .expect("put l0 only");
        }

        // Build interleaved query mix covering all 256 partitions in scrambled order.
        for step in 0..PARTITIONS {
            let p = (step * 73 + 19) % PARTITIONS;
            let part = p as u8;
            query_keys.push((addr_a, slot_in_partition(part, 1)));
            expected.push(Some(U256::from_u64(10_000 + p as u64)));

            query_keys.push((addr_a, slot_in_partition(part, 2)));
            expected.push(Some(U256::from_u64(90_000 + p as u64)));

            query_keys.push((addr_b, slot_in_partition(part, 3)));
            expected.push(None);

            query_keys.push((addr_a, slot_in_partition(part, 4)));
            expected.push(None);

            query_keys.push((addr_b, slot_in_partition(part, 5)));
            expected.push(Some(U256::from_u64(50_000 + p as u64)));
        }
        // Append duplicate present queries to verify intra-partition page deduplication.
        for p in 0..64usize {
            query_keys.push((addr_a, slot_in_partition(p as u8, 1)));
            expected.push(Some(U256::from_u64(10_000 + p as u64)));
        }

        // Empty batch sanity check.
        let (empty_vals, empty_hints) = store
            .get_batch_storage_partitioned(&[], true)
            .expect("empty batch");
        assert!(empty_vals.is_empty());
        assert!(empty_hints.is_empty());

        // Compare against reference get_batch_storage_with_hints.
        let baseline = store
            .get_batch_storage_with_hints(&query_keys)
            .expect("baseline batch");
        let baseline_vals: Vec<Option<U256>> = baseline.iter().map(|&(v, _)| v).collect();
        assert_eq!(baseline_vals, expected);

        let (vals_no_hints, hints_off) = store
            .get_batch_storage_partitioned(&query_keys, false)
            .expect("partitioned collect_hints=false");
        assert_eq!(vals_no_hints, baseline_vals);
        assert!(hints_off.is_empty());

        store.reset_stats();
        let (vals_with_hints, hints_on) = store
            .get_batch_storage_partitioned(&query_keys, true)
            .expect("partitioned collect_hints=true");
        assert_eq!(vals_with_hints, baseline_vals);

        let mut baseline_page_hints: HashMap<(u8, u32), PageRevealHint> = HashMap::new();
        for &(_, hint_opt) in &baseline {
            if let Some(hint) = hint_opt {
                baseline_page_hints.insert((hint.partition_id, hint.page_idx), hint);
            }
        }
        let mut partitioned_page_hints: HashMap<(u8, u32), PageRevealHint> = HashMap::new();
        for &(_, hint) in &hints_on {
            partitioned_page_hints.insert((hint.partition_id, hint.page_idx), hint);
        }
        assert_eq!(hints_on.len(), partitioned_page_hints.len());
        assert_eq!(partitioned_page_hints, baseline_page_hints);

        let st = store.stats();
        assert_eq!(st.l0_hits, (PARTITIONS * 3) as u64);
        assert!(st.nvme_pages_read >= PARTITIONS as u64);
        assert!(st.nvme_batches >= 1);

        // Verify active-fork fallback stays 100% bit-for-bit identical as well.
        let fork_slot = slot_in_partition(42, 1);
        let diff = ForkDiff {
            block_number: 101,
            storage: vec![(addr_a, fork_slot, U256::from_u64(777_777))],
            ..Default::default()
        };
        let fork_id = store
            .apply_fork_diff(ForkId::CANONICAL, diff)
            .expect("apply fork diff");
        store.set_active_fork(fork_id).expect("set active fork");

        let fork_baseline = store
            .get_batch_storage_with_hints(&query_keys)
            .expect("fork baseline");
        let fork_baseline_vals: Vec<Option<U256>> =
            fork_baseline.iter().map(|&(v, _)| v).collect();
        let (fork_part_vals, fork_part_hints_off) = store
            .get_batch_storage_partitioned(&query_keys, false)
            .expect("fork partitioned no hints");
        let (fork_part_vals_on, fork_part_hints_on) = store
            .get_batch_storage_partitioned(&query_keys, true)
            .expect("fork partitioned with hints");
        assert_eq!(fork_part_vals, fork_baseline_vals);
        assert!(fork_part_hints_off.is_empty());
        assert_eq!(fork_part_vals_on, fork_baseline_vals);
        assert!(!fork_part_hints_on.is_empty());
    }
}
