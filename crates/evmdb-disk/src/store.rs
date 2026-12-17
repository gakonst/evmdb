//! Zero-WAL Option B checkpointer, dual-slot superblock coordinator, batched `O_DIRECT`
//! multi-get, background non-blocking flush, leveled L1->L2 compaction with tombstone GC,
//! and k-way streaming range/prefix iteration.

use crate::batch_io::{ActiveIoBackend, BatchIoReader, MAX_IO_BATCH_SIZE};
use crate::index::{FingerprintIndex, SlabLocation, key_hash};
use crate::l0::{ForkId, ForkOverlayStack, KvOpt, L0Memtable, LookupState};
use crate::slab::{
    BulkSlabWriter, SectorLookup, SlabCursor, SlabEntry, SlabMeta, decode_large_entry,
    lookup_in_sector, open_slab, open_slab_trailer_only, slab_path, write_slab,
};
use crate::superblock::{DiskSuperblock, SlabDescriptor, sync_dir};
use core::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::thread::JoinHandle;
use tempodb_primitives::{Error, H256, Result, SECTOR_SIZE};

/// Configuration for `EvmdbDiskStore`.
#[derive(Debug, Clone)]
pub struct StoreConfig {
    /// Maximum 512 B `O_DIRECT` reads fired per single `io_uring` submission (default: 4096).
    pub max_batch_size: usize,
    /// Use `O_DIRECT` when opening slab files (default: true).
    pub o_direct: bool,
    /// Auto-trigger L1 -> L2 compaction once this many L1 slabs exist (0 disables auto-compaction).
    pub l1_compaction_trigger: usize,
    /// Spawn a dedicated background worker thread for non-blocking flush & compaction.
    pub background_worker: bool,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            max_batch_size: MAX_IO_BATCH_SIZE,
            o_direct: true,
            l1_compaction_trigger: 8,
            background_worker: true,
        }
    }
}

impl StoreConfig {
    /// Preset tuned for fast snapshot migration / bulk ingest:
    /// disables intermediate L1 -> L2 auto-compactions (`l1_compaction_trigger: 0`)
    /// and background worker threads (`background_worker: false`) so large L0 flushes
    /// or `EvmdbDiskStore::bulk_ingest_l2_slab` stream directly to NVMe without stalling.
    pub fn bulk_ingest() -> Self {
        Self {
            max_batch_size: MAX_IO_BATCH_SIZE,
            o_direct: true,
            l1_compaction_trigger: 0,
            background_worker: false,
        }
    }
}

/// Receipt returned after a durable checkpoint superblock flip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointReceipt {
    pub generation: u64,
    pub checkpoint_block: u64,
    pub checkpoint_hash: H256,
    pub state_root: H256,
    pub flushed_slab_id: Option<u64>,
    pub flushed_entries: u64,
    pub flushed_bytes: u64,
}

/// Statistics returned by leveled L1 -> L2 compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionStats {
    pub input_slabs: usize,
    pub output_slab_id: Option<u64>,
    pub live_entries: u64,
    pub tombstones_dropped: u64,
    pub bytes_written: u64,
    pub obsolete_slabs_gced: usize,
}

/// Point-in-time telemetry snapshot for `EvmdbDiskStore`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TelemetrySnapshot {
    pub cold_reads: u64,
    pub cold_read_bytes: u64,
    pub l0_hits: u64,
    pub fork_hits: u64,
    pub total_writes: u64,
    pub coalesced_writes: u64,
    pub flush_bytes_written: u64,
    pub compaction_bytes_written: u64,
    pub active_slabs: usize,
    pub l0_bytes: u64,
    pub index_bytes: usize,
}

impl TelemetrySnapshot {
    /// Ratio of total writes to unique (non-coalesced) writes. `>= 1.0`; higher means more
    /// multi-block DRAM coalescing before NVMe flush.
    pub fn write_coalescing_ratio(&self) -> f64 {
        let unique = self.total_writes.saturating_sub(self.coalesced_writes);
        if unique == 0 {
            1.0
        } else {
            self.total_writes as f64 / unique as f64
        }
    }
}

#[derive(Debug, Default)]
struct TelemetryCounters {
    cold_reads: AtomicU64,
    cold_read_bytes: AtomicU64,
    l0_hits: AtomicU64,
    fork_hits: AtomicU64,
    total_writes: AtomicU64,
    coalesced_writes: AtomicU64,
    flush_bytes_written: AtomicU64,
    compaction_bytes_written: AtomicU64,
}

#[derive(Debug)]
struct FrozenL0 {
    id: u64,
    mem: Arc<L0Memtable>,
}

#[derive(Debug)]
struct L0State {
    active: Arc<L0Memtable>,
    /// Ordered oldest -> newest; readers scan newest -> oldest.
    frozen: VecDeque<FrozenL0>,
    next_frozen_id: u64,
}

#[derive(Debug)]
struct DiskMetadata {
    superblock: DiskSuperblock,
    superblock_file: File,
    /// Active slabs indexed by `slab_id`.
    /// Compact trailer hashes are intentionally NOT retained permanently in RAM;
    /// surviving uncompacted L1 slab trailers are read on-the-fly during compaction.
    slabs: HashMap<u64, SlabMeta>,
}

#[derive(Debug)]
struct StoreInner {
    dir: PathBuf,
    config: StoreConfig,
    l0: RwLock<L0State>,
    forks: RwLock<ForkOverlayStack>,
    index: RwLock<FingerprintIndex>,
    meta: Mutex<DiskMetadata>,
    /// Serializes superblock-mutating flush jobs in submission order.
    flush_serial: Mutex<()>,
    /// Prevents concurrent L1->L2 compactions from overlapping.
    compact_serial: Mutex<()>,
    /// Shared-read by disk readers; exclusive-write briefly when unlinking GC'd slab files.
    slab_gc_lock: RwLock<()>,
    io: BatchIoReader,
    telemetry: TelemetryCounters,
}

enum BgJob {
    Flush {
        frozen_id: u64,
        frozen_mem: Arc<L0Memtable>,
        checkpoint_block: u64,
        checkpoint_hash: H256,
        state_root: H256,
        reply: mpsc::Sender<Result<CheckpointReceipt>>,
    },
    Compact,
    Barrier(mpsc::Sender<()>),
    Shutdown,
}

#[derive(Debug)]
struct BgWorker {
    tx: Mutex<Option<mpsc::Sender<BgJob>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

/// Handle returned by `EvmdbDiskStore::flush_checkpoint_async` to await background completion.
#[derive(Debug)]
pub struct FlushHandle {
    rx: mpsc::Receiver<Result<CheckpointReceipt>>,
}

impl FlushHandle {
    /// Block until the background checkpoint flush completes and return its receipt.
    pub fn wait(self) -> Result<CheckpointReceipt> {
        self.rx.recv().map_err(|_| Error::Closed)?
    }
}

/// Physical-limit on-disk NVMe KV & slab store (Zero-WAL Option B).
#[derive(Debug)]
pub struct EvmdbDiskStore {
    inner: Arc<StoreInner>,
    bg: Option<BgWorker>,
    bg_idle_cond: Arc<(Mutex<usize>, Condvar)>,
}

impl EvmdbDiskStore {
    /// Open or create an `EvmdbDiskStore` in `dir` with default configuration.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_config(dir, StoreConfig::default())
    }

    /// Open or create an `EvmdbDiskStore` in `dir` with explicit `StoreConfig`.
    pub fn open_with_config(dir: impl AsRef<Path>, config: StoreConfig) -> Result<Self> {
        let dir_path = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir_path).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "create evmdb-disk directory",
        })?;

        let (superblock, superblock_file) = DiskSuperblock::load_or_create(&dir_path)?;

        // Reopen every active slab referenced by the latest valid superblock and rebuild DRAM index.
        let total_entries: usize = superblock
            .slabs
            .iter()
            .map(|s| s.entry_count as usize)
            .sum();
        let mut index = FingerprintIndex::with_capacity(total_entries.max(64));
        let mut slabs = HashMap::with_capacity(superblock.slabs.len());
        let io = BatchIoReader::new(config.max_batch_size, config.o_direct);

        let mut active_ids = HashSet::with_capacity(superblock.slabs.len());
        for desc in &superblock.slabs {
            let (meta, entries) = open_slab(&dir_path, desc.slab_id)?;
            if meta.entry_count != desc.entry_count {
                return Err(Error::Corrupt("slab entry_count differs from superblock"));
            }
            index.insert_slab_entries(meta.slab_id, meta.level, &entries)?;
            drop(entries);
            io.register_slab(meta.slab_id, meta.path.clone())?;
            active_ids.insert(meta.slab_id);
            slabs.insert(meta.slab_id, meta);
        }

        // Crash-recovery cleanup: remove orphaned *.tmp files or unreferenced *.slab files.
        cleanup_orphaned_files(&dir_path, &active_ids);

        let inner = Arc::new(StoreInner {
            dir: dir_path,
            config: config.clone(),
            l0: RwLock::new(L0State {
                active: Arc::new(L0Memtable::new()),
                frozen: VecDeque::new(),
                next_frozen_id: 1,
            }),
            forks: RwLock::new(ForkOverlayStack::new()),
            index: RwLock::new(index),
            meta: Mutex::new(DiskMetadata {
                superblock,
                superblock_file,
                slabs,
            }),
            flush_serial: Mutex::new(()),
            compact_serial: Mutex::new(()),
            slab_gc_lock: RwLock::new(()),
            io,
            telemetry: TelemetryCounters::default(),
        });

        let bg_idle_cond = Arc::new((Mutex::new(0usize), Condvar::new()));
        let bg = if config.background_worker {
            let (tx, rx) = mpsc::channel::<BgJob>();
            let inner_bg = Arc::clone(&inner);
            let idle_bg = Arc::clone(&bg_idle_cond);
            let handle = std::thread::Builder::new()
                .name("evmdb-disk-bg".to_string())
                .spawn(move || background_loop(inner_bg, rx, idle_bg))
                .map_err(|e| Error::Io {
                    errno: e.raw_os_error().unwrap_or(5),
                    context: "spawn evmdb-disk background thread",
                })?;
            Some(BgWorker {
                tx: Mutex::new(Some(tx)),
                handle: Mutex::new(Some(handle)),
            })
        } else {
            None
        };

        Ok(Self {
            inner,
            bg,
            bg_idle_cond,
        })
    }

    #[inline]
    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }

    pub fn checkpoint_block(&self) -> u64 {
        self.inner
            .meta
            .lock()
            .map(|m| m.superblock.checkpoint_block)
            .unwrap_or(0)
    }

    pub fn checkpoint_hash(&self) -> H256 {
        self.inner
            .meta
            .lock()
            .map(|m| m.superblock.checkpoint_hash)
            .unwrap_or(H256::ZERO)
    }

    pub fn state_root(&self) -> H256 {
        self.inner
            .meta
            .lock()
            .map(|m| m.superblock.state_root)
            .unwrap_or(H256::ZERO)
    }

    pub fn superblock_generation(&self) -> u64 {
        self.inner
            .meta
            .lock()
            .map(|m| m.superblock.generation)
            .unwrap_or(0)
    }

    pub fn active_slab_descriptors(&self) -> Result<Vec<SlabDescriptor>> {
        let meta = self
            .inner
            .meta
            .lock()
            .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
        Ok(meta.superblock.slabs.clone())
    }

    pub fn active_io_backend(&self) -> Result<ActiveIoBackend> {
        self.inner.io.active_backend()
    }

    /// Snapshot live telemetry counters.
    pub fn telemetry(&self) -> TelemetrySnapshot {
        let l0_bytes = self
            .inner
            .l0
            .read()
            .map(|s| {
                let frozen_bytes: u64 = s.frozen.iter().map(|f| f.mem.dirty_bytes()).sum();
                s.active.dirty_bytes().saturating_add(frozen_bytes)
            })
            .unwrap_or(0);
        let active_slabs = self.inner.meta.lock().map(|m| m.slabs.len()).unwrap_or(0);
        let index_bytes = self.inner.index.read().map(|i| i.ram_bytes()).unwrap_or(0);
        let t = &self.inner.telemetry;
        TelemetrySnapshot {
            cold_reads: t.cold_reads.load(Ordering::Relaxed),
            cold_read_bytes: t.cold_read_bytes.load(Ordering::Relaxed),
            l0_hits: t.l0_hits.load(Ordering::Relaxed),
            fork_hits: t.fork_hits.load(Ordering::Relaxed),
            total_writes: t.total_writes.load(Ordering::Relaxed),
            coalesced_writes: t.coalesced_writes.load(Ordering::Relaxed),
            flush_bytes_written: t.flush_bytes_written.load(Ordering::Relaxed),
            compaction_bytes_written: t.compaction_bytes_written.load(Ordering::Relaxed),
            active_slabs,
            l0_bytes,
            index_bytes,
        }
    }

    // =========================================================================
    // Canonical L0 Writes
    // =========================================================================

    /// Write `(table_id, key) -> Some(value)` into canonical L0 memtable.
    #[inline]
    pub fn put(&self, table_id: u8, key: Vec<u8>, value: Vec<u8>) -> Result<()> {
        self.put_opt(table_id, key, Some(value))
    }

    /// Write a tombstone for `(table_id, key)` into canonical L0 memtable.
    #[inline]
    pub fn delete(&self, table_id: u8, key: Vec<u8>) -> Result<()> {
        self.put_opt(table_id, key, None)
    }

    /// Write `(table_id, key) -> Option<value>` (`None` = tombstone) into canonical L0.
    pub fn put_opt(&self, table_id: u8, key: Vec<u8>, value: Option<Vec<u8>>) -> Result<()> {
        let active = {
            let guard = self
                .inner
                .l0
                .read()
                .map_err(|_| Error::Corrupt("L0 read lock poisoned"))?;
            Arc::clone(&guard.active)
        };
        let coalesced = active.put(table_id, key, value)?;
        self.inner
            .telemetry
            .total_writes
            .fetch_add(1, Ordering::Relaxed);
        if coalesced {
            self.inner
                .telemetry
                .coalesced_writes
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Apply a batch of `(table_id, key, Option<value>)` mutations into canonical L0.
    pub fn put_batch(
        &self,
        entries: impl IntoIterator<Item = (u8, Vec<u8>, Option<Vec<u8>>)>,
    ) -> Result<()> {
        let active = {
            let guard = self
                .inner
                .l0
                .read()
                .map_err(|_| Error::Corrupt("L0 read lock poisoned"))?;
            Arc::clone(&guard.active)
        };
        let mut total = 0u64;
        let mut coalesced = 0u64;
        for (tid, k, v) in entries {
            total += 1;
            if active.put(tid, k, v)? {
                coalesced += 1;
            }
        }
        self.inner
            .telemetry
            .total_writes
            .fetch_add(total, Ordering::Relaxed);
        if coalesced > 0 {
            self.inner
                .telemetry
                .coalesced_writes
                .fetch_add(coalesced, Ordering::Relaxed);
        }
        Ok(())
    }

    // =========================================================================
    // EngineTree ForkOverlay API
    // =========================================================================

    /// Create an isolated fork branching off `parent_id` (`None` = canonical L0).
    pub fn create_fork(&self, parent_id: Option<ForkId>) -> Result<ForkId> {
        let mut forks = self
            .inner
            .forks
            .write()
            .map_err(|_| Error::Corrupt("forks write lock poisoned"))?;
        forks.create_fork(parent_id)
    }

    /// Write `(table_id, key) -> value` (`None` = tombstone) into `fork_id`.
    pub fn put_fork(
        &self,
        fork_id: ForkId,
        table_id: u8,
        key: Vec<u8>,
        value: Option<Vec<u8>>,
    ) -> Result<()> {
        let mut forks = self
            .inner
            .forks
            .write()
            .map_err(|_| Error::Corrupt("forks write lock poisoned"))?;
        forks.put_fork(fork_id, table_id, key, value)
    }

    /// Write a tombstone into `fork_id`.
    #[inline]
    pub fn delete_fork(&self, fork_id: ForkId, table_id: u8, key: Vec<u8>) -> Result<()> {
        self.put_fork(fork_id, table_id, key, None)
    }

    /// Read `(table_id, key)` as seen from `fork_id` (fork ancestry -> L0 -> disk slabs).
    pub fn get_fork(&self, fork_id: ForkId, table_id: u8, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let fork_res = {
            let forks = self
                .inner
                .forks
                .read()
                .map_err(|_| Error::Corrupt("forks read lock poisoned"))?;
            forks.get_fork(fork_id, table_id, key)?
        };
        match fork_res {
            LookupState::Present(v) => {
                self.inner
                    .telemetry
                    .fork_hits
                    .fetch_add(1, Ordering::Relaxed);
                Ok(Some(v))
            }
            LookupState::Tombstone => {
                self.inner
                    .telemetry
                    .fork_hits
                    .fetch_add(1, Ordering::Relaxed);
                Ok(None)
            }
            LookupState::Miss => self.get(table_id, key),
        }
    }

    /// Batched multi-get as seen from `fork_id`.
    pub fn get_batch_fork(
        &self,
        fork_id: ForkId,
        keys: &[(u8, &[u8])],
    ) -> Result<Vec<Option<Vec<u8>>>> {
        self.get_batch_internal(Some(fork_id), keys)
    }

    /// Promote `fork_id` (and any unpromoted ancestors) into canonical L0 in O(dirty).
    pub fn promote_fork(&self, fork_id: ForkId) -> Result<usize> {
        let active = {
            let guard = self
                .inner
                .l0
                .read()
                .map_err(|_| Error::Corrupt("L0 read lock poisoned"))?;
            Arc::clone(&guard.active)
        };
        let before_total = active.total_writes();
        let before_coal = active.coalesced_writes();
        let merged = {
            let mut forks = self
                .inner
                .forks
                .write()
                .map_err(|_| Error::Corrupt("forks write lock poisoned"))?;
            forks.promote_fork(fork_id, &active)?
        };
        let dt = active.total_writes().saturating_sub(before_total);
        let dc = active.coalesced_writes().saturating_sub(before_coal);
        self.inner
            .telemetry
            .total_writes
            .fetch_add(dt, Ordering::Relaxed);
        self.inner
            .telemetry
            .coalesced_writes
            .fetch_add(dc, Ordering::Relaxed);
        Ok(merged)
    }

    /// Drop `fork_id` (and any descendants) for O(1) free reorg.
    pub fn drop_fork(&self, fork_id: ForkId) -> Result<()> {
        let mut forks = self
            .inner
            .forks
            .write()
            .map_err(|_| Error::Corrupt("forks write lock poisoned"))?;
        forks.drop_fork(fork_id)
    }

    // =========================================================================
    // Point Reads & Batched O_DIRECT Multi-Get / Prewarm
    // =========================================================================

    /// Point lookup for `(table_id, key)`: checks active L0 -> frozen L0s -> DRAM
    /// fingerprint index -> 1.00x 512 B `O_DIRECT` NVMe read.
    pub fn get(&self, table_id: u8, key: &[u8]) -> Result<Option<Vec<u8>>> {
        if let Some(hit) = self.lookup_l0_chain(table_id, key)? {
            self.inner.telemetry.l0_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }

        // Pin active slabs against concurrent compaction unlink while probing + reading.
        let _gc_guard = self
            .inner
            .slab_gc_lock
            .read()
            .map_err(|_| Error::Corrupt("slab_gc_lock read poisoned"))?;

        let hash = key_hash(table_id, key);
        let mut cands = Vec::with_capacity(2);
        {
            let index = self
                .inner
                .index
                .read()
                .map_err(|_| Error::Corrupt("index read lock poisoned"))?;
            index.lookup_into(hash, &mut cands);
        }
        if cands.is_empty() {
            return Ok(None);
        }

        for cand in cands {
            let sector = self.inner.io.read_sector(cand.slab_id, cand.sector_idx)?;
            self.inner
                .telemetry
                .cold_reads
                .fetch_add(1, Ordering::Relaxed);
            self.inner
                .telemetry
                .cold_read_bytes
                .fetch_add(SECTOR_SIZE as u64, Ordering::Relaxed);

            match lookup_in_sector(&sector, table_id, key)? {
                SectorLookup::Found(val_opt) => return Ok(val_opt),
                SectorLookup::NotFound => continue,
                SectorLookup::LargeEntry {
                    total_sectors,
                    payload_bytes,
                    full_crc,
                } => {
                    let span = self.read_full_large_span(cand, &sector, total_sectors)?;
                    let (tid, k, v) = decode_large_entry(&span, payload_bytes, full_crc)?;
                    if tid == table_id && k.as_slice() == key {
                        return Ok(v);
                    }
                }
            }
        }
        Ok(None)
    }

    /// Batched multi-get / prewarm: resolves L0/overlay hits in RAM, gathers cold misses via
    /// the DRAM fingerprint index, and fires up to 4096 512 B `O_DIRECT` reads in ONE batched
    /// `UringIo` submission (with automatic `PreadIo` fallback).
    pub fn get_batch(&self, keys: &[(u8, &[u8])]) -> Result<Vec<Option<Vec<u8>>>> {
        self.get_batch_internal(None, keys)
    }

    /// Alias for `get_batch` tailored for prewarm pipelines.
    #[inline]
    pub fn prewarm(&self, keys: &[(u8, &[u8])]) -> Result<Vec<Option<Vec<u8>>>> {
        self.get_batch(keys)
    }

    fn get_batch_internal(
        &self,
        fork_id: Option<ForkId>,
        keys: &[(u8, &[u8])],
    ) -> Result<Vec<Option<Vec<u8>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut results: Vec<Option<Vec<u8>>> = vec![None; keys.len()];
        let mut unresolved: Vec<usize> = Vec::with_capacity(keys.len());

        // Phase 1: resolve fork overlay (if requested) in RAM.
        if let Some(fid) = fork_id {
            let forks = self
                .inner
                .forks
                .read()
                .map_err(|_| Error::Corrupt("forks read lock poisoned"))?;
            let mut fork_hits = 0u64;
            for (i, &(tid, k)) in keys.iter().enumerate() {
                match forks.get_fork(fid, tid, k)? {
                    LookupState::Present(v) => {
                        results[i] = Some(v);
                        fork_hits += 1;
                    }
                    LookupState::Tombstone => {
                        results[i] = None;
                        fork_hits += 1;
                    }
                    LookupState::Miss => unresolved.push(i),
                }
            }
            if fork_hits > 0 {
                self.inner
                    .telemetry
                    .fork_hits
                    .fetch_add(fork_hits, Ordering::Relaxed);
            }
        } else {
            unresolved.extend(0..keys.len());
        }

        if unresolved.is_empty() {
            return Ok(results);
        }

        // Phase 2: resolve active L0 + frozen L0s in RAM.
        let (active_l0, frozen_l0s) = {
            let guard = self
                .inner
                .l0
                .read()
                .map_err(|_| Error::Corrupt("L0 read lock poisoned"))?;
            let frozen: Vec<Arc<L0Memtable>> = guard
                .frozen
                .iter()
                .rev()
                .map(|f| Arc::clone(&f.mem))
                .collect();
            (Arc::clone(&guard.active), frozen)
        };

        let mut cold_indices: Vec<usize> = Vec::with_capacity(unresolved.len());
        let mut l0_hits = 0u64;
        'outer: for i in unresolved {
            let (tid, k) = keys[i];
            match active_l0.get(tid, k)? {
                LookupState::Present(v) => {
                    results[i] = Some(v);
                    l0_hits += 1;
                    continue 'outer;
                }
                LookupState::Tombstone => {
                    results[i] = None;
                    l0_hits += 1;
                    continue 'outer;
                }
                LookupState::Miss => {}
            }
            for fmem in &frozen_l0s {
                match fmem.get(tid, k)? {
                    LookupState::Present(v) => {
                        results[i] = Some(v);
                        l0_hits += 1;
                        continue 'outer;
                    }
                    LookupState::Tombstone => {
                        results[i] = None;
                        l0_hits += 1;
                        continue 'outer;
                    }
                    LookupState::Miss => {}
                }
            }
            cold_indices.push(i);
        }
        if l0_hits > 0 {
            self.inner
                .telemetry
                .l0_hits
                .fetch_add(l0_hits, Ordering::Relaxed);
        }
        if cold_indices.is_empty() {
            return Ok(results);
        }

        // Phase 3: probe DRAM fingerprint directory for all cold misses while pinning slabs.
        let _gc_guard = self
            .inner
            .slab_gc_lock
            .read()
            .map_err(|_| Error::Corrupt("slab_gc_lock read poisoned"))?;

        // Flat candidate pool eliminates per-key Vec heap allocations across 4096-key batches.
        struct PendingCold {
            key_idx: usize,
            cand_start: usize,
            cand_end: usize,
            next_cand: usize,
        }

        let mut cand_pool: Vec<SlabLocation> = Vec::with_capacity(cold_indices.len());
        let mut pending: Vec<PendingCold> = Vec::with_capacity(cold_indices.len());
        let mut scratch = Vec::with_capacity(4);
        {
            let index = self
                .inner
                .index
                .read()
                .map_err(|_| Error::Corrupt("index read lock poisoned"))?;
            for key_idx in cold_indices {
                let (tid, k) = keys[key_idx];
                let h = key_hash(tid, k);
                index.lookup_into(h, &mut scratch);
                if !scratch.is_empty() {
                    let cand_start = cand_pool.len();
                    cand_pool.extend_from_slice(&scratch);
                    let cand_end = cand_pool.len();
                    pending.push(PendingCold {
                        key_idx,
                        cand_start,
                        cand_end,
                        next_cand: cand_start,
                    });
                }
            }
        }

        // Phase 4: fire ONE batched zero-copy UringIo O_DIRECT submission for Round 0
        // (and rare collision fallback rounds if any key hits a 42+ bit fingerprint collision).
        let mut io_reqs: Vec<(u64, u32)> = Vec::with_capacity(pending.len());
        let mut large_followups: Vec<(usize, SlabLocation, [u8; SECTOR_SIZE], u16, u32, u32)> =
            Vec::new();
        while !pending.is_empty() {
            io_reqs.clear();
            large_followups.clear();
            for p in &pending {
                let loc = cand_pool[p.next_cand];
                io_reqs.push((loc.slab_id, loc.sector_idx));
            }

            let count = io_reqs.len() as u64;
            let mut next_round: Vec<PendingCold> = Vec::new();
            self.inner
                .io
                .visit_sectors_batch(&io_reqs, |req_i, sector| {
                    let p = &pending[req_i];
                    let (tid, k) = keys[p.key_idx];
                    let loc = cand_pool[p.next_cand];
                    match lookup_in_sector(sector, tid, k)? {
                        SectorLookup::Found(val_opt) => {
                            results[p.key_idx] = val_opt;
                        }
                        SectorLookup::NotFound => {
                            if p.next_cand + 1 < p.cand_end {
                                next_round.push(PendingCold {
                                    key_idx: p.key_idx,
                                    cand_start: p.cand_start,
                                    cand_end: p.cand_end,
                                    next_cand: p.next_cand + 1,
                                });
                            }
                        }
                        SectorLookup::LargeEntry {
                            total_sectors,
                            payload_bytes,
                            full_crc,
                        } => {
                            large_followups.push((
                                req_i,
                                loc,
                                *sector,
                                total_sectors,
                                payload_bytes,
                                full_crc,
                            ));
                        }
                    }
                    Ok(())
                })?;

            self.inner
                .telemetry
                .cold_reads
                .fetch_add(count, Ordering::Relaxed);
            self.inner
                .telemetry
                .cold_read_bytes
                .fetch_add(count * (SECTOR_SIZE as u64), Ordering::Relaxed);

            // Resolve any multi-sector large entries outside the ThreadIoState borrow.
            for (req_i, loc, sector0, total_sectors, payload_bytes, full_crc) in
                large_followups.drain(..)
            {
                let p = &pending[req_i];
                let (tid, k) = keys[p.key_idx];
                let span = self.read_full_large_span(loc, &sector0, total_sectors)?;
                let (etid, ek, ev) = decode_large_entry(&span, payload_bytes, full_crc)?;
                if etid == tid && ek.as_slice() == k {
                    results[p.key_idx] = ev;
                } else if p.next_cand + 1 < p.cand_end {
                    next_round.push(PendingCold {
                        key_idx: p.key_idx,
                        cand_start: p.cand_start,
                        cand_end: p.cand_end,
                        next_cand: p.next_cand + 1,
                    });
                }
            }

            pending = next_round;
        }

        Ok(results)
    }

    fn lookup_l0_chain(&self, table_id: u8, key: &[u8]) -> Result<Option<Option<Vec<u8>>>> {
        let (active, frozen) = {
            let guard = self
                .inner
                .l0
                .read()
                .map_err(|_| Error::Corrupt("L0 read lock poisoned"))?;
            let frozen: Vec<Arc<L0Memtable>> = guard
                .frozen
                .iter()
                .rev()
                .map(|f| Arc::clone(&f.mem))
                .collect();
            (Arc::clone(&guard.active), frozen)
        };
        match active.get(table_id, key)? {
            LookupState::Present(v) => return Ok(Some(Some(v))),
            LookupState::Tombstone => return Ok(Some(None)),
            LookupState::Miss => {}
        }
        for fmem in &frozen {
            match fmem.get(table_id, key)? {
                LookupState::Present(v) => return Ok(Some(Some(v))),
                LookupState::Tombstone => return Ok(Some(None)),
                LookupState::Miss => {}
            }
        }
        Ok(None)
    }

    fn read_full_large_span(
        &self,
        loc: SlabLocation,
        sector0: &[u8; SECTOR_SIZE],
        total_sectors: u16,
    ) -> Result<Vec<u8>> {
        let rem_sectors = (total_sectors as usize).saturating_sub(1);
        let mut span = Vec::with_capacity((total_sectors as usize) * SECTOR_SIZE);
        span.extend_from_slice(sector0);
        if rem_sectors > 0 {
            let tail =
                self.inner
                    .io
                    .read_sector_span(loc.slab_id, loc.sector_idx + 1, rem_sectors)?;
            self.inner
                .telemetry
                .cold_reads
                .fetch_add(1, Ordering::Relaxed);
            self.inner
                .telemetry
                .cold_read_bytes
                .fetch_add(tail.len() as u64, Ordering::Relaxed);
            span.extend_from_slice(&tail);
        }
        Ok(span)
    }

    // =========================================================================
    // Range / Prefix Iteration (Reth Cursors & Migration)
    // =========================================================================

    /// Streaming sorted iterator over `table_id` keys in `[start, end)` across L0 + L1/L2 slabs.
    pub fn scan_range(&self, table_id: u8, start: &[u8], end: Option<&[u8]>) -> Result<RangeIter> {
        self.scan_range_internal(None, table_id, start, end)
    }

    /// Streaming sorted iterator over all keys in `table_id` starting with `prefix`.
    pub fn scan_prefix(&self, table_id: u8, prefix: &[u8]) -> Result<RangeIter> {
        let end = prefix_exclusive_end(prefix);
        self.scan_range_internal(None, table_id, prefix, end.as_deref())
    }

    /// Streaming sorted iterator over every live key-value pair in `table_id`.
    pub fn scan_table(&self, table_id: u8) -> Result<RangeIter> {
        self.scan_range_internal(None, table_id, &[], None)
    }

    /// Streaming sorted range iterator layered with `fork_id`.
    pub fn scan_range_fork(
        &self,
        fork_id: ForkId,
        table_id: u8,
        start: &[u8],
        end: Option<&[u8]>,
    ) -> Result<RangeIter> {
        self.scan_range_internal(Some(fork_id), table_id, start, end)
    }

    /// Streaming sorted prefix iterator layered with `fork_id`.
    pub fn scan_prefix_fork(
        &self,
        fork_id: ForkId,
        table_id: u8,
        prefix: &[u8],
    ) -> Result<RangeIter> {
        let end = prefix_exclusive_end(prefix);
        self.scan_range_internal(Some(fork_id), table_id, prefix, end.as_deref())
    }

    fn scan_range_internal(
        &self,
        fork_id: Option<ForkId>,
        table_id: u8,
        start: &[u8],
        end: Option<&[u8]>,
    ) -> Result<RangeIter> {
        let mut sources: Vec<MergeSource> = Vec::new();

        // Priority 0: fork overlay (if any).
        if let Some(fid) = fork_id {
            let entries = {
                let forks = self
                    .inner
                    .forks
                    .read()
                    .map_err(|_| Error::Corrupt("forks read lock poisoned"))?;
                forks.collect_range_fork(fid, table_id, start, end)?
            };
            if !entries.is_empty() {
                sources.push(MergeSource::Memory(entries.into_iter()));
            }
        }

        // Priority 1..: active L0 then frozen L0s newest-to-oldest.
        let (active_l0, frozen_l0s) = {
            let guard = self
                .inner
                .l0
                .read()
                .map_err(|_| Error::Corrupt("L0 read lock poisoned"))?;
            let frozen: Vec<Arc<L0Memtable>> = guard
                .frozen
                .iter()
                .rev()
                .map(|f| Arc::clone(&f.mem))
                .collect();
            (Arc::clone(&guard.active), frozen)
        };

        let active_entries = active_l0.collect_range(table_id, start, end)?;
        if !active_entries.is_empty() {
            sources.push(MergeSource::Memory(active_entries.into_iter()));
        }
        for fmem in &frozen_l0s {
            let fe = fmem.collect_range(table_id, start, end)?;
            if !fe.is_empty() {
                sources.push(MergeSource::Memory(fe.into_iter()));
            }
        }

        // Remaining priorities: active slabs ordered newest-first (level ASC, slab_id DESC).
        {
            let _gc_guard = self
                .inner
                .slab_gc_lock
                .read()
                .map_err(|_| Error::Corrupt("slab_gc_lock read poisoned"))?;
            let mut slab_metas: Vec<SlabMeta> = {
                let meta = self
                    .inner
                    .meta
                    .lock()
                    .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
                meta.slabs.values().cloned().collect()
            };
            slab_metas.sort_unstable_by(|a, b| {
                a.level
                    .cmp(&b.level)
                    .then_with(|| b.slab_id.cmp(&a.slab_id))
            });
            for sm in slab_metas {
                let cursor = SlabCursor::open_range(&sm, table_id, start, end)?;
                sources.push(MergeSource::Slab(cursor));
            }
        }

        RangeIter::new(sources)
    }

    // =========================================================================
    // Zero-WAL Option B Checkpointer & Leveled L1 -> L2 Compaction
    // =========================================================================

    /// Synchronous Zero-WAL checkpoint flush.
    ///
    /// Hard invariant (Static Files = WAL): refuses with `Error::InvalidInput` if
    /// `checkpoint_block > static_file_tip`.
    /// Otherwise freezes L0, writes an immutable sorted L1 slab, `fsync`s slab + dir,
    /// updates the DRAM fingerprint index, and atomically flips the alternating 4 KiB
    /// `evmdb.superblock` slot + `fsync`s.
    pub fn flush_checkpoint(
        &self,
        checkpoint_block: u64,
        checkpoint_hash: H256,
        state_root: H256,
        static_file_tip: u64,
    ) -> Result<CheckpointReceipt> {
        if checkpoint_block > static_file_tip {
            return Err(Error::InvalidInput(
                "checkpoint_block exceeds static_file_tip (Static Files = WAL invariant)",
            ));
        }
        let (frozen_id, frozen_mem) = freeze_active_l0(&self.inner)?;
        let receipt = execute_flush(
            &self.inner,
            frozen_id,
            frozen_mem,
            checkpoint_block,
            checkpoint_hash,
            state_root,
        )?;
        self.maybe_trigger_compaction();
        Ok(receipt)
    }

    /// Non-blocking background checkpoint flush.
    ///
    /// Validates the Static Files = WAL invariant synchronously, freezes active L0 so new
    /// writes immediately proceed in a fresh L0 without stalling, and dispatches slab write
    /// + superblock flip to the background worker thread.
    pub fn flush_checkpoint_async(
        &self,
        checkpoint_block: u64,
        checkpoint_hash: H256,
        state_root: H256,
        static_file_tip: u64,
    ) -> Result<FlushHandle> {
        if checkpoint_block > static_file_tip {
            return Err(Error::InvalidInput(
                "checkpoint_block exceeds static_file_tip (Static Files = WAL invariant)",
            ));
        }
        let (frozen_id, frozen_mem) = freeze_active_l0(&self.inner)?;
        let (reply_tx, reply_rx) = mpsc::channel();

        if let Some(ref bg) = self.bg {
            let guard = bg
                .tx
                .lock()
                .map_err(|_| Error::Corrupt("bg tx lock poisoned"))?;
            if let Some(ref tx) = *guard {
                self.inc_bg_pending();
                tx.send(BgJob::Flush {
                    frozen_id,
                    frozen_mem,
                    checkpoint_block,
                    checkpoint_hash,
                    state_root,
                    reply: reply_tx,
                })
                .map_err(|_| Error::Closed)?;
                return Ok(FlushHandle { rx: reply_rx });
            }
        }

        // No background thread configured -> run inline and deliver through handle.
        let res = execute_flush(
            &self.inner,
            frozen_id,
            frozen_mem,
            checkpoint_block,
            checkpoint_hash,
            state_root,
        );
        let _ = reply_tx.send(res);
        self.maybe_trigger_compaction();
        Ok(FlushHandle { rx: reply_rx })
    }

    /// Streaming sorted bulk-ingest directly into an immutable level-2 slab file.
    ///
    /// Bypasses L0 memtable buffering and intermediate L1 -> L2 compactions entirely:
    /// streams strictly sorted `(table_id, key, Option<value>)` entries directly through
    /// `BulkSlabWriter` into a level-2 slab file, registers it with the DRAM fingerprint
    /// index (immediately freeing temporary trailer hashes), and flips the superblock ONCE.
    ///
    /// Enforces the Static Files = WAL invariant (`checkpoint_block <= static_file_tip`).
    pub fn bulk_ingest_l2_slab<I>(
        &self,
        entries: I,
        checkpoint_block: u64,
        checkpoint_hash: H256,
        state_root: H256,
        static_file_tip: u64,
    ) -> Result<CheckpointReceipt>
    where
        I: IntoIterator<Item = SlabEntry>,
    {
        if checkpoint_block > static_file_tip {
            return Err(Error::InvalidInput(
                "checkpoint_block exceeds static_file_tip (Static Files = WAL invariant)",
            ));
        }

        let _serial = self
            .inner
            .flush_serial
            .lock()
            .map_err(|_| Error::Corrupt("flush_serial lock poisoned"))?;

        let mut iter = entries.into_iter();
        let Some(first) = iter.next() else {
            let generation = {
                let mut meta = self
                    .inner
                    .meta
                    .lock()
                    .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
                let mut next_sb = meta.superblock.clone();
                next_sb.generation = next_sb.generation.saturating_add(1);
                next_sb.checkpoint_block = checkpoint_block;
                next_sb.checkpoint_hash = checkpoint_hash;
                next_sb.state_root = state_root;
                next_sb.write_slot_and_sync(&meta.superblock_file)?;
                meta.superblock = next_sb;
                meta.superblock.generation
            };
            return Ok(CheckpointReceipt {
                generation,
                checkpoint_block,
                checkpoint_hash,
                state_root,
                flushed_slab_id: None,
                flushed_entries: 0,
                flushed_bytes: 0,
            });
        };

        // Reserve monotonic slab_id outside the write loop.
        let slab_id = {
            let mut meta = self
                .inner
                .meta
                .lock()
                .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
            let id = meta.superblock.next_slab_id;
            meta.superblock.next_slab_id = id
                .checked_add(1)
                .ok_or(Error::InvalidConfig("slab_id overflow"))?;
            id
        };

        let expected = iter.size_hint().0.saturating_add(1);
        let mut writer = BulkSlabWriter::create_with_capacity(
            &self.inner.dir,
            slab_id,
            2,
            checkpoint_block,
            expected,
        )?;
        writer.push(first.0, &first.1, first.2.as_deref())?;
        for (table_id, key, value) in iter {
            writer.push(table_id, &key, value.as_deref())?;
        }
        let written = writer.finish()?;

        let flushed_entries = written.meta.entry_count;
        let flushed_bytes = written.meta.file_size;
        self.inner
            .telemetry
            .flush_bytes_written
            .fetch_add(flushed_bytes, Ordering::Relaxed);

        // Register slab with IO reader & DRAM fingerprint index, then immediately drop
        // index_entries so permanent RAM holds ONLY the compact 8 B/slot FingerprintIndex.
        self.inner
            .io
            .register_slab(slab_id, written.meta.path.clone())?;
        {
            let mut index = self
                .inner
                .index
                .write()
                .map_err(|_| Error::Corrupt("index write lock poisoned"))?;
            index.insert_slab_entries(slab_id, 2, &written.index_entries)?;
        }
        drop(written.index_entries);

        // Flip alternating superblock slot ONCE.
        let generation = {
            let mut meta = self
                .inner
                .meta
                .lock()
                .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
            let mut next_sb = meta.superblock.clone();
            next_sb.generation = next_sb.generation.saturating_add(1);
            next_sb.checkpoint_block = checkpoint_block;
            next_sb.checkpoint_hash = checkpoint_hash;
            next_sb.state_root = state_root;
            next_sb.slabs.push(written.meta.descriptor());
            next_sb.write_slot_and_sync(&meta.superblock_file)?;
            meta.superblock = next_sb;
            meta.slabs.insert(slab_id, written.meta);
            meta.superblock.generation
        };

        Ok(CheckpointReceipt {
            generation,
            checkpoint_block,
            checkpoint_hash,
            state_root,
            flushed_slab_id: Some(slab_id),
            flushed_entries,
            flushed_bytes,
        })
    }

    /// Synchronously compact all current L1 + L2 slabs into a single bottom-level L2 slab,
    /// dropping tombstones, atomically swapping the DRAM fingerprint index + superblock,
    /// and garbage-collecting obsolete slab files after the superblock flip.
    pub fn compact_l1_to_l2(&self) -> Result<Option<CompactionStats>> {
        execute_compaction(&self.inner)
    }

    /// Trigger a non-blocking background L1 -> L2 compaction.
    pub fn schedule_compaction(&self) -> Result<()> {
        if let Some(ref bg) = self.bg {
            let guard = bg
                .tx
                .lock()
                .map_err(|_| Error::Corrupt("bg tx lock poisoned"))?;
            if let Some(ref tx) = *guard {
                self.inc_bg_pending();
                tx.send(BgJob::Compact).map_err(|_| Error::Closed)?;
                return Ok(());
            }
        }
        let _ = execute_compaction(&self.inner)?;
        Ok(())
    }

    /// Wait until all previously queued background flush & compaction jobs have completed.
    pub fn wait_background(&self) -> Result<()> {
        if let Some(ref bg) = self.bg {
            let (tx_done, rx_done) = mpsc::channel();
            {
                let guard = bg
                    .tx
                    .lock()
                    .map_err(|_| Error::Corrupt("bg tx lock poisoned"))?;
                if let Some(ref tx) = *guard {
                    tx.send(BgJob::Barrier(tx_done))
                        .map_err(|_| Error::Closed)?;
                } else {
                    return Ok(());
                }
            }
            rx_done.recv().map_err(|_| Error::Closed)?;
        }
        Ok(())
    }

    fn inc_bg_pending(&self) {
        if let Ok(mut pending) = self.bg_idle_cond.0.lock() {
            *pending += 1;
        }
    }

    fn maybe_trigger_compaction(&self) {
        let trigger = self.inner.config.l1_compaction_trigger;
        if trigger == 0 {
            return;
        }
        let l1_count = self
            .inner
            .meta
            .lock()
            .map(|m| m.slabs.values().filter(|s| s.level == 1).count())
            .unwrap_or(0);
        if l1_count >= trigger {
            let _ = self.schedule_compaction();
        }
    }
}

impl Drop for EvmdbDiskStore {
    fn drop(&mut self) {
        if let Some(ref bg) = self.bg {
            if let Ok(mut tx_guard) = bg.tx.lock()
                && let Some(tx) = tx_guard.take()
            {
                let _ = tx.send(BgJob::Shutdown);
            }
            if let Ok(mut h_guard) = bg.handle.lock()
                && let Some(handle) = h_guard.take()
            {
                let _ = handle.join();
            }
        }
    }
}

fn freeze_active_l0(inner: &StoreInner) -> Result<(u64, Arc<L0Memtable>)> {
    let mut guard = inner
        .l0
        .write()
        .map_err(|_| Error::Corrupt("L0 write lock poisoned"))?;
    let frozen_mem = core::mem::replace(&mut guard.active, Arc::new(L0Memtable::new()));
    let id = guard.next_frozen_id;
    guard.next_frozen_id += 1;
    guard.frozen.push_back(FrozenL0 {
        id,
        mem: Arc::clone(&frozen_mem),
    });
    Ok((id, frozen_mem))
}

fn remove_frozen_l0(inner: &StoreInner, frozen_id: u64) -> Result<()> {
    let mut guard = inner
        .l0
        .write()
        .map_err(|_| Error::Corrupt("L0 write lock poisoned"))?;
    if let Some(pos) = guard.frozen.iter().position(|f| f.id == frozen_id) {
        guard.frozen.remove(pos);
    }
    Ok(())
}

fn execute_flush(
    inner: &StoreInner,
    frozen_id: u64,
    frozen_mem: Arc<L0Memtable>,
    checkpoint_block: u64,
    checkpoint_hash: H256,
    state_root: H256,
) -> Result<CheckpointReceipt> {
    let _serial = inner
        .flush_serial
        .lock()
        .map_err(|_| Error::Corrupt("flush_serial lock poisoned"))?;

    let sorted = frozen_mem.snapshot_sorted()?;
    if sorted.is_empty() {
        let generation = {
            let mut meta = inner
                .meta
                .lock()
                .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
            let mut next_sb = meta.superblock.clone();
            next_sb.generation = next_sb.generation.saturating_add(1);
            next_sb.checkpoint_block = checkpoint_block;
            next_sb.checkpoint_hash = checkpoint_hash;
            next_sb.state_root = state_root;
            next_sb.write_slot_and_sync(&meta.superblock_file)?;
            meta.superblock = next_sb;
            meta.superblock.generation
        };
        remove_frozen_l0(inner, frozen_id)?;
        return Ok(CheckpointReceipt {
            generation,
            checkpoint_block,
            checkpoint_hash,
            state_root,
            flushed_slab_id: None,
            flushed_entries: 0,
            flushed_bytes: 0,
        });
    }

    // Reserve monotonic slab_id before writing the immutable L1 slab outside the meta lock.
    let slab_id = {
        let mut meta = inner
            .meta
            .lock()
            .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
        let id = meta.superblock.next_slab_id;
        meta.superblock.next_slab_id = id
            .checked_add(1)
            .ok_or(Error::InvalidConfig("slab_id overflow"))?;
        id
    };

    let written = write_slab(
        &inner.dir,
        slab_id,
        1,
        checkpoint_block,
        sorted.into_iter().map(|e| (e.table_id, e.key, e.value)),
    )?;
    let flushed_entries = written.meta.entry_count;
    let flushed_bytes = written.meta.file_size;
    inner
        .telemetry
        .flush_bytes_written
        .fetch_add(flushed_bytes, Ordering::Relaxed);

    // Register slab file with IO reader & DRAM index BEFORE flipping superblock + dropping frozen L0.
    inner.io.register_slab(slab_id, written.meta.path.clone())?;
    {
        let mut index = inner
            .index
            .write()
            .map_err(|_| Error::Corrupt("index write lock poisoned"))?;
        index.insert_slab_entries(slab_id, 1, &written.index_entries)?;
    }
    drop(written.index_entries);

    let generation = {
        let mut meta = inner
            .meta
            .lock()
            .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
        let mut next_sb = meta.superblock.clone();
        next_sb.generation = next_sb.generation.saturating_add(1);
        next_sb.checkpoint_block = checkpoint_block;
        next_sb.checkpoint_hash = checkpoint_hash;
        next_sb.state_root = state_root;
        next_sb.slabs.push(written.meta.descriptor());
        next_sb.write_slot_and_sync(&meta.superblock_file)?;
        meta.superblock = next_sb;
        meta.slabs.insert(slab_id, written.meta);
        meta.superblock.generation
    };

    // Only remove frozen L0 once the slab is indexed and superblock is durably flipped.
    remove_frozen_l0(inner, frozen_id)?;

    Ok(CheckpointReceipt {
        generation,
        checkpoint_block,
        checkpoint_hash,
        state_root,
        flushed_slab_id: Some(slab_id),
        flushed_entries,
        flushed_bytes,
    })
}

fn execute_compaction(inner: &StoreInner) -> Result<Option<CompactionStats>> {
    let _compact_guard = inner
        .compact_serial
        .lock()
        .map_err(|_| Error::Corrupt("compact_serial lock poisoned"))?;

    // Snapshot all current L1 + L2 slabs for bottom-level compaction (drops all tombstones!).
    let (input_metas, compacted_ids, checkpoint_block, new_slab_id) = {
        let mut meta = inner
            .meta
            .lock()
            .map_err(|_| Error::Corrupt("meta lock poisoned"))?;
        let has_l1 = meta.slabs.values().any(|s| s.level == 1);
        let l2_count = meta.slabs.values().filter(|s| s.level == 2).count();
        if !has_l1 && l2_count <= 1 {
            return Ok(None);
        }
        let mut metas: Vec<SlabMeta> = meta.slabs.values().cloned().collect();
        // Order newest first: L1 before L2, then slab_id DESC.
        metas.sort_unstable_by(|a, b| {
            a.level
                .cmp(&b.level)
                .then_with(|| b.slab_id.cmp(&a.slab_id))
        });
        let ids: HashSet<u64> = metas.iter().map(|m| m.slab_id).collect();
        let cp_block = meta.superblock.checkpoint_block;
        let next_id = meta.superblock.next_slab_id;
        meta.superblock.next_slab_id = next_id
            .checked_add(1)
            .ok_or(Error::InvalidConfig("slab_id overflow"))?;
        (metas, ids, cp_block, next_id)
    };

    let input_slabs = input_metas.len();
    let mut cursors: Vec<SlabCursor> = Vec::with_capacity(input_slabs);
    for sm in &input_metas {
        cursors.push(SlabCursor::open_all(sm)?);
    }

    // Stream k-way merge across all input slabs directly into the new compacted L2 slab
    // (dropping tombstones without materializing the entire DB in RAM).
    let (written_opt, tombstones_dropped) =
        stream_kway_merge_into_l2(&inner.dir, new_slab_id, checkpoint_block, &mut cursors)?;

    if let Some(ref w) = written_opt {
        inner
            .telemetry
            .compaction_bytes_written
            .fetch_add(w.meta.file_size, Ordering::Relaxed);
        inner
            .io
            .register_slab(w.meta.slab_id, w.meta.path.clone())?;
    }

    let live_entries = written_opt.as_ref().map_or(0, |w| w.meta.entry_count);
    let bytes_written = written_opt.as_ref().map_or(0, |w| w.meta.file_size);
    let output_slab_id = written_opt.as_ref().map(|w| w.meta.slab_id);

    // Commit compaction atomically: build fresh consolidated FingerprintIndex for
    // (any L1 slabs flushed concurrently during compaction + new L2 slab) by reading
    // compact slab trailers on-the-fly from disk, flip superblock, swap index, then GC
    // obsolete slabs after superblock flip.
    let obsolete_paths: Vec<(u64, PathBuf)> = {
        let mut meta = inner
            .meta
            .lock()
            .map_err(|_| Error::Corrupt("meta lock poisoned"))?;

        let mut surviving_descs: Vec<SlabDescriptor> = Vec::new();
        let mut total_entries = live_entries as usize;
        for desc in &meta.superblock.slabs {
            if !compacted_ids.contains(&desc.slab_id) {
                surviving_descs.push(*desc);
                total_entries = total_entries.saturating_add(desc.entry_count as usize);
            }
        }
        if let Some(ref w) = written_opt {
            surviving_descs.push(w.meta.descriptor());
        }

        // Build consolidated 1-segment FingerprintIndex without retaining trailer hashes in RAM.
        let mut new_index = FingerprintIndex::with_capacity(total_entries.max(64));
        if let Some(ref w) = written_opt {
            new_index.insert_slab_entries(w.meta.slab_id, 2, &w.index_entries)?;
        }
        for desc in &surviving_descs {
            if Some(desc.slab_id) == output_slab_id {
                continue;
            }
            let entries = open_slab_trailer_only(&inner.dir, desc.slab_id)?;
            if entries.len() as u64 != desc.entry_count {
                return Err(Error::Corrupt(
                    "surviving slab trailer entry_count differs from superblock",
                ));
            }
            new_index.insert_slab_entries(desc.slab_id, desc.level, &entries)?;
        }

        // Flip alternating superblock slot + fsync FIRST (crash-safe commit point).
        let mut next_sb = meta.superblock.clone();
        next_sb.generation = next_sb.generation.saturating_add(1);
        next_sb.slabs = surviving_descs;
        next_sb.write_slot_and_sync(&meta.superblock_file)?;
        meta.superblock = next_sb;

        // Swap DRAM fingerprint index atomically.
        {
            let mut idx_guard = inner
                .index
                .write()
                .map_err(|_| Error::Corrupt("index write lock poisoned"))?;
            *idx_guard = new_index;
        }

        // Update active metadata maps and collect obsolete slab paths for post-flip GC.
        let mut obsolete = Vec::with_capacity(compacted_ids.len());
        for &old_id in &compacted_ids {
            if let Some(old_meta) = meta.slabs.remove(&old_id) {
                obsolete.push((old_id, old_meta.path));
            }
        }
        if let Some(w) = written_opt {
            let sid = w.meta.slab_id;
            meta.slabs.insert(sid, w.meta);
        }
        obsolete
    };

    // Wait for any in-flight disk readers referencing obsolete slabs, then unregister & unlink.
    let obsolete_ids: Vec<u64> = obsolete_paths.iter().map(|(id, _)| *id).collect();
    let mut gced = 0usize;
    {
        let _gc_exclusive = inner
            .slab_gc_lock
            .write()
            .map_err(|_| Error::Corrupt("slab_gc_lock write poisoned"))?;
        inner.io.unregister_slabs(&obsolete_ids)?;
        for (_, path) in &obsolete_paths {
            if std::fs::remove_file(path).is_ok() {
                gced += 1;
            }
        }
        let _ = sync_dir(&inner.dir);
    }

    Ok(Some(CompactionStats {
        input_slabs,
        output_slab_id,
        live_entries,
        tombstones_dropped,
        bytes_written,
        obsolete_slabs_gced: gced,
    }))
}

#[derive(Eq, PartialEq)]
struct CompactionHeapItem {
    table_id: u8,
    key: Vec<u8>,
    priority: usize,
    value: Option<Vec<u8>>,
}

impl Ord for CompactionHeapItem {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.table_id
            .cmp(&other.table_id)
            .then_with(|| self.key.cmp(&other.key))
            .then_with(|| self.priority.cmp(&other.priority))
    }
}

impl PartialOrd for CompactionHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

fn stream_kway_merge_into_l2(
    dir: &Path,
    slab_id: u64,
    checkpoint_block: u64,
    cursors: &mut [SlabCursor],
) -> Result<(Option<crate::slab::WrittenSlab>, u64)> {
    let mut heap: BinaryHeap<Reverse<CompactionHeapItem>> = BinaryHeap::new();
    for (prio, cur) in cursors.iter_mut().enumerate() {
        if let Some((tid, k, v)) = cur.next_entry()? {
            heap.push(Reverse(CompactionHeapItem {
                table_id: tid,
                key: k,
                priority: prio,
                value: v,
            }));
        }
    }

    let mut writer: Option<BulkSlabWriter> = None;
    let mut tombstones_dropped = 0u64;

    while let Some(Reverse(winner)) = heap.pop() {
        if let Some((ntid, nk, nv)) = cursors[winner.priority].next_entry()? {
            heap.push(Reverse(CompactionHeapItem {
                table_id: ntid,
                key: nk,
                priority: winner.priority,
                value: nv,
            }));
        }

        // Discard all shadowed lower-priority versions of the exact same (table_id, key).
        while let Some(Reverse(top)) = heap.peek() {
            if top.table_id == winner.table_id && top.key == winner.key {
                let Some(Reverse(dup)) = heap.pop() else {
                    break;
                };
                if let Some((ntid, nk, nv)) = cursors[dup.priority].next_entry()? {
                    heap.push(Reverse(CompactionHeapItem {
                        table_id: ntid,
                        key: nk,
                        priority: dup.priority,
                        value: nv,
                    }));
                }
            } else {
                break;
            }
        }

        match winner.value {
            Some(v) => {
                let w = match writer.as_mut() {
                    Some(w) => w,
                    None => {
                        writer = Some(BulkSlabWriter::create(dir, slab_id, 2, checkpoint_block)?);
                        writer.as_mut().ok_or(Error::Closed)?
                    }
                };
                w.push(winner.table_id, &winner.key, Some(&v))?;
            }
            None => tombstones_dropped += 1,
        }
    }

    let written_opt = match writer {
        Some(w) => Some(w.finish()?),
        None => None,
    };
    Ok((written_opt, tombstones_dropped))
}

fn background_loop(
    inner: Arc<StoreInner>,
    rx: mpsc::Receiver<BgJob>,
    idle_cond: Arc<(Mutex<usize>, Condvar)>,
) {
    while let Ok(job) = rx.recv() {
        match job {
            BgJob::Flush {
                frozen_id,
                frozen_mem,
                checkpoint_block,
                checkpoint_hash,
                state_root,
                reply,
            } => {
                let res = execute_flush(
                    &inner,
                    frozen_id,
                    frozen_mem,
                    checkpoint_block,
                    checkpoint_hash,
                    state_root,
                );
                let trigger = inner.config.l1_compaction_trigger;
                let need_compact = res.is_ok()
                    && trigger > 0
                    && inner
                        .meta
                        .lock()
                        .map(|m| m.slabs.values().filter(|s| s.level == 1).count() >= trigger)
                        .unwrap_or(false);
                let _ = reply.send(res);
                if need_compact {
                    let _ = execute_compaction(&inner);
                }
                dec_bg_pending(&idle_cond);
            }
            BgJob::Compact => {
                let _ = execute_compaction(&inner);
                dec_bg_pending(&idle_cond);
            }
            BgJob::Barrier(done) => {
                let _ = done.send(());
            }
            BgJob::Shutdown => break,
        }
    }
}

fn dec_bg_pending(idle_cond: &(Mutex<usize>, Condvar)) {
    if let Ok(mut pending) = idle_cond.0.lock() {
        *pending = pending.saturating_sub(1);
        if *pending == 0 {
            idle_cond.1.notify_all();
        }
    }
}

fn cleanup_orphaned_files(dir: &Path, active_ids: &HashSet<u64>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut removed_any = false;
    for entry in rd.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.ends_with(".tmp") {
            let _ = std::fs::remove_file(entry.path());
            removed_any = true;
            continue;
        }
        if let Some(hex) = name_str
            .strip_prefix("slab_")
            .and_then(|s| s.strip_suffix(".slab"))
            && let Ok(id) = u64::from_str_radix(hex, 16)
            && !active_ids.contains(&id)
        {
            let _ = std::fs::remove_file(entry.path());
            removed_any = true;
        }
    }
    if removed_any {
        let _ = sync_dir(dir);
    }
}

/// Compute the exclusive upper bound for a lexicographic prefix scan, or `None` if unbounded.
fn prefix_exclusive_end(prefix: &[u8]) -> Option<Vec<u8>> {
    for i in (0..prefix.len()).rev() {
        if prefix[i] < 0xFF {
            let mut end = prefix[..=i].to_vec();
            end[i] += 1;
            return Some(end);
        }
    }
    None
}

// =============================================================================
// Streaming K-Way Merge Range Iterator
// =============================================================================

#[derive(Debug)]
enum MergeSource {
    Memory(std::vec::IntoIter<(Vec<u8>, Option<Vec<u8>>)>),
    Slab(SlabCursor),
}

impl MergeSource {
    fn next_entry(&mut self) -> Result<Option<KvOpt>> {
        match self {
            Self::Memory(it) => Ok(it.next()),
            Self::Slab(cur) => Ok(cur.next_entry()?.map(|(_, k, v)| (k, v))),
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
struct RangeHeapItem {
    key: Vec<u8>,
    priority: usize,
    value: Option<Vec<u8>>,
}

impl Ord for RangeHeapItem {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.key
            .cmp(&other.key)
            .then_with(|| self.priority.cmp(&other.priority))
    }
}

impl PartialOrd for RangeHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

/// Streaming k-way merge iterator over a single table's key range across fork/L0/L1/L2 tiers.
#[derive(Debug)]
pub struct RangeIter {
    sources: Vec<MergeSource>,
    heap: BinaryHeap<Reverse<RangeHeapItem>>,
    failed: bool,
}

impl RangeIter {
    fn new(mut sources: Vec<MergeSource>) -> Result<Self> {
        let mut heap = BinaryHeap::with_capacity(sources.len());
        for (prio, src) in sources.iter_mut().enumerate() {
            if let Some((k, v)) = src.next_entry()? {
                heap.push(Reverse(RangeHeapItem {
                    key: k,
                    priority: prio,
                    value: v,
                }));
            }
        }
        Ok(Self {
            sources,
            heap,
            failed: false,
        })
    }
}

impl Iterator for RangeIter {
    type Item = Result<(Vec<u8>, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        loop {
            let Reverse(winner) = self.heap.pop()?;
            match self.sources[winner.priority].next_entry() {
                Ok(Some((nk, nv))) => {
                    self.heap.push(Reverse(RangeHeapItem {
                        key: nk,
                        priority: winner.priority,
                        value: nv,
                    }));
                }
                Ok(None) => {}
                Err(e) => {
                    self.failed = true;
                    return Some(Err(e));
                }
            }

            // Skip shadowed duplicate keys from lower-priority tiers.
            while let Some(Reverse(top)) = self.heap.peek() {
                if top.key == winner.key {
                    let Some(Reverse(dup)) = self.heap.pop() else {
                        break;
                    };
                    match self.sources[dup.priority].next_entry() {
                        Ok(Some((nk, nv))) => {
                            self.heap.push(Reverse(RangeHeapItem {
                                key: nk,
                                priority: dup.priority,
                                value: nv,
                            }));
                        }
                        Ok(None) => {}
                        Err(e) => {
                            self.failed = true;
                            return Some(Err(e));
                        }
                    }
                } else {
                    break;
                }
            }

            if let Some(val) = winner.value {
                return Some(Ok((winner.key, val)));
            }
        }
    }
}

/// Helper to remove a slab path by ID (exported for corruption/recovery tests).
pub fn slab_file_path(dir: &Path, slab_id: u64) -> PathBuf {
    slab_path(dir, slab_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::superblock::SUPERBLOCK_FILENAME;
    use std::os::unix::fs::FileExt;
    use tempodb_primitives::PAGE_SIZE;

    fn fresh_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "evmdb_disk_store_{}_{}_{}",
            tag,
            std::process::id(),
            tempodb_primitives::fast_hash64(0xCAFE, tag.as_bytes())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn static_files_wal_invariant_refuses_checkpoint_ahead_of_tip() {
        let dir = fresh_dir("wal_inv");
        let store = EvmdbDiskStore::open(&dir).unwrap();
        store.put(0, b"k1".to_vec(), b"v1".to_vec()).unwrap();

        // checkpoint_block (150) > static_file_tip (100) MUST refuse!
        let err = store
            .flush_checkpoint(150, H256([1; 32]), H256([2; 32]), 100)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        assert_eq!(store.checkpoint_block(), 0);
        assert_eq!(store.superblock_generation(), 0);
        // L0 data remains untouched and readable.
        assert_eq!(store.get(0, b"k1").unwrap(), Some(b"v1".to_vec()));

        // Async variant also refuses synchronously.
        let async_err = store
            .flush_checkpoint_async(101, H256([1; 32]), H256([2; 32]), 100)
            .unwrap_err();
        assert!(matches!(async_err, Error::InvalidInput(_)));

        // Valid checkpoint_block == static_file_tip succeeds.
        let rcpt = store
            .flush_checkpoint(100, H256([1; 32]), H256([2; 32]), 100)
            .unwrap();
        assert_eq!(rcpt.checkpoint_block, 100);
        assert_eq!(rcpt.generation, 1);
        assert_eq!(rcpt.flushed_entries, 1);

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_reopen_batched_get_parity_and_large_values() {
        let dir = fresh_dir("batch_parity");
        let cfg = StoreConfig {
            max_batch_size: 256,
            o_direct: true,
            l1_compaction_trigger: 0,
            background_worker: true,
        };
        let store = EvmdbDiskStore::open_with_config(&dir, cfg.clone()).unwrap();

        let n = 600usize;
        for i in 0..n {
            let k = format!("slot_{i:06}").into_bytes();
            let v = if i % 100 == 0 {
                vec![(i & 0xFF) as u8; 5_120] // large multi-sector bytecode value
            } else {
                format!("val_{i:06}").into_bytes()
            };
            store.put((i % 4) as u8, k, v).unwrap();
        }
        // Coalesce overwrites on a hot subset before flushing.
        for round in 0..5u8 {
            for i in 0..50usize {
                let k = format!("slot_{i:06}").into_bytes();
                let v = format!("hot_{i:06}_r{round}").into_bytes();
                store.put((i % 4) as u8, k, v).unwrap();
            }
        }
        assert_eq!(store.telemetry().coalesced_writes, 250);

        store
            .flush_checkpoint(50, H256([0x11; 32]), H256([0x22; 32]), 50)
            .unwrap();

        // Add fresh L0 overrides + tombstones on top of flushed L1 slab.
        store
            .put(0, b"slot_000004".to_vec(), b"l0_override".to_vec())
            .unwrap();
        store.delete(1, b"slot_000005".to_vec()).unwrap();

        let owned_keys: Vec<(u8, Vec<u8>)> = (0..n)
            .map(|i| ((i % 4) as u8, format!("slot_{i:06}").into_bytes()))
            .chain(core::iter::once((3u8, b"nonexistent_key".to_vec())))
            .collect();
        let key_refs: Vec<(u8, &[u8])> =
            owned_keys.iter().map(|(t, k)| (*t, k.as_slice())).collect();

        let batch = store.get_batch(&key_refs).unwrap();
        assert_eq!(batch.len(), key_refs.len());
        for (i, &(tid, k)) in key_refs.iter().enumerate() {
            let single = store.get(tid, k).unwrap();
            assert_eq!(batch[i], single, "parity mismatch at key index {i}");
        }
        assert_eq!(batch[4], Some(b"l0_override".to_vec()));
        assert_eq!(batch[5], None);
        assert_eq!(batch[n], None);

        // Flush L0 overrides too, drop store, reopen from disk, and verify cold O_DIRECT parity!
        store
            .flush_checkpoint(60, H256([0x33; 32]), H256([0x44; 32]), 60)
            .unwrap();
        drop(store);

        let reopened = EvmdbDiskStore::open_with_config(&dir, cfg).unwrap();
        assert_eq!(reopened.checkpoint_block(), 60);
        assert_eq!(reopened.checkpoint_hash(), H256([0x33; 32]));
        assert_eq!(reopened.state_root(), H256([0x44; 32]));

        let cold_batch = reopened.get_batch(&key_refs).unwrap();
        assert_eq!(cold_batch, batch);
        assert!(reopened.telemetry().cold_reads >= n as u64);

        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compaction_drops_tombstones_gcs_old_slabs_and_preserves_range_scans() {
        let dir = fresh_dir("compaction");
        let cfg = StoreConfig {
            max_batch_size: 128,
            o_direct: true,
            l1_compaction_trigger: 0,
            background_worker: true,
        };
        let store = EvmdbDiskStore::open_with_config(&dir, cfg.clone()).unwrap();

        // Flush 1: insert k000..k099 in table 2.
        for i in 0..100usize {
            store
                .put(
                    2,
                    format!("acct_{i:03}").into_bytes(),
                    format!("v1_{i}").into_bytes(),
                )
                .unwrap();
        }
        let r1 = store
            .flush_checkpoint(10, H256([1; 32]), H256([1; 32]), 10)
            .unwrap();
        let slab1 = r1.flushed_slab_id.unwrap();

        // Flush 2: overwrite even keys, delete keys 0..20.
        for i in (20..100usize).step_by(2) {
            store
                .put(
                    2,
                    format!("acct_{i:03}").into_bytes(),
                    format!("v2_{i}").into_bytes(),
                )
                .unwrap();
        }
        for i in 0..20usize {
            store
                .delete(2, format!("acct_{i:03}").into_bytes())
                .unwrap();
        }
        let r2 = store
            .flush_checkpoint(20, H256([2; 32]), H256([2; 32]), 20)
            .unwrap();
        let slab2 = r2.flushed_slab_id.unwrap();

        // Flush 3 (async non-blocking!): re-insert key 5, delete key 50.
        store
            .put(2, b"acct_005".to_vec(), b"resurrected".to_vec())
            .unwrap();
        store.delete(2, b"acct_050".to_vec()).unwrap();
        let handle = store
            .flush_checkpoint_async(30, H256([3; 32]), H256([3; 32]), 30)
            .unwrap();
        // Write to active L0 concurrently while background flush runs.
        store
            .put(2, b"acct_099".to_vec(), b"l0_live".to_vec())
            .unwrap();
        let r3 = handle.wait().unwrap();
        let slab3 = r3.flushed_slab_id.unwrap();

        assert_eq!(store.active_slab_descriptors().unwrap().len(), 3);

        // Compact all L1 -> single L2 slab!
        let stats = store.compact_l1_to_l2().unwrap().unwrap();
        assert_eq!(stats.input_slabs, 3);
        assert_eq!(stats.live_entries, 80); // 100 - 20 deleted + 1 resurrected - 1 deleted(050) = 80
        assert_eq!(stats.tombstones_dropped, 20); // 0..20 minus 5 + 50 = 20 tombstones dropped!
        assert_eq!(stats.obsolete_slabs_gced, 3);

        // Old slab files MUST be garbage-collected from disk.
        assert!(!slab_file_path(&dir, slab1).exists());
        assert!(!slab_file_path(&dir, slab2).exists());
        assert!(!slab_file_path(&dir, slab3).exists());
        let l2_id = stats.output_slab_id.unwrap();
        assert!(slab_file_path(&dir, l2_id).exists());
        assert_eq!(store.active_slab_descriptors().unwrap().len(), 1);
        assert_eq!(store.active_slab_descriptors().unwrap()[0].level, 2);

        // Prefix scan across L0 + compacted L2 verifies exact merged view.
        let scanned: Vec<(Vec<u8>, Vec<u8>)> = store
            .scan_prefix(2, b"acct_")
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(scanned.len(), 80);
        assert_eq!(scanned[0], (b"acct_005".to_vec(), b"resurrected".to_vec()));
        assert_eq!(
            scanned.last().unwrap(),
            &(b"acct_099".to_vec(), b"l0_live".to_vec())
        );
        assert!(scanned.iter().all(|(k, _)| k.as_slice() != b"acct_050"));
        assert!(scanned.iter().all(|(k, _)| k.as_slice() != b"acct_000"));

        // Range scan [acct_020, acct_025)
        let sub: Vec<(Vec<u8>, Vec<u8>)> = store
            .scan_range(2, b"acct_020", Some(b"acct_025"))
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(sub.len(), 5);
        assert_eq!(sub[0], (b"acct_020".to_vec(), b"v2_20".to_vec()));
        assert_eq!(sub[1], (b"acct_021".to_vec(), b"v1_21".to_vec()));

        // Reopen after compaction and verify durability.
        store
            .flush_checkpoint(40, H256([4; 32]), H256([4; 32]), 40)
            .unwrap();
        drop(store);
        let reopened = EvmdbDiskStore::open_with_config(&dir, cfg).unwrap();
        assert_eq!(
            reopened.get(2, b"acct_005").unwrap(),
            Some(b"resurrected".to_vec())
        );
        assert_eq!(reopened.get(2, b"acct_050").unwrap(), None);
        assert_eq!(
            reopened.get(2, b"acct_099").unwrap(),
            Some(b"l0_live".to_vec())
        );

        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_fork_overlay_end_to_end_and_torn_superblock_recovery() {
        let dir = fresh_dir("fork_and_torn");
        let store = EvmdbDiskStore::open(&dir).unwrap();
        store.put(0, b"k1".to_vec(), b"disk_v1".to_vec()).unwrap();
        store
            .flush_checkpoint(10, H256([10; 32]), H256([10; 32]), 10)
            .unwrap();

        // Create two competing unfinalized forks on top of flushed disk state.
        let f_win = store.create_fork(None).unwrap();
        store
            .put_fork(f_win, 0, b"k1".to_vec(), Some(b"fork_win_v1".to_vec()))
            .unwrap();
        store
            .put_fork(f_win, 0, b"k2".to_vec(), Some(b"fork_win_v2".to_vec()))
            .unwrap();

        let f_lose = store.create_fork(None).unwrap();
        store.delete_fork(f_lose, 0, b"k1".to_vec()).unwrap();

        assert_eq!(store.get(0, b"k1").unwrap(), Some(b"disk_v1".to_vec()));
        assert_eq!(
            store.get_fork(f_win, 0, b"k1").unwrap(),
            Some(b"fork_win_v1".to_vec())
        );
        assert_eq!(store.get_fork(f_lose, 0, b"k1").unwrap(), None);

        // Batched fork read + fork prefix scan.
        let fb = store
            .get_batch_fork(f_win, &[(0, b"k1"), (0, b"k2"), (0, b"k3")])
            .unwrap();
        assert_eq!(
            fb,
            vec![
                Some(b"fork_win_v1".to_vec()),
                Some(b"fork_win_v2".to_vec()),
                None
            ]
        );
        let fscan: Vec<_> = store
            .scan_prefix_fork(f_win, 0, b"k")
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(
            fscan,
            vec![
                (b"k1".to_vec(), b"fork_win_v1".to_vec()),
                (b"k2".to_vec(), b"fork_win_v2".to_vec())
            ]
        );

        // Reorg: drop losing fork, promote winning fork, flush gen 2 -> slot 0.
        store.drop_fork(f_lose).unwrap();
        store.promote_fork(f_win).unwrap();
        store
            .flush_checkpoint(20, H256([20; 32]), H256([20; 32]), 20)
            .unwrap();
        assert_eq!(store.superblock_generation(), 2);
        drop(store);

        // Corrupt slot 0 (generation 2) to simulate a torn write during gen 2 commit.
        let sb_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(dir.join(SUPERBLOCK_FILENAME))
            .unwrap();
        sb_file.write_all_at(&[0xDE; 128], 64).unwrap();
        sb_file.sync_all().unwrap();
        drop(sb_file);

        // Reopen recovers generation 1 (block 10) cleanly and GCs orphaned gen-2 slab!
        let recovered = EvmdbDiskStore::open(&dir).unwrap();
        assert_eq!(recovered.superblock_generation(), 1);
        assert_eq!(recovered.checkpoint_block(), 10);
        assert_eq!(recovered.get(0, b"k1").unwrap(), Some(b"disk_v1".to_vec()));
        assert_eq!(recovered.get(0, b"k2").unwrap(), None);

        // Verify slab CRC corruption is surfaced on cold get() and get_batch().
        let active_slab = recovered.active_slab_descriptors().unwrap()[0].slab_id;
        let sf = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(slab_file_path(&dir, active_slab))
            .unwrap();
        sf.write_all_at(&[0xFF; 8], PAGE_SIZE as u64 + 16).unwrap();
        sf.sync_all().unwrap();
        drop(sf);

        assert!(matches!(
            recovered.get(0, b"k1"),
            Err(Error::ChecksumMismatch { .. })
        ));
        assert!(matches!(
            recovered.get_batch(&[(0, b"k1")]),
            Err(Error::ChecksumMismatch { .. })
        ));

        drop(recovered);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bulk_ingest_l2_slab_correctness_reopen_and_compact_ram() {
        let dir = fresh_dir("bulk_ingest_l2");
        let cfg = StoreConfig::bulk_ingest();
        assert_eq!(cfg.l1_compaction_trigger, 0);
        assert!(!cfg.background_worker);

        let store = EvmdbDiskStore::open_with_config(&dir, cfg.clone()).unwrap();

        // WAL invariant refusal on bulk_ingest_l2_slab.
        let err = store
            .bulk_ingest_l2_slab(
                core::iter::once((0u8, b"k0".to_vec(), Some(b"v0".to_vec()))),
                200,
                H256([1; 32]),
                H256([2; 32]),
                100,
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
        assert_eq!(store.superblock_generation(), 0);
        assert!(store.active_slab_descriptors().unwrap().is_empty());

        // Unsorted stream must fail cleanly without flipping superblock or leaving .tmp files.
        let unsorted = vec![
            (0u8, b"k_b".to_vec(), Some(b"vb".to_vec())),
            (0u8, b"k_a".to_vec(), Some(b"va".to_vec())),
        ];
        assert!(matches!(
            store.bulk_ingest_l2_slab(unsorted, 100, H256([1; 32]), H256([2; 32]), 100),
            Err(Error::InvalidInput(_))
        ));
        assert_eq!(store.superblock_generation(), 0);
        assert!(store.active_slab_descriptors().unwrap().is_empty());

        // Stream 10,000 sorted entries across 2 tables (including large multi-sector bytecode values)
        // directly into a single L2 slab with ZERO L0 buffering and ONE superblock flip.
        let n_per_table = 5_000usize;
        let entries = (0u8..2).flat_map(move |tid| {
            (0..n_per_table).map(move |i| {
                let key = format!("k_{i:06}").into_bytes();
                let val = if tid == 1 && i % 1000 == 0 {
                    vec![(i / 1000) as u8 + 1; 4_500] // large multi-sector entry
                } else {
                    format!("v_{tid}_{i:06}").into_bytes()
                };
                (tid, key, Some(val))
            })
        });

        let rcpt = store
            .bulk_ingest_l2_slab(entries, 1_000, H256([0xAA; 32]), H256([0xBB; 32]), 1_000)
            .unwrap();

        let total = (n_per_table * 2) as u64;
        assert_eq!(rcpt.generation, 1);
        assert_eq!(rcpt.checkpoint_block, 1_000);
        assert_eq!(rcpt.checkpoint_hash, H256([0xAA; 32]));
        assert_eq!(rcpt.state_root, H256([0xBB; 32]));
        assert_eq!(rcpt.flushed_entries, total);
        let l2_id = rcpt.flushed_slab_id.unwrap();

        // Exactly 1 active L2 slab, 0 L0 bytes, single-segment FingerprintIndex <= 10.5 B/key,
        // and zero permanent slab_hashes RAM!
        let descs = store.active_slab_descriptors().unwrap();
        assert_eq!(descs.len(), 1);
        assert_eq!(descs[0].slab_id, l2_id);
        assert_eq!(descs[0].level, 2);
        assert_eq!(descs[0].entry_count, total);

        let tel = store.telemetry();
        assert_eq!(tel.l0_bytes, 0);
        assert_eq!(tel.active_slabs, 1);
        assert_eq!(store.inner.index.read().unwrap().segment_count(), 1);
        let bytes_per_key = tel.index_bytes as f64 / total as f64;
        assert!(
            bytes_per_key <= 10.5,
            "expected compact <= 10.5 B/key in DRAM index, got {bytes_per_key:.2}"
        );

        // Verify point lookups, batched get, large values, and range scan directly on L2 slab.
        assert_eq!(
            store.get(0, b"k_000000").unwrap(),
            Some(b"v_0_000000".to_vec())
        );
        assert_eq!(store.get(1, b"k_002000").unwrap(), Some(vec![3u8; 4_500]));
        assert_eq!(store.get(0, b"missing").unwrap(), None);

        let scan_t0: Vec<_> = store
            .scan_range(0, b"k_004995", Some(b"k_005000"))
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(scan_t0.len(), 5);
        assert_eq!(scan_t0[0], (b"k_004995".to_vec(), b"v_0_004995".to_vec()));

        // Empty bulk ingest flips superblock metadata only (no new slab).
        let empty_rcpt = store
            .bulk_ingest_l2_slab(
                core::iter::empty(),
                1_001,
                H256([0xCC; 32]),
                H256([0xDD; 32]),
                1_001,
            )
            .unwrap();
        assert_eq!(empty_rcpt.generation, 2);
        assert_eq!(empty_rcpt.flushed_slab_id, None);
        assert_eq!(store.active_slab_descriptors().unwrap().len(), 1);

        // Drop and reopen from disk; verify full cold durability and parity.
        drop(store);
        let reopened = EvmdbDiskStore::open_with_config(&dir, cfg).unwrap();
        assert_eq!(reopened.checkpoint_block(), 1_001);
        assert_eq!(reopened.state_root(), H256([0xDD; 32]));
        assert_eq!(reopened.active_slab_descriptors().unwrap().len(), 1);
        assert_eq!(reopened.active_slab_descriptors().unwrap()[0].level, 2);

        let probe_keys: Vec<(u8, Vec<u8>)> = (0..200)
            .map(|i| ((i % 2) as u8, format!("k_{:06}", i * 25).into_bytes()))
            .collect();
        let probe_refs: Vec<(u8, &[u8])> = probe_keys
            .iter()
            .map(|(t, k)| (*t, k.as_slice()))
            .collect();
        let got = reopened.get_batch(&probe_refs).unwrap();
        for (idx, &(tid, _)) in probe_refs.iter().enumerate() {
            let i = idx * 25;
            let expected = if tid == 1 && i % 1000 == 0 {
                vec![(i / 1000) as u8 + 1; 4_500]
            } else {
                format!("v_{tid}_{i:06}").into_bytes()
            };
            assert_eq!(got[idx], Some(expected));
        }

        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compaction_without_slab_hashes_rebuilds_surviving_l1_from_disk_trailer() {
        let dir = fresh_dir("compact_no_slab_hashes");
        let cfg = StoreConfig {
            max_batch_size: 128,
            o_direct: true,
            l1_compaction_trigger: 0,
            background_worker: false,
        };
        let store = Arc::new(EvmdbDiskStore::open_with_config(&dir, cfg.clone()).unwrap());

        // Seed an L2 base slab via bulk_ingest_l2_slab.
        let base_entries = (0..500usize).map(|i| {
            (
                0u8,
                format!("acct_{i:04}").into_bytes(),
                Some(format!("base_{i:04}").into_bytes()),
            )
        });
        store
            .bulk_ingest_l2_slab(base_entries, 10, H256([10; 32]), H256([10; 32]), 10)
            .unwrap();

        // Flush two L1 slabs updating + deleting subsets of keys.
        for i in 0..100usize {
            store
                .put(
                    0,
                    format!("acct_{i:04}").into_bytes(),
                    format!("l1a_{i:04}").into_bytes(),
                )
                .unwrap();
        }
        store
            .flush_checkpoint(20, H256([20; 32]), H256([20; 32]), 20)
            .unwrap();

        for i in 0..50usize {
            store
                .delete(0, format!("acct_{i:04}").into_bytes())
                .unwrap();
        }
        store
            .flush_checkpoint(30, H256([30; 32]), H256([30; 32]), 30)
            .unwrap();

        // Run compaction while a concurrent L1 flush lands on another thread so surviving
        // uncompacted L1 slab(s) exercise open_slab_trailer_only on-the-fly during commit!
        let writer_store = Arc::clone(&store);
        let flusher = std::thread::spawn(move || {
            for round in 0..4u64 {
                for j in 0..30usize {
                    let key = format!("surv_{round}_{j:03}").into_bytes();
                    let val = format!("sval_{round}_{j:03}").into_bytes();
                    writer_store.put(1, key, val).unwrap();
                }
                let blk = 31 + round;
                writer_store
                    .flush_checkpoint(blk, H256([blk as u8; 32]), H256([blk as u8; 32]), blk)
                    .unwrap();
            }
        });

        let stats = store.compact_l1_to_l2().unwrap().unwrap();
        flusher.join().unwrap();
        assert!(stats.input_slabs >= 3);
        assert!(stats.tombstones_dropped >= 50);

        // Run one more compaction to merge any surviving L1 slabs cleanly too.
        let _ = store.compact_l1_to_l2().unwrap();

        // Verify every surviving key, updated key, deleted key, and base key.
        for i in 0..50usize {
            assert_eq!(store.get(0, format!("acct_{i:04}").as_bytes()).unwrap(), None);
        }
        for i in 50..100usize {
            assert_eq!(
                store.get(0, format!("acct_{i:04}").as_bytes()).unwrap(),
                Some(format!("l1a_{i:04}").into_bytes())
            );
        }
        for i in 100..500usize {
            assert_eq!(
                store.get(0, format!("acct_{i:04}").as_bytes()).unwrap(),
                Some(format!("base_{i:04}").into_bytes())
            );
        }
        for round in 0..4u64 {
            for j in 0..30usize {
                assert_eq!(
                    store
                        .get(1, format!("surv_{round}_{j:03}").as_bytes())
                        .unwrap(),
                    Some(format!("sval_{round}_{j:03}").into_bytes())
                );
            }
        }

        // Reopen from disk and confirm 100% durability.
        drop(store);
        let reopened = EvmdbDiskStore::open_with_config(&dir, cfg).unwrap();
        assert_eq!(reopened.active_slab_descriptors().unwrap().len(), 1);
        assert_eq!(reopened.active_slab_descriptors().unwrap()[0].level, 2);
        assert_eq!(reopened.get(0, b"acct_0000").unwrap(), None);
        assert_eq!(reopened.get(0, b"acct_0075").unwrap(), Some(b"l1a_0075".to_vec()));
        assert_eq!(reopened.get(1, b"surv_3_029").unwrap(), Some(b"sval_3_029".to_vec()));

        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
