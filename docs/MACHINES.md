# tempodb v2 State Machines & Planted Canaries

The `tempodb` v2 core consists of **10 explicit, orthogonal Sans-IO finite state machines**. None owns OS threads, clocks, sockets, or syscalls. Every transition is a pure step function `step(&mut self, event) -> Effects`, checked by `check_invariants()` after every transition in deterministic simulation (`tempodb-sim`), with **40 planted canaries** (`>= 35` required) proving every critical invariant is actively enforced.

## Machine Overview

| # | Machine | Primary Crate | States | Canaries |
|---|---|---|---|---:|
| 1 | `Superblock` | `crates/pages` | `Uninitialized`, `Recovering`, `Clean`, `WritingData`, `SyncingData`, `FlippingSb`, `SyncingSb` | 4 |
| 2 | `Wal` | `crates/wal` | `Recovering`, `HealingTwin`, `Ready`, `AppendingDual`, `SyncingWal`, `Wrapping`, `Halted` | 4 |
| 3 | `Compaction + TIP-5 Expiry` | `crates/engine` | `Idle`, `BarActive`, `FlushingL0`, `ReadingSlice`, `MergingL1L2`, `ExpiringSlots`, `WritingBurst`, `WritingManifest`, `SyncingSlice`, `PublishingDir`, `Reclaiming` | 5 |
| 4 | `ReadPipeline + 512B + L1 Bloom` | `crates/engine` | `Idle`, `HotProbe`, `L0Overlay`, `L1BloomFilter`, `DirLookup`, `InFlight`, `SubPageVerify`, `Complete` | 4 |
| 5 | `StateCommitter` | `crates/r3` | `Clean`, `Ingesting`, `RevealingStubs`, `HashingBatch`, `QueueingDelayed`, `RootReady`, `EvictingClock` | 5 |
| 6 | `ShardedNonceDb` | `crates/ndb` | `Recovering`, `Ready`, `ApplyingPhase1`, `ApplyingPhase2`, `ReapingBackwardShift`, `RotatingEpoch`, `Checkpointing`, `Syncing` | 4 |
| 7 | `MvMemory` | `crates/mv` | `Idle`, `SchedulingDag`, `Executing`, `ApplyingDeltaAdd`, `HandlingRogueSload`, `Validating`, `ReExecuting`, `Finalized` | 5 |
| 8 | `ShardedHotTable + CodeCache` | `crates/hot` | `Ready`, `ProbingBatch`, `UpdatingOverlay`, `EvictingClock`, `CachingCode`, `Saturated` | 3 |
| 9 | `Prefetcher` | `crates/mv` | `Idle`, `ScanningBlock`, `Coalescing`, `Dispatching`, `Draining`, `Backpressured` | 3 |
| 10 | `AllocGuard` | `crates/primitives` | `Disarmed`, `Armed`, `Verified`, `Violated` | 3 |
| | **Total** | | | **40** |

---

## 1. `Superblock` (`SuperblockMachine`)

Manages alternating double superblocks (pages 0 and 1), strict data-sync-before-flip ordering, 2-generation CoW `PageAllocator`, L0/L1/L2 manifest roots, and monotonic `ForkPolicy` activation epochs.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Uninitialized` | `Bootstrap(budget, policy)` | `max_pages > 2` | `SyncingSb` | Write gen=0 SB to page 0 & 1; emit `Fdatasync(DATA)` |
| `Uninitialized` | `Recover` | — | `Recovering` | Emit `Read(0)`, `Read(1)` |
| `Recovering` | `SbPagesRead(p0, p1)` | `>= 1` valid CRC32C | `Clean` | Pick higher monotonic `generation`; restore `ForkPolicy` watermark & `PageAllocator` bitset |
| `Clean` | `BeginCommit(pages)` | Free pages available | `WritingData` | Allocate CoW pages disjoint from `active`; emit 512 KiB coalesced `Write`s |
| `WritingData` | `WritesDone` | all `res == len` | `SyncingData` | Emit `Fdatasync(DATA)` |
| `SyncingData` | `SyncDone` | — | `FlippingSb` | Bump `generation`; write SB to `generation & 1` |
| `FlippingSb` | `SbWriteDone` | `res == 4096` | `SyncingSb` | Emit `Fdatasync(DATA)` |
| `SyncingSb` | `SyncDone` | — | `Clean` | Commit generation; reclaim deferred pages |

- **Crash Points:** Crash during `WritingData` or `SyncingData` leaves previous SB intact; crash during `FlippingSb` (torn 512 B write on `gen & 1`) recovers cleanly from the opposite SB page.
- **Invariants:** Monotonic `generation` & `fork_epoch`; `active ∩ staged == ∅` before `SyncingSb -> Clean`; `SyncingData` strictly precedes `FlippingSb`.
- **Planted Canaries (4):** `reuse-active-page`, `skip-data-sync`, `ignore-sb-crc`, `regress-fork-epoch`.

---

## 2. `Wal` (`WalMachine`)

Preallocated, pre-zeroed 4 KiB-aligned mirrored circular WAL (`O_DIRECT | O_DSYNC`) with single-half healing and torn-tail cutoff.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Recovering` | `DualRead(pri, mir)` | both valid & `seq == expected` | `Recovering` | Replay `BlockDelta`; advance `seq` & 4 KiB offset |
| `Recovering` | `DualRead(pri, mir)` | exactly 1 half valid | `HealingTwin` | Overwrite damaged twin with valid half + `Fdatasync(WAL)` |
| `HealingTwin` | `HealSyncDone` | — | `Recovering` | Replay healed record; continue scan |
| `Recovering` | `DualRead(pri, mir)` | neither valid / torn tail | `Ready` | Truncate logical tail at first invalid slot |
| `Ready` | `Append(delta)` | fits before half end | `AppendingDual` | Encode 4 KiB-aligned record; submit primary + mirror `WRITE_FIXED` |
| `Ready` | `Append(delta)` | exceeds remaining half | `Wrapping` | Emit dual wrap sentinel; reset cursor to 0 → `AppendingDual` |
| `AppendingDual` | `DualWriteDone` | both `res == len` | `SyncingWal` | Emit `Fdatasync(WAL)` |
| `SyncingWal` | `SyncDone` | — | `Ready` | Advance `next_seq`; emit `CommitDurable` |

- **Crash Points:** Torn 512 B sector in primary or mirror during `AppendingDual` heals from valid twin; torn write in both halves at tail stops replay cleanly at last durable `seq`; crash during `Wrapping` preserves pre-wrap blocks.
- **Invariants:** Every durable block exists identically in both halves; every write offset & length is 4 KiB-aligned (0 FTL RMW); sequence numbers are strictly contiguous.
- **Planted Canaries (4):** `skip-mirror-heal`, `ignore-wal-crc`, `accept-gap-seq`, `unaligned-wal-write`.

---

## 3. `Compaction + TIP-5 Expiry` (`CompactionMachine`)

TigerBeetle paced bars & beats over L0/L1/L2 leveled storage, eliminating Coupon-Collector SSD wear, enforcing EIP-6780 destroy wipes, and executing TIP-5 `expiry_epoch` eviction during merges.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Idle` | `BlockCommitted(bn)` | `uncompacted_bars <= 2` | `BarActive` | Compute beat quota `div_ceil(remaining, beats_left)` |
| `Idle` | `BlockCommitted(bn)` | `uncompacted_bars > 2` | `Idle` | Emit `Refusal::Full("delta_bars")` |
| `BarActive` | `FlushL0Run` | L0 >= run threshold | `FlushingL0` | Sort L0 delta, build per-run bloom, emit sequential L1 `WRITE_FIXED` |
| `BarActive` | `PickL2Slice(sid)` | L1 size ratio due | `ReadingSlice` | Emit batched `READ_FIXED` for L1 overlapping runs + L2 slice pages |
| `ReadingSlice` | `PagesRead` | all CRC32C valid | `MergingL1L2` | K-way merge L1 runs + L2 pages + EIP-6780 destroy marks |
| `MergingL1L2` | `Merged` | TIP-5 active ? `ExpiringSlots` : `WritingBurst` | `ExpiringSlots` / `WritingBurst` | Evaluate `leaf.expiry_epoch < current_epoch` (only if `expiry_epoch != 0`) |
| `ExpiringSlots` | `Expired` | — | `WritingBurst` | Drop expired cold leaves; emit expiry witness digest; pack 512 B sub-pages into 4 KiB CoW bursts |
| `WritingBurst` | `BurstWritten` | — | `WritingManifest` | Write L2 `IX` directory pages & slice manifest |
| `WritingManifest` | `ManifestWritten` | — | `SyncingSlice` | Delegate to `Superblock` (`SyncingData -> FlippingSb -> SyncingSb`) |
| `SyncingSlice` | `SbCommitted` | — | `PublishingDir` | Stage inactive 2-level directory generation; atomic release swap |
| `PublishingDir` | `Published` | — | `Reclaiming` | Evict compacted L0/L1 runs `<= merged_block`; prune destroys `<= min_merged_block` → `BarActive` / `Idle` |

- **Crash Points:** Crash before `SyncingSlice -> PublishingDir` discards newly written CoW L1/L2 pages with zero visibility to readers; crash after `FlippingSb` recovers the committed L1/L2 manifests cleanly.
- **Invariants:** Uncompacted delta `<= 2 bars`; directory never publishes before `Superblock` sync; destroyed accounts never resurrect; TIP-5 never evicts slots with `expiry_epoch == 0` or `expiry_epoch >= current_epoch`.
- **Planted Canaries (5):** `skip-bar-backpressure`, `publish-before-sync`, `skip-eip6780-wipe`, `prune-destroy-early`, `expire-active-slot`.

---

## 4. `ReadPipeline + 512B Sub-Page + L1 Bloom` (`ReadPipelineMachine`)

Serves batched point lookups across `ShardedHotTable`, L0 overlay, L1 bloom-filtered runs, and L2 2-level directory, issuing coalesced 512 B sub-page or 4 KiB `READ_FIXED` NVMe reads.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Idle` | `ReadBatch(keys)` | `keys.len() <= batch_cap` | `HotProbe` | 16-way `_mm_prefetch` probe of `ShardedHotTable` |
| `HotProbe` | `HotMisses(misses)` | `misses > 0` | `L0Overlay` | O(1) probe of active L0 delta map + EIP-6780 wipe marks |
| `L0Overlay` | `L0Misses(misses)` | `misses > 0` | `L1BloomFilter` | Test each L1 run's key fence + per-run bloom filter; collect candidate runs |
| `L1BloomFilter` | `NeedDisk(misses)` | `misses > 0` | `DirLookup` | Probe 2-level compact L2 directory (L1 RAM radix → L2 `IX` entry + fence/bloom); pruned keys resolve `Absent` |
| `DirLookup` | `TargetsResolved(reqs)` | deduplicated `reqs > 0` | `InFlight` | Coalesce duplicate `(page_id, subpage_mask)`; issue single batched `READ_FIXED` (512 B sub-page if 1 sector & 512e NS, else 4 KiB) |
| `InFlight` | `IoCompleted(bufs)` | all CQEs ok | `SubPageVerify` | Verify per-subpage/page CRC32C; binary-search keys; populate `ShardedHotTable` (`Present` or `Absent`) |
| `SubPageVerify` | `Verified` | — | `Complete` | Return ordered answers matching original `keys` |

- **Crash Points:** Read-only path; torn/corrupt disk sectors from prior crash are caught by CRC32C in `SubPageVerify` and surfaced as `Error::ChecksumMismatch`.
- **Invariants:** Coalesced duplicate page/sub-page targets issue at most 1 NVMe I/O; bloom/fence negatives issue 0 NVMe I/Os; 512 B sub-page offset & length always align to `512 B` sector boundaries.
- **Planted Canaries (4):** `no-coalesce`, `bypass-l1-bloom`, `ignore-page-crc`, `bad-subpage-offset`.

---

## 5. `StateCommitter` (`EthMptKeccak` / `FlatBinaryBlake3` / `DelayedRoot`)

Zero-migration commitment engine supporting Day-0 Ethereum hexary MPT, TIP-3a pipelined `DelayedRoot`, and TIP-3b `FlatBinaryBlake3` inside a bounded 16-shard `StaticSlab`.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Clean` | `ApplyDirty(writes, policy)` | — | `Ingesting` | Route hashed keys to 16 shards; mark dirty paths according to `policy.commit_mode` |
| `Ingesting` | `NeedsReveal(stubs)` | blinded stubs on path | `RevealingStubs` | Issue batched async reads via `ReadPipeline` to materialize blinded children |
| `RevealingStubs` | `StubsLoaded` | hashes match stub commitments | `HashingBatch` | Splice revealed nodes into `StaticSlab` |
| `Ingesting` / `RevealingStubs` | `AllMaterialized` | `!policy.delayed_root` | `HashingBatch` | Bottom-up SIMD batch hash: `keccak256_x8/x4` (`EthMptKeccak`) or `blake3_x8/x4` (`FlatBinaryBlake3`) |
| `Ingesting` / `RevealingStubs` | `AllMaterialized` | `policy.delayed_root` | `QueueingDelayed` | Enqueue dirty diff into bounded N-block lag ring; advance lagged block to `HashingBatch` |
| `QueueingDelayed` | `LaggedReady` | — | `HashingBatch` | Hash block `B - lag` asynchronously off the synchronous execution critical path |
| `HashingBatch` | `ShardsHashed` | all 16 shard roots ready | `RootReady` | Compute top-level root; publish `state_root` (for `B` or `B - lag`) |
| `RootReady` | `EnforceCap(min_epoch)` | `slab.live > watermark` | `EvictingClock` | Sweep CLOCK hand; re-blind clean subtries with `last_touch < min_epoch` to 32 B stubs → `Clean` |

- **Crash Points:** Crash before WAL/SB commit discards uncommitted dirty trie mutations; recovery replays WAL into `StateCommitter` (including any in-flight `DelayedRoot` lag window) deterministically.
- **Invariants:** `EthMptKeccak` root matches `RefMpt` bit-for-bit; `FlatBinaryBlake3` root matches reference binary BLAKE3 tree bit-for-bit; `DelayedRoot` binds exact block `B - lag` state; CLOCK never evicts dirty or epoch-pinned nodes.
- **Planted Canaries (5):** `wrong-hp-prefix`, `evict-dirty-node`, `skip-reveal-hash-check`, `delayed-root-drift`, `blake3-leaf-mismatch`.

---

## 6. `ShardedNonceDb` (`T11Ring-2phase` / `EpochDrop`)

Isolated sharded store for high-churn expiring nonces. Runs Day-0 `T11Ring-2phase` (backward-shift deletion + own WAL/CK0/CK1/trie) and switches cleanly to TIP-1 `EpochDrop` (O(1) epoch-bucket rotation, 0 MPT leaves).

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Recovering` | `LoadCk` | `>= 1` valid `CK0`/`CK1` | `Recovering` | Load newer checkpoint; replay `ndb.wal` from `ndb_wal_seq`; verify `ndb_root` → `Ready` |
| `Ready` | `ApplyBlock(ops, epoch, policy)` | load < max_load | `ApplyingPhase1` | Phase 1: check seen-set duplicates & stage new nonces into shard MVCC ring |
| `ApplyingPhase1` | `Phase1Ok` | — | `ApplyingPhase2` | Phase 2: commit seen-set inserts, append `ndb.wal`, update NDB trie (if `T11Ring`) |
| `ApplyingPhase2` | `WalSynced` | `!policy.epoch_drop` & expired exist | `ReapingBackwardShift` | Pop expired keys `<= epoch - R` from FIFO; delete via **backward-shift** (0 tombstones) |
| `ApplyingPhase2` | `WalSynced` | `policy.epoch_drop` & epoch rolled | `RotatingEpoch` | O(1) drop entire expired epoch ring bucket; 0 per-key deletes, 0 MPT leaves |
| `ReapingBackwardShift` / `RotatingEpoch` | `Done` | checkpoint due ? `Checkpointing` : `Ready` | `Checkpointing` / `Ready` | Write alternating `CK0`/`CK1` sequentially + `Fdatasync` |
| `Checkpointing` | `CkSynced` | — | `Syncing` | Publish `(ndb_gen, ndb_block, ndb_root)` to next `Superblock` → `Ready` |

- **Crash Points:** Crash between `ApplyingPhase1` and `ApplyingPhase2` leaves no partial WAL record; crash during `Checkpointing` preserves the alternating valid `CK0`/`CK1` + `ndb.wal` replay.
- **Invariants:** 0 tombstones in open-addressed table after every reap; probe chains unbroken; `T11Ring` `ndb_root` matches exact Ethereum MPT of live nonces; `EpochDrop` never drops an unexpired epoch.
- **Planted Canaries (4):** `leave-tombstone`, `break-shift-chain`, `skip-ndb-ck-sync`, `epoch-drop-premature`.

---

## 7. `MvMemory` (`Block-STM` / `DeltaAdd` / `rogue-SLOAD` / `TIP-2` / `TIP-4` / `lane-pinning`)

Multi-version parallel execution memory supporting optimistic Block-STM, TIP-2 commutative `DeltaAdd`, `rogue-SLOAD` safety fallback, TIP-4 static DAG scheduling, and per-core `lane-pinning`.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Idle` | `BeginBlock(txs, policy)` | `txs.len() <= block_cap` | `SchedulingDag` | If TIP-4 active: build deterministic static DAG & pin disjoint partitions to core lanes; else assign Block-STM incarnation 0 |
| `SchedulingDag` | `Ready` | — | `Executing` | Dispatch transactions across pinned lanes / worker shards |
| `Executing` | `CommutativeDelta(tx, key, d)` | TIP-2 active & slot is `DeltaAdd`-eligible | `ApplyingDeltaAdd` | Record deferred signed/checked delta in per-slot delta log without taking a read dependency → `Executing` |
| `Executing` | `ReadSlot(tx, key)` | slot has pending `DeltaAdd` & tx does `SLOAD` | `HandlingRogueSload` | Flag `rogue-SLOAD`: halt optimistic bypass, force deterministic materialization of all deltas `< tx`, record strict read dep → `Executing` |
| `Executing` | `TxDone(tx)` | — | `Validating` | Validate read-set versions against committed writes `< tx` |
| `Validating` | `Conflict(tx)` | version mismatch or `ESTIMATE` hit | `ReExecuting` | Increment incarnation, mark write-set `ESTIMATE`, re-schedule `tx` (and dependent txs) → `Executing` |
| `Validating` | `AllValidated` | all txs validated & materialized | `Finalized` | Collapse all `DeltaAdd` logs in canonical tx order; emit deterministic block write-set |

- **Crash Points:** Pure in-RAM per-block execution machine; process crash before WAL commit loses no durable state and replays identically from last committed block.
- **Invariants:** Final state after parallel execution equals sequential `T=1` execution bit-for-bit; `DeltaAdd` checks overflow/underflow deterministically in canonical order; `rogue-SLOAD` never observes an unmaterialized delta; TIP-4 DAG is acyclic; lane-pinned shards never suffer cross-lane uncoordinated writes.
- **Planted Canaries (5):** `skip-stm-validate`, `delta-add-overflow`, `miss-rogue-sload`, `tip4-dag-cycle`, `lane-pin-cross-write`.

---

## 8. `ShardedHotTable + CodeCache` (`HotTableMachine`)

Shared-nothing per-core `MADV_HUGEPAGE` open-addressed hot record table (positive + negative `Absent` entries, per-bucket seqlocks, 16-way `_mm_prefetch`) paired with an immutable static `CodeCache` keyed by `code_hash`.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Ready` | `ProbeBatch(keys)` | `keys.len() <= batch_cap` | `ProbingBatch` | Execute 16-way circular `_mm_prefetch` lookup with raw keyed hash (0 Keccak) → `Ready` |
| `Ready` | `ApplyOverlay(writes)` | free slots > reserve | `UpdatingOverlay` | Bump bucket seqlock; insert/update values, invalidate stale `Absent` entries, apply EIP-6780 wipes → `Ready` |
| `Ready` | `ApplyOverlay(writes)` | occupancy > watermark | `EvictingClock` | Sweep CLOCK hand over clean entries only; reclaim slots → `UpdatingOverlay` |
| `Ready` | `PutCode(hash, bytes)` | arena has space | `CachingCode` | Verify `keccak256(bytes) == hash`; store immutable slice in static arena → `Ready` |
| `EvictingClock` | `AllPinned` | no evictable clean entries | `Saturated` | Return `Refusal::Full("hot_table")` (never evict dirty overlay) |

- **Crash Points:** Volatile RAM cache; rebuilt lazily on cold reads after recovery with zero durability hazard.
- **Invariants:** A newly written key never hits a stale `Absent` entry; CLOCK never evicts dirty overlay entries; `CodeCache` entries are strictly content-addressed by `code_hash`.
- **Planted Canaries (3):** `stale-absent-hit`, `evict-dirty-hot-slot`, `codecache-hash-mismatch`.

---

## 9. `Prefetcher` (`PrefetcherMachine`)

Block-level lookahead I/O prefetcher converting transaction access lists, sender/recipient/fee-payer tuples, and TIP-4 static DAG hints into coalesced QD32–256 async `READ_FIXED` batches ahead of execution.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Idle` | `ScanBlock(txs, hints)` | — | `ScanningBlock` | Extract cold candidate keys; filter out `ShardedHotTable` hits |
| `ScanningBlock` | `Candidates(keys)` | `keys > 0` | `Coalescing` | Deduplicate identical keys and co-located page/sub-page targets |
| `Coalescing` | `ReadyBatch(reqs)` | `inflight + reqs <= cap` | `Dispatching` | Submit batched `READ_FIXED` via `ReadPipeline` → `Draining` |
| `Coalescing` | `ReadyBatch(reqs)` | `inflight + reqs > cap` | `Backpressured` | Bound submission to remaining cap; yield `Refusal::Busy` without blocking commit |
| `Draining` / `Backpressured` | `Completions(n)` | `inflight == 0` ? `Idle` : `Draining` | `Idle` / `Draining` | Populate `ShardedHotTable` only if key has no newer L0 overlay write |

- **Crash Points:** Pure read-ahead optimization; crash or drop only degrades latency, never correctness.
- **Invariants:** In-flight prefetches never exceed static `inflight_cap`; prefetched cold disk bytes never overwrite a newer dirty L0/HotTable value; coalesced waiters all wake on completion.
- **Planted Canaries (3):** `prefetch-bypass-cap`, `prefetch-stale-overwrite`, `prefetch-drop-coalesced`.

---

## 10. `AllocGuard` (`AllocGuardMachine`)

Deterministic allocation-audit guard backed by `CountingAllocator`, enforcing the zero-heap-allocation invariant on every hot path across both production tests and DST.

| From | Event | Guard | To | Effects |
|---|---|---|---|---|
| `Disarmed` | `Arm(scope_id)` | — | `Armed` | Snapshot `(alloc_count, realloc_count, alloc_bytes)` into thread-local guard |
| `Armed` | `CheckAndDisarm` | `delta_alloc == 0 && delta_realloc == 0` | `Verified` | Disarm guard cleanly → `Disarmed` |
| `Armed` | `CheckAndDisarm` | `delta_alloc > 0 || delta_realloc > 0` | `Violated` | Record offending `scope_id`, count, and bytes; fail test / DST seed immediately |
| `Armed` | `DropOnError` | — | `Disarmed` / `Violated` | Audit delta even on early `Err`/`Refusal` return paths |

- **Crash Points:** In-process verification guard; ensures error-return paths cannot silently leak or leave the guard disarmed.
- **Invariants:** Zero `alloc` and zero `realloc` inside every armed hot-path scope; error-return paths always run the check before disarming.
- **Planted Canaries (3):** `hot-path-vec-push`, `disarm-on-error-skip`, `ignore-realloc-bump`.

---

## Master Planted Canary Index (40 Canaries)

Running `tempodb-sim --canaries` activates each canary in isolation and asserts that `tempodb-sim` catches and kills **40 / 40 (0 survived)**:

| # | Machine | Canary ID | Fault Injected |
|---:|---|---|---|
| 1 | `Superblock` | `reuse-active-page` | Allocate an active page into staged CoW set before SB sync |
| 2 | `Superblock` | `skip-data-sync` | Flip superblock before `Fdatasync(DATA)` completes |
| 3 | `Superblock` | `ignore-sb-crc` | Accept a superblock page with corrupted CRC32C |
| 4 | `Superblock` | `regress-fork-epoch` | Allow `ForkPolicy` epoch to step backward across recovery |
| 5 | `Wal` | `skip-mirror-heal` | Skip rewriting damaged WAL twin during recovery |
| 6 | `Wal` | `ignore-wal-crc` | Replay WAL record with bad CRC32C |
| 7 | `Wal` | `accept-gap-seq` | Continue WAL replay across a missing sequence number |
| 8 | `Wal` | `unaligned-wal-write` | Emit a non-4 KiB-aligned WAL write offset/length |
| 9 | `Compaction` | `skip-bar-backpressure` | Allow uncompacted delta to exceed 2 bars |
| 10 | `Compaction` | `publish-before-sync` | Swap 2-level directory before `Superblock` sync finishes |
| 11 | `Compaction` | `skip-eip6780-wipe` | Omit pre-destroy storage slot wipe during L1/L2 merge |
| 12 | `Compaction` | `prune-destroy-early` | Drop destroy tombstone before all slices pass destroy block |
| 13 | `Compaction` | `expire-active-slot` | Evict a slot with `expiry_epoch == 0` or `>= current_epoch` |
| 14 | `ReadPipeline` | `no-coalesce` | Issue duplicate NVMe reads for same `(page_id, subpage)` |
| 15 | `ReadPipeline` | `bypass-l1-bloom` | Skip L1 per-run bloom pruning on absent keys |
| 16 | `ReadPipeline` | `ignore-page-crc` | Skip CRC32C check on loaded disk page / sub-page |
| 17 | `ReadPipeline` | `bad-subpage-offset` | Compute misaligned 512 B sub-page read offset |
| 18 | `StateCommitter` | `wrong-hp-prefix` | Corrupt hex-prefix nibble encoding in Ethereum MPT |
| 19 | `StateCommitter` | `evict-dirty-node` | Allow CLOCK re-blinding to evict an unpersisted dirty node |
| 20 | `StateCommitter` | `skip-reveal-hash-check` | Splice revealed stub without verifying hash commitment |
| 21 | `StateCommitter` | `delayed-root-drift` | Bind `DelayedRoot` to wrong block offset `B - lag ± 1` |
| 22 | `StateCommitter` | `blake3-leaf-mismatch` | Omit key-domain separation in `FlatBinaryBlake3` leaf hash |
| 23 | `ShardedNonceDb` | `leave-tombstone` | Mark reaped slot as tombstone instead of backward-shift |
| 24 | `ShardedNonceDb` | `break-shift-chain` | Stop backward-shift early, stranding a downstream key |
| 25 | `ShardedNonceDb` | `skip-ndb-ck-sync` | Publish `ndb_gen` in SB before `CK0`/`CK1` `Fdatasync` |
| 26 | `ShardedNonceDb` | `epoch-drop-premature` | Rotate and drop an `EpochDrop` bucket before expiry |
| 27 | `MvMemory` | `skip-stm-validate` | Commit Block-STM tx without validating read-set versions |
| 28 | `MvMemory` | `delta-add-overflow` | Wrap `DeltaAdd` accumulator silently on overflow/underflow |
| 29 | `MvMemory` | `miss-rogue-sload` | Let `SLOAD` read stale base value instead of materializing deltas |
| 30 | `MvMemory` | `tip4-dag-cycle` | Accept a cyclic TIP-4 static dependency graph |
| 31 | `MvMemory` | `lane-pin-cross-write` | Write across pinned core lanes without synchronization |
| 32 | `ShardedHotTable` | `stale-absent-hit` | Fail to clear `Absent` cache entry on key insert |
| 33 | `ShardedHotTable` | `evict-dirty-hot-slot` | Allow CLOCK to evict an uncommitted dirty overlay slot |
| 34 | `ShardedHotTable` | `codecache-hash-mismatch` | Insert bytecode without verifying `keccak256(bytes) == hash` |
| 35 | `Prefetcher` | `prefetch-bypass-cap` | Exceed static `inflight_cap` during block lookahead |
| 36 | `Prefetcher` | `prefetch-stale-overwrite` | Let cold prefetch completion clobber newer L0 overlay write |
| 37 | `Prefetcher` | `prefetch-drop-coalesced` | Drop coalesced waiter when shared prefetch completes |
| 38 | `AllocGuard` | `hot-path-vec-push` | Perform a dynamic heap allocation inside an armed hot scope |
| 39 | `AllocGuard` | `disarm-on-error-skip` | Skip allocation check on early `Err`/`Refusal` exit |
| 40 | `AllocGuard` | `ignore-realloc-bump` | Ignore `realloc` count while checking only `alloc` count |
