# State Machines

The storage core is **six orthogonal, pure Sans-IO state machines**. None of them owns threads, sockets, clocks, or OS syscalls. Every transition is a pure function `step(&mut self, event) -> Effects`, audited by `check_invariants()` after every step in deterministic simulation (`tempodb-sim`), with at least one planted `--canary` proving every invariant is enforced.

## Summary

| # | Machine | States | Purpose |
|---|---|---|---|
| 1 | `SuperblockMachine` | `Uninitialized`, `Recovering`, `Clean`, `WritingData`, `SyncingData`, `FlippingSb`, `SyncingSb` | Alternating double superblocks (pages 0/1), data-sync-before-flip barrier, 2-generation CoW `PageAllocator`. |
| 2 | `WalMachine` | `Recovering`, `HealingTwin`, `Ready`, `AppendingDual`, `SyncingWal`, `Wrapping`, `Halted` | Pre-zeroed 4 KiB-aligned mirrored circular WAL, single-half healing, torn-tail cutoff. |
| 3 | `CompactionMachine` | `Idle`, `BarActive`, `ReadingSlice`, `Merging`, `WritingBurst`, `WritingManifest`, `SyncingSlice`, `PublishingIndex`, `Reclaiming` | TigerBeetle paced bars & beats, 512 KiB coalesced CoW writes, O(1) double-buffered index flip, EIP-6780 destroy propagation. |
| 4 | `ReadPipelineMachine` | `Idle`, `HotProbe`, `IndexFilter`, `InFlight`, `PageVerify`, `Complete` | 16-way MLP `HotTable` probe, O(1) delta lookup, fence+bloom pruning, in-flight page coalescing, batched `READ_FIXED`. |
| 5 | `R3TrieMachine` | `Clean`, `Ingesting`, `RevealingStubs`, `HashingBatch`, `RootReady`, `EvictingClock` | 16-nibble sharded bounded `StaticSlab<TrieNode>`, exact Ethereum MPT, AVX-512F 8-way Keccak, epoch-safe CLOCK re-blinding. |
| 6 | `NonceDbMachine` | `Recovering`, `Ready`, `ApplyingBlock`, `ReapingBackwardShift`, `Checkpointing`, `Syncing` | Isolated expiring-nonce ring + seen set, MVCC ring, backward-shift deletion (0 tombstones), own WAL + alternating `CK0`/`CK1` + own `R3TrieMachine`. |

---

## 1. `SuperblockMachine`

| From | Input | Guard | To | Effects |
|---|---|---|---|---|
| `Uninitialized` | `Bootstrap(budget)` | `max_pages > 2` | `SyncingSb` | Encode gen=0 SB to page 0 + page 1; emit `Write(0)`, `Write(1)`, `Fdatasync(DATA)` |
| `Uninitialized` | `Recover` | - | `Recovering` | Emit `Read(0)`, `Read(1)` |
| `Recovering` | `SbPagesRead(p0, p1)` | >= 1 valid CRC32C | `Clean` | Select higher monotonic `generation`; seed `PageAllocator` from active slice manifests |
| `Clean` | `BeginCommit(pages)` | Allocator has capacity | `WritingData` | Allocate CoW pages strictly outside `active` bitset; emit 512 KiB coalesced `Write`s |
| `WritingData` | `WritesDone` | all `res == len` | `SyncingData` | Emit `Fdatasync(DATA)` |
| `SyncingData` | `SyncDone` | - | `FlippingSb` | Increment `generation`; encode SB to `generation & 1`; emit `Write(target_page)` |
| `FlippingSb` | `SbWriteDone` | `res == PAGE_SIZE` | `SyncingSb` | Emit `Fdatasync(DATA)` |
| `SyncingSb` | `SyncDone` | - | `Clean` | `PageAllocator::commit_generation()` reclaims deferred pages |

**Invariants & Canaries:**
- `generation` strictly increases; active page is `generation & 1`.
- No data page in `active` is ever allocated into `staged` before `SyncingSb -> Clean` (`canary: reuse-active-page`).
- `SyncingData` always completes before `FlippingSb` (`canary: skip-data-sync`).
- Corrupt superblock CRC32C is always rejected (`canary: ignore-sb-crc`).

---

## 2. `WalMachine`

| From | Input | Guard | To | Effects |
|---|---|---|---|---|
| `Recovering` | `DualSectorRead(pri, mir)` | both valid & `seq == expected` | `Recovering` | Replay `BlockDelta`, advance `seq` and 4 KiB-aligned `offset` |
| `Recovering` | `DualSectorRead(pri, mir)` | exactly 1 half valid | `HealingTwin` | Write valid twin over damaged half + `Fdatasync(WAL)` |
| `HealingTwin` | `HealSyncDone` | - | `Recovering` | Replay healed record, continue scan |
| `Recovering` | `DualSectorRead(pri, mir)` | neither valid / torn tail | `Ready` | Set write cursor at first torn/unwritten slot |
| `Ready` | `Append(delta)` | fits before half end | `AppendingDual` | Encode 4 KiB-aligned record; emit batched primary + mirror `Write` |
| `Ready` | `Append(delta)` | exceeds remaining half | `Wrapping` | Emit dual wrap sentinel + wrap cursor to offset 0, then `AppendingDual` |
| `AppendingDual` | `DualWriteDone` | both `res == len` | `SyncingWal` | Emit `Fdatasync(WAL)` |
| `SyncingWal` | `SyncDone` | - | `Ready` | Advance `next_seq`, `write_offset`, emit `CommitDurable` |

**Invariants & Canaries:**
- Every durable commit exists identically in both primary and mirror halves; single-half corruption heals automatically (`canary: skip-mirror-heal`).
- CRC32C mismatch or sequence gap halts replay cleanly at last synced block (`canary: ignore-wal-crc`, `canary: accept-gap-seq`).
- Every write offset & length is 4 KiB-aligned (0 FTL RMW), while recovery survives arbitrary 512 B torn sectors.

---

## 3. `CompactionMachine` (TigerBeetle Paced Bars & Beats)

A **bar** spans `K` blocks. Across `K` blocks the machine completes one deterministic pass over all dirty slices, executing `beats_this_block = div_ceil(slices_remaining, beats_left)` slice merges per block.

| From | Input | Guard | To | Effects |
|---|---|---|---|---|
| `Idle` | `BlockCommitted(bn)` | `uncompacted_bars <= 2` & dirty slices > 0 | `BarActive` | Compute deterministic slice quota for this beat |
| `Idle` | `BlockCommitted(bn)` | `uncompacted_bars > 2` | `Idle` | Emit `Refusal::Full("delta_bars")` |
| `BarActive` | `PickSlice(sid)` | - | `ReadingSlice` | Emit batched `READ_FIXED` for all active pages in `sid` |
| `ReadingSlice` | `PagesRead` | all CRC32C valid | `Merging` | K-way merge old slice pages + O(1) slice dirty list + EIP-6780 destroy marks |
| `Merging` | `Merged` | - | `WritingBurst` | Emit 512 KiB coalesced CoW `WRITE_FIXED` bursts into newly allocated pages |
| `WritingBurst` | `BurstWritten` | - | `WritingManifest` | Encode `PageKind::Ix` manifest chain for `sid`; emit `WRITE_FIXED` |
| `WritingManifest` | `ManifestWritten` | - | `SyncingSlice` | Hand off to `SuperblockMachine` (`SyncingData -> FlippingSb -> SyncingSb`) |
| `SyncingSlice` | `SbCommitted` | - | `PublishingIndex` | Stage inactive `PageIndex` generation for `sid` and flip atomic active bit in O(1) |
| `PublishingIndex` | `Published` | - | `Reclaiming` | Evict compacted entries `<= merged_block` from O(1) delta map; prune destroys `<= min_merged_block` |
| `Reclaiming` | `Done` | more slices in beat ? `BarActive` : `Idle` | `BarActive` / `Idle` | Ready for next beat |

**Invariants & Canaries:**
- Uncompacted delta never exceeds `2` bars (`canary: skip-bar-backpressure`).
- `PageIndex` never publishes a slice before `SuperblockMachine` completes `SyncingSb` (`canary: publish-before-sync`).
- Destroyed accounts wipe all pre-destroy storage slots during merge and never resurrect on later reads (`canary: skip-eip6780-wipe`, `canary: prune-destroy-early`).
- Every `IndexEntry` has exact sorted `[key_low, key_high]` fences and valid 128-bit bloom (`canary: broken-key-fence`).

---

## 4. `ReadPipelineMachine`

| From | Input | Guard | To | Effects |
|---|---|---|---|---|
| `Idle` | `ReadBatch(keys)` | `keys.len() <= batch_cap` | `HotProbe` | 16-way `_mm_prefetch` probe of `HotTable` + O(1) dirty overlay + `DeltaMap` |
| `HotProbe` | `Misses(miss_keys)` | any misses | `IndexFilter` | `PageIndex::lookup_batch` (256-bit fence + 128-bit bloom); pruned misses resolve immediately as `Absent` |
| `IndexFilter` | `PagesNeeded(pids)` | deduplicated `pids > 0` | `InFlight` | Coalesce duplicate `PageId`s; emit single batched `READ_FIXED` (up to QD256) |
| `InFlight` | `PagesLoaded` | all CQEs ok | `PageVerify` | Verify CRC32C on each 4 KiB page, binary-search requested keys, populate `HotTable` (`Present` or `Absent`) |
| `PageVerify` | `Verified` | - | `Complete` | Return complete answer vector in original key order |

**Invariants & Canaries:**
- Duplicate keys mapping to the same `PageId` issue at most **1** NVMe read (`canary: no-coalesce`).
- Bloom/fence negatives never issue NVMe reads (`canary: bypass-bloom`).
- Corrupted page bytes never return stale/garbage values (`canary: ignore-page-crc`).

---

## 5. `R3TrieMachine` (Bounded Parallel Ethereum MPT)

| From | Input | Guard | To | Effects |
|---|---|---|---|---|
| `Clean` | `ApplyDirty(writes)` | - | `Ingesting` | Route each hashed key by top nibble `0..16` to its shard; mark affected subtrie paths dirty |
| `Ingesting` | `NeedsReveal(stubs)` | blinded stubs on dirty path | `RevealingStubs` | Emit batched async page reads via `ReadPipelineMachine` to materialize blinded children |
| `RevealingStubs` | `StubsLoaded` | hashes match stub commitments | `HashingBatch` | Splice revealed children back into `StaticSlab<TrieNode>` |
| `Ingesting` / `RevealingStubs` | `AllMaterialized` | - | `HashingBatch` | Bottom-up dirty hashing in batches of 8 (`keccak256_x8` AVX-512F) / 4 (`keccak256_x4` AVX2) |
| `HashingBatch` | `ShardsHashed` | all 16 nibble roots ready | `RootReady` | Hash top-level 16-child root branch; publish `state_root` |
| `RootReady` | `EnforceMemoryCap(min_reader_epoch)` | `slab.live > watermark` | `EvictingClock` | Sweep CLOCK hand; re-blind clean subtries with `last_touch_epoch < min_reader_epoch` into 32 B `Blinded(hash)` stubs |
| `EvictingClock` | `BelowWatermark` | - | `Clean` | Memory strictly bounded; 0 restarts |

**Invariants & Canaries:**
- `state_root` equals `RefMpt` differential oracle bit-for-bit after every block (`canary: wrong-hp-prefix`, `canary: inline-threshold-bug`).
- CLOCK re-blinding never evicts dirty nodes or nodes touched at `>= min_reader_epoch` (`canary: evict-dirty-node`, `canary: skip-epoch-pin`).
- Revealed stub hash must equal expected blinded commitment (`canary: skip-reveal-hash-check`).

---

## 6. `NonceDbMachine` (`ndb`)

| From | Input | Guard | To | Effects |
|---|---|---|---|---|
| `Recovering` | `LoadCheckpoints` | >= 1 valid `CK0`/`CK1` | `Recovering` | Load newer checkpoint, replay `NDB_WAL` from `ndb_wal_seq`, verify `ndb_root` |
| `Recovering` | `ReplayComplete` | - | `Ready` | Open-addressed table + MVCC ring + `R3TrieMachine` live |
| `Ready` | `ApplyBlock(writes, epoch)` | table below max load | `ApplyingBlock` | Insert/update slots, append MVCC version ring, update `R3TrieMachine`, append `NDB_WAL` |
| `ApplyingBlock` | `WalSynced` | expired entries exist `<= epoch - R` | `ReapingBackwardShift` | Pop expired keys from FIFO; delete via **backward-shift deletion** (0 tombstones!) |
| `ReapingBackwardShift` | `Reaped` | checkpoint interval due ? `Checkpointing` : `Ready` | `Checkpointing` / `Ready` | Alternate `CK0`/`CK1` sequential write + `Fdatasync` |
| `Checkpointing` | `CkSynced` | - | `Syncing` | Record new `ndb_gen`/`ndb_block`/`ndb_root` in next `Superblock` |

**Invariants & Canaries:**
- Open-addressed table contains **0** tombstones after every reap; every key remains reachable along its probe chain (`canary: leave-tombstone`, `canary: break-shift-chain`).
- `ndb_root` matches exact Ethereum storage MPT of live non-zero nonce slots (`canary: skip-ndb-reap-trie`).
- Alternating `CK0`/`CK1` + `NDB_WAL` survives power loss at any 512 B boundary (`canary: skip-ndb-ck-sync`).
