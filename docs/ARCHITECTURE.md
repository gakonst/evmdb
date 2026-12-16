# tempodb v2 Architecture

`tempodb` v2 is a pure-Rust, zero-external-dependency, thread-per-core storage and parallel execution-memory engine organized into **12 workspace crates** (10 library crates + 2 binaries).

---

## 1. 12-Crate Workspace Graph

```
                    +---------------------+   +----------------------+
                    |  bin/tempodb-sim    |   |  bin/tempodb-bench   |
                    |  (DST + 40 Canaries)|   | (Roofline + Rungs)   |
                    +----------+----------+   +----------+-----------+
                               |                         |
                               +------------+------------+
                                            |
                                    +-------v-------+
                                    |  crates/sim   |  SimIo, RefStateOracle, Faults, Scale
                                    +-------+-------+
                                            |
                                    +-------v-------+
                                    | crates/engine |  TempoDb, L0/L1/L2 Compaction, ReadPipeline
                                    +---+---+---+---+
                                        |   |   |
              +-------------------------+   |   +-------------------------+
              |                             |                             |
       +------v------+               +------v------+               +------v------+
       |  crates/mv  |               |  crates/r3  |               | crates/ndb  |
       | MvMemory +  |               | StateCommit |               | Sharded     |
       | Prefetcher  |               | MPT/BLAKE3  |               | NonceDb     |
       +------+------+               +------+------+               +------+------+
              |                             |                             |
              +--------------+--------------+--------------+--------------+
                             |                             |
                      +------v------+               +------v------+
                      | crates/hot  |               | crates/wal  |
                      | HotTable +  |               | Mirrored    |
                      | CodeCache   |               | WAL + L0    |
                      +------+------+               +------+------+
                             |                             |
                             +--------------+--------------+
                                            |
                                    +-------v-------+
                                    | crates/pages  |  4K/512B Pages, 2-Level Dir, Double SB
                                    +-------+-------+
                                            |
                                    +-------v-------+
                                    |   crates/io   |  Sans-IO IoEngine (io_uring / uNVMe / SimIo)
                                    +-------+-------+
                                            |
                                    +-------v-------+
                                    |crates/primitiv|  H256, U256, ForkPolicy, SIMD Hash, AllocGuard
                                    +---------------+
```

| # | Crate | Responsibility |
|---:|---|---|
| 1 | `crates/primitives` | Fixed-width types (`H256`, `U256`, `Address`), `ForkPolicy`, `StaticSlab`/`StaticRing`/`StaticVec`, AVX-512/AVX2 Keccak-256 & BLAKE3, CRC32C, RLP, `CountingAllocator` & `AllocGuard`. |
| 2 | `crates/io` | Sans-IO `IoEngine` trait: Linux `io_uring` (`O_DIRECT`, registered fixed buffers/files, `SINGLE_ISSUER \| DEFER_TASKRUN \| COOP_TASKRUN`, multi-NVMe striping), userspace NVMe passthrough (`IORING_OP_URING_CMD`), `PreadIo`, and `SimIo`. |
| 3 | `crates/pages` | Double superblock (pages 0/1), 4 KiB pages with 512 B sub-page framing, 4-byte `expiry_epoch` leaf header, L1/L2 page kinds (`FA`, `FS`, `CODE`, `TT`, `IX`, `META`), 2-level compact directory, 2-generation CoW `PageAllocator`. |
| 4 | `crates/wal` | Preallocated, pre-zeroed 4 KiB-aligned mirrored circular WAL (`O_DIRECT \| O_DSYNC`), dual primary+mirror writes in 1 `io_uring_enter`, single-half healing, L0 delta overlays. |
| 5 | `crates/hot` | `ShardedHotTable` (`MADV_HUGEPAGE`, 16-way `_mm_prefetch` MLP, negative `Absent` cache, per-bucket seqlocks, CLOCK eviction) + immutable `CodeCache` keyed by `code_hash`. |
| 6 | `crates/r3` | `StateCommitter`: 16-shard bounded `StaticSlab` supporting Day-0 `EthMptKeccak` (CLOCK re-blinding + hash-verified reveal), TIP-3a `DelayedRoot`, and TIP-3b `FlatBinaryBlake3`. |
| 7 | `crates/ndb` | `ShardedNonceDb`: Day-0 `T11Ring-2phase` (backward-shift reaping, 0 tombstones, own mirrored WAL, alternating `CK0`/`CK1`, own MPT) + TIP-1 `EpochDrop` (O(1) epoch rotation). |
| 8 | `crates/mv` | `MvMemory` (Block-STM, TIP-2 `DeltaAdd`, `rogue-SLOAD` fallback, TIP-4 static DAG, lane-pinning) + block-level `Prefetcher`. |
| 9 | `crates/engine` | Unified `TempoDb` coordinator: L0/L1/L2 TigerBeetle paced compaction + TIP-5 expiry, `ReadPipeline`, `ForkPolicy` dispatch, recovery orchestration. |
| 10 | `crates/sim` | Deterministic simulation engine, fault injection (512 B torn sectors, reordered CQEs, crashes, bitflips), `RefStateOracle`, 40 planted canaries, scale-cost harness. |
| 11 | `bin/tempodb-sim` | Multi-seed DST, canary verification, double-run determinism, and scale-cost CLI. |
| 12 | `bin/tempodb-bench` | Hardware-roofline probe suite and Rung 0a–4 macro-benchmark CLI. |

---

## 2. On-Disk Layouts

### 2.1 L0 / L1 / L2 Leveled Storage

To defeat Coupon-Collector SSD wear (reducing 8–10 DWPD down to **0.5–0.7 DWPD @ 300k TPS** and **1.2 DWPD @ 3M TPS**), writes flow through three bounded tiers:

- **L0 (In-RAM Delta + Mirrored WAL):** O(1) static open-addressed delta map + per-slice dirty list, bounded to **`<= 2 bars`**. Absorbs hot-slot overwrites before hitting sorted storage.
- **L1 (Immutable Sorted Runs + Per-Run Blooms):** Flushed sequentially in 512 KiB–2 MiB bursts (`MDTS`-aligned, 0 kernel splits). Each run carries sorted key fences and a compact bloom filter so cold absent lookups prune L1 in RAM.
- **L2 (Sliced Cold Store):** Key space partitioned into `S` slices (`top log2(S) bits of hashed_key ^ owner_hash`). TigerBeetle paced bars & beats merge overlapping L1 runs into L2 via CoW 512 KiB bursts, publishing atomically through the double superblock.

### 2.2 2-Level Compact Directory (`<= 5 GB @ 100 GiB`, `<= 6 GB @ 1 TiB`)

Instead of holding every 4 KiB page's index entry in RAM, `tempodb` v2 splits page indexing into two levels:

- **Level 1 (Resident RAM):** Coarse radix + 8-byte key-fence table pointing to on-disk `IX` directory pages (one L1 entry covers 256 data pages = 1 MiB of state; 1 TiB of state requires only ~1M L1 entries).
- **Level 2 (On-Disk `IX` Pages, Cached):** Each 4 KiB `IX` page stores packed 16-byte page descriptors (`first_key8: u64 | page_id: u32 | checksum: u32`) plus per-page bloom fingerprints.
- **O(1) Atomic Handoff:** Double-buffered generations (`gen & 1`) allow compaction to stage `gen + 1` in the inactive buffer and publish via a single release store with zero reader stalls.

### 2.3 4 KiB Pages, 512 B Sub-Pages & 4-Byte `expiry_epoch`

Every data page (`FA` accounts, `FS` storage slots) is 4 KiB aligned and subdivided into **8 × 512 B logical sub-pages**:

```
+-------------------------------------------------------------------+
| 4 KiB Page Header (48 B): magic | kind | flags | count | gen |    |
|   page_crc32c | owner_hash (32 B)                                 |
+-------------------------------------------------------------------+
| Sub-Page 0 (512 B): [sub_crc32c | entry_dir | sorted KV records]  |
| Sub-Page 1 (512 B): [sub_crc32c | entry_dir | sorted KV records]  |
| ...                                                               |
| Sub-Page 7 (512 B): [sub_crc32c | entry_dir | sorted KV records]  |
+-------------------------------------------------------------------+

Leaf Record Header (pre-allocated from Block 0):
+-------------------+-------------------+-------------------+-------+
| key_suffix (var)  | expiry_epoch: u32 | val_len: u16      | value |
+-------------------+-------------------+-------------------+-------+
```

- **4-byte `expiry_epoch: u32`:** Present in every account and storage leaf from Block 0 (`0` when TIP 5 is inactive). Activating TIP 5 requires **zero disk migration**.
- **512 B Sub-Page Reads:** When a cold lookup targets a single account or slot on a 512e NVMe namespace, `ReadPipeline` issues a single 512 B aligned `READ_FIXED` verified by `sub_crc32c`, cutting PCIe/DMA traffic by up to 8x while preserving full 4 KiB CoW write alignment.

### 2.4 Mirrored Circular WAL (`crates/wal`)

- Preallocated and pre-zeroed ring split into equal **primary** (`[0, H)`) and **mirror** (`[H, 2H)`) halves.
- Every commit encodes a 4 KiB-aligned record (block height, parent/state/NDB roots, `ForkPolicy` epoch, sorted dirty accounts/slots/codes/destroys, CRC32C) and writes both halves in a single `io_uring_enter` with `O_DIRECT | O_DSYNC`.
- Recovery scans both halves, automatically heals any single-half 512 B torn sector or bitflip from its valid twin, and cuts off cleanly at the first invalid tail slot.

### 2.5 Isolated Nonce DB On-Disk Layout (`crates/ndb`)

- **`ndb.wal`:** Dedicated mirrored circular WAL isolating high-churn nonce writes from the main WAL.
- **`CK0` / `CK1` (`.ndbc0` / `.ndbc1`):** Alternating sequential checkpoint files written in 512 KiB bursts and synced before their `(ndb_gen, ndb_block, ndb_root)` descriptor is recorded in the main double superblock.
- Supports both Day-0 `T11Ring-2phase` snapshots and TIP-1 `EpochDrop` epoch-bucket descriptors with zero format migration.

---

## 3. `ForkPolicy` Zero-Migration Matrix

A single `ForkPolicy` bitmask stored in the superblock and WAL header governs protocol activation at any block height:

| `ForkPolicy` Flag | TIP | Rung | Affected Crates & Machines | On-Disk Migration |
|---|---|---|---|---|
| `0x00` (default) | Day-0 Mainnet (T12–T15) | 0a–0c | All 10 machines in baseline Day-0 mode | Baseline format |
| `TIP1_EPOCH_DROP` | **TIP 1** | 1 | `ndb` (`ShardedNonceDb`), `r3` (drops 3.00 nonce leaves/tx) | **None** (epoch ring pre-provisioned) |
| `TIP2_DELTA_ADD` | **TIP 2** | 2 | `mv` (`MvMemory` `DeltaAdd` + `rogue-SLOAD` guard) | **None** (execution-layer only) |
| `TIP3A_DELAYED_ROOT` | **TIP 3a** | 2 | `r3` (`StateCommitter` N-block lag queue), `wal` | **None** (lag height in WAL/SB header) |
| `TIP4_STATIC_DAG` | **TIP 4** | 3 | `mv` (`MvMemory` DAG + lane-pinning, `Prefetcher`) | **None** (execution/prefetch only) |
| `TIP3B_BLAKE3_TREE` | **TIP 3b** | 4 | `r3` (`StateCommitter` `FlatBinaryBlake3`), `primitives` | **None** (parallel commitment mode) |
| `TIP5_STATE_EXPIRY` | **TIP 5** | 4 | `engine` (`Compaction`), `pages` (4-byte `expiry_epoch`) | **None** (`expiry_epoch` present from Block 0) |

---

## 4. DST & Benchmark CLI

### Deterministic Simulation (`tempodb-sim`)

```sh
# Full verification: 1,000 seeds, double-run determinism, 40 canaries, 1/8/64x scale proof
nanorust run --release -p tempodb-sim -- --seeds 1000 --blocks 20 --double-run --canaries --scale 1,8,64

# Exercise mid-run ForkPolicy transitions across all TIPs (Rung 0c -> Rung 4)
nanorust run --release -p tempodb-sim -- --seeds 200 --fork-policy progressive --canaries
```

### Hardware-Roofline & Rung Benchmarks (`tempodb-bench`)

```sh
# Direct hardware-roofline probes (raw NVMe IOPS, 512 B sub-page, 512 KiB write BW, O_DSYNC WAL, DRAM MLP, SIMD hash)
nanorust run --release -p tempodb-bench -- limits

# End-to-end public-mix benchmark across Progressive TIP Ladder rungs (0a, 0b, 0c, 1, 2, 3, 4)
nanorust run --release -p tempodb-bench -- e2e --rung 0c --drives 2
nanorust run --release -p tempodb-bench -- e2e --rung 4 --drives 2

# Adversarial cold-sender stress (3.0 NVMe IOs/tx)
nanorust run --release -p tempodb-bench -- e2e --workload cold-sender --drives 2
```
