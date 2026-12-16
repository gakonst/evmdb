# tempodb

High-throughput Ethereum & Tempo state database written in Rust (**zero external crates**, TigerStyle, static allocation after startup, Deterministic Simulation Testing, pure CPU + NVMe + DRAM — **zero GPUs**) engineered to approach the physical limits of modern NVMe drives on realistic `public-mix` workloads.

## Unified Zero-Migration Architecture (v2)

`tempodb` v2 ships **100% drop-in compatible with Tempo Mainnet (T12–T15, zero TIPs required)** and exact Ethereum Keccak-256 RLP MPT roots, while supporting progressive protocol upgrades via per-block `ForkPolicy` switches with **zero on-disk migration**:

- **12 Workspace Crates, 0 External Dependencies:** `primitives`, `io`, `pages`, `wal`, `hot`, `ndb`, `r3`, `mvcc`, `engine`, `sim`, `tempodb-sim`, `tempodb-bench`.
- **10 Pure Sans-IO State Machines (`docs/MACHINES.md`):** running identically inside deterministic simulation (`SimIo`) and thread-per-core Linux `io_uring` (`UringIo` / `RawBlockIo`, `O_DIRECT`, registered fixed buffers & files, `SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN`, multi-NVMe striping, 512 B sub-page reads):
  1. **`SuperblockMachine`** (`crates/pages`): alternating double superblocks, strict data-sync-before-flip barrier, 2-generation CoW `PageAllocator`.
  2. **`WalMachine`** (`crates/wal`): preallocated, pre-zeroed 4 KiB-aligned circular mirrored WAL (`O_DIRECT | O_DSYNC`), dual primary+mirror writes in a single `io_uring_enter`, automatic single-half healing.
  3. **`L0/L1/L2 CompactionMachine`** (`crates/pages`, `crates/engine`): 3-tier `L0` RAM → `L1` compact sorted runs (10-bit/key bloom, ~0.8% FP, 1× sequential NVMe write amp) → `L2` radix-sorted 4 KiB pages (512-bit bloom, 2-level 16 B/page `CompactDir` keeping mandatory RAM `<= 5–6 GB` at 100 GiB–1 TiB), 4-byte `expiry_epoch` reserved from Day 0 for free TIP-5 expiry sweeps.
  4. **`ReadPipelineMachine`** (`crates/io`, `crates/pages`, `crates/engine`): 512 B sub-page & 4 KiB page cold reads, 256-bit key fences + 512-bit bloom filters, in-flight coalescing, `RawBlockIo` / passthrough backend abstraction.
  5. **`ShardedHotTableMachine`** (`crates/hot`): 16 cache-line-aligned `MADV_HUGEPAGE` shared-nothing shards (`HotSlotTable` + `HotAccountTable` + negative cache) + L2/L3-pinned `CodeCache`.
  6. **`ShardedNonceDbMachine`** (`crates/ndb`): 16-sharded expiring-nonce engine supporting **Day-0 `T11Ring`** (2-phase deterministic `ptr_i` reservation, 0 `ring_ptr` Block-STM aborts, bit-exact TIP-1093 MPT leaves) and **TIP-1 `EpochDrop`** (O(1) expired-bucket drop, 0 MPT leaves, unbounded TPS).
  7. **`MvMemoryMachine`** (`crates/mvcc`): 16-shard lock-free Block-STM + first-class commutative `DeltaAdd`/`SubBounded` (optimistic folding with exact Day-0 mid-block rogue `SLOAD` prefix materialization; zero-barrier in TIP-2), multi-selector hot-domain lane pinning (`UserVault`, 6 `StablecoinDEX` sides), and TIP-4 O(N) static DAG scheduling.
  8. **`StateCommitterMachine`** (`crates/r3`): decoupled from flat disk storage — 16-shard parallel `EthMptKeccak` (AVX-512F x8 / AVX2 x4, epoch-safe CLOCK re-blinding + hash-verified reveal), **TIP-3b `FlatBinaryBlake3Committer`** (pure-Rust AVX-512F x16 / AVX2 x8 BLAKE3), and **TIP-3a `DeferredRootPipeline`** (1-block delayed header root).
  9. **`PrefetcherMachine` & `AllocationGuardMachine`** (`crates/mvcc`, `crates/primitives`): speculative calldata/access-list hints + `CountingAllocator`/`AllocGuard` enforcement.

## Measured Hardware-Roofline & `public-mix` TIP Ladder Results

Measured on AMD EPYC 4585PX (16C/32T Zen 5, AVX-512, 128 MiB L3) with 2× Micron 7500 PRO 3.84 TB PCIe Gen4 x4 NVMe (`LOG-SEC = 512`, `PHY-SEC = 4096`, `MDTS = 512 KiB`) via `tempodb-bench`:

### v2 Hardware Primitives & `public-mix` Subsystems

| Benchmark | Target / Reference | `tempodb` (`nanorust -O3`) | `tempodb` (`LLVM -O3`) |
|---|---|---|---|
| **BLAKE3-256 64 B Node Hash (SIMD)** | Scalar `57.5–73.1 ns/h` | Scalar `57.48 ns/h` | AVX-512F x16 **`6.29 ns/h` (`11.63x`)** |
| **16C State Commitment (64k leaves)** | `T=1 == T=16` bit-exact | `ParallelR3` `3.11M/s` vs **`FlatBinaryBlake3` `26.85M/s` (`8.65x`)** | `ParallelR3` `13.40M/s` vs **`FlatBinaryBlake3` `75.79M/s` (`5.65x`)** |
| **2× NVMe 512 B Sub-Page Cold Reads (16C)** | `1.000` IO/key, 8× less PCIe BW | **`1,538,664 IOPS`** @ `0.79 GB/s` (`8.10x` less BW vs 4 KiB) | **`1,534,639 IOPS`** @ `0.79 GB/s` (`8.28x` less BW vs 4 KiB) |
| **2× NVMe 4 KiB Page Cold Reads (16C)** | `1.58–1.59M` raw ext4 | **`1,558,383 IOPS`** (`1.000` IO/key) | **`1,588,424 IOPS`** (`1.000` IO/key) |
| **Real NVMe `L0→L1` Flush Write-Amp** | `<= 250 B/upd` | **`105.09 B/upd`** (`39.0x` vs 4K CoW), `3.35M upd/s` | **`105.09 B/upd`** (`39.0x` vs 4K CoW), `4.11M upd/s` (`3.12 GB/s`) |
| **TIP-5 Expiry Sweep (25% expired)** | Free compaction drop | **`10.55M recs/s`**, post-expiry WA `78.78 B/upd` | **`8.57M recs/s`**, post-expiry WA `78.78 B/upd` |
| **Single Contended `UserVault` Pinned Lane** | `<= 2.0 us/tx`, 0 aborts | **`p50=0.07 us` / `p99=0.08 us`** (`19.9M ops/s` + `313M` on 15C) | **`p50=0.06 us` / `p99=0.28 us`** (`17.0M ops/s` + `475M` on 15C) |
| **`ConflictScheduler` 16C Lane Pinning** | 0 aborts | **`1,933,712 tx/s`** (`0` aborts) | **`1,943,243 tx/s`** (`0` aborts) |
| **4 KiB Pre-Zeroed Mirrored WAL (`O_DSYNC`)** | `11.1–11.3 us p50` raw | `10.9–11.7 us p50` (`0.98–1.04x` raw) | `10.8 us p50` (`0.96x` raw) |

### `public-mix` Progressive TIP Ladder (16C `ShardedTempoDb`, 8,192 tx/block, real `UringIo` WAL)

Exact 11-shape `public-mix` distribution (72.4% cold bloat recipients, 79.8% cold absent lookups, 12.6% new leaves, `FeeManager` + `NonceManager` + pinned `UserVault` + 6 `StablecoinDEX` sides + 16 portals):

| Rung | Active `ForkPolicy` | `nanorust -O3` (In-Engine) | `LLVM -O3` (In-Engine) | `LLVM -O3` (Real 2× NVMe Cold, `0.725 IO/tx`, Pipe / Seq) | Tail (`p99/p50`) |
|---|---|---:|---:|---:|---:|
| **Rung 0c** *(0 TIPs)* | Mainnet T12–T15 (T11Ring + Block-STM + Sync Eth-MPT) | `115,021 tx/s` | **`178,300 tx/s`** | `178,829` / `159,847 tx/s` | `1.03–1.04x` |
| **Rung 1** | `+ TIP 1` (EpochDrop nonces out-of-MPT) | `220,979 tx/s` | **`289,835 tx/s`** | `286,014` / `239,638 tx/s` | `1.01–1.07x` |
| **Rung 2** | `+ TIP 2` (Block-End Fees) + `TIP 3a` (Delayed Root) | `251,843 tx/s` | **`306,339 tx/s`** | **`361,017`** / `291,946 tx/s` | `1.03–1.07x` |
| **Rung 3** | `+ TIP 4` (Enforced Access Lists / Static DAG, 0 aborts) | `451,737 tx/s` | **`765,976 tx/s`** | **`621,681`** / `443,915 tx/s` | `1.03–1.12x` |
| **Rung 4** | `+ TIP 3b` (Flat Binary BLAKE3) + `TIP 5` (State Expiry) | `460,958 tx/s` | **`818,464 tx/s`** | **`588,547`** / `416,634 tx/s` | `1.00–1.18x` |

### Persistent 16-Thread `WorkerPool` Update (`0` Hot-Path Allocs at `T=16`)

Replaced per-block `std::thread::scope` spawns across `mvcc`, `ndb`, `r3`, and `engine` with a zero-dependency persistent 16-thread `WorkerPool` (`crates/primitives/src/pool.rs`, `0` allocations over 1,000 16-thread dispatches):
- **Rung 0c (0 TIPs):** `190,947 tx/s` (`0` hot-path allocs at `T=16`)
- **Rung 1 (+TIP1 EpochDrop):** `344,605 tx/s` (`0` hot-path allocs at `T=16`)
- **Rung 2 (+TIP2 + TIP3a):** `367,747 tx/s` (`387,985 tx/s` piped real 2× NVMe cold, `0` hot-path allocs at `T=16`)
- **Rung 3 (+TIP4 Static DAG):** `699,666 tx/s` (`719,851 tx/s` piped real 2× NVMe cold)
- **Rung 4 (+TIP3b BLAKE3 + TIP5):** `666,575 tx/s` (`712,758 tx/s` piped real 2× NVMe cold)

*(Remaining headroom to the `1.23M–3.13M TPS` 16C silicon roofline in `docs/LIMITS.md`: overlapping `io_uring` WAL flush across blocks and unprivileged `/dev/ng*` NVMe passthrough.)*

## Deterministic Simulation & 40/40 Planted Canaries

`tempodb-sim` verifies every read and every committed Ethereum MPT / BLAKE3 / NDB state root bit-for-bit against pure differential oracles under reordered completions, torn 512 B sectors, abrupt power-loss reboots, bitflips, Block-STM conflicts, rogue mid-block `FeeManager` `SLOAD`s, live zero-migration `ForkPolicy` transitions, and `AllocGuard` enforcement:

- **v1 DST:** **1,000 / 1,000 seeds PASS** (20,000 blocks, 3,000 crash-recoveries, `0` hot-path allocs, 100% double-run bitwise determinism).
- **Scale proof (`--scale`):** `work/op` at 1× = `1.19`, 8× = `1.33`, 64× = `1.38` (`1.16x` growth at 64× scale, bound `<= 2.00x`).
- **v2 DST (`--v2`):** **10 / 10 seeds × 5 `ForkPolicy` rungs PASS** (1,000 blocks, 17,000 txs, 550 aborts, 8,000 delta folds, 400 rogue `SLOAD` materializations, 500 L1 flushes with 190 TIP-5 expired, 200 L2 merges, 50 crash-recoveries, 40 live Rung 0→4 fork switches, `0` hot-path allocs, **`T=1 == T=4/16` bit-exact 100%**).
- **Planted Canaries (`--canaries`):** **40 / 40 killed, 0 survived** across all 10 state machines (98.4 ms).

## Building & Testing

```sh
# Build & test with nanorust (primary fast feedback loop) or cargo
nanorust test --release --workspace
cargo clippy --workspace --all-targets -- -D warnings
nanorust run --release -p tempodb-sim -- --seeds 1000 --blocks 20 --all
nanorust run --release -p tempodb-bench -- --bench all --dir1 /path/to/nvme1 --dir2 /path/to/nvme2
```

See `docs/LIMITS.md`, `docs/GOALS.md`, `docs/MACHINES.md`, and `docs/ARCHITECTURE.md`.
