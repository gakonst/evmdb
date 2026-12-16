# tempodb

High-throughput Ethereum state database written in Rust (zero external crates, TigerStyle, static allocation after startup, Deterministic Simulation Testing) engineered to approach the physical limits of modern NVMe drives.

## Architecture

`tempodb` is built around **six pure Sans-IO state machines** (`docs/MACHINES.md`) running identically inside deterministic simulation (`SimIo`) and thread-per-core Linux `io_uring` (`UringIo`, `O_DIRECT`, registered fixed buffers & files, `SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN`, multi-NVMe striping):

1. **`SuperblockMachine`** (`crates/pages`): alternating double superblocks (pages 0/1), strict data-sync-before-flip barrier, 2-generation CoW `PageAllocator`.
2. **`WalMachine`** (`crates/wal`): preallocated, pre-zeroed 4 KiB-aligned circular mirrored WAL (`O_DIRECT | O_DSYNC`), dual primary+mirror writes in a single `io_uring_enter`, automatic single-half bitflip/torn-sector healing.
3. **`CompactionMachine`** (`crates/engine`): TigerBeetle-style paced sliced compaction (bars of `K` blocks, uniform per-block beats, hard `<= 2 bars` uncompacted backpressure), 512 KiB coalesced CoW sequential writes, O(1) atomic per-slice double-buffered `PageIndex` swap, EIP-6780 destroy propagation & pruning.
4. **`ReadPipelineMachine`** (`crates/engine`, `crates/hot`): `MADV_HUGEPAGE` open-addressed `HotTable` with 16-way circular `_mm_prefetch` MLP, O(1) `DeltaLayer` lookup, 256-bit key fences + 512-bit per-page bloom filters (`k = 6`), in-flight page coalescing, batched `READ_FIXED`.
5. **`R3TrieMachine`** (`crates/r3`): 16-nibble sharded bounded `StaticSlab<TrieNode>` Ethereum MPT, batched 8-way AVX-512F / 4-way AVX2 Keccak-256, in-place epoch-safe CLOCK subtrie re-blinding + hash-verified reveal (zero worker restarts, zero OOM).
6. **`NonceDbMachine`** (`crates/ndb`): isolated high-churn expiring-nonce storage with backward-shift deletion (zero tombstones), own mirrored WAL, alternating checkpoints (`CK0`/`CK1`), and own bounded `ParallelR3` trie.

## Measured Hardware-Roofline Results

Measured on AMD EPYC 4585PX (16C/32T Zen 5, AVX-512, 128 MiB L3) with 2x Micron 7500 PRO 3.84 TB PCIe Gen4 x4 NVMe (`PHY-SEC = 4096`, `MDTS = 512 KiB`) via `tempodb-bench`:

| Benchmark | Same-Host Direct Reference | `tempodb` (`nanorust -O3`) | `tempodb` (`LLVM -O3`) |
|---|---|---|---|
| **1x NVMe Cold 4 KiB Reads (16C, QD64/C)** | `788k–793k IOPS` | `789,008 IOPS` (`1.00x` raw, `1.000` IO/key) | `796,297 IOPS` (`1.00x` raw, `1.000` IO/key) |
| **2x NVMe Striped Cold 4 KiB Reads (16C, QD64/C)** | `1.58M–1.59M IOPS` | `1,569,704 IOPS` (`0.99x` raw, `1.000` IO/key) | `1,588,747 IOPS` (`1.00x` raw, `1.000` IO/key) |
| **1x NVMe 512 KiB CoW Page-Build + Write** | `5.77–5.96 GB/s` | `5.26 GB/s` (`0.91x` raw) | `5.54–5.75 GB/s` (`0.93–0.97x` raw) |
| **2x NVMe Striped 512 KiB CoW Page-Build + Write** | `9.05–9.36 GB/s` | `8.32 GB/s` (`0.89x` raw) | `8.13–8.67 GB/s` (`0.90–0.93x` raw) |
| **Cold 100% Absent-Key Rejection** | `0` IOs ideal | `11.5M–12.4M/s`, **`0.0074` NVMe IOs/key** (99.26% pruned) | `15.9M–16.2M/s`, **`0.0074` NVMe IOs/key** (99.26% pruned) |
| **4 KiB Pre-Zeroed Mirrored WAL (`O_DSYNC`)** | `11.1–11.3 us p50` | `10.9–11.7 us p50` (`0.98–1.04x` raw) | `10.8 us p50` (`0.96x` raw) |
| **Bounded 16-Shard `ParallelR3` MPT (64k leaves)** | `T=1 == T=16` bit-exact | `3.20M–3.34M leaves/s` (`0` restarts) | `10.58M–11.80M leaves/s` (`0` restarts) |
| **Keccak-256 SIMD (32 B / 532 B branch)** | Scalar `227 / 891 ns` | AVX2 x4 `132 / 536 ns` (`3.46–3.68x`) | AVX-512F x8 `28.6 / 114.8 ns` (`7.76–7.95x`) |
| **`HotSlotTable` (256 MiB DRAM, 16-way MLP)** | Scalar `84.4 ns/key` | `126–135 ns/key` (`80–91 Mops/s` 16C) | `33.6–36.9 ns/key` (`178–184 Mops/s` 16C) |
| **E2E `TempoDb<UringIo>` Zipf(0.99) 2R/2W** | Continuous paced compaction | `32,281 tx/s`, `p50=7.69 ms`, `p99/p50=1.20x`, **`0` allocs** | `43,713 tx/s`, `p50=5.78 ms`, `p99/p50=1.18x`, **`0` allocs** |

## Deterministic Simulation & Planted Canaries

`tempodb-sim` verifies every read and every committed Ethereum MPT state root & NDB root bit-for-bit against a pure differential oracle (`RefStateOracle`) under reordered completions, torn 512 B sectors, abrupt power-loss reboots, bitflips, and strict `AllocGuard` zero-allocation enforcement:

- **1,000 / 1,000 seeds PASS** (20,000 blocks, 3,000 crash-recoveries, `0` hot-path heap allocations, 100% double-run bitwise determinism).
- **Scale proof (`--scale`):** `work/op` at 1x = `1.19`, 8x = `1.33`, 64x = `1.38` (`1.16x` growth at 64x scale, bound `<= 2.00x`).
- **Planted Canaries (`--canaries`):** **25 / 25 killed, 0 survived** across all 6 state machines.

## Building & Testing

```sh
# Build & test with nanorust (or cargo)
nanorust test --workspace
nanorust run --release -p tempodb-sim -- --seeds 200 --blocks 20 --all
nanorust run --release -p tempodb-bench
```

See `docs/GOALS.md`, `docs/MACHINES.md`, `docs/ARCHITECTURE.md`, and `docs/LIMITS.md`.
