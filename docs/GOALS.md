# tempodb Ruthless Goals

Hard, falsifiable hardware-roofline targets measured on `HEAD` against same-host direct hardware probes.
No composite scores. No extrapolated numbers.

## 1. Hardware-Roofline Targets

All ratios are `tempodb median / same-host direct hardware reference median` measured by `tempodb-bench limits` on the same machine, filesystem, and NVMe drive(s).

| Pillar | Same-Host Direct Hardware Reference | `tempodb` Target |
|---|---|---|
| **Cold 4 KiB Random Read IOPS (1x / 2x NVMe)** | Direct 16C `io_uring` `READ_FIXED` QD128 | **>= 0.85x** raw NVMe IOPS, **<= 1.02** IOs/present key, **<= 1.02x** read-byte amp |
| **Cold Absent-Key Rejection** | 0 NVMe IOs ideal | **<= 0.03** NVMe IOs / absent key (256-bit fence + 128-bit bloom + `Absent` cache) |
| **Sequential Compaction Write BW (1x / 2x NVMe)** | Direct 512 KiB `WRITE_FIXED` QD32 | **>= 0.85x** raw sequential NVMe write BW (0 kernel splits at `MDTS = 512 KiB`) |
| **Durable Mirrored WAL Commit (4 KiB PLP)** | Direct pre-zeroed 4 KiB `O_DIRECT | O_DSYNC` | **<= 1.30x** direct `O_DSYNC` p50 (dual write in 1 `io_uring_enter`, 0 512B->4K RMW) |
| **Hot DRAM Batch Lookup (`HotTable`)** | 16-way MLP THP DRAM miss | **<= 15 ns/key** (>= 65M/s/core, >= 500M/s across 16C), **0** Keccak on hot reads |
| **SIMD Keccak-256 (`r3` hashing)** | AVX-512F 8-way / AVX2 4-way | **>= 3.0x** over scalar (<= 60 ns/hash amortized on 532 B branches & 32 B keys) |
| **Bounded `r3` MPT (16 shards, 10% RAM cap)** | 16C AVX-512 Keccak roofline | **>= 3.0M** leaves/s under continuous CLOCK re-blinding (**0** restarts, **0** OOM) |
| **End-to-End 2R/2W Payment Workload** | Hardware-bound per regime | **Hot:** >= 2.0M tx/s · **Zipf(0.99):** >= 750k tx/s · **Cold:** >= 0.80x `raw_iops / cold_reads_per_tx` · **Compaction p99 <= 1.8x p50** |
| **Nonce-Ring Write Amp (`ndb`)** | Isolated high-churn ring | **< 5%** of total store write bytes; **0** tombstones across 10M+ epochs |

## 2. Eliminated Legacy Bottlenecks

- **No `fork()`, no multi-GB shmem stagers, no minor page-fault storms:** single-process thread-per-core shared-nothing shards (`W = 1..16`) with `MADV_HUGEPAGE` static arenas.
- **No buffered `pread64` / no 16x readahead bloat:** 100% `O_DIRECT` `io_uring` (`SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN | SUBMIT_ALL | CLAMP`) + registered fixed buffers & files + batched QD32-256 prefetch + multi-NVMe striping (`1..D` drives).
- **No unbounded `r3` memory / no 4-80 s worker restarts:** fixed `StaticSlab<TrieNode>` with in-place epoch-safe CLOCK subtrie re-blinding + batched async reveal.
- **No 2-24 s stop-the-world CoW merges / no O(store) index reloads:** TigerBeetle paced sliced compaction (bars & beats, 512 KiB coalesced CoW writes) + O(1) atomic double-buffered per-slice RAM index swap + `<= 2 bars` uncompacted delta cap.
- **No 75 us ext4 append-journal WAL commits & no 512B->4K NVMe RMW:** preallocated, pre-zeroed 4 KiB-aligned mirrored circular WAL ring tolerating 512 B torn sectors on crash.
- **No O(N) delta scans:** O(1) static open-addressed delta map + intrusive per-slice dirty list.
- **No cold absent-key disk probes:** exact 256-bit key fences + 128-bit bloom filter + hot-tier negative (`Absent`) cache.
- **No 88% nonce-ring write amplification:** isolated `ndb` with backward-shift deletion, MVCC ring, own mirrored WAL, alternating checkpoints, and own bounded `r3` trie.

## 3. Code, Memory & Verification Discipline

- **Zero external crates:** `Cargo.lock` contains `0` crates.io dependencies (pure `std`/`core` + raw Linux syscalls).
- **Zero steady-state heap allocations:** enforced via `CountingAllocator` + `AllocGuard::assert_zero()` across reads, writes, commits, MPT hashing, and compaction.
- **Zero `Mutex`/`RwLock` on hot paths:** shared-nothing per-core shards + lock-free SPSC rings + atomic double-buffered index generation flips.
- **Zero fake caps:** capacities derive from startup `HostProfile` / `StorageBudget`; physical exhaustion returns typed `Refusal::{Full, Busy, EpochPinned}`.
- **TigerStyle:** workspace lints deny `unwrap_used`, `expect_used`, `todo`, `unimplemented`, `dbg_macro`, `unsafe_op_in_unsafe_fn`; paired pre/post assertions; bounded loops; deterministic iteration everywhere.
- **Ironclad DST (`tempodb-sim`):**
  - `>= 1,000` deterministic seeds passing bit-for-bit against an exact Ethereum MPT differential oracle (`RefMpt`).
  - Double-run determinism (`T=1 == T=N`) producing bit-identical state roots and durable disk digests.
  - Scale-cost verification (`--scale 1,8,64`): core loop work/op growth `<= 2.0x` at 64x store size.
  - `>= 25` planted fault canaries (`--canaries`): **100% killed, 0 survived**.
- **`nanorust` feedback loop:** build, check, test, sim, and benchmark with `nanorust` as primary compiler driver, tracking compile times and `nanorust -O3` vs LLVM `-O3` runtime parity (`<= 1.00x` target).
