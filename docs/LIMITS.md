# Hardware Ceilings & Eliminated Bottlenecks

`tempodb` is designed top-down from physical hardware limits rather than incremental tuning.

## 1. Physical Hardware Ceilings (Reference NVMe Class: Micron 7500 PRO / Samsung PM9A3)

| Resource | Typical Enterprise NVMe Ceiling (1 drive / 2x RAID0) | Engineering Target in `tempodb` |
|---|---|---|
| 4 KiB Random Read IOPS (`O_DIRECT io_uring`) | ~1.1M / ~2.2M IOPS | Batched QD32–256 `READ_FIXED` with registered buffers & files; zero buffered `pread` |
| 4 KiB Random Read QD1 Latency | ~60–65 µs p50 | Never issue cold reads serially on execution thread; whole-batch prefetch |
| CPU Cost per 4 KiB I/O | ~7.2 µs (buffered miss) → ~4.8 µs (ext4 fixed) → ~3.3 µs (raw NVMe fixed) → ~2.9 µs (passthrough) | `O_DIRECT` + `IORING_REGISTER_BUFFERS` + `IORING_REGISTER_FILES` + `SINGLE_ISSUER \| DEFER_TASKRUN` |
| 16 KiB Random Read IOPS | ~86% of 4 KiB IOPS (~4x payload/CPU) | Support multi-page bucket extents & 4 KiB/16 KiB aligned I/O |
| Sequential Write Bandwidth (1 MiB, QD32) | ~4.1–5.5 GB/s per drive (~8–10.9 GB/s 2x) | Paced sliced sequential CoW bucket writes via batched `WRITE_FIXED` |
| Durable WAL Commit (PLP NVMe) | ~75 µs (extending append) vs **~14.5–17 µs** (pre-written `O_DIRECT \| O_DSYNC`) | Preallocated & pre-zeroed mirrored circular WAL ring |
| DRAM Random Miss Latency | ~113 ns (THP) / ~140 ns (4 KiB pages); **~8 ns** effective at 16-way MLP | `MADV_HUGEPAGE` static slabs + software-prefetched `get_batch` |
| Keccak-256 (Zen 4 / AVX2 / AVX-512) | ~190–204 ns scalar vs **~54–68 ns** per hash batched 4x/8x | Batched multi-lane SIMD Keccak-256 for MPT branch & leaf hashing |

## 2. Bottlenecks Explicitly Eliminated

| Legacy Bottleneck | Root Cause | `tempodb` Solution |
|---|---|---|
| Buffered `pread64` QD1 stalls & 16x read-byte amplification | Kernel readahead (`read_ahead_kb`) + page-cache double caching + serial I/O | 100% `O_DIRECT` `io_uring` with fixed buffers/files & batched async prefetch |
| Unbounded MPT RAM growth & 4–80 s worker restarts | Forked root workers pinned old epochs, blocking in-place eviction | Single-process threads + static bounded `r3` arena with epoch-safe CLOCK subtrie re-blinding |
| Stop-the-world 2–24 s merges & 0.6–1.3 s O(store) index reloads | All-at-once forked CoW merge + full meta-chain re-parse on adoption | TigerBeetle paced sliced compaction (bars & beats) + O(1) double-buffered index handoff |
| 6–8 GB stager shmem & minor page-fault storms | Multi-process `fork()` + `MAP_SHARED` rings + `madvise` faults | Preallocated static pools inside one process; zero `fork()`, zero steady-state allocations |
| 88% write amplification from expiring-nonce ring churn | Mixing 3M-slot high-churn ring with 100 GiB cold storage tries | Isolated `ndb` crate: static open-addressed table + backward-shift reaping + own WAL/checkpoint/trie |
| Ext4 append-journal WAL commits (75 µs) | Extending WAL file size per block | Preallocated, pre-zeroed mirrored circular WAL ring (`O_DIRECT \| O_DSYNC`) |
| Cold absent-key disk reads (e.g. unset policy slots) | Probing disk when a key is not in cache | Strict 8-byte page key fences + per-page fingerprint filter + hot-tier negative (ABSENT) cache |
| Unchecked heap growth & silent drops under load | Dynamic `HashMap` / `Vec` allocations | Fixed-capacity `StaticSlab` / `StaticRing` / `StaticVec` returning `Refusal::Full`, verified by `AllocGuard` |
