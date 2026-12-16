# tempodb v2 Goals & Exit Gates

`tempodb` v2 is a **unified, zero-migration, TIP-ready blockchain state database** engineered for pure CPU + NVMe + DRAM. It ships **Day-0 Mainnet (T12–T15) compatible with zero TIPs required**, and unlocks every rung of the Progressive TIP Ladder (TIP 1 through TIP 5) via runtime `ForkPolicy` switches with **zero on-disk data migration**.

---

## 1. Zero-Migration TIP-Ready Design

Every v2 on-disk structure and state machine is provisioned from Block 0 so protocol upgrades require flipping a `ForkPolicy` bit at a fork height—never re-indexing, re-hashing, or migrating historical pages:

| Capability | Day-0 Mainnet (T12–T15, 0 TIPs) | TIP Upgrade (`ForkPolicy` Switch) | Disk Migration |
|---|---|---|---|
| **State Commitment** | `EthMptKeccak` (exact Ethereum hexary RLP MPT, AVX-512/AVX2 Keccak-256) | **TIP 3a** `DelayedRoot` (pipelined N-block lag) · **TIP 3b** `FlatBinaryBlake3` | **Zero** |
| **Expiring Nonces** | `T11Ring-2phase` (isolated `ndb`, backward-shift reaping, 0 tombstones) | **TIP 1** `EpochDrop` (O(1) epoch rotation, 0 MPT leaves/tx) | **Zero** |
| **Parallel Execution** | `Block-STM` optimistic MVCC (`MvMemory`) | **TIP 2** `DeltaAdd` (+ `rogue-SLOAD` guard) · **TIP 4** Static DAG + lane-pinning | **Zero** |
| **State Lifecycle** | 4-byte `expiry_epoch = 0` pre-allocated in every leaf header | **TIP 5** State Expiry (compaction-time eviction + proof-based resurrection) | **Zero** |

---

## 2. Hard Engineering Invariants

These invariants are non-negotiable and continuously enforced by CI, workspace lints, and deterministic simulation:

1. **Zero external crates:** `Cargo.lock` contains **0** third-party crates. Pure Rust `std`/`core` + direct Linux syscalls (`io_uring`, `O_DIRECT`, `fdatasync`, `mmap`, `madvise`).
2. **Zero hot-path heap allocations:** Every slab, ring, page pool, directory buffer, trie arena, MVCC slot, and I/O buffer is preallocated at startup. `CountingAllocator` + `AllocGuard::assert_zero()` enforces **0 allocations and 0 reallocations** across reads, writes, MVCC execution, WAL commits, state commitment, nonce reaping, and compaction beats.
3. **TigerStyle safety & determinism:**
   - Workspace Clippy lints deny `unwrap_used`, `expect_used`, `todo`, `unimplemented`, `dbg_macro`, and `unsafe_op_in_unsafe_fn`.
   - Paired pre/post assertions on every state-machine transition; explicit loop bounds; explicit fixed-width integers (`u8`–`u128`); deterministic iteration order everywhere.
   - No fake caps and no silent drops: capacities derive from startup `HostProfile` / `StorageBudget`, and exhaustion returns typed `Refusal::{Full, Busy, EpochPinned}`.
   - Pure Sans-IO state machines: production `UringIo` and deterministic `SimIo` execute identical logic.
4. **Pure CPU + NVMe + DRAM:** Commodity CPU + NVMe + DRAM only—zero external accelerators, zero `fork()`, zero multi-GB shmem stagers, zero kernel page-cache double-caching.
5. **`nanorust` primary feedback loop:** All build, check, test, simulation, and benchmark workflows run with `nanorust` as the primary compiler driver, tracking compile latency and `nanorust -O3` vs `LLVM -O3` runtime parity (**`<= 1.00x`** target).

---

## 3. Measurable v2 Targets & Exit Gates

All hardware-roofline ratios are measured on `HEAD` via `tempodb-bench` against same-host direct hardware probes. No composite scores; no extrapolated numbers.

### 3.1 Hardware-Roofline & Storage Gates

| Pillar | Reference Baseline | v2 Target / Exit Gate |
|---|---|---|
| **Cold 4 KiB Random Read IOPS** | Direct 16C `io_uring` `READ_FIXED` QD128 | **>= 0.85x** raw NVMe IOPS, **<= 1.02** IOs/present key, **<= 1.02x** read-byte amp |
| **512 B Sub-Page Cold Read** | Direct 512 B `O_DIRECT` random read (512e NS) | **>= 0.85x** raw sub-page IOPS, **<= 0.25x** DMA bytes vs 4 KiB read |
| **Cold Absent-Key Rejection** | 0 NVMe IOs ideal | **<= 0.03** NVMe IOs/absent key (L1 bloom + 2-level dir fences + `Absent` cache) |
| **L0/L1/L2 Compaction Write BW** | Direct 512 KiB `WRITE_FIXED` QD32 | **>= 0.85x** raw sequential NVMe write BW, **0** kernel splits at `MDTS = 512 KiB` |
| **SSD Wear (Coupon-Collector Guard)** | 4 KiB CoW baseline (8–10 DWPD) | **0.5–0.7 DWPD** @ 300k TPS · **<= 1.2 DWPD** @ 3M TPS |
| **Durable Mirrored WAL Commit** | Direct pre-zeroed 4 KiB `O_DIRECT \| O_DSYNC` | **<= 1.30x** direct `O_DSYNC` p50 (dual write in 1 `io_uring_enter`, 0 512B→4K RMW) |
| **Hot DRAM Batch Lookup (`ShardedHotTable`)** | 16-way MLP THP DRAM miss | **<= 15 ns/key** (>= 65M/s/core), **0** Keccak on hot reads |
| **SIMD State Hashing** | Scalar Keccak-256 / BLAKE3 | Keccak-256 **>= 3.0x** over scalar (AVX-512F x8 / AVX2 x4) · BLAKE3 **>= 6 GB/s/core** |
| **Bounded `StateCommitter` (10% RAM cap)** | 16-shard parallel roofline | **>= 3.0M** MPT leaves/s under continuous CLOCK re-blinding (**0** restarts, **0** OOM) |
| **Resident RAM Envelope** | 2-level compact directory | **<= 5.0 GB** @ 100 GiB on-disk state · **<= 6.0 GB** @ 1 TiB on-disk state |
| **Nonce-Ring Write Amp (`ShardedNonceDb`)** | Isolated high-churn ring | **< 5%** of total store write bytes; **0** tombstones across 10M+ epochs |

### 3.2 Progressive TIP Ladder Throughput Gates

| Rung | 16C Zen 5 + 2x Gen4 NVMe | 128C Zen 5 + 4x Gen5 NVMe | DB CPU Budget |
|---|---:|---:|---:|
| **Rung 0a / 0b** (Day-0 caps) | 120k / 300k TPS | 120k / 300k TPS | <= 13.00 core-µs/tx |
| **Rung 0c** (Day-0 uncapped DB silicon) | **>= 1.23M TPS** | **>= 9.84M TPS** | <= 13.00 core-µs/tx |
| **Rung 1** (+TIP 1 `EpochDrop`) | **>= 1.90M TPS** | **>= 15.19M TPS** | <= 8.43 core-µs/tx |
| **Rung 2** (+TIP 2/3a + userspace NVMe) | **>= 2.48M TPS** | **>= 16.09M TPS** | <= 6.46 core-µs/tx |
| **Rung 3** (+TIP 4 Static DAG) | **>= 2.73M TPS** | **>= 16.09M TPS** | <= 5.86 core-µs/tx |
| **Rung 4** (+TIP 3b BLAKE3 + TIP 5 Expiry) | **>= 3.13M TPS** (<= 7/16 cores) | **>= 16.53M TPS** | <= 2.25 core-µs/tx |

### 3.3 Verification & DST Exit Gates

A v2 release candidate passes only when **all** of the following pass cleanly on `HEAD`:

- `cargo fmt --all --check` and `cargo clippy --release --workspace --all-targets -- -D warnings`: **0 warnings**.
- **Zero third-party crates:** `Cargo.lock` verified empty of external dependencies.
- **Zero hot-path allocations:** `AllocGuard` passes across all unit, integration, sim, and benchmark runs.
- **Multi-seed DST (`tempodb-sim`):** **>= 1,000 seeds** passing bit-for-bit against the pure differential oracle (`RefStateOracle`) across torn 512 B sectors, reordered I/O completions, power-loss crashes, bitflips, eviction pressure, and mid-run `ForkPolicy` transitions.
- **Double-run determinism:** `T=1 == T=N` producing bit-identical state roots, NDB roots, and durable disk digests.
- **Scale-cost proof (`--scale 1,8,64`):** core loop `work/op` growth **<= 2.0x** at 64x store size.
- **Planted fault canaries (`--canaries`):** **>= 35 canaries** (40 defined across all 10 state machines) — **100% killed, 0 survived**.
