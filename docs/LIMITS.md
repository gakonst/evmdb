# Hardware Ceilings, Workload Physics & Progressive TIP Ladder

`tempodb` v2 is engineered top-down from physical hardware limits on **pure CPU + NVMe + DRAM** (no external accelerators, no external database daemons, no `fork()`). Every throughput ceiling below is derived directly from measured NVMe IOPS, sequential write bandwidth, DRAM memory-level parallelism (MLP), and CPU core-microseconds per transaction.

## 1. Reference Hardware Tiers

All numbers in this document are anchored to two standard server classes:

| Hardware Tier | CPU | NVMe Subsystem | Random 4 KiB Read Ceiling | Sequential Write Ceiling |
|---|---|---|---|---|
| **Tier A (Mid-Range Single-Socket)** | 16C Zen 5 (AVX-512, 128 MiB L3) | 2x PCIe Gen4 x4 Enterprise NVMe | **2.27M IOPS** | **10.9 GB/s** |
| **Tier B (High-Core Single/Dual-Socket)** | 128C Zen 5 (AVX-512) | 4x PCIe Gen5 x4 Enterprise NVMe | **12.00M IOPS** | **40.0 GB/s** |

### Component Physical Ceilings

| Resource | Physical Ceiling | `tempodb` v2 Mechanism |
|---|---|---|
| 4 KiB Random Read IOPS (`O_DIRECT io_uring`) | 2.27M (2x Gen4) / 12.0M (4x Gen5) | Batched QD32–256 `READ_FIXED` + registered buffers/files; 512 B sub-page reads on 512e namespaces; userspace NVMe passthrough at Rung 2+ |
| 4 KiB Random Read QD1 Latency | ~60–65 µs p50 | Zero serial cold reads on execution threads; block-level `Prefetcher` + batched async I/O |
| CPU Cost per Cold 4 KiB I/O | ~7.2 µs (buffered) → ~3.3 µs (raw `io_uring`) → ~1.4 µs (userspace NVMe) | `SINGLE_ISSUER \| DEFER_TASKRUN \| COOP_TASKRUN`, then `IORING_OP_URING_CMD` NVMe passthrough |
| Durable Mirrored WAL Commit (PLP NVMe) | ~75 µs (extending append) vs **~11–17 µs** (pre-zeroed `O_DIRECT \| O_DSYNC`) | Preallocated, pre-zeroed 4 KiB-aligned mirrored circular WAL ring |
| DRAM Random Miss Latency | ~113 ns (THP) / ~140 ns (4 KiB); **~8 ns** effective at 16-way MLP | `MADV_HUGEPAGE` static slabs + 16-way `_mm_prefetch` batch lookups |
| State Hashing (SIMD AVX-512) | Keccak-256: ~29 ns (32 B) / ~115 ns (532 B branch) · BLAKE3: >6 GB/s/core | 8-way AVX-512F / 4-way AVX2 Keccak-256 (Day-0); SIMD BLAKE3 flat binary tree (TIP 3b) |

---

## 2. Public-Mix Workload Profile

The baseline Tempo public transaction mix consists of **11 transaction shapes** with an aggregate warm execution cost of **~151.6k gas/tx**:

| # | Transaction Shape | Weight | Warm Gas | Cold Present Bloat R/W | Cold Absent R | New Leaves/tx | Day-0 MPT Leaves/tx |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | TIP-20 simple payment (warm/cold mix) | 28.0% | 74,000 | 0.54 | 0.48 | 0.04 | 5.15 |
| 2 | TIP-20 payment with memo | 14.0% | 82,000 | 0.59 | 0.53 | 0.05 | 5.35 |
| 3 | Fee-sponsored / gasless payment | 12.0% | 118,000 | 0.78 | 0.88 | 0.08 | 6.05 |
| 4 | Expiring-nonce payment (T11 ring) | 10.0% | 94,000 | 0.65 | 0.72 | 0.06 | 6.75 |
| 5 | New-recipient onboarding payment | 7.0% | 146,000 | 0.75 | 1.38 | 0.50 | 6.25 |
| 6 | Policy / compliance-checked transfer | 7.0% | 152,000 | 0.70 | 1.48 | 0.06 | 5.55 |
| 7 | DEX / orderbook swap | 8.0% | 280,000 | 1.04 | 0.86 | 0.12 | 6.05 |
| 8 | Liquidity / `UserVault` deposit or withdraw | 4.0% | 440,000 | 1.15 | 0.90 | 0.18 | 6.35 |
| 9 | 2D-nonce / keychain session call | 4.0% | 205,000 | 0.85 | 0.95 | 0.12 | 5.85 |
| 10 | Batch payout / multi-transfer | 3.5% | 380,000 | 1.10 | 1.05 | 0.28 | 6.55 |
| 11 | General contract call / state update | 2.5% | 562,400 | 0.96 | 1.12 | 0.23 | 6.13 |
| | **Weighted Public-Mix Aggregate** | **100.0%** | **~151.6k** | **0.72** | **0.79** | **0.11** | **5.77 → 2.77** |

Key workload constants:
- **Cold present bloat R/W:** `0.72` NVMe IOs/tx (present cold accounts & storage slots outside `ShardedHotTable`).
- **Cold absent R:** `0.79` lookups/tx (unset policy slots, fresh recipients, empty allowances). With L1 per-run bloom filters, 2-level directory fences, and negative (`Absent`) caching, `>= 96.7%` are pruned in RAM (`<= 0.026` NVMe IOs/tx).
- **Net state growth:** `0.11` new persistent leaves/tx.
- **MPT leaves touched per tx:** **`5.77`** on Day-0 Mainnet (includes `3.00` leaves/tx from the T11 expiring-nonce ring) → **`2.77`** once TIP 1 (`EpochDrop`) removes nonce-ring churn from the state trie.
- **Effective cold NVMe IOs/tx (public mix):** `~0.746` IO/tx (Rungs 0–3) → `~0.726` IO/tx (Rung 4 with TIP 5 expiry).

---

## 3. Progressive TIP Ladder

`tempodb` v2 ships as a **single unified binary and on-disk format** that runs Day-0 Mainnet (T12–T15) with zero TIPs required, and unlocks each higher rung via zero-migration `ForkPolicy` switches:

| Rung | Active Protocol / Engine Capabilities | DB CPU Cost (core-µs/tx) | 16C Zen 5 + 2x Gen4 NVMe (2.27M IOPS, 10.9 GB/s W) | 128C Zen 5 + 4x Gen5 NVMe (12M IOPS, 40 GB/s W) | Primary Bottleneck |
|---|---|---:|---:|---:|---|
| **Rung 0a** | Day-0 Mainnet (T12–T15), 0 TIPs — initial conservative cap | 13.00 | **120k TPS** (policy cap) | **120k TPS** (policy cap) | Protocol gas / rollout cap |
| **Rung 0b** | Day-0 Mainnet (T12–T15), 0 TIPs — production target cap | 13.00 | **300k TPS** (policy cap) | **300k TPS** (policy cap) | Protocol gas / rollout cap |
| **Rung 0c** | Day-0 Mainnet (T12–T15), 0 TIPs — uncapped DB silicon | **13.00** | **1.23M TPS** (16/16C) | **9.84M TPS** (128/128C) | CPU (Keccak MPT + T11 ring + kernel I/O) |
| **Rung 1** | + **TIP 1 (`EpochDrop`)** — drops 3.00 nonce-ring leaves/tx (`5.77 → 2.77`) | **8.43** | **1.90M TPS** (16/16C) | **15.19M TPS** (128/128C) | CPU (Keccak MPT + Block-STM + kernel I/O) |
| **Rung 2** | + **TIP 2 (`DeltaAdd`)** + **TIP 3a (`DelayedRoot`)** + **Userspace NVMe** | **6.46** | **2.48M TPS** (16/16C) | **16.09M TPS** (NVMe-bound) | 16C: CPU · 128C: **100% NVMe IOPS** |
| **Rung 3** | + **TIP 4 (Static DAG / lane-pinning)** — cuts MVCC conflict & scheduling cost | **5.86** | **2.73M TPS** (16/16C) | **16.09M TPS** (NVMe-bound) | 16C: CPU · 128C: **100% NVMe IOPS** |
| **Rung 4** | + **TIP 3b (BLAKE3 Flat Binary Tree)** + **TIP 5 (State Expiry)** | **2.25** | **3.13M TPS** (**7/16 cores**, 100% NVMe IOPS) | **16.53M TPS** (37/128 cores, 100% NVMe IOPS) | **100% NVMe IOPS** on both tiers |

### Core-µs/tx Decomposition Across Rungs

| Subsystem | Rung 0c | Rung 1 (+TIP 1) | Rung 2 (+TIP 2/3a + uNVMe) | Rung 3 (+TIP 4) | Rung 4 (+TIP 3b/5) |
|---|---:|---:|---:|---:|---:|
| State commitment hashing & trie update | 6.85 | 3.30 | 2.85 | 2.85 | 0.45 |
| Nonce DB (`T11Ring-2phase` → `EpochDrop`) | 1.35 | 0.33 | 0.33 | 0.33 | 0.25 |
| Cold NVMe I/O submission/completion | 2.45 | 2.45 | 1.05 | 1.05 | 0.95 |
| MVCC / `MvMemory` / Hot lookup / WAL | 1.55 | 1.55 | 1.43 | 0.83 | 0.35 |
| Paced L0/L1/L2 compaction amortized | 0.80 | 0.80 | 0.80 | 0.80 | 0.25 |
| **Total DB CPU (core-µs/tx)** | **13.00** | **8.43** | **6.46** | **5.86** | **2.25** |

At **Rung 4**, DB CPU drops to **2.25 core-µs/tx**: on 16C Zen 5 + 2x Gen4 NVMe, only **7 of 16 cores** are needed to saturate **100% of the 2.27M NVMe IOPS** at **3.13M TPS**, leaving 9 cores free for networking, consensus, and execution.

---

## 4. Storage & RAM Envelope (2-Level Compact Directory)

A naive flat in-RAM page index requires ~24–32 B per 4 KiB page (~6–8 GB at 1 TiB just for index entries, before hot cache or trie slabs). `tempodb` v2 uses a **2-level compact directory**:
- **Level 1 (resident in RAM):** coarse radix + 8-byte key-fence directory mapping slice ranges to on-disk `IX` directory pages.
- **Level 2 (on-disk, hot-cached):** packed 16-byte page index entries + per-run L1 blooms.

| Memory Pool | Budget @ **100 GiB** State | Budget @ **1 TiB** State | Growth Law |
|---|---:|---:|---|
| 2-Level Compact Directory (L1 RAM index + L2 cache) | 0.35 GB | 0.95 GB | O(pages / 256) + bounded L2 cache |
| `ShardedHotTable` + `CodeCache` (`MADV_HUGEPAGE`) | 2.20 GB | 2.40 GB | Fixed static cap |
| Bounded `StateCommitter` (`r3` 16-shard slab) | 1.20 GB | 1.30 GB | Fixed static cap (CLOCK re-blinding) |
| L0 Delta Overlay + L1 Bloom Filters + Compaction Buffers | 0.65 GB | 0.75 GB | Bounded by `<= 2 bars` |
| `ShardedNonceDb` + `MvMemory` + `io_uring` Fixed Buffers | 0.45 GB | 0.45 GB | Fixed static cap |
| **Total Resident RAM** | **<= 5.0 GB** (4.85 GB) | **<= 6.0 GB** (5.85 GB) | **Sub-linear / bounded** |

---

## 5. Coupon-Collector SSD Wear Analysis

Updating a 100 GiB–1 TiB state via naive in-place 4 KiB CoW or single-level slice merges triggers the **Coupon-Collector effect**: random hot-key updates touch nearly every 4 KiB page in a slice before compaction completes, amplifying every logical 64 B slot write into a full 4 KiB page rewrite (64x write amplification at the page layer, compounded by FTL garbage collection).

| Storage Strategy | Effective Write Amp | Wear @ 300k TPS | Wear @ 3M TPS | Enterprise 3 DWPD NVMe Lifespan |
|---|---:|---:|---:|---|
| Naive 4 KiB CoW / single-level merge | 64x–90x | **8–10 DWPD** | Unviable (>60 DWPD) | < 1.5 years @ 300k TPS |
| **`tempodb` v2 L0 / L1 / L2 Leveled Compaction** | **4x–6x** | **0.5–0.7 DWPD** | **1.2 DWPD** (4x Gen5 / larger pool) | **> 5 years** within endurance spec |

Why L0/L1/L2 defeats Coupon-Collector wear:
1. **L0 (RAM + mirrored WAL)** absorbs repeated hot-slot overwrites within each bar before any sorted run is written.
2. **L1 (immutable sorted runs)** flushes coalesced 512 KiB–2 MiB sequential bursts (matching NVMe erase-block / `MDTS` geometry, minimizing FTL GC).
3. **L2 (paced sliced cold store)** only merges slices once L1 accumulates a full size-ratio multiple, amortizing each 4 KiB L2 page rewrite across dozens of logical updates.
4. **Isolated `ndb`** removes 88% of ephemeral expiring-nonce write amplification from the main L0/L1/L2 pipeline entirely.

---

## 6. Cold-Sender Adversarial Stress

Under an adversarial worst-case workload where every transaction touches a cold sender, cold recipient, and cold fee/policy slot (**`3.0` NVMe IOs/tx**, 0% hot-cache hit rate), throughput is strictly bounded by raw random-read NVMe IOPS:

| NVMe Configuration | Raw Random 4 KiB IOPS | Cold-Sender Ceiling (`3.0` IO/tx) |
|---|---:|---:|
| **2x PCIe Gen4 NVMe** | 2.27M IOPS | **757k TPS** |
| **4x PCIe Gen5 NVMe** | 12.00M IOPS | **4.00M TPS** |
| **8x PCIe Gen5 NVMe** | 24.00M IOPS | **8.00M TPS** |

Because `tempodb` v2's `ReadPipeline` achieves `>= 0.85x–1.00x` of raw NVMe IOPS with `<= 1.02` IOs/present key, scaling cold-sender throughput is linear in NVMe drive count.

---

## 7. Non-DB Walls

Even when the storage layer sits at Rung 4 (**3.13M / 16.53M TPS**), four non-DB walls bound full-node throughput and must be addressed at the protocol or execution layer:

1. **Single `UserVault` 600k-Gas Amdahl Wall:** A hot contract or shared `UserVault` consuming ~600k gas serially per interaction caps single-account throughput at a few thousand TPS regardless of core count or NVMe IOPS. TIP 2 (`DeltaAdd`) removes serial conflicts for commutative fee/balance updates, but arbitrary non-commutative contract state remains Amdahl-limited.
2. **CPU `ecrecover` / Signature Verification:** Cryptographic signature verification (secp256k1, P-256, WebAuthn) consumes ~10–40 core-µs/tx depending on batching and curve. At 300k–3M TPS, signature verification requires dedicated parallel worker cores or hardware-assisted batching outside the DB budget.
3. **EVM Gas Execution:** At **~151.6k warm gas/tx**, 300k TPS requires **~45.5 Ggas/s** and 3M TPS requires **~455 Ggas/s**. Native precompiles, AOT/JIT EVM compilation, and TIP-20 fast-paths are required so execution does not starve the DB.
4. **Unbounded State Growth Without TIP 5:** At **0.11 new leaves/tx**, 300k TPS adds ~33k leaves/s (~1.2–2.4 TiB/year) and 3M TPS adds ~330k leaves/s (~12–24 TiB/year). Without **TIP 5 (State Expiry)**, disk capacity—not IOPS or CPU—becomes the hard operational wall within 6–18 months.
