# tempodb — Engineering Standards

`tempodb` is a high-throughput blockchain state database written in pure Rust (zero external crates) engineered to approach the physical limits of modern NVMe drives and CPUs.

## Core Principles

1. **Zero External Dependencies**: Pure `std` / `core` plus direct Linux syscalls (`io_uring`, `O_DIRECT`, `fdatasync`, `madvise`, `mmap`). `Cargo.lock` must contain zero third-party crates.
2. **Static Allocation After Startup**: Every slab, ring, page pool, index table, trie arena, and I/O buffer is preallocated at startup from explicit `Config` bounds. Hot paths (read, write, root, WAL commit, compaction beat) must perform **zero heap allocations**, verified by `AllocGuard` / `CountingAllocator`.
3. **TigerStyle Safety**:
   - Pair preconditions and postconditions with `assert!` / `debug_assert!` on state-machine invariants.
   - Bound every loop explicitly; no unbounded retries or scans.
   - Use explicit fixed-width integer types (`u8`, `u16`, `u32`, `u64`, `u128`); avoid implicit widening or narrowing.
   - Zero `.unwrap()` or `.expect()` in library crates (enforced via workspace Clippy lints).
   - Return typed `Error` / `Refusal::Full` when fixed capacities are reached — never silently drop state.
   - Keep core state machines **sans-IO** behind explicit `IoEngine` traits so production `io_uring` and deterministic `SimIo` execute the exact same code paths.
4. **NVMe Physical Limits**:
   - 100% `O_DIRECT` `io_uring` with registered fixed buffers, registered fixed files, `SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN`, and batched QD32–QD256 submission. Zero kernel page-cache double-caching or readahead waste.
   - Preallocated, pre-zeroed mirrored circular WAL ring (`O_DIRECT | O_DSYNC`) to avoid filesystem extent-extension journal commits.
   - Paced sliced CoW compaction (bars & beats) with O(dirty) double-buffered generation handoff — no stop-the-world merges or O(store) index reloads.
   - Bounded-memory streaming MPT (`r3`) with epoch-safe CLOCK subtrie re-blinding, batched SIMD Keccak-256, and batched async reveal reads — zero OOMs, zero worker restarts.
   - Dedicated Nonce DB (`ndb`) with backward-shift reaping isolating high-churn ring tables from main compaction.
   - Hugepage-backed static slabs (`MADV_HUGEPAGE`) and software-prefetched batch lookups to exploit memory-level parallelism (MLP).
5. **Deterministic Simulation Testing (DST) & Canaries**:
   - Every storage, recovery, compaction, eviction, and trie invariant is tested under deterministic multi-seed simulation (`tempodb-sim`) injecting torn 512B writes, reordered I/O completions, power-loss crashes before/after sync, bitflips, and eviction pressure.
   - Every seed run twice must produce bit-identical state roots and logs.
   - Planted canaries (intentional fault modes) must be caught by the simulator.

## Verification Checklist

```bash
cargo fmt --all --check
cargo clippy --release --workspace --all-targets -- -D warnings
cargo test --release --workspace
cargo run --release -p tempodb-sim -- --seeds 200 --canaries
```
