# tempodb Architecture

## Layered Crate Graph

```
                    +--------------------+
                    |   bin/tempodb-sim  |  (Multi-seed DST + Oracle + Canaries)
                    |  bin/tempodb-bench |  (Live NVMe & Engine Micro/Macro Benches)
                    +---------+----------+
                              |
                    +---------v----------+
                    |   crates/engine    |  Unified TempoDb + Paced Sliced Compaction
                    +----+----+----+-----+
                         |    |    |
          +--------------+    |    +---------------+
          |                   |                    |
   +------v------+     +------v------+      +------v------+
   | crates/hot  |     |  crates/r3  |      | crates/ndb  |
   | Hot Record  |     | Bounded MPT |      | Isolated    |
   | Table + MLP |     | 16-Shard    |      | Nonce DB    |
   +------+------+     +------+------+      +------+------+
          |                   |                    |
          +---------+---------+----------+---------+
                    |                    |
             +------v------+      +------v------+
             |crates/pages |      | crates/wal  |
             | 4 KiB Pages |      | Mirrored    |
             | Radix Index |      | WAL + Delta |
             +------+------+      +------+------+
                    |                    |
                    +---------+----------+
                              |
                       +------v------+
                       |  crates/io  |  Sans-IO IoEngine (Linux io_uring / Pread / SimIo)
                       +------+------+
                              |
                    +---------v----------+
                    | crates/primitives  |  H256, U256, StaticSlab, Keccak-x4/x8, CRC32C, RLP, AllocGuard
                    +--------------------+
```

## 1. On-Disk Page Format (`crates/pages`)

- **Double Superblock** at page 0 and page 1 (4 KiB each, CRC32C checksummed, monotonic `generation`, active slice manifest pointer, WAL checkpoint sequence/offset, NDB checkpoint descriptor, committed block height & state root).
- **4 KiB Aligned Data Pages** (`PF_HDR = 48 B`: magic, page kind, flags, entry count, payload end, generation, CRC32C, 32-byte owner hash):
  - `FA`: Accounts sorted by `keccak(address)` with strict 8-byte key fences, prefix compression, u16 offset directory at page tail for binary search, and 64-bit bloom/fingerprint filter.
  - `FS`: Storage slots for a single owner sorted by `keccak(slot)`, same prefix/bisect/fence layout.
  - `CODE`: Bytecode chunks keyed by `code_hash`.
  - `TT`: Trie top-table bucket summaries at bucket depth `D`.
  - `IX`: Compact 16-byte page index entries (`first_key8: u64 | page_id: u32 | checksum: u32`) partitioned per slice for O(dirty) reload.
  - `META`: Slice manifest records linking each slice `s` to its `IX` run, `TT` pages, and merged block mark `t_s`.
- **In-RAM Radix + Fence Page Index**:
  - Top radix bits jump directly into a tiny slice of sorted `IX` entries, followed by branchless binary search.
  - Double-buffered generations (`gen % 2`): compaction writes `gen + 1` into the inactive buffer and publishes via a single atomic release store — O(1) reader handoff with zero reload stalls.

## 2. Mirrored Circular Logical WAL (`crates/wal`)

- Preallocated and pre-zeroed ring split into two equal halves: **primary** and **mirror** (both 512-byte sector aligned).
- Every committed block record (header + block height + parent root + state root + NDB root + sorted dirty accounts, slots, codes, destroys + CRC32C) is written to both halves at `offset` and `offset + half_size`.
- On recovery, if either half has a torn sector or bitflip after a power loss, the valid twin heals it; any incomplete tail after the last valid synced block is discarded cleanly.
- Bounded in-RAM delta layers (`<= 2 bars`) serve reads newer than each slice's compacted mark `t_s`.

## 3. Resident Record Table (`crates/hot`)

- Static-allocated open-addressed table backed by hugepage-advised memory (`MADV_HUGEPAGE`), keyed by **raw key** (`Address` or `(Address, SlotKey)`) using a fast keyed hash so hot reads never invoke Keccak.
- Stores resident values, **negative entries (`Absent`)**, cached hashed keys, and per-block **overlay version chains** plus **EIP-6780 wipe marks** for instant commit/rollback.
- Lock-free readers via per-bucket seqlocks; bounded capacity maintained by CLOCK eviction of clean entries; software-prefetched `get_batch` exploits 16-way DRAM MLP.

## 4. Bounded-Memory Streaming MPT (`crates/r3`)

- 16-nibble sharded workers (`(nibble * W) >> 4 == worker`) fed by static lock-free SPSC rings.
- Every worker allocates trie nodes from a fixed-capacity `StaticSlab`. When occupancy crosses the eviction watermark, clean persisted subtries older than `k` blocks are re-blinded to 32-byte hash stubs **in place** — zero OOM, zero restarts.
- Cold stub reveals are collected into batches and issued via `IoEngine` at high queue depth.
- Multi-lane SIMD Keccak-256 hashes branch and leaf RLPs in parallel.

## 5. Isolated Nonce DB (`crates/ndb`)

- Dedicated static open-addressed hash table for high-churn bounded storage (e.g., 3M-slot expiring-nonce ring + seen set).
- Zeroed entries are queued onto a static FIFO and removed via **backward-shift deletion** once `R` epochs have passed, keeping probe lengths bounded forever with zero tombstones.
- Carries its own MVCC version ring, mirrored WAL, alternating checkpoints (`.ndbc0` / `.ndbc1`), and bounded `r3` trie, referenced from the main superblock.

## 6. Paced Sliced CoW Compaction (`crates/engine`)

- Key space split into `S` slices (`top log2(S) bits of hashed_key ^ owner_hash`).
- A **bar** spans `K` blocks; each finalized block executes one **beat** with deterministic quota `div_ceil(remaining_entries, remaining_beats)`.
- Each beat rewrites whole slices sequentially via CoW into pre-reserved free pages, syncs data, flips the slice manifest + double superblock, and swaps the double-buffered RAM index generation atomically.
- Live delta layers never exceed 2 bars.
