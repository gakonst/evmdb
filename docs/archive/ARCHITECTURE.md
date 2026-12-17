# evmdb-archive: one durable prefix, three access paths

**Design contract for `--storage.v3`.** An executed block supplies the immutable rows,
their inverse changes and the keys needed to index them. Persist those rows **once**.
Derive two indexes from the same stream. Never fetch yesterday's postings to append today's.
One manifest selects a consistent prefix across all three paths. The only independently
recoverable frontier is evmdb state. The production format and budgets below are targets,
not claims that the prototype implements them or that a drive has been benchmarked.

```text
                          canonical block + reverts
                    +---------------+--------------+
                    |               |              |
              ordinal rows      hash -> tx      key -> blocks
              Static Store      TxHashIndex     HistoryIndex
              forever append    seal once       merge once
                    +---------------+--------------+
                                    | data sync -> manifest sync
                             S = durable static tip
                                    | verified replay (C,S]
                             C = evmdb checkpoint
                           state + WAL + ParallelR3
```

Pure Rust, no third-party engine, codec or runtime. `archive-primitives` defines wire
types/CRC/LZ4/postings; `archive-io` owns fixed buffers and completion identities.
`archive-static` and `archive-index` produce extents. Only `archive-engine` may publish
through `archive-manifest`. Production and `archive-sim` drive the same state machine.
Bound staging, inflight bytes, builders, reader pins and merge work at open. Reserve
before accepting a block; on exhaustion return backpressure, never a partial block.

## 1. What v2 pays for

Baseline: [Tempo c600587c](https://github.com/tempoxyz/tempo/blob/c600587cd3d138e7987e059a9f897630cd2cf6ca/Cargo.toml)
pins [Reth 94cda3c9](https://github.com/paradigmxyz/reth/tree/94cda3c9c353696cee0f924874681818088a494b).
Paths below are relative to Reth's `crates/storage`. Costs distinguish cold misses from hits.

| v2 operation | Dependency on the critical path | v3 change |
|---|---|---|
| NippyJar ordinal | Four paths per segment: data, `.off`, `.conf`, `.idx` (index need not exist). Data and offsets have separate mmaps. Cold `.off[i..i+1]` must fault **before** the data address is known. Two 4 KiB faults for 20 B = 409.6× host page traffic, before boundary crossings/readahead; hot pages need neither fault. | Compute a sector, or locate a frame in a resident directory. |
| NippyJar encoding | Default segment config selects LZ4; when enabled, `write_column` compresses individual values, so even a one-column row resets the match window. Mutable offsets alone cost `1 + 8(rows × columns + 1)` B. | No codec or offsets for fixed widths. Share an LZ4 window across rows. |
| Changeset recovery | First reconcile jar offsets/data against config; then `heal_changeset_sidecar` reconciles **three** views: header range, healed row count and additional `.csoff` block offsets, including interrupted prune. | Embed block identity, count and row boundaries together. |
| `TransactionHashNumbers` | Random 32 B hashes overlap existing sorted runs. At an **assumed** 10–30× leveled LSM write amplification, each 40 B pair costs 400–1,200 B, or 120–360 MB/s at 300k inserts/s. Actual amplification depends on level overlap, compression, WAL and compaction counters. | Seal immutable hash epochs; never merge older hashes. |
| `AccountsHistory` / `StoragesHistory` | Each nonempty per-key append synchronously gets the last shard, decodes a `BlockNumberList` (`IntegerList(RoaringTreemap)`), appends, possibly splits and serializes it back. Batching combines changes **per key**, not one read per transaction. Rayon parallelizes storage reads without removing them. | Append (key, block) from the changeset, deduplicate in RAM. |
| RocksDB miss / recovery | A 16 KiB default data block is 32 sectors or 2,048× an 8 B answer before compression/cache effects. The 1,717-line `providers/rocksdb/invariants.rs` **including tests** compares against stage checkpoints, prunes ahead-of-tip hashes, heals from changesets or asks for unwind. | One selected generation; no independent index tip to reconcile by guesswork. |

Sources: [jar paths and mappings][jar], [value writes][jarwriter], [segment config][segment],
[sidecar recovery][writer], [block size, history writes and snapshots][rocks],
[integer list][list], [cross-store checks][heal]. Neither 10–30× nor two page faults is a
universal measured constant. Measure host bytes written / logical bytes inserted over
the same warmed, steady-state interval, including the final compaction backlog.

## 2. Start at the device

Use the sibling evmdb `docs/LIMITS.md` (f2646fd5) hardware envelopes, **not** a
fabricated 512 B benchmark. PCIe x4 one-way payload before packet overhead is
`GT/s × 4 × (128/130) / 8`. At 16/32 GT/s this gives 7.877/15.754 GB/s per link.
A smaller transfer saves DMA, not necessarily media operations. Use 4 KiB command
rates as planning inputs until 512 B is probed separately.

| Per drive, decimal units | Gen4 x4 | Gen5 x4 |
|---|---:|---:|
| Wire-only ceiling, 512 B reads/s | 15.385 M | 30.769 M |
| Assumed 512 B commands/s from 4 KiB reference | 1,135,000 | 3,000,000 |
| Payload at that rate, B/s | 581,120,000 | 1,536,000,000 |
| Outstanding commands at an assumed 60 µs mean (ceil) | 69 | 180 |
| Sustained sequential write budget | 5.45 GB/s | 10 GB/s |
| 512 KiB writes/s needed (ceil) | 10,396 | 19,074 |

Two Gen4 drives: 2.27 M reads/s or 10.9 GB/s writes. Four Gen5: 12 M or 40 GB/s.
Do not add read and write peaks. Sweep queue depths 1/32/64/128/256 and report
p50/p99, actual command sizes, CPU, barriers/s and mixed bandwidth. For nonzero
MDTS the controller limit is `2^MDTS × 2^(12+CAP.MPSMIN)` B; zero specifies no such
limit. Split 512 KiB–2 MiB sequential batches at the smaller controller, kernel and
buffer limit; round down to direct-I/O alignment. Use registered files/buffers with
batched `io_uring`. Probe namespace and filesystem alignment: a 4Kn or 4 KiB-only
direct path must read a covering page, not claim a physical 512 B operation.

```text
rate <= min(random IOPS / misses per tx, sequential B/s / bytes per tx,
            cores × 1,000,000 / core-µs per tx, durable commits/s × tx per commit)
```

### Exact steady-state budgets

Let `N` be unique tx hashes, or **key-epoch pairs** for history. A hot address in 50
epochs costs 50 filter memberships. Apply each ceiling per epoch (each history table
separately), then sum; the examples use a single full-scale run. Bytes exclude L0,
I/O pools, static directories, epoch descriptors, rebuild scratch and reader-pinned
old generations. Size those explicitly; these are **not** RSS estimates.

| Resident bytes | Formula | N = 100,000,000 | N = 1,000,000,000 |
|---|---|---:|---:|
| SIMD locator at 84% | 64 ceil(N / 13.44) | 476,190,528 | 4,761,904,768 |
| Tx split directory | 160 ceil(N / 768) | 20,833,440 | 208,333,440 |
| **Tx total, 4.97024 B/key** | sum above | **497,023,968** | **4,970,238,208** |
| Blocked Bloom | 64 ceil(12N / 512) | 150,000,000 | 1,500,000,000 |
| History upper fences | 64 ceil(N / 3,969) | 1,612,544 | 16,124,992 |
| **History total, 1.51613 B/key** | sum above | **151,612,544** | **1,516,124,992** |

Count two different ratios. **Rewrite WA** = host stream bytes / first sealed stream
bytes, including that first write. **Expansion** = sealed bytes / input bytes. Full
fixed sectors and Tx buckets expand by `512/480 = 1.06667×`; each is written once.
At 100M/1B hashes the exact disk bill is 4,266,667,008 / 42,666,667,008 B
(`512 ceil(N/12)`). At 300k/s that's 12.8 MB/s and 1.10592 TB/day for hashes alone.
Static and tx target **~1.00–1.07×** for dense sequential output, not for a forced
single-row flush. History rewrite WA **≤2.0×** under the one-merge rule in section 6.
Also report physical host total: charge directory bytes, extent rounding, at least
4,096 B per manifest switch, catalog writes, rebuilds, reorgs and GC separately.
NAND/FTL amplification is not observable from application byte counts.

## 3. One publication point

All offsets below are bytes. Unsigned integers little-endian; hash/address bytes in
canonical order. No native struct padding. Zero reserved bytes and unused tail.
CRC = CRC32C Castagnoli (check `123456789 → e3069283`), covering the stated object
with its CRC field zeroed. Reject unsupported versions, invalid widths, overlapping
ranges, count/offset overflow, unexpected identity and CRC mismatch before trusting
offsets. CRC detects accidental damage, not malicious substitution.

```text
manifest.sb (8,192 B, preallocated; slot = generation & 1)
0                       4096                     8192
+------------------------+------------------------+
| SB[0]                  | SB[1]                  |
+------------------------+------------------------+
slot, byte offsets
   0 magic[8]="EVARCH01"    8 version:u32=1        12 slot:u32
  16 generation:u64        24 chain_id:u64         32 genesis_hash[32]
  64 S:u64                 72 tip_hash[32]        104 next_tx:u64
 112 catalog_off:u64      120 catalog_len:u64     128 catalog_crc:u32
 132 extent_count:u32     136 tx_sealed_to:u64    144 history_sealed_to:u64
 152 replay_floor:u64     160 reserved[3932]     4092 slot_crc:u32
```

`*_sealed_to` are **exclusive block ends**; their suffix through S is durable in
static rows and indexed by a rebuildable L0. `next_tx` is exclusive. An empty index
has end zero. Avoid rewriting all historical descriptors at each commit: the root
points to one sector-rounded record in the precreated append-only `catalog` file.
CRC covers the entire record including zero padding. Walk strictly descending
generation links to a base record (zero parent tuple); apply forward. A base has
only inserts. Bound chain depth at open and write a fresh base before exceeding
it. Charge base rewrites to metadata, not stream WA. Retain parent records while
reachable. `extent_count` must equal the final live count. Each descriptor names
an immutable range in `data-<file_id>` (decimal suffix), not current EOF.

```text
catalog record = header[40] | remove[remove_count] | insert[insert_count] | pad
 0 "CAT1"    4 remove_count:u32  8 insert_count:u32  12 parent_crc:u32
16 generation:u64  24 parent_off:u64  32 parent_len:u64
remove and insert entries: full 80 B descriptors sorted by (kind, column, lo)
 0 kind:u8   1 column:u8  2 tier:u8     3 flags:u8   4 epoch:u32
 8 lo:u64   16 hi:u64    24 file_id:u64 32 off:u64  40 bytes:u64
48 rows:u64 56 dir:u64   64 dir_len:u64 72 data_crc:u32 76 dir_crc:u32
```

`[lo,hi)` is the logical ordinal range (block for changes/history, tx number for
tx-based segments/index). `off` and `bytes` are sector aligned. `dir` is relative
to extent start, `dir_len` excludes tail padding; both zero when absent. CRCs cover
the entire extent and exact directory respectively. Static kinds 0–6 follow section 4.
Kind 7 = tx hash, 8/9 = account/storage history. Column and tier default to zero;
tier 1/2 identifies history pass. Flags zero. Store per-kind pruning floors as
kind 10 descriptors (column = affected kind, lo = hi = first retained ordinal,
other fields zero); absence means no pruning. Keep files named and fsync their
parent directory before referencing new names.

**Single writer, any number of pinned readers.**

1. Construct an unreachable generation from complete canonical blocks. Cross-check parent,
   all segment counts, body tx spans, tx/hash pairs, history keys and retained BAL hashes.
   Build its catalog and immutable in-memory snapshot including any unsealed L0 suffix.
2. Write data and catalog into fresh space. Match every CQE by request id, file and
   expected length; reject short I/O. **After** the last successful write, issue and
   await `fdatasync` on every touched file. Submission order alone is not a barrier.
3. Write exactly one inactive 4 KiB slot, await completion, then `fdatasync(manifest.sb)`.
   Only now release-publish the snapshot, acknowledge S or allow evmdb to advance C.
   On an ambiguous sync error stop the writer and reopen; don't guess or reuse extents.
4. At open validate both slots and roots independently; select highest valid generation
   on the configured chain. A torn inactive slot cannot splice roots. A valid slot with
   corrupt referenced data is a repair error, **not** permission to silently roll back
   acknowledged history. Validate small directories at open and every accessed frame;
   scrub full extent CRCs in the background. Rebuild locator and L0 before serving.
   Reclaim only bytes unreachable from **both** slots and all pinned readers.

**Partial persistence.** C comes from the durable evmdb checkpoint, never a guessed
archive field. Require `replay_floor ≤ C ≤ S` and the same canonical hash/root at C.
Read `C..=S`: authenticate C, don't execute it. Accept a contiguous, checksummed
evmdb WAL prefix after C only while its parent, block hash and post-state commitments
agree with static data through S. Discard speculative WAL beyond S; replay the missing
successors through S using complete bodies and fork rules, checking roots before each
checkpoint. If C = S, authenticate only. If C > S, a gap is pruned, or C is on another
fork, stop and restore a compatible pair. Never synthesize archive rows from plain state.

## 4. Static Store: address by ordinal, not by a second lookup

Kinds in wire order: `Headers` (0), `Transactions` (1), `Receipts` (2),
`TransactionSenders` (3), `AccountChangeSets` (4), `StorageChangeSets` (5),
`BlockAccessLists` (6). `HeaderHashes` is **column 1 of Headers**, not an eighth
Reth segment; block body metadata is column 2. All other columns are 0. Each
column owns a distinct extent. Give the smallest read its own address.

### Fixed columns

```text
512 B sector: header 32 B                                | payload 480 B
 0 "FIX1"   4 kind:u8   5 column:u8  6 count:u16          |
 8 epoch:u32  12 width:u32  16 first_ordinal:u64           | 24 × Address[20]
24 reserved:u32              28 sector_crc:u32             | or 15 × B256[32]
```

For `i = ordinal − lo`, read `off + 512 floor(i / capacity)` and select
`32 + width × (i mod capacity)`. Validate sector CRC, first ordinal, kind,
column, epoch, count and width. Only the last sector can be short. Unused slots
are zero, never a sentinel for a zero address/hash. No per-row offset table.

### Variable columns and block-native changesets

```text
extent = [frame 0][frame 1] ... [frame n-1][directory: n × 24 B][pad to 512]
directory entry = first:u64 | relative_offset:u64 | frame_bytes:u32 | rows:u32
frame (packed, not individually sector-padded)
 0 "FRM1"      4 kind:u8    5 column:u8  6 codec:u8    7 flags:u8
 8 first:u64  16 rows:u32  20 raw:u32   24 stored:u32 28 epoch:u32
32 aux:u64    40 raw_crc:u32            44 frame_crc:u32
48 [stored bytes]
decoded body = offsets:u32[rows+1] | concatenated record bytes
```

`frame_bytes = 48 + stored`. Frame CRC covers header and stored bytes, raw CRC
covers the entire decoded body. Offsets count from record area start, first 0, last
exactly its length, monotone and bounded. Directory first keys strictly increase.
Binary-search the resident directory (24 B/frame), issue a covering aligned read,
decode only the selected frame. Pack to 64 KiB decoded including offsets; isolate
oversized records and bound lengths before allocating. Codec 0 raw, 1 independent
**raw LZ4 block inside archive framing**, no external dictionary; store raw if not
smaller. This is not a concatenation of standard LZ4 stream files. Flags/aux zero
except below. For 256 rows filling 65,536 B, offsets cost 1,028 B and frame + directory
72 B: 65,608 / 64,508 = 1.0171× before compression and final extent rounding.

| Kind / column | First and row bytes |
|---|---|
| Headers / 0 | Block number; `total_difficulty_be[32] \| canonical header RLP`. |
| Headers / 2 | Block number; `first_tx:u64 \| tx_count:u64 \| canonical non-tx body RLP`. Retain ommers, withdrawals and fork-specific replay inputs; empty blocks still have rows. |
| Transactions / Receipts | Global tx number; exact chain envelope (typed tag if applicable), one per tx; preserve receipt fields needed by the chain codec. |
| BlockAccessLists | Block number; `hash[32] \| presence:u8 \| raw BAL`. Absent (0) carries no bytes; present (1) may be empty. Resolve hash via the canonical block-number mapping and compare full hash. |

For changesets set flag bit 0, `first = block`, `aux = global first change ordinal`,
and emit **one whole frame per block per kind**, even zero changes (one zero offset).
Do not split an oversized block silently: fail admission if configured decode bounds
or a u32 length would be exceeded. Use codec 0 for direct row access. Directory index
is `block − lo`. Accounts sort by address, storage by (address, slot), bytewise.
Keep the original pre-block value once; collapse intermediate writes before emitting.

```text
account row = address[20] | present:u8 | if present: canonical account RLP
storage row = address[20] | slot_be[32] | previous_value_be[32]
```

Authenticate the frame, binary-search full keys through its own offsets. The count,
row bytes and block identity share one CRC and one root. No `.csoff`, inferred runs
of empty blocks, or sidecar truncation on unwind.

## 5. TxHashIndex: spend RAM on routing, not full keys

L0 is a bounded exact table of `(B256, tx_number)` over the current suffix. Freeze at
a block boundary, build from a sorted permutation, retain the old snapshot until
the new one publishes. Newer writes enter a second reserved buffer. If sealing falls
behind, block admission. Unsealed rows recover by hashing the canonical tx envelopes.
A sealed epoch is append-only; pruning removes epochs, not tombstones in every file.

```text
one 512 B bucket, contiguous in bucket-number order
 0 "TXB1"  4 epoch:u32      8 bucket:u64      16 salt:u64
24 seed:u16  26 count:u8   27 version:u8=1    28 sector_crc:u32
32 slot[0] ... slot[11] = hash[32] | tx_number:u64   (12 × 40 B)

one resident locator line, aligned 64 B
+---------------+---------------+-----+---------------+
| lane 0 (u32)  | lane 1 (u32)  | ... | lane 15       |
+---------------+---------------+-----+---------------+
31         12 11             0
[    fp20    |    epoch12    ]    epoch 0 = empty
```

**Packing matters.** Plain `hash % ceil(N/12)` overflows many buckets; dividing by
average occupancy alone does not buy one read. The dense format uses a resident
split directory. Sort the epoch by full hash into groups of up to 768 keys. A group
of n keys has m = ceil(n/12) contiguous buckets. Recursively split m leaves into
`l=floor(m/2)` and `m−l`; choose the first u16 seed giving exactly `floor(n×l/m)`
left keys. Route left iff `H × m < l × 2^64` in u128 arithmetic, with
`H=fast_hash64(salt_le || group_u64_le || preorder_node_u16_le || seed_le || hash)`
using the v1 primitives mixer. Recurse on each subset. Every leaf fits, depth ≤6.
Use one salt per epoch; on seed exhaustion retry a bounded number of salts, then
refuse the seal. This is **build CPU** to benchmark, not free random placement.

Store the m−1 internal seeds in preorder in the first m−1 bucket headers of that
group, last seed field zero. Sort live slots by hash, zero the rest. Reconstruct
`first_hash[32] | n:u16 | seeds[63]:u16` (160 B/group) from a sequential scan at
open, alongside the locator. For a candidate epoch, predecessor-search its group
minima, traverse the splits, then read **one** sector at `off + 512 × bucket`.
No additional disk pointer or overflow page. A serialized startup cache, if added,
must be generation-tagged, checked and discardable.

Use two independently salted candidate lines per hash. SIMD compare all 16 upper
20-bit fingerprints per line (or bit-identical scalar). Insert at ≤84% load by
bounded cuckoo displacement using source hashes at build time; re-seed/rebuild or
refuse if placement fails. Never overwrite a different epoch on a fingerprint tie.
Epoch ids in lanes are snapshot-local handles to full u32 ids: 1…4,095 live epochs
per locator. Reserve capacity upfront or partition into more locators and charge all
their probes. Do not wrap into a live handle. Reuse only after the old snapshot drains.

Check L0 first. Deduplicate matched epoch handles, try newest first, verify sector
CRC/identity and **all 32 hash bytes**, and enforce visible tx bounds. A mismatch
continues to the next candidate; I/O or CRC failure is not absence. Normal present
lookup: **1.000 NVMe read of 512 B** to three decimals, not an exact worst-case
guarantee. With uniform independent fingerprints the expected extra candidates are
at most `32 × 0.84 / 2^20 = 0.00002564` per locator. Absent keys generally cost zero
I/O. Deliberate collisions can visit every matching handle. Compaction count: **0**.

## 6. HistoryIndex: append the fact, not the list

L0 appends `(key, block)` into generation-local buffers, sorts and deduplicates at
freeze, **zero synchronous read-modify-write**. Key is address[20] or address[20] +
slot[32], never only a fingerprint. Each table's active runs partition time into
disjoint half-open block intervals, including empty intervals. A key can occur in
many runs. Record the original generation until both its frozen L0 and replacement
have a single atomic handoff.

```text
history extent (all offsets relative to extent)
 0 "HIS1"    4 kind:u8    5 tier:u8     6 version:u16=1    8 epoch:u32
12 reserved:u32          16 lo:u64     24 hi:u64           32 keys:u64
40 bloom_off:u64         48 upper_off:u64                  56 ix_off:u64
64 leaf_off:u64          72 postings_off:u64               80 salt:u64
88 reserved[420]        508 header_crc:u32
512 [Bloom lines][upper fences][zero align to 4096][IX pages][leaf pages]
    [PostingCodec streams packed back-to-back][zero align to 512]

IX or leaf page = 64 B header + 63 × 64 B entries = 4,096 B
 0 "HIX1" or "HLF1"   4 epoch:u32  8 page_no:u64 16 count:u16
18 reserved[42]      60 page_crc:u32
entry = key[52] | target_off:u64 | len:u32
```

Account keys are right-padded with 32 zero bytes. Leaf entries point to exact posting
streams; IX entries hold the first key of each leaf and upper entries the first key
of each IX page (`len = 4096` for page references). Pack pages left to right; only the
last page at each level may be short. One resident fence covers 63 × 63 = 3,969
keys. Descriptor directory covers Bloom + upper fences, excluding alignment pad.
Recheck cached filter and fence CRC on load. Stream bytes must be authenticated on
point reads: each leaf target includes a trailing CRC32C of the preceding stream,
included in len. Check page identity, bounds, sortedness and full-key equality.

Allocate `ceil(12 × keys / 512)` aligned 64 B Bloom lines. Use
`fast_hash64(salt_le || domain_u8 || key)`, domain 0 modulo line count for the line
and domains 1…8 modulo 512 for eight bits in that line (LSB first). Empty run skips
hashing. Ideal unblocked FP ≈ `(1 − exp(−8/12))^8 = 0.00314`; blocked load variance
can raise it, so measure by epoch. A negative costs one cache line and no disk.
A positive uses two predecessor searches (upper then IX), a leaf and a posting
slice. A cold positive may need IX **and** leaf **and** posting I/O, not one sector.

### PostingCodec (archive-primitives/posting.rs)

```text
 0 count:u32   4 min:u64  12 max:u64  20 chunks:u16 = ceil(count/64)
22 chunks × (first_block:u64 | absolute_byte_offset:u32)
.. chunk = width:u8 | packed gap_minus_one[m−1]   (1 ≤ m ≤ 64)
```

Each chunk resets the frame of reference to its first block. Encode strictly increasing
blocks as `gap = b[i] − b[i−1] − 1` with the minimum common width 0…64, low bits
first. Clear final partial-byte high bits. A chunk costs `1 + ceil((m−1)w/8)` B;
64 consecutive writes need **35 B** including the list header and skip, before CRC.
The empty list is 22 zero bytes. Binary-search first blocks, decode ≤63 gaps; if the
bound falls between chunks use the next skip's first value. Validate counts, offsets,
monotonicity, min/max and arithmetic. Cap a run at 65,535 chunks/key (4,194,240
blocks if every block touches that key); split time ranges before exceeding it.

### Lookups and wear

Pin the archive generation and companion state snapshot. For query q use the first
retained write **≥ q** and **≤ visible_tip** (call it f), plus whether any visible
write is **< q** (p). Search forward across time ranges and L0; if the first hit is
later than q, earlier ranges may still establish p. A Bloom miss in one range does
not establish global absence. For a post-block B state query the caller normally
passes B+1; do not increment again. The provider handles unavailable/pruned requests
before this internal routing decision.

| Condition, first match wins | No pruning floor | `lowest_available = Some(_)` |
|---|---|---|
| f = q, or f exists and p | InChangeset(f) | InChangeset(f) |
| f > q, no p | NotYetWritten | InChangeset(f) |
| no f, p | InPlainState | InPlainState |
| no f, no p (also future-only or missing key) | NotYetWritten | MaybeInPlainState |

A referenced changeset contains the **before** image. Missing indexed bytes are
corruption. `Some` means pruning may have hidden a predecessor; it is not a second
lower-bound calculation. This matches [Reth rank and previous-shard logic][historical]
and [Rocks visible-tip filtering][rocks]. Example: writes 10,30; query 15 returns
change 30 at tip 30 but plain state at tip 29.

**Two disk tiers only.** First write immutable T1 runs. Select adjacent, finalized
T1 windows, merge sorted keys/postings into one disjoint T2 run, and **never merge
T2 again**. At each beat charge read/write credits against admitted bytes; limit in-flight
slabs and defer when foreground queue latency rises. Require output bytes including
filters, skips and padding ≤ selected input bytes, otherwise skip that merge. Publish
all replacement descriptors or none. With input F and disjoint merged output M ≤ F,
`(F + M)/F ≤ 2`. This buys bounded wear, not bounded lookback: old negative searches
may probe every retained epoch. Track probes/query, backlog, retries and stranded
bytes; retain backpressure if the configured epoch cap would be exceeded.

## 7. Crash, unwind and prune are publication tests

A read pins one generation including descriptors, RAM negatives and the matching
state view. A new generation may shrink the canonical prefix. Never seek later
entries by inode length, a footer scan or a newer in-memory filter.

- **Unwind to U.** Fence the writer, pin old data, verify the common ancestor.
  If C > U, first checkpoint evmdb back to U using retained before-images (or
  restore an earlier verified checkpoint). This remains compatible with old S.
  Then publish a higher generation at U: cut whole future epochs, rebuild only
  crossing extents, clip tx spans, regenerate L0, drop orphan BAL hashes and
  replace all snapshot-local handles. Only then append the new fork. A crash before
  the cut may replay the old chain; persist the pending unwind intent until its
  target hash is selected. A deep reorg below retention requires restore, not guesses.
- **Prune.** Advance floors and remove whole dead descriptors atomically. Mask the
  retained side of a crossing extent by ordinal; do not rewrite a cold T2 run just
  to free its first page. Align history visibility with its changeset floor. Preserve
  C's anchor and every replay input through S, the reorg window and any independent
  BAL/body retention obligation. Logical removal precedes physical reclamation.
  Pinned snapshots, the rollback source and either valid slot can delay reuse.

### Deterministic simulation contract

Drive the same read, seal, publish, recovery and GC logic against stable/volatile
file images. Use an independent ordered map of canonical blocks, tx ids and
before-images as oracle. Run each seed twice; require identical event logs, selected
generations and state roots. These are acceptance tests, not benchmark results.

| Inject at every boundary | Required observation |
|---|---|
| Reorder, delay or fail CQEs; short write, ENOSPC, late completion after abort | No borrowed buffer reused early, no stale completion credited to a new generation, no slot submitted on incomplete data. |
| Tear a multi-sector write into arbitrary old/new **512 B sectors**; separately flip bytes in data, offsets, filters, directory, manifest and WAL | No mixed prefix. Detect corrupt identity/CRC before a negative answer; rebuild derived state from trusted bytes or return corruption. |
| Power loss before/after every data `fdatasync`, during slot write, before/after manifest `fdatasync` and before reply | Before slot write: old. During unsynced slot: old or complete new. After successful slot sync: new, even if reply lost. Reopen twice, same tip. |
| Crash while C lags, WAL duplicates/diverges, missing anchor, checkpoint ahead | Apply each successor exactly once; no state beyond S. Reject incompatible snapshots. |
| Same-height fork, prune concurrent with pinned reader, merge cutover, epoch-id reuse and crash during GC | New lookups cannot see orphan txs/postings. Old reader sees its complete view. No referenced extent reused. |
| Empty changesets, zero hashes, all-ones heights, forced fingerprint ties, corrupt skip, stale floor | Differential checks against the four history outcomes, full-key equality and bounded decoder errors. |

Plant canaries: publish before sync, skip the previous epoch, trust a fingerprint,
reuse a pinned extent, execute C twice. A passing harness **must fail** each mutant.

## 8. Upstream cutover without a read outage

The [standalone adapter](../integration/reth-hybrid-archive/README.md) describes ports.
[StorageSettings][settings] currently has **only** `storage_v2`. Add a versioned
`storage_v3` flag, default false on old metadata; (false,false) legacy, (true,false)
v2, (false,true) v3, (true,true) error. Reject a mismatched datadir before opening
writers. Preserve `use_hashed_state` in v3 even though the RocksDB gates are false.

| Upstream seam | v3 binding |
|---|---|
| [StaticFileProviderFactory][staticfactory] / `StaticFileProviderRW` | Preserve six segment variants and typed append, empty-block, TD and unwind semantics. Return an archive reader or scoped staging writer. |
| [RocksDBProviderFactory][rocksfactory] / `RocksReadSnapshot` | Intercept typed operations **before** Rocks WriteBatch serialization. Stage batches; threshold flush cannot publish. Bind `transaction_id` to `tx_number_by_hash`, plus account/storage history with the companion snapshot's visible tip. |
| [BalStore][bal] | Keep pending noncanonical entries in the hot buffer; flush confirmed (number, hash) only; preserve response ordering and retention. |
| State and replay | evmdb owns plain/hashed state and ParallelR3. Pin body indices, hash-to-number mapping and stage visibility to the selected generation. Do not expose S as executable state until replay catches up. |

**Offline:** stop writers, pin a consistent v2 source, perform steps 2–4 below without
tail capture, then reopen only after checking the durable selector. **Online:**

1. Leave v2 authoritative. Begin durable ordered capture of appends, unwinds and
   prune events **before** pinning a consistent (height, hash, tx end, floors,
   source generation). Briefly fence writers to establish this cut. Pin source jars,
   Rocks snapshot and state; budget staging space plus tail and rollback retention.
2. Copy complete block ranges to a separate v3 directory. Decode NippyJar through
   its provider including empty blocks. Stream Rocks tx pairs, history shards and
   BALs; cross-check against tx envelopes and changesets within common retention.
   Do not invent pruned rows. Import or pin a verified evmdb state checkpoint.
   Persist source identity, range digests and a resume watermark only after each
   target manifest sync. Discard stale fork ranges on resume.
3. Drain capture in order, replaying forks and floor changes. Compare per-range
   counts/digests, full tx lookup and posting streams, sampled history routing
   including absent/pruned keys, BAL hashes, canonical roots and checkpoint replay.
   Shadow reads while v2 serves. Never cut over with a gap or mismatched hash.
4. Fence writers briefly; compare the **generation and hash**, not height alone.
   If stale, release and repeat catch-up. Sync v3, then atomically persist the
   versioned route plus generation (temporary file, sync, rename, parent fsync).
   Release-publish one provider handle for new readers. Old readers drain on v2.
   Reopen from the selector after ambiguous failure; never retry a blind switch.
5. Mirror writes and unwinds back to v2 during the rollback window. Roll back only
   at a verified common tip under the same fence. If the mirror lags, catch it up
   first. Release old data only after restart/replay verification and pin drain.
   This avoids a read outage, not all write latency or temporary double capacity.

[jar]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/nippy-jar/src/lib.rs#L345-L424
[jarwriter]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/nippy-jar/src/writer.rs#L251-L262
[segment]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/static-file/types/src/segment.rs#L31-L115
[writer]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/provider/src/providers/static_file/writer.rs#L388-L520
[rocks]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/provider/src/providers/rocksdb/provider.rs
[list]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/db-api/src/models/integer_list.rs
[heal]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/provider/src/providers/rocksdb/invariants.rs
[historical]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/provider/src/providers/state/historical.rs#L25-L123
[settings]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/db-api/src/models/metadata.rs
[staticfactory]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/provider/src/traits/static_file_provider.rs
[rocksfactory]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/provider/src/traits/rocksdb_provider.rs
[bal]: https://github.com/paradigmxyz/reth/blob/94cda3c9c353696cee0f924874681818088a494b/crates/storage/provider/src/bal/rocksdb.rs
