# Archive storage comparison (Linux)

This is an independent Cargo workspace and lockfile. Only this harness pulls
RocksDB and other registry packages. It reuses the core's dependency-free
`archive-primitives` types and PRNG. Build with `--features evmdb-archive` to run the two arms head-to-head.
Without it the default is the Reth baseline alone.

## Run

From this directory, on the target host (Ubuntu 26.04 example):

```sh
export CC=clang-22 CXX=clang++-22 LIBCLANG_PATH=/usr/lib/llvm-22/lib
cargo build --release --locked --features evmdb-archive -j4
cargo test --release --locked --all-features
findmnt -T /mnt/nvme
target/release/bench-compare --backend both --dir /mnt/nvme/paired-run-001 \
  --num-blocks 500 --txs-per-block 100 --hot-accounts 64 --cold-accounts 100000 \
  --slots-per-tx 3 --seed 42 --reads 128 --commit-batch 16 --rings 1
```

Use a **new** directory; the harness refuses to reuse one and retains the data.
Use `--format json` for a single JSON object, `--format markdown` for tables,
or omit it for both. On other systems use your installed C/C++ toolchain and
libclang. The first build compiles bundled RocksDB 10.4.2. Allow 128 worker
threads plus RocksDB's own workers. No root or global cache drop needed.

`--backend both` runs Reth then the archive in isolated processes under the
same directory, with identical settings and independent RSS high-water marks.
The parent compares every ordered (depth, query, answer) record byte-for-byte
after both arms verify against the generator. A missing or mismatched record
fails the comparison. Only the parent retains the two lossless transcripts;
allow memory proportional to the probe count. The JSON object contains
`reth`, `evmdb-archive` and `verified_pairs`. For order sensitivity, repeat
with separate `--backend evmdb-archive` and `--backend reth` runs in reverse
order on the same volume. Use `--commit-batch 16` or `64` to sync each
group of blocks (including the last partial group) rather than each block.
Use many more than 2,000 blocks for shard growth and enough data for sustained
flushes/compactions. A 128-read smoke test has **one** QD128 batch per operation;
use more batches and repeat before drawing conclusions.

## Model and scope

Reference: paradigmxyz/reth at
[1c96cc6](https://github.com/paradigmxyz/reth/tree/1c96cc670aabfb4c747594e9ce1fe71cf5623a57).

- [Rocks provider](https://github.com/paradigmxyz/reth/blob/1c96cc670aabfb4c747594e9ce1fe71cf5623a57/crates/storage/provider/src/providers/rocksdb/provider.rs):
  three real RocksDB CFs, 16 KiB blocks, shared 128 MiB LRU, pinned L0 metadata,
  dynamic levels. No filter or compression on TransactionHashNumbers.
  History uses LZ4, Zstd at the bottom, 128 MiB write buffers and the shared
  4 GiB write buffer manager. One synchronous WAL batch per commit.
  Transaction numbers are fixed-width little-endian values (reth-codecs
  0.9.0 SCALE); history keys end with a big-endian block.
- Each changed key is deduplicated per block and grouped across a commit. Read and deserialize its
  RoaringTreemap tail at MAX, append the ordered blocks, split only when over 2,000,
  and reserialize. The sealed key ends at the actual maximum; the mutable
  tail stays at MAX. [Historical lookup](https://github.com/paradigmxyz/reth/blob/1c96cc670aabfb4c747594e9ce1fe71cf5623a57/crates/storage/provider/src/providers/state/historical.rs)
  uses seek, rank/select, visible-tip filtering and a previous-shard check.
- [NippyJar](https://github.com/paradigmxyz/reth/tree/1c96cc670aabfb4c747594e9ce1fe71cf5623a57/crates/storage/nippy-jar/src)
  equivalent: six one-column segments with per-row raw LZ4 blocks, mmap reads,
  `.off` width byte and LE u64 boundaries, and two
  [changeset sidecars](https://github.com/paradigmxyz/reth/blob/1c96cc670aabfb4c747594e9ce1fe71cf5623a57/crates/static-file/types/src/changeset_offsets.rs)
  with LE (first row, count) pairs. Binary search sorted keys within a block.
  Sync all 14 static files before committing the RocksDB batch.
- Synthetic EVM-shaped rows, not signed chain data. Hot contracts and relayers
  follow Zipf (exponent 1.1); other senders are uniform. Slots mix shared
  counters, mappings and random keys. Blocks can be regenerated independently.
  All six query streams sample known hits; timed results are checked against
  regenerated numbers, full bytes, or HistoryInfo **outside** the timer.
- This isolates archive I/O, not full Reth. No execution, MDBX, pruning,
  native Reth column codecs/configs, segment rollover, or multi-block parallel
  provider scheduling. Files are not interchangeable with a node's database.

## Reading the numbers

- Rates use summed durable commit time; JSON also includes generator-inclusive
  wall time. Logical bytes = uncompressed segment rows + 40 per tx index entry
  + 28 per account posting + 60 per storage posting. Decimal MB, binary MiB.
- Ingest WA = writer `/proc/self/io` write_bytes delta from database creation
  through the last synced commit divided by logical bytes. Total WA adds the
  recovery/checkpoint/close delta. These are Linux process-accounted writes,
  **not** SSD/NAND bytes. syscw counts write syscalls, not device commands.
  Disk footprint sums regular-file lengths after checkpoint; allocated bytes
  use st_blocks. Writer RSS is VmRSS after ingest; peaks are per-process VmHWM.
- The parent SIGKILLs the live writer **after** the last acknowledged block,
  evicts files and times reopening including WAL replay and static length
  validation. It then verifies the last full transaction and receipt and
  flushes CFs to SST and waits for compactions (A), or seals all four indexes (B). This does not test power loss,
  mid-commit repair or cross-store atomicity.
- Buffered readers (including Reth) reopen for every QD1 probe and QD128
  batch with a fresh application cache. Direct archive readers bypass the page
  cache and stay open for one operation at one depth. Every cold open issues
  POSIX_FADV_DONTNEED before and after open to discard readahead. Cache
  control, open and thread setup are not timed. This is advisory; check
  read_bytes for evidence of actual kernel I/O. Device/host caches may remain.
  QD1 reports nearest-rank percentiles and count / summed service time.
  Arm A QD128 releases 128 synchronous workers together and measures to last result;
  the batch can share pages. It's application concurrency and lookups/s, not
  a claim of hardware queue occupancy. QD128 rounds samples up to full batches.

## Arm B

The engine consumes the same sorted rows as A, with the first 32 random
header bytes as its opaque header tag. The defaults are 1,048,576 tx hashes
per epoch, 1,048,576 postings per history epoch and 500,000 static blocks per epoch (override with `--tx-epoch-cap`
and `--blocks-per-epoch`). Each commit calls `commit_blocks` once. Unsealed
postings are recovered from static WAL data. `flush_all_indices` occurs after
timed crash recovery; a nonempty L0 at checkpoint or reader open fails the run.

Linux x86-64: a real aligned 512-byte write/sync/read probes O_DIRECT. The
default is UringIo with 128 aligned 64 KiB buffers. If the memlock limit
prevents registration, the same aligned buffers still use O_DIRECT. Unsupported ring APIs or
policy select PreadIo (synchronous, **not** hardware QD128); unsupported
direct transfers select buffered I/O. The report identifies both settings.
Resource failures and errors during a run never trigger silent fallback.

All six operations use native engine batches, including 4 KiB changeset
sub-blocks. No second static directory is opened. `--rings 1` (default)
uses the engine's own issuer. With `--rings 2` through `--rings 16`, a
persistent pool handles the hash stage of QD128 number and full-transaction
lookups. This requires io_uring and O_DIRECT. The application batch remains
128 total, not 128 per ring. For full transactions the engine then fetches
transaction and receipt batches by number. Reth always runs 128 synchronous
lookup workers. To compare at a fixed CPU budget, use the same CPU affinity
or quota for the whole run; the flag does not pin CPUs.

Both arms require nonzero OS read bytes per group. Archive counters sum
actual engine and pool reads, bytes and submissions after metadata loading.
Duplicate frames and additional epoch candidates can change the counts.
These checks do not prove physical NVMe access or exclude controller,
virtualization or other host caching.

## Local v2 smoke evidence

2026-12-17: 500 × 100, seed 42, commit batch 16, 128 samples per depth.
Both the [one-ring](results-local-v2/paired-b16-r1.json) and
[16-ring](results-local-v2/paired-b16-r16.json) runs matched all 1,536
query/answer pairs, with cold I/O verified for every group. Each QD128
rate represents **one batch**. The ext4 volume is virtual, with a four-CPU
quota; 16 workers are oversubscribed, not a 16-core NVMe measurement.

| One-ring run | Ingest tx/s | Total OS WA | File bytes | Crash reopen ms | Hash QD128/s | Account changes QD128/s | Storage changes QD128/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reth | 90,976 | 1.102 | 44,809,636 | 173.49 | 62,311 | 79,653 | 51,318 |
| Archive | 176,570 | 0.693 | 40,430,080 | 172.85 | 237,407 | 117,848 | 183,125 |

The [standalone sweep](results-local-v2/roofline.txt) uses a different
synthetic workload and **clean** reopen. It ran auto (1 and 4 rings), then
explicit 8 and 16, each with 8,192 verified lookups per ring count.

## Earlier paired smoke evidence

2026-12-17: Ubuntu 26.04, ext4 on virtio (not verified NVMe), 500 blocks ×
100 transactions, seed 42, 58,769,760 common logical bytes. Both runs used
io_uring and O_DIRECT for B; all 1,536 query/answer pairs per run matched at
both depths, all 12 groups per arm recorded OS reads, and B had nonzero
engine reads and zero checkpoint L0 entries. Each QD128 rate is from **one
batch**, not a sustained estimate. See the linked JSON for all six groups.

| Commit batch | Arm | Tx/s | Total OS WA | File bytes | Crash reopen ms | Tx hash QD1 p50 µs | Tx hash QD128/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| [1](smoke-paired-1.json) | Reth | 25,624.14 | 1.770 | 44,995,344 | 298.993 | 113.958 | 21,938 |
| 1 | Archive | 34,884.50 | 0.955 | 51,751,936 | 102.909 | 80.920 | 90,080 |
| [16](smoke-paired-16.json) | Reth | 96,930.70 | 1.102 | 44,810,985 | 184.056 | 106.638 | 48,261 |
| 16 | Archive | 89,872.57 | 0.871 | 50,931,200 | 112.758 | 74.981 | 190,160 |

The archive ingested faster per block but slower at batch 16. Its total
write amplification was lower, while its file footprint was larger. These
local results do not establish a production throughput or device limit.

### Earlier baseline-only run

[Example raw result](smoke.json), 2026-12-17: 200 × 50, seed 42, 128 reads
per operation and depth, Ubuntu 26.04, ext4 on virtio **not verified NVMe**.
335.64 blocks/s, 16,781.80 tx/s, 11,986,040 logical bytes, 24,391,680 OS
ingest write bytes (2.035×), 2.199× including recovery/checkpoint, 9,320,971
file bytes and 56.62 ms reopen. This validates the harness, not a performance
comparison. A separate 2,001-block, one-hot-account run exercised a live split.
