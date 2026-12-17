# Standalone archive benchmark

Linux x86-64; no registry dependencies. From the workspace root:

```sh
cargo run --release -p archive-bench -- --dir /mnt/nvme/new-run \
  --blocks 500 --txs-per-block 100 --commit-batch 16 --reads 8192 --raw-mib 64 --rings 0
```

Use a fresh directory. The engine uses 128 aligned 64 KiB buffers; if the
kernel cannot pin them, it still uses aligned direct I/O. The benchmark
checks the archive after a clean reopen and reports both whole-archive
footprint and the sealed transaction index's disk and locator bytes per tx.
The 5 ms check is a measurement, not an assumption or a pass requirement.

In addition to the original single-issuer QD1 and QD128 tests, `--rings 0`
sweeps 1, 4, 8 and 16 persistent workers, capped at available parallelism
with duplicate counts removed. Use `--rings N` (1–16) for one exact count,
including oversubscription. Each worker has its own ring at QD64. Sample
counts round up to a common multiple of all requested depths.

Each pool first reads random 512-byte O_DIRECT sectors from a populated,
synced raw file, then switches to the sealed index files. The timed lookup
includes planning, reads and decoding. The benchmark checks every raw
ordinal and transaction number outside the timer and removes the raw file.
`pct_of_raw_iops` is verified lookups/s divided by the same pool's raw
IOPS, in percent. `sector_iops_pct_of_raw` uses actual sector reads/s,
including extra epoch candidates. This is a measured baseline on the chosen
volume, not a guaranteed hardware limit. Sampling noise can exceed 100%.
An unavailable ring skips raw measurements and uses synchronous pread only
in automatic mode; an explicit ring request fails. A failed 512-byte direct
I/O probe stops the run rather than claiming buffered results as cold.

The synthetic workload has one sender, account change and slot change per
transaction. It is **not** the Zipf workload of the separate paired benchmark.
Logical bytes count uncompressed rows, header hash, transaction mapping and
history postings. Ingest times sum calls to commit_blocks (default one block
each); the second WA includes sealing all indexes. OS bytes are process I/O
accounting, not NAND writes. File sizes include inactive files, unlike active
logical bytes. RSS and high-water mark cover the process, not just the index.
Reopen is clean, after checkpoint. Cold transaction lookups use resident
locators and direct reads, not cache eviction between calls. Hardware caches
may stay warm. All depths use the same verified probes. Reported latencies are for a whole batch, not amortized per query.
