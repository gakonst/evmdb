//! Real NVMe physical-limit benchmark for `evmdb-radix` on `/mnt/nvme`.
//!
//! Benchmarks:
//! 1. Bulk ingest throughput (2,000,000 storage slots + 200,000 accounts)
//! 2. Reopen latency + exact RAM footprint (bytes/key)
//! 3. Cold 4 KiB O_DIRECT batched `io_uring` read IOPS across 1 / 4 / 16 / 32 threads:
//!    - Present keys returning state + inline Merkle `PageRevealHint` in 1 NVMe I/O
//!    - Absent keys filtered by per-partition 10-bit cache-line blocked Bloom filter
//! 4. Per-partition sliced compaction latency & L0 write coalescing ratio
//! 5. Direct-extent raw O_DIRECT `io_uring` NVMe ceiling comparison

use evmdb_radix::{
    AccountWithRoot, DirectExtentIo, DiskAccountRecord, DiskStorageRecord, EvmdbRadixStore,
    RadixConfig,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tempodb_primitives::{
    EMPTY_CODE_HASH, EMPTY_ROOT_HASH, Error, H256, PAGE_SIZE, Prng, Result, U256, WorkerPool,
    keccak256,
};

const NUM_ACCOUNTS: usize = 200_000;
const NUM_STORAGE: usize = 2_000_000;
const BATCH_SIZE: usize = 128;

#[inline]
fn fast_key(domain: u64, idx: u64) -> H256 {
    let mut out = [0u8; 32];
    let mut x = idx
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(domain.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    let (chunks, _) = out.as_chunks_mut::<8>();
    for chunk in chunks {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        chunk.copy_from_slice(&x.to_le_bytes());
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    }
    H256(out)
}

fn pick_bench_dir() -> PathBuf {
    let nvme = PathBuf::from("/mnt/nvme");
    let base = if nvme.is_dir() {
        nvme
    } else {
        std::env::temp_dir()
    };
    base.join(format!("evmdb_radix_nvme_bench_{}", std::process::id()))
}

fn run_bench() -> Result<()> {
    let dir = pick_bench_dir();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "bench create_dir_all",
    })?;

    println!("=========================================================================");
    println!("  evmdb-radix v2 Physical-Limit NVMe Benchmark");
    println!("  Dir: {}", dir.display());
    println!(
        "  Dataset: {} accounts + {} storage slots ({} total keys)",
        NUM_ACCOUNTS,
        NUM_STORAGE,
        NUM_ACCOUNTS + NUM_STORAGE
    );
    println!("=========================================================================");

    // Prepare dataset in parallel before timing bulk_ingest.
    let gen_t0 = Instant::now();
    let path_usd = keccak256(b"PATH_USD_TIP20_CONTRACT");
    let pool = WorkerPool::new(16);

    let mut accounts = vec![DiskAccountRecord::ZEROED; NUM_ACCOUNTS];
    let mut storage = vec![DiskStorageRecord::ZEROED; NUM_STORAGE];
    {
        let acct_ptr = accounts.as_mut_ptr() as usize;
        let stor_ptr = storage.as_mut_ptr() as usize;
        pool.execute(|wid, nworkers| {
            let a_chunk = NUM_ACCOUNTS.div_ceil(nworkers);
            let a_start = wid * a_chunk;
            let a_end = (a_start + a_chunk).min(NUM_ACCOUNTS);
            for i in a_start..a_end {
                let h = fast_key(1, i as u64);
                let rec = DiskAccountRecord::present(
                    h,
                    AccountWithRoot {
                        nonce: i as u64,
                        balance: U256::from_u64((i as u64).wrapping_mul(1000) + 1),
                        code_hash: EMPTY_CODE_HASH,
                        storage_root: EMPTY_ROOT_HASH,
                    },
                );
                // SAFETY: Disjoint worker ranges [a_start..a_end) within accounts allocation.
                unsafe {
                    (acct_ptr as *mut DiskAccountRecord).add(i).write(rec);
                }
            }

            let s_chunk = NUM_STORAGE.div_ceil(nworkers);
            let s_start = wid * s_chunk;
            let s_end = (s_start + s_chunk).min(NUM_STORAGE);
            for i in s_start..s_end {
                let h_slot = fast_key(2, i as u64);
                let rec = DiskStorageRecord::new(
                    path_usd,
                    h_slot,
                    U256::from_u64((i as u64).wrapping_mul(17) + 1),
                );
                // SAFETY: Disjoint worker ranges [s_start..s_end) within storage allocation.
                unsafe {
                    (stor_ptr as *mut DiskStorageRecord).add(i).write(rec);
                }
            }
        });
    }
    println!(
        "[prep] Generated 2.2M keys in {:.1} ms",
        gen_t0.elapsed().as_secs_f64() * 1000.0
    );

    // -----------------------------------------------------------------------
    // 1. Bulk Ingest Benchmark (Direct Streaming Sorted 256-Partition Write)
    // -----------------------------------------------------------------------
    {
        let mut cfg = RadixConfig::new(&dir);
        cfg.num_workers = 16;
        cfg.page_cache_pages_per_partition = 0;
        let store = EvmdbRadixStore::open(cfg)?;

        let t0 = Instant::now();
        let rep = store.bulk_ingest_accounts_and_storage(
            accounts,
            storage,
            1_000,
            keccak256(b"block_1000"),
            keccak256(b"state_root_1000"),
            1_000,
        )?;
        let dt = t0.elapsed().as_secs_f64();
        let total_keys = rep.accounts_ingested + rep.storage_slots_ingested;
        let mb = (rep.total_bytes_written as f64) / (1024.0 * 1024.0);
        println!(
            "
[1] Bulk Ingest (256 parallel partitions, 512 KiB MDTS O_DIRECT, 1 superblock flip):"
        );
        println!(
            "    Time: {:.3} s | Throughput: {:.1} MB/s ({:.2} MiB written) | Rate: {:.0} keys/s",
            dt,
            mb / dt,
            mb,
            (total_keys as f64) / dt
        );
        println!(
            "    Pages: {} account + {} storage = {} 4 KiB pages",
            rep.acct_pages_written,
            rep.stor_pages_written,
            rep.acct_pages_written + rep.stor_pages_written
        );
    }

    // -----------------------------------------------------------------------
    // 2. Reopen Latency + Exact RAM Footprint
    // -----------------------------------------------------------------------
    let reopen_t0 = Instant::now();
    let mut cfg = RadixConfig::new(&dir);
    cfg.num_workers = 16;
    cfg.page_cache_pages_per_partition = 0; // Strictly cold O_DIRECT NVMe reads!
    let store = Arc::new(EvmdbRadixStore::open(cfg)?);
    let reopen_ms = reopen_t0.elapsed().as_secs_f64() * 1000.0;
    let fp = store.ram_footprint();
    println!("
[2] Reopen & RAM Footprint (zero page cache, zero slab_hashes):");
    println!("    Reopen time (256 partitions): {:.2} ms", reopen_ms);
    println!(
        "    Bloom RAM: {:.2} MiB | 2-Level Fence RAM: {:.2} MiB | Total Index RAM: {:.2} MiB",
        (fp.bloom_bytes as f64) / (1024.0 * 1024.0),
        (fp.fence_bytes as f64) / (1024.0 * 1024.0),
        (fp.total_index_bytes() as f64) / (1024.0 * 1024.0)
    );
    println!(
        "    Total live keys: {} | Persistent RAM / key: {:.3} B/key",
        fp.total_keys(),
        fp.index_bytes_per_key()
    );

    // -----------------------------------------------------------------------
    // 3. Cold 4 KiB O_DIRECT Batched io_uring Read IOPS (1 / 4 / 16 / 32 threads)
    // -----------------------------------------------------------------------
    println!("
[3] Cold 4 KiB O_DIRECT Batched io_uring Reads (batch={}, page_cache=0):", BATCH_SIZE);
    println!("    --- Present Storage Keys (returns value + co-located Merkle PageRevealHint in 1 I/O) ---");
    for &threads in &[1usize, 4, 16, 32] {
        store.reset_stats();
        let batches_per_thread = match threads {
            1 => 300usize,
            4 => 250usize,
            16 => 200usize,
            _ => 150usize,
        };
        let t0 = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let st = Arc::clone(&store);
            let h = std::thread::spawn(move || -> Result<u64> {
                let mut rng = Prng::from_seed(0x000A_11CE_0000 + tid as u64);
                let mut keys = Vec::with_capacity(BATCH_SIZE);
                let mut verified = 0u64;
                for _ in 0..batches_per_thread {
                    keys.clear();
                    for _ in 0..BATCH_SIZE {
                        let idx = rng.next_u64() % (NUM_STORAGE as u64);
                        keys.push((path_usd, fast_key(2, idx)));
                    }
                    let res = st.get_batch_storage_local_with_hints(&keys)?;
                    for (val, hint) in res {
                        if val.is_some() && hint.is_some_and(|h| !h.subtree_hash.is_zero()) {
                            verified += 1;
                        }
                    }
                }
                Ok(verified)
            });
            handles.push(h);
        }
        let mut total_verified = 0u64;
        for h in handles {
            let v = h.join().map_err(|_| Error::Closed)??;
            total_verified += v;
        }
        let dt = t0.elapsed().as_secs_f64();
        let st_snap = store.stats();
        let keys_per_sec = (total_verified as f64) / dt;
        let iops = (st_snap.nvme_pages_read as f64) / dt;
        println!(
            "    T={:2} | verified={:7} | NVMe 4K reads={:7} | {:9.0} keys/s | {:9.0} 4K IOPS | {:.2} ms",
            threads,
            total_verified,
            st_snap.nvme_pages_read,
            keys_per_sec,
            iops,
            dt * 1000.0
        );
    }

    println!("    --- Absent Storage Keys (filtered by per-partition 10-bit Blocked Bloom Filter) ---");
    for &threads in &[1usize, 4, 16, 32] {
        store.reset_stats();
        let batches_per_thread = match threads {
            1 => 1500usize,
            4 => 1500usize,
            16 => 1000usize,
            _ => 800usize,
        };
        let t0 = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let st = Arc::clone(&store);
            let h = std::thread::spawn(move || -> Result<u64> {
                let mut rng = Prng::from_seed(0xBEEF_0000 + tid as u64);
                let mut keys = Vec::with_capacity(BATCH_SIZE);
                let mut checked = 0u64;
                for _ in 0..batches_per_thread {
                    keys.clear();
                    for _ in 0..BATCH_SIZE {
                        let idx = (NUM_STORAGE as u64) + 10_000_000 + (rng.next_u64() & 0x0FFF_FFFF);
                        keys.push((path_usd, fast_key(2, idx)));
                    }
                    let res = st.get_batch_storage_local_with_hints(&keys)?;
                    for (val, _) in res {
                        if val.is_none() {
                            checked += 1;
                        }
                    }
                }
                Ok(checked)
            });
            handles.push(h);
        }
        let mut total_checked = 0u64;
        for h in handles {
            let v = h.join().map_err(|_| Error::Closed)??;
            total_checked += v;
        }
        let dt = t0.elapsed().as_secs_f64();
        let st_snap = store.stats();
        let skip_pct = 100.0 * (st_snap.bloom_skips as f64) / (total_checked as f64);
        println!(
            "    T={:2} | absent={:8} | Bloom skip={:5.2}% | NVMe IOs={:6} | {:10.0} lookups/s",
            threads,
            total_checked,
            skip_pct,
            st_snap.nvme_pages_read,
            (total_checked as f64) / dt
        );
    }

    // -----------------------------------------------------------------------
    // 4. Per-Partition Sliced Compaction Latency & Write Coalescing Ratio
    // -----------------------------------------------------------------------
    let target_part: u8 = 0x42;
    let mut part_slots = Vec::with_capacity(500);
    for i in 0u64..300_000 {
        let hs = fast_key(9, i);
        if hs.0[0] == target_part {
            part_slots.push(hs);
            if part_slots.len() == 500 {
                break;
            }
        }
    }
    // Apply 12 rounds of repeated updates to the same 500 keys in partition 0x42 (12x coalescing!).
    for round in 1u64..=12 {
        for (j, &hs) in part_slots.iter().enumerate() {
            store.put_storage_hashed(path_usd, hs, U256::from_u64(round * 10_000 + j as u64))?;
        }
    }
    let comp_t0 = Instant::now();
    let comp_rep = store.compact_partition_with_checkpoint(
        target_part,
        1_012,
        keccak256(b"block_1012"),
        keccak256(b"root_1012"),
        1_012,
    )?;
    let comp_ms = comp_t0.elapsed().as_secs_f64() * 1000.0;
    println!("
[4] Per-Partition Sliced Compaction (1/256th of keyspace, part=0x{target_part:02x}):");
    println!(
        "    Latency: {:.2} ms | Written: {:.2} KiB ({:.1} MB/s) | L0 writes: {} -> {} unique ({:.1}x coalescing)",
        comp_ms,
        (comp_rep.bytes_written as f64) / 1024.0,
        ((comp_rep.bytes_written as f64) / (1024.0 * 1024.0)) / (comp_ms / 1000.0),
        comp_rep.l0_writes_coalesced,
        comp_rep.l0_unique_keys,
        comp_rep.coalescing_ratio
    );
    println!(
        "    Live after compaction: {} accounts, {} storage slots",
        comp_rep.live_accounts, comp_rep.live_storage_slots
    );

    // -----------------------------------------------------------------------
    // 5. Direct Extent O_DIRECT io_uring Hardware Ceiling (tempodb_io::RawBlockIo)
    // -----------------------------------------------------------------------
    let ext_path = dir.join("direct_extent_bench.raw");
    let ext_pages = 32_768u32; // 128 MiB preallocated extent
    {
        let mut ext = DirectExtentIo::open(&ext_path, ext_pages, BATCH_SIZE, true)?;
        let chunk = vec![[0x5Au8; PAGE_SIZE]; BATCH_SIZE];
        let mut p = 0u32;
        while p < ext_pages {
            let n = ((ext_pages - p) as usize).min(BATCH_SIZE);
            ext.write_page_batch(p, &chunk[..n])?;
            p += n as u32;
        }
        ext.sync()?;
    }
    println!("
[5] Direct-Extent Raw O_DIRECT io_uring Ceiling (128 MiB file, batch={}):", BATCH_SIZE);
    for &threads in &[1usize, 4, 16, 32] {
        let batches_per_thread = match threads {
            1 => 300usize,
            4 => 250usize,
            16 => 200usize,
            _ => 150usize,
        };
        let t0 = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let pth = ext_path.clone();
            let h = std::thread::spawn(move || -> Result<u64> {
                let mut ext = DirectExtentIo::open(&pth, ext_pages, BATCH_SIZE, true)?;
                let mut rng = Prng::from_seed(0xD1EC_0000 + tid as u64);
                let mut idxs = Vec::with_capacity(BATCH_SIZE);
                let mut count = 0u64;
                for _ in 0..batches_per_thread {
                    idxs.clear();
                    for _ in 0..BATCH_SIZE {
                        idxs.push((rng.next_u64() % (ext_pages as u64)) as u32);
                    }
                    let n = ext.read_page_batch(&idxs, |_pidx, _buf| Ok(()))?;
                    count += n as u64;
                }
                Ok(count)
            });
            handles.push(h);
        }
        let mut total = 0u64;
        for h in handles {
            total += h.join().map_err(|_| Error::Closed)??;
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "    T={:2} | reads={:7} | {:9.0} 4K IOPS | {:.2} ms",
            threads,
            total,
            (total as f64) / dt,
            dt * 1000.0
        );
    }

    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
    println!("
Benchmark complete and temporary directory cleaned up.");
    Ok(())
}

fn main() {
    if let Err(e) = run_bench() {
        eprintln!("radix_nvme_bench failed: {e}");
        std::process::exit(1);
    }
}
