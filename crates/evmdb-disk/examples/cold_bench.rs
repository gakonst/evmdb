//! Real cold O_DIRECT `get_batch` IOPS & multi-block L0 write coalescing microbenchmark.
//!
//! Run with:
//! `CARGO_TARGET_DIR=/mnt/nanocodex-scratch/work/target-evmdb-disk cargo run --release -p evmdb-disk --example cold_bench -- /mnt/nanocodex-scratch/tmp-evmdb-disk-bench`

use evmdb_disk::{EvmdbDiskStore, StoreConfig};
use std::path::PathBuf;
use std::time::Instant;
use tempodb_primitives::{H256, Prng, Result};

fn main() -> Result<()> {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/mnt/nanocodex-scratch/tmp-evmdb-disk-bench"));

    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| tempodb_primitives::Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "create bench dir",
    })?;

    let num_keys: usize = 500_000;
    let total_block_writes: usize = 2_000_000;
    let batch_size: usize = 4096;
    let num_batches: usize = 50; // 204,800 cold 512 B O_DIRECT reads

    let cfg = StoreConfig {
        max_batch_size: batch_size,
        o_direct: true,
        l1_compaction_trigger: 0,
        background_worker: false,
    };

    // 1. Measure multi-block L0 write coalescing (2M writes over 500k unique 52B slot keys).
    let store = EvmdbDiskStore::open_with_config(&dir, cfg.clone())?;
    let mut prng = Prng::from_seed(0xE71D_B001);
    let t_write = Instant::now();
    // First populate all 500k keys, then apply 1.5M Zipf-like / hot-slot overwrites.
    for i in 0..num_keys {
        let mut k = [0u8; 52];
        k[0..8].copy_from_slice(&(i as u64).to_be_bytes());
        k[20..28].copy_from_slice(&((i as u64).wrapping_mul(0x9e37_79b9)).to_be_bytes());
        let mut v = [0u8; 32];
        v[24..32].copy_from_slice(&(i as u64).to_be_bytes());
        store.put(1, k.to_vec(), v.to_vec())?;
    }
    for w in num_keys..total_block_writes {
        // 80% of overwrites hit a hot 50k working set; 20% uniform across 500k keys.
        let idx = if (prng.next_u64() % 100) < 80 {
            (prng.next_u64() as usize) % 50_000
        } else {
            (prng.next_u64() as usize) % num_keys
        };
        let mut k = [0u8; 52];
        k[0..8].copy_from_slice(&(idx as u64).to_be_bytes());
        k[20..28].copy_from_slice(&((idx as u64).wrapping_mul(0x9e37_79b9)).to_be_bytes());
        let mut v = [0u8; 32];
        v[24..32].copy_from_slice(&(w as u64).to_be_bytes());
        store.put(1, k.to_vec(), v.to_vec())?;
    }
    let write_elapsed = t_write.elapsed();
    let t_snap_pre = store.telemetry();

    // 2. Flush coalesced L0 into immutable sorted 512 B CRC32C L1 slab + superblock flip.
    let t_flush = Instant::now();
    let rcpt = store.flush_checkpoint(1000, H256([0xAB; 32]), H256([0xCD; 32]), 1000)?;
    let flush_elapsed = t_flush.elapsed();
    drop(store);

    // 3. Reopen clean store (empty L0 -> 100% cold O_DIRECT reads straight from NVMe!).
    let t_open = Instant::now();
    let cold_store = EvmdbDiskStore::open_with_config(&dir, cfg)?;
    let open_elapsed = t_open.elapsed();
    let backend = cold_store.active_io_backend()?;
    let idx_bytes = cold_store.telemetry().index_bytes;

    // Prepare random cold key batches.
    let mut all_keys: Vec<Vec<u8>> = Vec::with_capacity(batch_size * num_batches);
    for _ in 0..(batch_size * num_batches) {
        let idx = (prng.next_u64() as usize) % num_keys;
        let mut k = [0u8; 52];
        k[0..8].copy_from_slice(&(idx as u64).to_be_bytes());
        k[20..28].copy_from_slice(&((idx as u64).wrapping_mul(0x9e37_79b9)).to_be_bytes());
        all_keys.push(k.to_vec());
    }

    // Measure single-threaded batched 4096-deep O_DIRECT get_batch IOPS!
    let t_cold = Instant::now();
    let mut hits = 0usize;
    for b in 0..num_batches {
        let base = b * batch_size;
        let reqs: Vec<(u8, &[u8])> = (0..batch_size)
            .map(|j| (1u8, all_keys[base + j].as_slice()))
            .collect();
        let vals = cold_store.get_batch(&reqs)?;
        for v in vals {
            if v.is_some() {
                hits += 1;
            }
        }
    }
    let cold_elapsed = t_cold.elapsed();
    let t_snap_post = cold_store.telemetry();
    let total_reads = (batch_size * num_batches) as f64;
    let iops = total_reads / cold_elapsed.as_secs_f64();
    let reads_per_lookup = t_snap_post.cold_reads as f64 / total_reads;
    let index_b_per_key = idx_bytes as f64 / num_keys as f64;

    println!("=== evmdb-disk Cold O_DIRECT Microbenchmark ===");
    println!("Backend: {:?}", backend);
    println!(
        "Write coalescing: {} writes -> {} unique flushed ({:.2}x coalescing ratio, {} coalesced) in {:.2}ms ({:.0} writes/s)",
        t_snap_pre.total_writes,
        rcpt.flushed_entries,
        t_snap_pre.write_coalescing_ratio(),
        t_snap_pre.coalesced_writes,
        write_elapsed.as_secs_f64() * 1000.0,
        t_snap_pre.total_writes as f64 / write_elapsed.as_secs_f64(),
    );
    println!(
        "Flush L1 slab: {:.2} MiB in {:.2}ms ({:.1} MiB/s), reopen + index build: {:.2}ms",
        rcpt.flushed_bytes as f64 / (1024.0 * 1024.0),
        flush_elapsed.as_secs_f64() * 1000.0,
        (rcpt.flushed_bytes as f64 / (1024.0 * 1024.0)) / flush_elapsed.as_secs_f64(),
        open_elapsed.as_secs_f64() * 1000.0,
    );
    println!(
        "DRAM FingerprintIndex: {:.2} MiB ({:.2} B/key for {} keys)",
        idx_bytes as f64 / (1024.0 * 1024.0),
        index_b_per_key,
        num_keys,
    );
    println!(
        "Cold O_DIRECT get_batch (depth={}): {} lookups ({} hits) in {:.2}ms -> {:.0} IOPS ({:.2} us/batch-avg-per-key, {:.4}x 512B reads/lookup, {:.2} MiB/s)",
        batch_size,
        batch_size * num_batches,
        hits,
        cold_elapsed.as_secs_f64() * 1000.0,
        iops,
        (cold_elapsed.as_secs_f64() * 1_000_000.0) / total_reads,
        reads_per_lookup,
        (t_snap_post.cold_read_bytes as f64 / (1024.0 * 1024.0)) / cold_elapsed.as_secs_f64(),
    );

    // Also measure 4-thread parallel batched O_DIRECT IOPS to observe NVMe queue scaling!
    let shared = std::sync::Arc::new(cold_store);
    let threads = 4usize;
    let batches_per_thread = 25usize;
    let t_mt = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        let s = std::sync::Arc::clone(&shared);
        let start = (t * batches_per_thread * batch_size) % all_keys.len();
        let keys_slice: Vec<Vec<u8>> = (0..(batches_per_thread * batch_size))
            .map(|i| all_keys[(start + i) % all_keys.len()].clone())
            .collect();
        handles.push(std::thread::spawn(move || -> Result<usize> {
            let mut local_hits = 0usize;
            for b in 0..batches_per_thread {
                let base = b * batch_size;
                let reqs: Vec<(u8, &[u8])> = (0..batch_size)
                    .map(|j| (1u8, keys_slice[base + j].as_slice()))
                    .collect();
                let vals = s.get_batch(&reqs)?;
                for v in vals {
                    if v.is_some() {
                        local_hits += 1;
                    }
                }
            }
            Ok(local_hits)
        }));
    }
    let mut mt_hits = 0usize;
    for h in handles {
        if let Ok(Ok(c)) = h.join() {
            mt_hits += c;
        }
    }
    let mt_elapsed = t_mt.elapsed();
    let mt_total = (threads * batches_per_thread * batch_size) as f64;
    println!(
        "Cold O_DIRECT get_batch (4 threads x depth={}): {} lookups ({} hits) in {:.2}ms -> {:.0} IOPS",
        batch_size,
        mt_total as usize,
        mt_hits,
        mt_elapsed.as_secs_f64() * 1000.0,
        mt_total / mt_elapsed.as_secs_f64(),
    );

    drop(shared);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
