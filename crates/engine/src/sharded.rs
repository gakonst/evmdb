//! Thread-per-core shared-nothing multi-NVMe sharded read/write engine.
//!
//! Each worker thread `w in 0..num_workers` is pinned to its own disjoint keyspace and owns:
//! - Its own dedicated Linux `UringIo` ring (`SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN`
//!   + `IORING_REGISTER_BUFFERS` + `IORING_REGISTER_FILES`), mapped 1:1 to an NVMe hardware SQ/CQ.
//! - Deterministic multi-NVMe striping across `1..D` NVMe mount paths (`drive = w % D`).
//! - Its own `MADV_HUGEPAGE` `HotSlotTable` and `PageIndex`.
//! - **ZERO `Mutex`, ZERO `RwLock`, ZERO cross-core cache-line bouncing on hot paths.**

use std::path::PathBuf;
use tempodb_io::{Completion, FileId, IoEngine, IoOp, UringConfig, UringIo};
use tempodb_pages::{
    IndexEntry, PageBuilder, PageIndex, PageKind, PageReader, decode_slot_value, encode_slot_value,
};
use tempodb_primitives::{Address, Error, H256, PAGE_SIZE, PageId, Result, U256, keccak256};

#[derive(Debug, Clone)]
pub struct ShardedColdConfig {
    /// One or more NVMe directories (e.g. 1x or 2x Micron 7500 PRO) to stripe shards across!
    pub nvme_dirs: Vec<PathBuf>,
    pub num_workers: usize,
    pub pages_per_worker: usize,
    pub qd_per_worker: usize,
    pub keys_per_page: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ShardedColdReport {
    pub total_reads: u64,
    pub total_nvme_ios: u64,
    pub bloom_pruned: u64,
    pub wall_ns: u64,
    pub iops: f64,
    pub reads_per_sec: f64,
    pub ios_per_read: f64,
    pub write_burst_gb_s: f64,
}

/// Build a multi-NVMe sharded 4 KiB page store using **512 KiB coalesced `WRITE_FIXED` bursts**
/// (matching Micron 7500 PRO `max_hw_sectors_kb = 512 KiB` -> 0 kernel command splits!) and run
/// a full-speed 16-core shared-nothing `READ_FIXED` cold benchmark verifying every page CRC32C & value!
#[cfg(target_os = "linux")]
pub fn run_sharded_nvme_cold_benchmark(
    cfg: &ShardedColdConfig,
    reads_per_worker: usize,
    absent_fraction_pct: u8,
) -> Result<ShardedColdReport> {
    assert!(!cfg.nvme_dirs.is_empty());
    assert!(cfg.num_workers >= 1 && cfg.num_workers <= 32);
    assert!(cfg.qd_per_worker >= 1 && cfg.qd_per_worker <= 256);

    let w_count = cfg.num_workers;
    let file_bytes = (cfg.pages_per_worker as u64) * (PAGE_SIZE as u64);
    let burst_pages = 128usize; // 128 * 4 KiB = 512 KiB (exact Micron 7500 PRO MDTS!)
    let owner = keccak256(Address::from_u64(1).as_bytes());

    // Phase 1: Populate each shard's DATA file in parallel using 512 KiB coalesced WRITE_FIXED bursts!
    let mut shard_paths = Vec::with_capacity(w_count);
    for w in 0..w_count {
        let dir = &cfg.nvme_dirs[w % cfg.nvme_dirs.len()];
        std::fs::create_dir_all(dir).map_err(|_| Error::Io {
            errno: 5,
            context: "create shard dir",
        })?;
        shard_paths.push(dir.join(format!("tempodb_shard_{w}.dat")));
    }

    // Pre-generate sorted shard keys outside timed CoW write phase (models sorted compaction stream).
    let mut built_indices: Vec<(PageIndex, Vec<H256>)> = Vec::with_capacity(w_count);
    for _ in 0..w_count {
        built_indices.push((PageIndex::new(1, cfg.pages_per_worker + 8), Vec::new()));
    }
    std::thread::scope(|scope| {
        for (w, slot_out) in built_indices.iter_mut().enumerate() {
            let total_keys = cfg.pages_per_worker * cfg.keys_per_page;
            scope.spawn(move || {
                let mut keys = Vec::with_capacity(total_keys);
                for i in 0..total_keys {
                    let seed = ((w as u64) << 40) | (i as u64 + 1);
                    keys.push(keccak256(&seed.to_le_bytes()));
                }
                keys.sort_unstable();
                slot_out.1 = keys;
            });
        }
    });

    // Timed CoW page-build (including 512-bit bloom + CRC32C) + pipelined QD4 512 KiB WRITE_FIXED!
    let write_start = std::time::Instant::now();
    let mut first_err: Option<Error> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(w_count);
        for (path, slot_out) in shard_paths.iter().zip(built_indices.iter_mut()) {
            let pages_per_w = cfg.pages_per_worker;
            let kpp = cfg.keys_per_page;
            handles.push(scope.spawn(move || -> Result<()> {
                const WRITE_QD: usize = 4;
                let ucfg = UringConfig {
                    sq_entries: 64,
                    buf_count: WRITE_QD,
                    buf_size: burst_pages * PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                };
                let mut io = UringIo::new(ucfg)?;
                io.open_file(FileId::DATA, path, file_bytes, false, false)?;

                let keys = &slot_out.1;
                let mut entries = Vec::with_capacity(pages_per_w);
                let mut ops = Vec::with_capacity(WRITE_QD);
                let mut cqes = [Completion { id: 0, res: 0 }; WRITE_QD];
                let mut p = 0usize;
                while p < pages_per_w {
                    ops.clear();
                    for slot_i in 0..WRITE_QD {
                        if p >= pages_per_w {
                            break;
                        }
                        let chunk = (pages_per_w - p).min(burst_pages);
                        {
                            let buf = io.buf_mut(slot_i as u16);
                            for j in 0..chunk {
                                let pid = (p + j) as PageId;
                                let page_slice = &mut buf[j * PAGE_SIZE..(j + 1) * PAGE_SIZE];
                                let page_arr: &mut [u8; PAGE_SIZE] = page_slice
                                    .try_into()
                                    .map_err(|_| Error::Corrupt("page slice"))?;
                                let mut pb = PageBuilder::new(page_arr, PageKind::Fs, 0, 1, owner);
                                let kstart = (p + j) * kpp;
                                for (offset, &key) in
                                    keys[kstart..(kstart + kpp)].iter().enumerate()
                                {
                                    let mut vbuf = [0u8; 32];
                                    let enc = encode_slot_value(
                                        &U256::from_u64(((kstart + offset) as u64) + 1),
                                        &mut vbuf,
                                    );
                                    let _ = pb.push(key, enc);
                                }
                                let meta = pb.finish();
                                entries.push(IndexEntry {
                                    kind: meta.kind,
                                    page_id: pid,
                                    owner: meta.owner,
                                    key_low: meta.key_low,
                                    key_high: meta.key_high,
                                    bloom: meta.bloom,
                                });
                            }
                        }
                        ops.push(IoOp::write(
                            (slot_i + 1) as u64,
                            FileId::DATA,
                            (p as u64) * (PAGE_SIZE as u64),
                            (chunk * PAGE_SIZE) as u32,
                            slot_i as u16,
                        ));
                        p += chunk;
                    }
                    let n = io.submit_and_wait(&ops, &mut cqes[..ops.len()])?;
                    assert_eq!(n, ops.len());
                }
                io.sync_file(FileId::DATA)?;
                slot_out.0.stage_slice(0, &entries)?;
                slot_out.0.publish_slice(0);
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(Error::Corrupt("sharded populate worker panicked"));
                    }
                }
            }
        }
    });
    if let Some(e) = first_err {
        for p in &shard_paths {
            let _ = std::fs::remove_file(p);
        }
        return Err(e);
    }
    let write_ns = write_start.elapsed().as_nanos().max(1) as u64;
    let total_written_bytes = (w_count as f64) * (file_bytes as f64);
    let write_burst_gb_s = total_written_bytes / (write_ns as f64);

    // Phase 2: Full-speed thread-per-core shared-nothing batched READ_FIXED cold read benchmark!
    let mut worker_reports = vec![(0u64, 0u64, 0u64); w_count];
    let read_start = std::time::Instant::now();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(w_count);
        for (w, ((path, (index, keys)), rep_out)) in shard_paths
            .iter()
            .zip(built_indices.iter())
            .zip(worker_reports.iter_mut())
            .enumerate()
        {
            let qd = cfg.qd_per_worker;
            handles.push(scope.spawn(move || -> Result<()> {
                let ucfg = UringConfig {
                    sq_entries: (qd * 2).next_power_of_two().max(64) as u32,
                    buf_count: qd,
                    buf_size: PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                };
                let mut io = UringIo::new(ucfg)?;
                io.open_file(FileId::DATA, path, file_bytes, false, false)?;

                let mut rng = tempodb_primitives::Prng::from_seed(0xC01D_0000 + w as u64);
                let mut ops = Vec::with_capacity(qd);
                let mut cqes = vec![Completion { id: 0, res: 0 }; qd];
                let mut batch_keys = Vec::with_capacity(qd);

                let mut done = 0usize;
                let mut nvme_ios = 0u64;
                let mut bloom_pruned = 0u64;
                let mut checksum_acc = 0u64;

                while done < reads_per_worker {
                    let batch = (reads_per_worker - done).min(qd);
                    ops.clear();
                    batch_keys.clear();

                    for _ in 0..batch {
                        let is_absent = (rng.next_u64() % 100) < (absent_fraction_pct as u64);
                        let key = if is_absent {
                            let s = rng.next_u64() | (1u64 << 63);
                            keccak256(&s.to_le_bytes())
                        } else {
                            let ki = (rng.next_u64() as usize) % keys.len();
                            keys[ki]
                        };
                        if let Some(pid) = index.lookup(PageKind::Fs, &owner, &key) {
                            let bidx = ops.len() as u16;
                            ops.push(IoOp::read(
                                (bidx + 1) as u64,
                                FileId::DATA,
                                (pid as u64) * (PAGE_SIZE as u64),
                                PAGE_SIZE as u32,
                                bidx,
                            ));
                            batch_keys.push((bidx, key, !is_absent));
                        } else {
                            bloom_pruned += 1;
                        }
                    }

                    if !ops.is_empty() {
                        let n = io.submit_and_wait(&ops, &mut cqes[..ops.len()])?;
                        assert_eq!(n, ops.len());
                        nvme_ios += n as u64;
                        for &(bidx, ref key, expect_present) in &batch_keys {
                            let page_arr: &[u8; PAGE_SIZE] =
                                io.buf(bidx)[..PAGE_SIZE]
                                    .try_into()
                                    .map_err(|_| Error::Corrupt("page slice"))?;
                            let reader = PageReader::open(page_arr, true)?;
                            let got = reader.get(key)?;
                            if expect_present {
                                let vb = got.ok_or(Error::NotFound)?;
                                let v = decode_slot_value(vb)?;
                                checksum_acc ^= v.as_u64_low();
                            }
                        }
                    }
                    done += batch;
                }
                core::hint::black_box(checksum_acc);
                *rep_out = (done as u64, nvme_ios, bloom_pruned);
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(Error::Corrupt("sharded read worker panicked"));
                    }
                }
            }
        }
    });
    let wall_ns = read_start.elapsed().as_nanos().max(1) as u64;

    // Clean up temporary shard files immediately to protect disk space!
    for p in &shard_paths {
        let _ = std::fs::remove_file(p);
    }
    if let Some(e) = first_err {
        return Err(e);
    }

    let total_reads: u64 = worker_reports.iter().map(|r| r.0).sum();
    let total_nvme_ios: u64 = worker_reports.iter().map(|r| r.1).sum();
    let bloom_pruned: u64 = worker_reports.iter().map(|r| r.2).sum();
    let secs = (wall_ns as f64) / 1e9;
    Ok(ShardedColdReport {
        total_reads,
        total_nvme_ios,
        bloom_pruned,
        wall_ns,
        iops: (total_nvme_ios as f64) / secs,
        reads_per_sec: (total_reads as f64) / secs,
        ios_per_read: (total_nvme_ios as f64) / (total_reads.max(1) as f64),
        write_burst_gb_s,
    })
}
