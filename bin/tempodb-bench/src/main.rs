#![allow(clippy::panic)]

mod public_mix;
mod v2_roofline;

use std::path::{Path, PathBuf};
use std::time::Instant;
use tempodb_engine::{Config, ShardedColdConfig, TempoDb, run_sharded_nvme_cold_benchmark};
use tempodb_hot::{HotLookup, HotSlotTable};
use tempodb_io::{Completion, FileId, IoEngine, IoOp, UringConfig, UringIo};
use tempodb_primitives::{
    Account, Address, AllocGuard, CountingAllocator, H256, PAGE_SIZE, Prng, RlpBuf, U256,
    ZipfSampler, keccak256, keccak256_x4, keccak256_x8,
};
use tempodb_r3::{LeafVal, NoopReveal, ParallelR3};
use tempodb_wal::{AccountWrite, BlockDelta, MirroredWal};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

fn percentile(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct RawNvmeRef {
    read_iops: f64,
    seq_write_gb_s: f64,
    odsync_4k_p50_us: f64,
    odsync_4k_p99_us: f64,
}

/// Direct same-host raw NVMe hardware probes via O_DIRECT io_uring fixed buffers & files.
fn probe_raw_nvme(dirs: &[PathBuf], workers: usize, qd: usize) -> RawNvmeRef {
    let pages_per_worker = 8_192usize; // 32 MiB per worker (512 MiB across 16 workers)
    let file_bytes = (pages_per_worker * PAGE_SIZE) as u64;
    let burst_bytes = 128 * PAGE_SIZE; // 512 KiB (exact Micron 7500 PRO MDTS)

    let mut paths = Vec::with_capacity(workers);
    for w in 0..workers {
        let d = &dirs[w % dirs.len()];
        let _ = std::fs::create_dir_all(d);
        paths.push(d.join(format!("raw_probe_{w}.dat")));
    }

    // 1. Sequential 512 KiB WRITE_FIXED bandwidth across all workers & drives.
    let wt0 = Instant::now();
    std::thread::scope(|scope| {
        for (w, path) in paths.iter().enumerate() {
            scope.spawn(move || {
                let mut io = UringIo::new(UringConfig {
                    sq_entries: 64,
                    buf_count: 2,
                    buf_size: burst_bytes,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                })
                .unwrap_or_else(|e| panic!("UringIo raw write init failed: {e}"));
                io.open_file(FileId::DATA, path, file_bytes, false, false)
                    .unwrap_or_else(|e| panic!("open raw file failed: {e}"));
                io.buf_mut(0).fill((w as u8).wrapping_add(0x5a));
                let mut off = 0u64;
                while off < file_bytes {
                    let len = ((file_bytes - off) as usize).min(burst_bytes) as u32;
                    io.write_sync(FileId::DATA, off, len, 0)
                        .unwrap_or_else(|e| panic!("raw write failed: {e}"));
                    off += len as u64;
                }
                io.sync_file(FileId::DATA)
                    .unwrap_or_else(|e| panic!("raw sync failed: {e}"));
            });
        }
    });
    let w_ns = wt0.elapsed().as_nanos().max(1) as f64;
    let seq_write_gb_s = ((workers as f64) * (file_bytes as f64)) / w_ns;

    // 2. Random 4 KiB READ_FIXED IOPS across all workers & drives.
    let reads_per_worker = 25_000usize;
    let rt0 = Instant::now();
    std::thread::scope(|scope| {
        for (w, path) in paths.iter().enumerate() {
            scope.spawn(move || {
                let mut io = UringIo::new(UringConfig {
                    sq_entries: (qd * 2).next_power_of_two().max(64) as u32,
                    buf_count: qd,
                    buf_size: PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                })
                .unwrap_or_else(|e| panic!("UringIo raw read init failed: {e}"));
                io.open_file(FileId::DATA, path, file_bytes, false, false)
                    .unwrap_or_else(|e| panic!("open raw read failed: {e}"));
                let mut rng = Prng::from_seed(0xBEEF + w as u64);
                let mut ops = Vec::with_capacity(qd);
                let mut cqes = vec![Completion { id: 0, res: 0 }; qd];
                let mut done = 0usize;
                let mut acc = 0u8;
                while done < reads_per_worker {
                    let batch = (reads_per_worker - done).min(qd);
                    ops.clear();
                    for j in 0..batch {
                        let pid = rng.range_usize(pages_per_worker) as u64;
                        ops.push(IoOp::read(
                            (j + 1) as u64,
                            FileId::DATA,
                            pid * (PAGE_SIZE as u64),
                            PAGE_SIZE as u32,
                            j as u16,
                        ));
                    }
                    let n = io
                        .submit_and_wait(&ops, &mut cqes[..batch])
                        .unwrap_or_else(|e| panic!("raw read failed: {e}"));
                    assert_eq!(n, batch);
                    acc ^= io.buf(0)[0];
                    done += batch;
                }
                core::hint::black_box(acc);
            });
        }
    });
    let r_secs = rt0.elapsed().as_secs_f64().max(1e-9);
    let read_iops = ((workers * reads_per_worker) as f64) / r_secs;

    // 3. Direct pre-zeroed 4 KiB O_DIRECT | O_DSYNC commit latency (PLP floor).
    let dsync_path = dirs[0].join("raw_odsync_4k.dat");
    let dsync_bytes = 4 * 1024 * 1024u64;
    let mut lats = Vec::with_capacity(500);
    {
        let mut io = UringIo::new(UringConfig {
            sq_entries: 32,
            buf_count: 2,
            buf_size: PAGE_SIZE,
            o_direct: true,
            register_buffers: true,
            register_files: true,
        })
        .unwrap_or_else(|e| panic!("odsync io init failed: {e}"));
        io.open_file(FileId::WAL, &dsync_path, dsync_bytes, true, true)
            .unwrap_or_else(|e| panic!("open odsync file failed: {e}"));
        io.buf_mut(0).fill(0xab);
        for i in 0u64..500 {
            let off = ((i % 1024) * (PAGE_SIZE as u64)) % dsync_bytes;
            let t = Instant::now();
            io.write_sync(FileId::WAL, off, PAGE_SIZE as u32, 0)
                .unwrap_or_else(|e| panic!("odsync write failed: {e}"));
            lats.push(t.elapsed().as_nanos() as u64);
        }
    }
    lats.sort_unstable();
    let odsync_4k_p50_us = (percentile(&lats, 0.50) as f64) / 1000.0;
    let odsync_4k_p99_us = (percentile(&lats, 0.99) as f64) / 1000.0;

    for p in &paths {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_file(&dsync_path);

    RawNvmeRef {
        read_iops,
        seq_write_gb_s,
        odsync_4k_p50_us,
        odsync_4k_p99_us,
    }
}

fn bench_keccak() {
    println!(
        "
=== 1a. Keccak-256 SIMD Kernels (Scalar / AVX2 x4 / AVX-512F x8) ==="
    );
    for &(label, len) in &[("32B key", 32usize), ("532B branch", 532usize)] {
        let mut bufs = vec![vec![0x42u8; len]; 8];
        for (i, b) in bufs.iter_mut().enumerate() {
            b[0] = i as u8;
        }
        let iters = 60_000usize;

        let t_s = Instant::now();
        let mut acc = 0u8;
        for _ in 0..iters {
            for b in &bufs {
                acc ^= keccak256(b).0[0];
            }
        }
        let ns_scalar = (t_s.elapsed().as_nanos() as f64) / ((iters * 8) as f64);

        let t_x4 = Instant::now();
        for _ in 0..iters {
            let h1 = keccak256_x4([&bufs[0], &bufs[1], &bufs[2], &bufs[3]]);
            let h2 = keccak256_x4([&bufs[4], &bufs[5], &bufs[6], &bufs[7]]);
            acc ^= h1[0].0[0] ^ h2[0].0[0];
        }
        let ns_x4 = (t_x4.elapsed().as_nanos() as f64) / ((iters * 8) as f64);

        let t_x8 = Instant::now();
        for _ in 0..iters {
            let h = keccak256_x8([
                &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], &bufs[7],
            ]);
            acc ^= h[0].0[0];
        }
        let ns_x8 = (t_x8.elapsed().as_nanos() as f64) / ((iters * 8) as f64);
        core::hint::black_box(acc);

        println!(
            "  keccak256 ({label:11}): scalar={ns_scalar:6.1} ns/h | avx2_x4={ns_x4:5.1} ns/h ({:.2}x) | avx512_x8={ns_x8:5.1} ns/h ({:.2}x)",
            ns_scalar / ns_x4,
            ns_scalar / ns_x8
        );
    }
}

fn bench_hot_table() {
    println!(
        "
=== 1b. HotSlotTable MADV_HUGEPAGE 16-Way MLP (208 MiB DRAM) ==="
    );
    let cap = 2 * 1024 * 1024usize;
    let populate = 1_000_000usize;
    let mut table = HotSlotTable::with_capacity_pow2(cap);
    let mut probe_keys = Vec::with_capacity(262_144);
    for i in 0..populate {
        let a = Address::from_u64((i as u64) & 0x3fff);
        let s = U256::from_u64(i as u64);
        let _ = table.insert(a, s, U256::from_u64(i as u64 + 1), false);
    }
    let mut rng = Prng::from_seed(0xD8A3);
    for _ in 0..262_144 {
        let i = rng.range_usize(populate) as u64;
        probe_keys.push((Address::from_u64(i & 0x3fff), U256::from_u64(i)));
    }
    let mut out = vec![HotLookup::Miss; probe_keys.len()];

    let t_scalar = Instant::now();
    let mut hits = 0u64;
    for &(a, s) in &probe_keys {
        if matches!(table.get(&a, &s), HotLookup::Present(_)) {
            hits += 1;
        }
    }
    let ns_hot_scalar = (t_scalar.elapsed().as_nanos() as f64) / (probe_keys.len() as f64);

    let t_mlp = Instant::now();
    table.get_batch_ro(&probe_keys, &mut out);
    let ns_hot_mlp = (t_mlp.elapsed().as_nanos() as f64) / (probe_keys.len() as f64);
    let mlp_mops_1c = 1000.0 / ns_hot_mlp;

    // 16-core read-only MLP scaling across shared table (zero lock contention!).
    let t_16c = Instant::now();
    let table_ref = &table;
    let keys_ref = &probe_keys;
    std::thread::scope(|scope| {
        for _ in 0..16 {
            scope.spawn(move || {
                let mut local_out = vec![HotLookup::Miss; keys_ref.len()];
                table_ref.get_batch_ro(keys_ref, &mut local_out);
                core::hint::black_box(&local_out);
            });
        }
    });
    let mlp_mops_16c =
        ((16 * probe_keys.len()) as f64) / (t_16c.elapsed().as_secs_f64().max(1e-9) * 1e6);

    core::hint::black_box(hits);
    println!(
        "  HotSlotTable (208 MiB DRAM): scalar={ns_hot_scalar:5.1} ns/key | 16-way MLP={ns_hot_mlp:5.1} ns/key ({mlp_mops_1c:5.1} Mops/s 1C, {mlp_mops_16c:6.1} Mops/s 16C)"
    );
}

fn bench_r3_parallel() {
    println!(
        "
=== 2. Bounded 16-Shard Parallel r3 Ethereum MPT (AVX-512F x8 + CLOCK Re-blinding) ==="
    );
    let total_leaves = 64_000usize;
    let mut keys = Vec::with_capacity(total_leaves);
    let mut vals = Vec::with_capacity(total_leaves);
    for i in 0..total_leaves {
        keys.push(keccak256(&(i as u64).to_le_bytes()));
        let mut rlp = RlpBuf::<40>::new();
        rlp.encode_u256(&U256::from_u64(i as u64 * 13 + 7));
        vals.push(LeafVal::from_slice(rlp.as_slice()).unwrap_or(LeafVal::EMPTY));
    }

    let mut r3_1 = ParallelR3::new(16_384);
    let mut r3_16 = ParallelR3::new(16_384);
    let mut noop = NoopReveal;
    for i in 0..total_leaves {
        let _ = r3_1.upsert(&keys[i], vals[i], 1, &mut noop);
        let _ = r3_16.upsert(&keys[i], vals[i], 1, &mut noop);
    }

    let t1 = Instant::now();
    let root1 = r3_1.compute_root(1).unwrap_or(H256::ZERO);
    let dt1 = t1.elapsed().as_secs_f64().max(1e-9);

    let t16 = Instant::now();
    let root16 = r3_16.compute_root(16).unwrap_or(H256::ZERO);
    let dt16 = t16.elapsed().as_secs_f64().max(1e-9);
    assert_eq!(root1, root16, "r3 T=1 != T=16!");

    let live_before = r3_16.total_live_nodes();
    r3_16.set_watermarks(600, 1000);
    let freed = r3_16.evict_all(2);
    let live_after = r3_16.total_live_nodes();
    let stats = r3_16.total_stats();

    println!(
        "  64k leaves full hash: T=1 {:7.0} leaves/s | T=16 {:9.0} leaves/s ({:.2}x scaling, T=1==T=16 bit-exact)",
        (total_leaves as f64) / dt1,
        (total_leaves as f64) / dt16,
        dt1 / dt16
    );
    println!(
        "  AVX-512 x8 batches={}, total_hashes={}, CLOCK re-blinded {} nodes ({} -> {} live, 0 restarts)",
        stats.simd_x8_batches, stats.hashes_computed, freed, live_before, live_after
    );
}

fn bench_mirrored_wal(dir: &Path, raw_odsync_p50_us: Option<f64>) {
    println!(
        "
=== 3. Pre-Zeroed 4 KiB Mirrored WAL (O_DIRECT | O_DSYNC dual primary+mirror) ==="
    );
    let _ = std::fs::create_dir_all(dir);
    let path = dir.join("bench_mirrored_wal.dat");
    let total_bytes = 16 * 1024 * 1024u64;
    let mut io = UringIo::new(UringConfig {
        sq_entries: 32,
        buf_count: 4,
        buf_size: 65536,
        o_direct: true,
        register_buffers: true,
        register_files: true,
    })
    .unwrap_or_else(|e| panic!("WAL UringIo init failed: {e}"));
    io.open_file(FileId::WAL, &path, total_bytes, true, true)
        .unwrap_or_else(|e| panic!("WAL open failed: {e}"));

    let mut wal = MirroredWal::new(FileId::WAL, total_bytes, 1, 0);
    let mut delta = BlockDelta::with_capacity(16, 16, 4, 4);
    let mut lats = Vec::with_capacity(400);

    for b in 1u64..=400 {
        delta.clear();
        delta.block_num = b;
        delta.state_root = keccak256(&b.to_le_bytes());
        let addr = Address::from_u64(b);
        let _ = delta.accounts.push(AccountWrite {
            address: addr,
            hashed_addr: keccak256(addr.as_bytes()),
            account: Some(Account {
                nonce: b,
                balance: U256::from_u64(b * 100),
                ..Account::EMPTY
            }),
        });
        let t = Instant::now();
        let _ = wal
            .append(&mut io, 0, &delta, false)
            .unwrap_or_else(|e| panic!("WAL append failed: {e}"));
        lats.push(t.elapsed().as_nanos() as u64);
    }
    let _ = std::fs::remove_file(&path);

    lats.sort_unstable();
    let p50 = (percentile(&lats, 0.50) as f64) / 1000.0;
    let p99 = (percentile(&lats, 0.99) as f64) / 1000.0;
    if let Some(raw_p50) = raw_odsync_p50_us {
        println!(
            "  MirroredWal 4 KiB dual commit: p50={p50:5.1} us | p99={p99:5.1} us | ratio vs raw O_DSYNC={:.2}x",
            p50 / raw_p50.max(0.1)
        );
    } else {
        println!("  MirroredWal 4 KiB dual commit: p50={p50:5.1} us | p99={p99:5.1} us");
    }
}

fn bench_e2e_tempodb(dir: &Path) {
    println!(
        "
=== 4. End-to-End TempoDb<UringIo> 2R/2W Payment Workload (Real NVMe) ==="
    );
    let _ = std::fs::create_dir_all(dir);
    let cfg = Config::bench_default();
    let mut io = UringIo::new(UringConfig {
        sq_entries: 256,
        buf_count: 66,
        buf_size: 262_144,
        o_direct: true,
        register_buffers: true,
        register_files: true,
    })
    .unwrap_or_else(|e| panic!("E2E UringIo init failed: {e}"));

    let p_data = dir.join("e2e_data.dat");
    let p_wal = dir.join("e2e_wal.dat");
    let p_nwal = dir.join("e2e_nwal.dat");
    let p_ck0 = dir.join("e2e_ck0.dat");
    let p_ck1 = dir.join("e2e_ck1.dat");

    io.open_file(
        FileId::DATA,
        &p_data,
        (cfg.max_data_pages as u64) * (PAGE_SIZE as u64),
        false,
        false,
    )
    .unwrap_or_else(|e| panic!("open data: {e}"));
    io.open_file(FileId::WAL, &p_wal, cfg.wal_total_bytes, true, false)
        .unwrap_or_else(|e| panic!("open wal: {e}"));
    io.open_file(
        FileId::NDB_WAL,
        &p_nwal,
        cfg.ndb_wal_total_bytes,
        true,
        false,
    )
    .unwrap_or_else(|e| panic!("open nwal: {e}"));
    io.open_file(FileId::NDB_CK0, &p_ck0, 256 * 1024, false, false)
        .unwrap_or_else(|e| panic!("open ck0: {e}"));
    io.open_file(FileId::NDB_CK1, &p_ck1, 256 * 1024, false, false)
        .unwrap_or_else(|e| panic!("open ck1: {e}"));

    let mut db = TempoDb::create(cfg, io).unwrap_or_else(|e| panic!("TempoDb::create: {e}"));

    let num_accounts = 2_000usize;
    for chunk in 0..20usize {
        db.begin_block().unwrap_or_else(|e| panic!("begin: {e}"));
        for i in (chunk * 100)..((chunk + 1) * 100) {
            let a = Address::from_u64(i as u64 + 1);
            let _ = db.put_account(
                a,
                Some(Account {
                    nonce: 1,
                    balance: U256::from_u64(1_000_000),
                    ..Account::EMPTY
                }),
            );
            let _ = db.put_slot(a, U256::from_u64(0), U256::from_u64(1_000_000));
        }
        let _ = db
            .commit_block()
            .unwrap_or_else(|e| panic!("genesis commit: {e}"));
    }

    let blocks = 64usize;
    let txs_per_block = 250usize;
    let zipf = ZipfSampler::new(num_accounts as u64, 0.99);
    let mut rng = Prng::from_seed(0xE2E0);
    let mut block_lats = Vec::with_capacity(blocks);
    let mut read_keys = vec![(Address::ZERO, U256::ZERO); txs_per_block * 2];
    let mut read_vals = vec![U256::ZERO; txs_per_block * 2];

    let alloc_guard = AllocGuard::enter("e2e_steady_state");
    let t_all = Instant::now();
    for b in 0..blocks {
        let tb = Instant::now();
        db.begin_block().unwrap_or_else(|e| panic!("begin: {e}"));
        for tx in 0..txs_per_block {
            let from_i = zipf.sample(&mut rng) + 1;
            let to_i = zipf.sample(&mut rng) + 1;
            read_keys[tx * 2] = (Address::from_u64(from_i), U256::from_u64(0));
            read_keys[tx * 2 + 1] = (Address::from_u64(to_i), U256::from_u64(0));
        }
        db.get_slots_batch(&read_keys, &mut read_vals)
            .unwrap_or_else(|e| panic!("batch read: {e}"));
        for tx in 0..txs_per_block {
            let (fa, fs) = read_keys[tx * 2];
            let (ta, ts) = read_keys[tx * 2 + 1];
            let _ = db.put_slot(fa, fs, read_vals[tx * 2].wrapping_add(&U256::from_u64(1)));
            let _ = db.put_slot(
                ta,
                ts,
                read_vals[tx * 2 + 1].wrapping_add(&U256::from_u64(1)),
            );
        }
        let _ = db.put_ndb_slot(U256::from_u64(b as u64 + 1), U256::from_u64(1));
        let _ = db.commit_block().unwrap_or_else(|e| panic!("commit: {e}"));
        block_lats.push(tb.elapsed().as_nanos() as u64);
    }
    let total_secs = t_all.elapsed().as_secs_f64().max(1e-9);
    let d_alloc = alloc_guard.delta();

    block_lats.sort_unstable();
    let p50_ms = (percentile(&block_lats, 0.50) as f64) / 1e6;
    let p99_ms = (percentile(&block_lats, 0.99) as f64) / 1e6;
    let total_txs = (blocks * txs_per_block) as f64;

    println!(
        "  Zipf(0.99) 2R/2W E2E: {:8.0} tx/s | block p50={p50_ms:5.2} ms | p99={p99_ms:5.2} ms (p99/p50={:.2}x) | slices_compacted={} | hot_path_allocs={}",
        total_txs / total_secs,
        p99_ms / p50_ms.max(0.001),
        db.compaction.stats.slices_compacted,
        d_alloc.allocs + d_alloc.reallocs
    );

    drop(db);
    for p in [&p_data, &p_wal, &p_nwal, &p_ck0, &p_ck1] {
        let _ = std::fs::remove_file(p);
    }
}

fn bench_nvme_cold(dir1: &Path, dir2: Option<&Path>, run_absent: bool) -> RawNvmeRef {
    println!(
        "
=== 5. NVMe Roofline — 1x NVMe (16 cores, QD64/core = QD1024) ==="
    );
    let d1 = dir1.to_path_buf();
    let raw1 = probe_raw_nvme(std::slice::from_ref(&d1), 16, 64);
    println!(
        "  RAW 1x NVMe: 4K READ_FIXED = {:9.0} IOPS | 512K WRITE_FIXED = {:5.2} GB/s | 4K O_DSYNC p50={:5.1} us p99={:5.1} us",
        raw1.read_iops, raw1.seq_write_gb_s, raw1.odsync_4k_p50_us, raw1.odsync_4k_p99_us
    );

    let scfg1 = ShardedColdConfig {
        nvme_dirs: vec![d1.clone()],
        num_workers: 16,
        pages_per_worker: 2_048,
        qd_per_worker: 64,
        keys_per_page: 48,
    };
    let cold1 = run_sharded_nvme_cold_benchmark(&scfg1, 20_000, 0)
        .unwrap_or_else(|e| panic!("sharded 1x cold failed: {e}"));
    println!(
        "  tempodb 1x NVMe (100% present cold): {:9.0} IOPS ({:.2}x raw) | 512K CoW write={:5.2} GB/s ({:.2}x raw) | IOs/key={:.3}",
        cold1.iops,
        cold1.iops / raw1.read_iops.max(1.0),
        cold1.write_burst_gb_s,
        cold1.write_burst_gb_s / raw1.seq_write_gb_s.max(0.01),
        cold1.ios_per_read
    );

    if run_absent {
        let abs1 = run_sharded_nvme_cold_benchmark(&scfg1, 20_000, 100)
            .unwrap_or_else(|e| panic!("sharded 1x absent failed: {e}"));
        println!(
            "  tempodb 1x NVMe (100% absent cold):  {:9.0} lookups/s | NVMe IOs/absent key={:.4} (bloom+fence pruned {}/{})",
            abs1.reads_per_sec, abs1.ios_per_read, abs1.bloom_pruned, abs1.total_reads
        );
    }

    if let Some(d2) = dir2
        && std::fs::create_dir_all(d2).is_ok()
    {
        println!(
            "
=== 6. NVMe Roofline — 2x NVMe Striped (16 cores, QD64/core) ==="
        );
        let dirs2 = vec![d1, d2.to_path_buf()];
        let raw2 = probe_raw_nvme(&dirs2, 16, 64);
        println!(
            "  RAW 2x NVMe: 4K READ_FIXED = {:9.0} IOPS | 512K WRITE_FIXED = {:5.2} GB/s",
            raw2.read_iops, raw2.seq_write_gb_s
        );
        let scfg2 = ShardedColdConfig {
            nvme_dirs: dirs2,
            num_workers: 16,
            pages_per_worker: 2_048,
            qd_per_worker: 64,
            keys_per_page: 48,
        };
        let cold2 = run_sharded_nvme_cold_benchmark(&scfg2, 20_000, 0)
            .unwrap_or_else(|e| panic!("sharded 2x cold failed: {e}"));
        println!(
            "  tempodb 2x NVMe (100% present cold): {:9.0} IOPS ({:.2}x raw) | 512K CoW write={:5.2} GB/s ({:.2}x raw) | IOs/key={:.3}",
            cold2.iops,
            cold2.iops / raw2.read_iops.max(1.0),
            cold2.write_burst_gb_s,
            cold2.write_burst_gb_s / raw2.seq_write_gb_s.max(0.01),
            cold2.ios_per_read
        );
    }

    raw1
}

fn bench_absent_only(dir1: &Path) {
    println!(
        "
=== 5b. NVMe 100% Absent Cold Bloom+Fence Pruning (16 cores) ==="
    );
    let scfg1 = ShardedColdConfig {
        nvme_dirs: vec![dir1.to_path_buf()],
        num_workers: 16,
        pages_per_worker: 2_048,
        qd_per_worker: 64,
        keys_per_page: 48,
    };
    let abs1 = run_sharded_nvme_cold_benchmark(&scfg1, 20_000, 100)
        .unwrap_or_else(|e| panic!("sharded 1x absent failed: {e}"));
    println!(
        "  tempodb 1x NVMe (100% absent cold):  {:9.0} lookups/s | NVMe IOs/absent key={:.4} (bloom+fence pruned {}/{})",
        abs1.reads_per_sec, abs1.ios_per_read, abs1.bloom_pruned, abs1.total_reads
    );
}

fn print_usage() {
    println!(
        "Usage: tempodb-bench [--dir1 PATH] [--dir2 PATH] [--bench NAME]
         Benchmarks:
           all (default)     Run full v1 + v2 roofline & public-mix TIP ladder suite
           keccak            Keccak-256 scalar vs AVX2 x4 vs AVX-512F x8
           hot               HotSlotTable 208 MiB DRAM 16-way MLP (1C & 16C)
           r3                16-shard ParallelR3 Ethereum MPT + CLOCK re-blinding
           wal               Pre-zeroed 4 KiB Mirrored WAL O_DIRECT | O_DSYNC
           nvme-cold         1x/2x NVMe raw probe + sharded 4 KiB cold store
           absent            100% absent cold bloom+fence pruning
           e2e               End-to-end TempoDb<UringIo> 2R/2W Zipf(0.99)
           blake3            BLAKE3-256 SIMD (scalar/x8/x16) + 16C committer speedup
           subpage           16C NVMe 512 B sub-page vs 4 KiB page cold reads
           l1-wa             Real NVMe L0->L1 write-amp (<=250 B/upd) + TIP-5 expiry
           vault-lane        Contended UserVault pinned lane + 15 parallel threads
           public-mix        16C public-mix Progressive TIP Ladder (Rung 0c..Rung 4)
           public-mix-cold   Real NVMe cold public-mix (0.746 IO/tx) Rung 0c..Rung 4"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dir1 = std::env::var("TEMPODB_BENCH_DIR1")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("tempodb_bench_d1"));
    let mut dir2: Option<PathBuf> = std::env::var("TEMPODB_BENCH_DIR2").ok().map(PathBuf::from);
    let mut selected: Vec<String> = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dir1" if i + 1 < args.len() => {
                dir1 = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--dir2" if i + 1 < args.len() => {
                dir2 = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--bench" if i + 1 < args.len() => {
                for part in args[i + 1].split(',') {
                    if !part.is_empty() {
                        selected.push(part.to_string());
                    }
                }
                i += 2;
            }
            "--help" | "-h" => {
                print_usage();
                return;
            }
            _ => i += 1,
        }
    }
    if selected.is_empty() {
        selected.push("all".to_string());
    }

    let run_dir1 = dir1.join("tempodb_bench_run");
    let run_dir2 = dir2.as_ref().map(|d| d.join("tempodb_bench_run"));
    std::fs::create_dir_all(&run_dir1)
        .unwrap_or_else(|e| panic!("failed to create --dir1 ({}): {e}", run_dir1.display()));
    if let Some(d2) = run_dir2.as_ref() {
        std::fs::create_dir_all(d2)
            .unwrap_or_else(|e| panic!("failed to create --dir2 ({}): {e}", d2.display()));
    }

    let mut nvme_dirs = vec![run_dir1.clone()];
    if let Some(d2) = run_dir2.as_ref() {
        nvme_dirs.push(d2.clone());
    }

    println!("==========================================================================");
    println!(" tempodb Hardware-Roofline & v2 public-mix TIP Ladder Benchmark Suite");
    println!("==========================================================================");

    let t_suite = Instant::now();
    for bench_name in &selected {
        match bench_name.as_str() {
            "all" => {
                bench_keccak();
                bench_hot_table();
                bench_r3_parallel();
                let raw1 = bench_nvme_cold(&run_dir1, run_dir2.as_deref(), true);
                bench_mirrored_wal(&run_dir1, Some(raw1.odsync_4k_p50_us));
                bench_e2e_tempodb(&run_dir1);
                v2_roofline::bench_blake3();
                v2_roofline::bench_subpage_nvme(&nvme_dirs);
                v2_roofline::bench_l1_write_amp(&run_dir1);
                public_mix::bench_vault_lane();
                public_mix::bench_public_mix_tip_ladder(&run_dir1);
                public_mix::bench_public_mix_cold(&nvme_dirs);
            }
            "keccak" => bench_keccak(),
            "hot" => bench_hot_table(),
            "r3" => bench_r3_parallel(),
            "wal" => bench_mirrored_wal(&run_dir1, None),
            "nvme-cold" => {
                let _ = bench_nvme_cold(&run_dir1, run_dir2.as_deref(), false);
            }
            "absent" => bench_absent_only(&run_dir1),
            "e2e" => bench_e2e_tempodb(&run_dir1),
            "blake3" => v2_roofline::bench_blake3(),
            "subpage" => v2_roofline::bench_subpage_nvme(&nvme_dirs),
            "l1-wa" => v2_roofline::bench_l1_write_amp(&run_dir1),
            "vault-lane" => public_mix::bench_vault_lane(),
            "public-mix" => public_mix::bench_public_mix_tip_ladder(&run_dir1),
            "public-mix-cold" => public_mix::bench_public_mix_cold(&nvme_dirs),
            other => {
                eprintln!("Unknown --bench target: {other}");
                print_usage();
                let _ = std::fs::remove_dir_all(&run_dir1);
                if let Some(d2) = run_dir2.as_ref() {
                    let _ = std::fs::remove_dir_all(d2);
                }
                std::process::exit(1);
            }
        }
    }

    println!(
        "
==========================================================================
 Done in {:.2}s (all temp files removed).
==========================================================================",
        t_suite.elapsed().as_secs_f64()
    );

    let _ = std::fs::remove_dir_all(&run_dir1);
    if let Some(d2) = run_dir2.as_ref() {
        let _ = std::fs::remove_dir_all(d2);
    }
}
