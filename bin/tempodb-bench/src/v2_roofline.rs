use std::path::{Path, PathBuf};
use std::time::Instant;

use tempodb_io::{Completion, FileId, IoEngine, IoOp, UringConfig, UringIo};
use tempodb_pages::{
    L1Record, L1SortedRun, PageBuilder, PageKind, PageReader, SubPageReader, build_subpage,
    decode_slot_value, encode_slot_value,
};
use tempodb_primitives::{
    Address, EXPIRY_IMMORTAL, H256, PAGE_SIZE, Prng, RlpBuf, SUBPAGE_SIZE, U256, blake3_hash_64,
    blake3_hash_64_x8, blake3_hash_64_x16, keccak256,
};
use tempodb_r3::{FlatBinaryBlake3Committer, LeafVal, NoopReveal, ParallelR3};

/// Benchmark BLAKE3-256 scalar vs AVX2 x8 vs AVX-512F x16 (64 B node hash) AND
/// 16-core FlatBinaryBlake3Committer leaves/s vs ParallelR3 EthMptKeccak leaves/s.
pub fn bench_blake3() {
    println!(
        "
=== v2.1 BLAKE3-256 SIMD (Scalar / AVX2 x8 / AVX-512F x16) & 16C Committer Speedup ==="
    );

    let mut pairs = [(H256::ZERO, H256::ZERO); 16];
    let mut blocks16 = [[0u8; 64]; 16];
    for i in 0..16usize {
        let l = keccak256(&((i as u64) * 2 + 1).to_le_bytes());
        let r = keccak256(&((i as u64) * 2 + 2).to_le_bytes());
        pairs[i] = (l, r);
        blocks16[i][..32].copy_from_slice(&l.0);
        blocks16[i][32..64].copy_from_slice(&r.0);
    }
    let blocks8_lo = [
        blocks16[0],
        blocks16[1],
        blocks16[2],
        blocks16[3],
        blocks16[4],
        blocks16[5],
        blocks16[6],
        blocks16[7],
    ];
    let blocks8_hi = [
        blocks16[8],
        blocks16[9],
        blocks16[10],
        blocks16[11],
        blocks16[12],
        blocks16[13],
        blocks16[14],
        blocks16[15],
    ];

    // Bit-exact verification across scalar, AVX2 x8, and AVX-512F x16.
    let ref_x16 = blake3_hash_64_x16(&blocks16);
    let ref_x8_lo = blake3_hash_64_x8(&blocks8_lo);
    let ref_x8_hi = blake3_hash_64_x8(&blocks8_hi);
    for i in 0..16usize {
        let scalar_h = blake3_hash_64(&pairs[i].0, &pairs[i].1);
        assert_eq!(scalar_h, ref_x16[i], "blake3 scalar vs x16 mismatch at {i}");
        if i < 8 {
            assert_eq!(
                scalar_h, ref_x8_lo[i],
                "blake3 scalar vs x8 mismatch at {i}"
            );
        } else {
            assert_eq!(
                scalar_h,
                ref_x8_hi[i - 8],
                "blake3 scalar vs x8 mismatch at {i}"
            );
        }
    }

    let iters = 100_000usize;
    let total_hashes = (iters * 16) as f64;
    let mut acc = 0u8;

    let t_scalar = Instant::now();
    for _ in 0..iters {
        for &(l, r) in &pairs {
            acc ^= blake3_hash_64(&l, &r).0[0];
        }
    }
    let ns_scalar = (t_scalar.elapsed().as_nanos() as f64) / total_hashes;

    let t_x8 = Instant::now();
    for _ in 0..iters {
        let lo = blake3_hash_64_x8(&blocks8_lo);
        let hi = blake3_hash_64_x8(&blocks8_hi);
        acc ^= lo[0].0[0] ^ hi[0].0[0];
    }
    let ns_x8 = (t_x8.elapsed().as_nanos() as f64) / total_hashes;

    let t_x16 = Instant::now();
    for _ in 0..iters {
        let out = blake3_hash_64_x16(&blocks16);
        acc ^= out[0].0[0];
    }
    let ns_x16 = (t_x16.elapsed().as_nanos() as f64) / total_hashes;
    core::hint::black_box(acc);

    println!(
        "  blake3_hash_64 (64B node): scalar={ns_scalar:5.2} ns/h | avx2_x8={ns_x8:5.2} ns/h ({:.2}x) | avx512_x16={ns_x16:5.2} ns/h ({:.2}x) [bit-exact]",
        ns_scalar / ns_x8.max(0.01),
        ns_scalar / ns_x16.max(0.01)
    );

    // 16-core FlatBinaryBlake3Committer vs ParallelR3 EthMptKeccak (64,000 leaves).
    let total_leaves = 64_000usize;
    let mut keys = Vec::with_capacity(total_leaves);
    let mut vals = Vec::with_capacity(total_leaves);
    for i in 0..total_leaves {
        keys.push(keccak256(&(i as u64).to_le_bytes()));
        let mut rlp = RlpBuf::<40>::new();
        rlp.encode_u256(&U256::from_u64((i as u64) * 17 + 3));
        vals.push(LeafVal::from_slice(rlp.as_slice()).unwrap_or(LeafVal::EMPTY));
    }

    let mut r3 = ParallelR3::new(16_384);
    let mut b3 = FlatBinaryBlake3Committer::new(12, 16_384);
    let mut noop = NoopReveal;
    for i in 0..total_leaves {
        let _ = r3.upsert(&keys[i], vals[i], 1, &mut noop);
        let _ = b3.upsert(&keys[i], vals[i]);
    }

    let t_r3 = Instant::now();
    let r3_root = r3.compute_root(16).unwrap_or(H256::ZERO);
    let dt_r3 = t_r3.elapsed().as_secs_f64().max(1e-9);
    let r3_lps = (total_leaves as f64) / dt_r3;

    let t_b3 = Instant::now();
    let b3_root = b3.compute_root(16).unwrap_or(H256::ZERO);
    let dt_b3 = t_b3.elapsed().as_secs_f64().max(1e-9);
    let b3_lps = (total_leaves as f64) / dt_b3;

    core::hint::black_box((r3_root, b3_root));
    println!(
        "  16C full 64k leaves: ParallelR3(Keccak)={r3_lps:10.0} leaves/s ({:.2} ms) | FlatBinaryBlake3={b3_lps:10.0} leaves/s ({:.2} ms) | speedup={:.2}x",
        dt_r3 * 1000.0,
        dt_b3 * 1000.0,
        b3_lps / r3_lps.max(1.0)
    );

    // Incremental 4,096-leaf block update comparison on 16 cores.
    let delta_leaves = 4_096usize;
    let mut delta_vals = Vec::with_capacity(delta_leaves);
    for i in 0..delta_leaves {
        let mut rlp = RlpBuf::<40>::new();
        rlp.encode_u256(&U256::from_u64((i as u64) * 31 + 99));
        delta_vals.push(LeafVal::from_slice(rlp.as_slice()).unwrap_or(LeafVal::EMPTY));
    }
    for (i, &dv) in delta_vals.iter().enumerate() {
        let idx = (i * 13) % total_leaves;
        let _ = r3.upsert(&keys[idx], dv, 2, &mut noop);
        let _ = b3.upsert(&keys[idx], dv);
    }

    let t_r3_inc = Instant::now();
    let r3_inc_root = r3.compute_root(16).unwrap_or(H256::ZERO);
    let dt_r3_inc = t_r3_inc.elapsed().as_secs_f64().max(1e-9);
    let r3_inc_lps = (delta_leaves as f64) / dt_r3_inc;

    let t_b3_inc = Instant::now();
    let b3_inc_root = b3.compute_root(16).unwrap_or(H256::ZERO);
    let dt_b3_inc = t_b3_inc.elapsed().as_secs_f64().max(1e-9);
    let b3_inc_lps = (delta_leaves as f64) / dt_b3_inc;

    let b3_stats = b3.total_stats();
    core::hint::black_box((r3_inc_root, b3_inc_root));
    println!(
        "  16C incr 4k leaves:  ParallelR3(Keccak)={r3_inc_lps:10.0} leaves/s ({:.2} ms) | FlatBinaryBlake3={b3_inc_lps:10.0} leaves/s ({:.2} ms) | speedup={:.2}x (x16={}, x8={})",
        dt_r3_inc * 1000.0,
        dt_b3_inc * 1000.0,
        b3_inc_lps / r3_inc_lps.max(1.0),
        b3_stats.simd_x16_batches,
        b3_stats.simd_x8_batches
    );
}

/// 16-core 2x NVMe (or 1x if single dir) 512 B sub-page cold reads (IoOp::read_subpage + SubPageReader CRC32C)
/// vs 4 KiB page cold reads (IOPS, PCIe read GB/s reduction, IO/key).
pub fn bench_subpage_nvme(dirs: &[PathBuf]) {
    println!(
        "
=== v2.2 16-Core {}x NVMe 512 B Sub-Page vs 4 KiB Page Cold Reads (QD64/core) ===",
        dirs.len()
    );

    let workers = 16usize;
    let qd = 64usize;
    let pages_per_worker = 2_048usize; // 8 MiB per worker = 128 MiB across 16 workers
    let subpages_per_page = PAGE_SIZE / SUBPAGE_SIZE; // 8
    let subpages_per_worker = pages_per_worker * subpages_per_page;
    let file_bytes = (pages_per_worker * PAGE_SIZE) as u64;
    let burst_pages = 128usize; // 512 KiB burst
    let reads_per_worker = 25_000usize;
    let owner = keccak256(Address::from_u64(7).as_bytes());

    let mut sub_paths = Vec::with_capacity(workers);
    let mut page_paths = Vec::with_capacity(workers);
    for w in 0..workers {
        let d = &dirs[w % dirs.len()];
        let _ = std::fs::create_dir_all(d);
        sub_paths.push(d.join(format!("v2_subpage_{w}.dat")));
        page_paths.push(d.join(format!("v2_page4k_{w}.dat")));
    }

    // Populate 512 B sub-page shard files & 4 KiB page shard files in parallel.
    let mut sample_keys_sub: Vec<Vec<(u64, H256)>> = vec![Vec::new(); workers];
    let mut sample_keys_4k: Vec<Vec<(u64, H256)>> = vec![Vec::new(); workers];

    std::thread::scope(|scope| {
        for (w, ((sp, pp), (sk_sub, sk_4k))) in sub_paths
            .iter()
            .zip(page_paths.iter())
            .zip(sample_keys_sub.iter_mut().zip(sample_keys_4k.iter_mut()))
            .enumerate()
        {
            scope.spawn(move || {
                // Build 512 B sub-page file (4 records per 512 B sub-page).
                let mut io_s = UringIo::new(UringConfig {
                    sq_entries: 64,
                    buf_count: 2,
                    buf_size: burst_pages * PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                })
                .unwrap_or_else(|e| panic!("subpage write UringIo init failed: {e}"));
                io_s.open_file(FileId::DATA, sp, file_bytes, false, false)
                    .unwrap_or_else(|e| panic!("open subpage file failed: {e}"));

                sk_sub.reserve(subpages_per_worker);
                let mut p = 0usize;
                while p < pages_per_worker {
                    let chunk = (pages_per_worker - p).min(burst_pages);
                    let buf = io_s.buf_mut(0);
                    for j in 0..chunk {
                        let page_idx = p + j;
                        for s in 0..subpages_per_page {
                            let sp_idx = page_idx * subpages_per_page + s;
                            let mut recs = [L1Record::new_put(
                                owner,
                                H256::ZERO,
                                [0u8; 32],
                                8,
                                EXPIRY_IMMORTAL,
                            ); 4];
                            for (k_i, rec) in recs.iter_mut().enumerate() {
                                let seed =
                                    ((w as u64) << 40) | ((sp_idx as u64) << 4) | (k_i as u64 + 1);
                                let key = keccak256(&seed.to_le_bytes());
                                let mut val = [0u8; 32];
                                val[..8].copy_from_slice(&seed.to_le_bytes());
                                *rec = L1Record::new_put(owner, key, val, 8, EXPIRY_IMMORTAL);
                            }
                            recs.sort_unstable_by_key(L1Record::sort_key);
                            let off_in_buf = j * PAGE_SIZE + s * SUBPAGE_SIZE;
                            let sub_slice = &mut buf[off_in_buf..off_in_buf + SUBPAGE_SIZE];
                            let sub_arr: &mut [u8; SUBPAGE_SIZE] = sub_slice
                                .try_into()
                                .unwrap_or_else(|_| panic!("subpage slice len"));
                            let packed = build_subpage(sub_arr, &recs)
                                .unwrap_or_else(|e| panic!("build_subpage failed: {e}"));
                            assert!(packed >= 1);
                            sk_sub.push(((sp_idx as u64) * (SUBPAGE_SIZE as u64), recs[0].key));
                        }
                    }
                    let write_off = (p * PAGE_SIZE) as u64;
                    let write_len = (chunk * PAGE_SIZE) as u32;
                    io_s.write_sync(FileId::DATA, write_off, write_len, 0)
                        .unwrap_or_else(|e| panic!("subpage write failed: {e}"));
                    p += chunk;
                }
                io_s.sync_file(FileId::DATA)
                    .unwrap_or_else(|e| panic!("subpage sync failed: {e}"));

                // Build 4 KiB page file (32 keys per 4 KiB page).
                let mut io_4k = UringIo::new(UringConfig {
                    sq_entries: 64,
                    buf_count: 2,
                    buf_size: burst_pages * PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                })
                .unwrap_or_else(|e| panic!("4k write UringIo init failed: {e}"));
                io_4k
                    .open_file(FileId::DATA, pp, file_bytes, false, false)
                    .unwrap_or_else(|e| panic!("open 4k file failed: {e}"));

                sk_4k.reserve(pages_per_worker);
                let mut p4 = 0usize;
                let mut page_keys = Vec::with_capacity(32);
                while p4 < pages_per_worker {
                    let chunk = (pages_per_worker - p4).min(burst_pages);
                    let buf = io_4k.buf_mut(0);
                    for j in 0..chunk {
                        let page_idx = p4 + j;
                        page_keys.clear();
                        for k_i in 0..32usize {
                            let seed =
                                ((w as u64) << 40) | ((page_idx as u64) << 6) | (k_i as u64 + 1);
                            page_keys.push(keccak256(&seed.to_le_bytes()));
                        }
                        page_keys.sort_unstable();
                        let page_slice = &mut buf[j * PAGE_SIZE..(j + 1) * PAGE_SIZE];
                        let page_arr: &mut [u8; PAGE_SIZE] = page_slice
                            .try_into()
                            .unwrap_or_else(|_| panic!("4k page slice len"));
                        let mut pb = PageBuilder::new(page_arr, PageKind::Fs, 0, 1, owner);
                        for (idx_k, &k) in page_keys.iter().enumerate() {
                            let mut vbuf = [0u8; 32];
                            let enc =
                                encode_slot_value(&U256::from_u64(idx_k as u64 + 1), &mut vbuf);
                            let _ = pb.push(k, enc);
                        }
                        let _ = pb.finish();
                        sk_4k.push(((page_idx as u64) * (PAGE_SIZE as u64), page_keys[0]));
                    }
                    let write_off = (p4 * PAGE_SIZE) as u64;
                    let write_len = (chunk * PAGE_SIZE) as u32;
                    io_4k
                        .write_sync(FileId::DATA, write_off, write_len, 0)
                        .unwrap_or_else(|e| panic!("4k write failed: {e}"));
                    p4 += chunk;
                }
                io_4k
                    .sync_file(FileId::DATA)
                    .unwrap_or_else(|e| panic!("4k sync failed: {e}"));
            });
        }
    });

    // Benchmark 1: 16-core 512 B sub-page cold reads (IoOp::read_subpage + SubPageReader CRC32C).
    let t_sub = Instant::now();
    std::thread::scope(|scope| {
        for (w, (path, sk)) in sub_paths.iter().zip(sample_keys_sub.iter()).enumerate() {
            scope.spawn(move || {
                let mut io = UringIo::new(UringConfig {
                    sq_entries: (qd * 2).next_power_of_two().max(64) as u32,
                    buf_count: qd,
                    buf_size: PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                })
                .unwrap_or_else(|e| panic!("subpage read UringIo failed: {e}"));
                io.open_file(FileId::DATA, path, file_bytes, false, false)
                    .unwrap_or_else(|e| panic!("open subpage read failed: {e}"));

                let mut rng = Prng::from_seed(0x5B00 + w as u64);
                let mut ops = Vec::with_capacity(qd);
                let mut expected_keys = Vec::with_capacity(qd);
                let mut cqes = vec![Completion { id: 0, res: 0 }; qd];
                let mut done = 0usize;
                let mut hits = 0u64;

                while done < reads_per_worker {
                    let batch = (reads_per_worker - done).min(qd);
                    ops.clear();
                    expected_keys.clear();
                    for j in 0..batch {
                        let idx = rng.range_usize(sk.len());
                        let (off, key) = sk[idx];
                        ops.push(IoOp::read_subpage(
                            (j + 1) as u64,
                            FileId::DATA,
                            off,
                            j as u16,
                        ));
                        expected_keys.push(key);
                    }
                    let n = io
                        .submit_and_wait(&ops, &mut cqes[..batch])
                        .unwrap_or_else(|e| panic!("subpage submit failed: {e}"));
                    assert_eq!(n, batch);
                    for (j, key) in expected_keys.iter().enumerate() {
                        let buf = io.buf(j as u16);
                        let sub_arr: &[u8; SUBPAGE_SIZE] = buf[..SUBPAGE_SIZE]
                            .try_into()
                            .unwrap_or_else(|_| panic!("subpage buf slice"));
                        let reader = SubPageReader::open(sub_arr, true)
                            .unwrap_or_else(|e| panic!("SubPageReader CRC failed: {e}"));
                        if reader
                            .get(&owner, key)
                            .unwrap_or_else(|e| panic!("SubPageReader get failed: {e}"))
                            .is_some()
                        {
                            hits += 1;
                        }
                    }
                    done += batch;
                }
                assert_eq!(hits, reads_per_worker as u64);
            });
        }
    });
    let dt_sub = t_sub.elapsed().as_secs_f64().max(1e-9);
    let total_reads = (workers * reads_per_worker) as f64;
    let sub_iops = total_reads / dt_sub;
    let sub_gb_s = (total_reads * (SUBPAGE_SIZE as f64)) / (dt_sub * 1e9);

    // Benchmark 2: 16-core 4 KiB page cold reads (IoOp::read + PageReader CRC32C).
    let t_4k = Instant::now();
    std::thread::scope(|scope| {
        for (w, (path, sk)) in page_paths.iter().zip(sample_keys_4k.iter()).enumerate() {
            scope.spawn(move || {
                let mut io = UringIo::new(UringConfig {
                    sq_entries: (qd * 2).next_power_of_two().max(64) as u32,
                    buf_count: qd,
                    buf_size: PAGE_SIZE,
                    o_direct: true,
                    register_buffers: true,
                    register_files: true,
                })
                .unwrap_or_else(|e| panic!("4k read UringIo failed: {e}"));
                io.open_file(FileId::DATA, path, file_bytes, false, false)
                    .unwrap_or_else(|e| panic!("open 4k read failed: {e}"));

                let mut rng = Prng::from_seed(0x4C00 + w as u64);
                let mut ops = Vec::with_capacity(qd);
                let mut expected_keys = Vec::with_capacity(qd);
                let mut cqes = vec![Completion { id: 0, res: 0 }; qd];
                let mut done = 0usize;
                let mut hits = 0u64;

                while done < reads_per_worker {
                    let batch = (reads_per_worker - done).min(qd);
                    ops.clear();
                    expected_keys.clear();
                    for j in 0..batch {
                        let idx = rng.range_usize(sk.len());
                        let (off, key) = sk[idx];
                        ops.push(IoOp::read(
                            (j + 1) as u64,
                            FileId::DATA,
                            off,
                            PAGE_SIZE as u32,
                            j as u16,
                        ));
                        expected_keys.push(key);
                    }
                    let n = io
                        .submit_and_wait(&ops, &mut cqes[..batch])
                        .unwrap_or_else(|e| panic!("4k submit failed: {e}"));
                    assert_eq!(n, batch);
                    for (j, key) in expected_keys.iter().enumerate() {
                        let buf = io.buf(j as u16);
                        let page_arr: &[u8; PAGE_SIZE] = buf[..PAGE_SIZE]
                            .try_into()
                            .unwrap_or_else(|_| panic!("4k buf slice"));
                        let reader = PageReader::open(page_arr, true)
                            .unwrap_or_else(|e| panic!("PageReader CRC failed: {e}"));
                        if let Some(v) = reader
                            .get(key)
                            .unwrap_or_else(|e| panic!("PageReader get failed: {e}"))
                            && decode_slot_value(v).is_ok()
                        {
                            hits += 1;
                        }
                    }
                    done += batch;
                }
                assert_eq!(hits, reads_per_worker as u64);
            });
        }
    });
    let dt_4k = t_4k.elapsed().as_secs_f64().max(1e-9);
    let p4k_iops = total_reads / dt_4k;
    let p4k_gb_s = (total_reads * (PAGE_SIZE as f64)) / (dt_4k * 1e9);

    for p in sub_paths.iter().chain(page_paths.iter()) {
        let _ = std::fs::remove_file(p);
    }

    println!(
        "  512 B sub-page cold (CRC32C+get): {:9.0} IOPS | PCIe read={sub_gb_s:5.2} GB/s | IO/key=1.000",
        sub_iops
    );
    println!(
        "  4 KiB page cold     (CRC32C+get): {:9.0} IOPS | PCIe read={p4k_gb_s:5.2} GB/s | IO/key=1.000",
        p4k_iops
    );
    println!(
        "  PCIe read bandwidth reduction:    {:.2}x lower GB/s ({:.2}x IOPS ratio, 8.00x smaller transfer/read)",
        p4k_gb_s / sub_gb_s.max(0.001),
        sub_iops / p4k_iops.max(1.0)
    );
}

/// Real 3-tier L0->L1 sequential 4 KiB block flush on NVMe under 222k/s-shape uniform cold bloat writes.
/// Verifies exact serialized write-amp <= 250 B/update vs naive 4 KiB CoW AND TIP-5 expiry sweep throughput.
pub fn bench_l1_write_amp(dir: &Path) {
    println!(
        "
=== v2.3 Real NVMe L0->L1 Sequential Flush Write-Amp & TIP-5 Expiry Sweep ==="
    );
    let _ = std::fs::create_dir_all(dir);
    let l1_path = dir.join("v2_l1_run_flush.dat");

    let num_updates = 64_000usize;
    let current_epoch = 1_000u32;
    let mut records_no_exp = Vec::with_capacity(num_updates);
    let mut records_with_exp = Vec::with_capacity(num_updates);

    for i in 0..num_updates {
        // Uniform cold bloat distribution across distinct owners & keys (worst-case for 4 KiB CoW!).
        let owner = keccak256(&((i as u64) * 0x9E37_79B9 + 1).to_le_bytes());
        let key = keccak256(&((i as u64) * 0xBF58_476D + 7).to_le_bytes());
        let mut val = [0u8; 32];
        val[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
        // 25% of records expired at current_epoch (TIP-5 expiry sweep test).
        let expiry = if i % 4 == 0 {
            current_epoch - (i as u32 % 10)
        } else {
            EXPIRY_IMMORTAL
        };
        records_no_exp.push(L1Record::new_put(owner, key, val, 32, EXPIRY_IMMORTAL));
        records_with_exp.push(L1Record::new_put(owner, key, val, 32, expiry));
    }

    let mut run = L1SortedRun::with_capacity(num_updates + 64);

    // 1. L0 -> L1 sort + encode + real NVMe O_DIRECT sequential 4 KiB block flush (no expiry).
    let t0 = Instant::now();
    let stats = run
        .build_from_unsorted(&mut records_no_exp, current_epoch, false)
        .unwrap_or_else(|e| panic!("L1 build failed: {e}"));
    let encoded_len = run.encoded_len();

    let file_bytes = (encoded_len as u64)
        .next_multiple_of(PAGE_SIZE as u64)
        .max(8 * 1024 * 1024);
    let mut io = UringIo::new(UringConfig {
        sq_entries: 32,
        buf_count: 2,
        buf_size: encoded_len.next_multiple_of(PAGE_SIZE),
        o_direct: true,
        register_buffers: true,
        register_files: true,
    })
    .unwrap_or_else(|e| panic!("L1 UringIo init failed: {e}"));
    io.open_file(FileId::DATA, &l1_path, file_bytes, false, false)
        .unwrap_or_else(|e| panic!("L1 file open failed: {e}"));

    let t_encode_write = Instant::now();
    let wrote = run
        .encode_blocks(io.buf_mut(0))
        .unwrap_or_else(|e| panic!("L1 encode_blocks failed: {e}"));
    io.write_sync(FileId::DATA, 0, wrote as u32, 0)
        .unwrap_or_else(|e| panic!("L1 write_sync failed: {e}"));
    io.sync_file(FileId::DATA)
        .unwrap_or_else(|e| panic!("L1 sync failed: {e}"));
    let dt_write = t_encode_write.elapsed().as_secs_f64().max(1e-9);
    let dt_total = t0.elapsed().as_secs_f64().max(1e-9);

    let write_amp = (wrote as f64) / (num_updates as f64);
    assert!(
        write_amp <= 250.0,
        "L1 write-amp {write_amp:.2} B/upd exceeded 250 B/upd target!"
    );
    let cow_wa = PAGE_SIZE as f64;
    let nvme_gb_s = (wrote as f64) / (dt_write * 1e9);

    // 2. TIP-5 expiry sweep throughput (drops 25% expired records during L0 -> L1 compaction).
    let t_exp = Instant::now();
    let exp_stats = run
        .build_from_unsorted(&mut records_with_exp, current_epoch, true)
        .unwrap_or_else(|e| panic!("L1 expiry build failed: {e}"));
    let dt_exp = t_exp.elapsed().as_secs_f64().max(1e-9);
    let exp_recs_per_sec = (num_updates as f64) / dt_exp;

    let _ = std::fs::remove_file(&l1_path);

    println!(
        "  64k uniform cold updates -> {} bytes ({} x 4KiB blocks) | write_amp={write_amp:6.2} B/upd (<= 250 B/upd PASS, {:.1}x lower than 4KiB CoW)",
        wrote,
        wrote / PAGE_SIZE,
        cow_wa / write_amp.max(0.01)
    );
    println!(
        "  L0->L1 sort+encode+NVMe flush: {:8.0} upd/s ({:.2} ms total, NVMe flush={nvme_gb_s:4.2} GB/s)",
        (num_updates as f64) / dt_total,
        dt_total * 1000.0
    );
    println!(
        "  TIP-5 expiry sweep (25% exp):  {:8.0} recs/s | dropped={}/{} | post-expiry write_amp={:.2} B/upd (stats.wamp={:.2})",
        exp_recs_per_sec,
        exp_stats.expired_dropped,
        exp_stats.input_records,
        exp_stats.write_amp_bytes_per_update,
        stats.write_amp_bytes_per_update
    );
}
