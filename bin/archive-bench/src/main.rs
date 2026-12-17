//! Linux x86-64, no registry crates. Timings exclude generation, /proc sampling
//! and oracle checks. Direct I/O bypasses the page cache, not a device cache.
use archive_bench::{BenchIo, QD, RING_QD, TxReader, add_reads, probe, sector_pool};
use archive_engine::{
    AccountChangeEntry, Address, B256, BlockData, EngineConfig, HybridArchiveEngine,
    StorageChangeEntry, TxRecord,
};
use archive_io::{Completion, IoOp, IoStats, PreadIo, ReadReq, UringIo};
use archive_primitives::Prng;
use std::{
    env, fs,
    io::Write,
    os::unix::fs::MetadataExt,
    path::PathBuf,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Config {
    dir: PathBuf,
    blocks: u64,
    txs: u64,
    batch: u64,
    reads: usize,
    raw_mib: u64,
    rings: usize,
    engine: EngineConfig,
}

impl Config {
    fn parse() -> Result<Self> {
        let mut cfg = Self {
            dir: format!("archive-run-{}", std::process::id()).into(),
            blocks: 500,
            txs: 100,
            batch: 1,
            reads: 8192,
            raw_mib: 64,
            rings: 0,
            engine: EngineConfig::default(),
        };
        let mut args = env::args().skip(1);
        while let Some(key) = args.next() {
            if matches!(key.as_str(), "--help" | "-h") {
                println!(
                    "archive-bench [--dir NEW_DIRECTORY] [--blocks 500] [--txs-per-block 100]
  [--commit-batch 1] [--reads 8192] [--raw-mib 64] [--rings 0]
  [--tx-epoch-cap 1048576] [--blocks-per-epoch 500000]
--rings 0 sweeps 1, 4, 8, 16 capped at available CPUs; 1..16 selects a single pool.
Reads round up to whole waves of 128 and of every selected pool. The archive is retained; the raw file is removed."
                );
                std::process::exit(0);
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {key}"))?;
            match key.as_str() {
                "--dir" => cfg.dir = value.into(),
                "--blocks" | "--num-blocks" => cfg.blocks = value.parse()?,
                "--txs-per-block" => cfg.txs = value.parse()?,
                "--commit-batch" => cfg.batch = value.parse()?,
                "--reads" => cfg.reads = value.parse()?,
                "--raw-mib" => cfg.raw_mib = value.parse()?,
                "--rings" => cfg.rings = value.parse()?,
                "--tx-epoch-cap" => cfg.engine.tx_epoch_capacity = value.parse()?,
                "--blocks-per-epoch" => cfg.engine.static_cfg.blocks_per_epoch = value.parse()?,
                _ => return Err(format!("unknown flag {key}").into()),
            }
        }
        if cfg.rings > 16 {
            return Err("--rings must be 0..=16".into());
        }
        if [
            cfg.blocks,
            cfg.txs,
            cfg.batch,
            cfg.raw_mib,
            cfg.engine.static_cfg.blocks_per_epoch,
        ]
        .contains(&0)
            || cfg.engine.tx_epoch_capacity == 0
            || cfg.reads == 0
        {
            return Err("all sizes must be positive".into());
        }
        // Choose one common sample count, even for a non-power-of-two
        // CPU cap or explicit ring count. Never advertise a partial QD64 wave.
        let mut wave = QD;
        for rings in cfg.ring_counts() {
            let depth = rings * RING_QD;
            let step = wave;
            while !wave.is_multiple_of(depth) {
                wave += step;
            }
        }
        cfg.reads = cfg
            .reads
            .checked_next_multiple_of(wave)
            .ok_or("read count overflow")?;
        cfg.raw_mib
            .checked_mul(1 << 20)
            .ok_or("raw size overflow")?;
        cfg.blocks
            .checked_mul(cfg.txs)
            .and_then(|n| n.checked_mul(2048))
            .ok_or("dataset size overflow")?;
        Ok(cfg)
    }

    fn ring_counts(&self) -> Vec<usize> {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        ring_counts(self.rings, cpus)
    }
}

fn ring_counts(requested: usize, cpus: usize) -> Vec<usize> {
    if requested != 0 {
        return vec![requested];
    }
    let mut counts = [1, 4, 8, 16].map(|n| n.min(cpus)).to_vec();
    counts.dedup();
    counts
}

fn counter(path: &str, key: &str) -> Result<u64> {
    let data = fs::read_to_string(path)?;
    Ok(data
        .lines()
        .find_map(|line| line.strip_prefix(key))
        .and_then(|s| s.split_whitespace().next())
        .ok_or_else(|| format!("missing {key} in {path}"))?
        .parse()?)
}

fn os_bytes(field: &str) -> Result<u64> {
    counter("/proc/self/io", field)
}

fn report_reads(
    name: &str,
    qd: usize,
    count: usize,
    mut timings: Vec<Duration>,
    s: IoStats,
    os: u64,
) -> Result<f64> {
    if os == 0 || s.reads == 0 || s.read_bytes == 0 {
        return Err(format!("{name}: cannot verify disk reads: OS bytes {os}, {s:?}").into());
    }
    let seconds = timings.iter().sum::<Duration>().as_secs_f64();
    timings.sort_unstable();
    let pct = |p: usize| timings[(p * timings.len()).div_ceil(100) - 1].as_secs_f64() * 1_000_000.;
    let rate = count as f64 / seconds;
    println!(
        "{name} qd={qd} verified={count} ops_per_s={:.2} io_ops_per_s={:.2} batch_us_p50={:.3} batch_us_p95={:.3} batch_us_p99={:.3} io_reads={} io_read_bytes={} io_batches={} os_read_bytes={os}",
        rate,
        s.reads as f64 / seconds,
        pct(50),
        pct(95),
        pct(99),
        s.reads,
        s.read_bytes,
        s.batches
    );
    Ok(rate)
}

fn raw(cfg: &Config, io: &mut impl BenchIo) -> Result<Vec<ReadReq>> {
    // Real allocated data, never sparse/preallocated zeroes. Stamp each sector
    // with its ordinal so a short or misdirected completion cannot count.
    let path = cfg.dir.join("raw.bin");
    let mut file = fs::File::create_new(&path)?;
    let mut rng = Prng::from_seed(42);
    let mut data = vec![0; 1 << 20];
    for mib in 0..cfg.raw_mib {
        rng.fill_bytes(&mut data);
        for (i, chunk) in data.as_chunks_mut::<512>().0.iter_mut().enumerate() {
            chunk[..8].copy_from_slice(&(mib * 2048 + i as u64).to_le_bytes());
        }
        file.write_all(&data)?;
    }
    file.sync_all()?;
    drop(file);
    let slot = io.open_file("raw.bin", 0)?;
    let sectors: Vec<_> = (0..cfg.reads)
        .map(|_| rng.next_range(cfg.raw_mib * 2048))
        .collect();
    for qd in [1, QD] {
        let mut done = vec![Completion::default(); qd];
        let mut ops = vec![IoOp::read_sector(0, slot, 0, 0); qd];
        let mut timings = Vec::with_capacity(cfg.reads / qd);
        io.reset_stats();
        let before = os_bytes("read_bytes:")?;
        for wave in sectors.chunks_exact(qd) {
            for (i, &sector) in wave.iter().enumerate() {
                ops[i] = IoOp::read_sector(i as u64, slot, sector * 512, i as u16);
            }
            let start = Instant::now();
            let n = io.submit_and_wait(&ops, &mut done)?;
            timings.push(start.elapsed());
            if n != qd {
                return Err("missing raw completion".into());
            }
            let mut seen = [false; QD];
            for c in &done {
                let i = usize::try_from(c.id)?;
                if i >= n
                    || seen[i]
                    || c.res != 512
                    || io.buf(i as u16)[..8] != wave[i].to_le_bytes()
                {
                    return Err(format!("invalid raw completion {c:?}").into());
                }
                seen[i] = true;
            }
        }
        report_reads(
            "raw_uring_512B",
            qd,
            cfg.reads,
            timings,
            io.stats(),
            os_bytes("read_bytes:")? - before,
        )?;
    }
    io.close_file(slot)?;
    Ok(sectors
        .iter()
        .map(|&sector| ReadReq {
            file_idx: 0,
            offset: sector * 512,
            len: 512,
        })
        .collect())
}

fn pool_bench<I: BenchIo>(
    cfg: &Config,
    db: &mut HybridArchiveEngine<I>,
    keys: &[B256],
    ids: &[u64],
) -> Result<()> {
    let requests = raw(cfg, db.io_mut())?;
    let index = db.tx_index();
    for rings in cfg.ring_counts() {
        // Benchmark both sides with the same workers, buffer registration,
        // total depth and sample count. Exclude registration and checks.
        let pool = sector_pool(&cfg.dir, rings)?;
        pool.register_read_files(&["raw.bin".into()])?;
        let qd = rings * RING_QD;
        let mut data = vec![0; qd * 512];
        let mut stats = IoStats::default();
        let mut timings = Vec::with_capacity(cfg.reads.div_ceil(qd));
        let before = os_bytes("read_bytes:")?;
        for wave in requests.chunks(qd) {
            let start = Instant::now();
            let delta = pool.read_sectors_parallel(wave, &mut data, 512)?;
            timings.push(start.elapsed());
            add_reads(&mut stats, delta);
            for (req, sector) in wave.iter().zip(data.as_chunks::<512>().0) {
                if sector[..8] != (req.offset / 512).to_le_bytes() {
                    return Err("invalid raw pool sector".into());
                }
            }
        }
        if stats.reads != cfg.reads as u64 || stats.read_bytes != stats.reads * 512 {
            return Err("raw pool I/O count mismatch".into());
        }
        let label = format!(
            "rings={rings} qd_per_ring={RING_QD} buffers_registered={}",
            pool.buffers_registered()
        );
        let raw_iops = report_reads(
            &format!("raw_pool_512B {label}"),
            qd,
            cfg.reads,
            timings,
            stats,
            os_bytes("read_bytes:")? - before,
        )?;

        let mut reader = TxReader::new(pool, index)?;
        let mut timings = Vec::with_capacity(cfg.reads.div_ceil(qd));
        let before = os_bytes("read_bytes:")?;
        for (wave, expected) in keys.chunks(qd).zip(ids.chunks(qd)) {
            let start = Instant::now();
            let answers = reader.lookup(index, wave)?;
            timings.push(start.elapsed());
            if !answers.into_iter().eq(expected.iter().copied().map(Some)) {
                return Err(format!("tx number mismatch with {rings} rings").into());
            }
        }
        let stats = reader.stats();
        if stats.reads < cfg.reads as u64 || stats.read_bytes != stats.reads * 512 {
            return Err("cold pool I/O count mismatch".into());
        }
        let rate = report_reads(
            &format!("cold_pool_tx_hash_to_number {label}"),
            qd,
            cfg.reads,
            timings,
            stats,
            os_bytes("read_bytes:")? - before,
        )?;
        println!(
            "pool_comparison rings={rings} raw_iops={raw_iops:.2} verified_tx_per_s={rate:.2} pct_of_raw_iops={:.4} sector_iops_pct_of_raw={:.4} reads_per_tx={:.6}",
            100. * rate / raw_iops,
            100. * rate * stats.reads as f64 / cfg.reads as f64 / raw_iops,
            stats.reads as f64 / cfg.reads as f64
        );
    }
    db.io_mut().remove_file("raw.bin")?;
    Ok(())
}

fn random<const N: usize>(rng: &mut Prng) -> [u8; N] {
    let mut out = [0; N];
    rng.fill_bytes(&mut out);
    out
}

fn hash(number: u64) -> B256 {
    B256(random(&mut Prng::from_seed(number ^ 0x566d_6265_6e63_6821)))
}

// Fixed synthetic rows: 256 B tx, 388 B sparse receipt, one account and
// one slot change each. The comparison harness has its own shared Zipf stream.
fn block(n: u64, txs: u64) -> BlockData {
    let mut rng = Prng::from_seed(n ^ 42);
    let mut b = BlockData {
        block_number: n,
        header_hash: B256(random(&mut rng)),
        header_bytes: random::<544>(&mut rng).to_vec(),
        ..Default::default()
    };
    for i in 0..txs {
        let sender = Address(random(&mut rng));
        let mut receipt_bytes = vec![0; 388];
        receipt_bytes[0] = 1;
        rng.fill_bytes(&mut receipt_bytes[257..]);
        b.txs.push(TxRecord {
            hash: hash(n * txs + i),
            sender,
            tx_bytes: random::<256>(&mut rng).to_vec(),
            receipt_bytes,
        });
        b.account_changes.push(AccountChangeEntry {
            address: sender,
            value: random::<24>(&mut rng).to_vec(),
        });
        b.storage_changes.push(StorageChangeEntry {
            address: sender,
            slot: B256(random(&mut rng)),
            value: random::<32>(&mut rng).to_vec(),
        });
    }
    b
}

fn archive<I: BenchIo>(cfg: &Config) -> Result<()> {
    let open = || HybridArchiveEngine::open(I::at(&cfg.dir, true)?, cfg.engine);
    let before = os_bytes("write_bytes:")?;
    let mut db = open()?;
    let mut commits = Duration::ZERO;
    let mut logical = 0_u64;
    for first in (0..cfg.blocks).step_by(cfg.batch.try_into()?) {
        let end = first.saturating_add(cfg.batch).min(cfg.blocks);
        let blocks: Vec<_> = (first..end).map(|n| block(n, cfg.txs)).collect();
        for b in &blocks {
            // Uncompressed rows, header hash, hash->number and two key->block postings.
            logical += (b.header_bytes.len() + 32) as u64;
            for t in &b.txs {
                logical += (t.tx_bytes.len() + t.receipt_bytes.len() + 20 + 40) as u64;
            }
            logical += b
                .account_changes
                .iter()
                .map(|a| (20 + a.value.len() + 28) as u64)
                .sum::<u64>();
            logical += b
                .storage_changes
                .iter()
                .map(|s| (52 + s.value.len() + 60) as u64)
                .sum::<u64>();
        }
        let start = Instant::now();
        db.commit_blocks(&blocks)?;
        commits += start.elapsed();
    }
    let written = os_bytes("write_bytes:")? - before;
    let start = Instant::now();
    db.flush_all_indices()?;
    let checkpoint = start.elapsed();
    let total = os_bytes("write_bytes:")? - before;
    let stats = db.stats_summary();
    if stats.l0_entries != 0 {
        return Err("indices still mutable".into());
    }
    let txs = cfg.blocks * cfg.txs;
    println!(
        "ingest commits={} commit_seconds={:.6} blocks_per_s={:.2} tx_per_s={:.2} logical_bytes={logical} os_write_bytes={written} os_wa={:.4}",
        cfg.blocks.div_ceil(cfg.batch),
        commits.as_secs_f64(),
        cfg.blocks as f64 / commits.as_secs_f64(),
        txs as f64 / commits.as_secs_f64(),
        written as f64 / logical as f64
    );
    println!(
        "through_checkpoint checkpoint_ms={:.3} os_write_bytes={total} os_wa={:.4} io_write_bytes={} io_wa={:.4} io_syncs={} l0_entries={}",
        checkpoint.as_secs_f64() * 1000.,
        total as f64 / logical as f64,
        stats.io_stats.write_bytes,
        stats.io_stats.write_bytes as f64 / logical as f64,
        stats.io_stats.syncs,
        stats.l0_entries
    );
    let (mut disk, mut allocated) = (0, 0);
    for entry in fs::read_dir(&cfg.dir)? {
        let md = entry?.metadata()?;
        if md.is_file() {
            disk += md.len();
            allocated += md.blocks() * 512;
        }
    }
    println!(
        "footprint file_bytes={disk} allocated_bytes={allocated} active_bytes={} index_bytes={} static_bytes={} locator_ram_bytes={} rss_bytes={} peak_rss_bytes={}",
        stats.disk_bytes,
        stats.index_disk_bytes,
        stats.static_disk_bytes,
        stats.locator_ram_bytes,
        counter("/proc/self/status", "VmRSS:")? * 1024,
        counter("/proc/self/status", "VmHWM:")? * 1024
    );
    let index = db.tx_index();
    println!(
        "tx_index epochs={} disk_bytes={} disk_bytes_per_tx={:.4} locator_ram_bytes={} locator_ram_bytes_per_tx={:.4}",
        index.epoch_files().len(),
        index.disk_bytes(),
        index.disk_bytes() as f64 / txs as f64,
        index.locator_ram_bytes(),
        index.locator_ram_bytes() as f64 / txs as f64
    );
    drop(db);
    let start = Instant::now();
    let mut db = open()?;
    let elapsed = start.elapsed();
    if !db.manifest().has_blocks
        || db.manifest().static_tip_block != cfg.blocks - 1
        || db.stats_summary().l0_entries != 0
    {
        return Err("invalid checkpoint after reopen".into());
    }
    println!(
        "clean_reopen_ms={:.3} under_5ms={} io_read_bytes={}",
        elapsed.as_secs_f64() * 1000.,
        elapsed < Duration::from_millis(5),
        db.io().stats().read_bytes
    );
    let mut rng = Prng::from_seed(0xc01d);
    let ids: Vec<_> = (0..cfg.reads).map(|_| rng.next_range(txs)).collect();
    let keys: Vec<_> = ids.iter().copied().map(hash).collect();
    for qd in [1, QD] {
        let mut timings = Vec::with_capacity(cfg.reads / qd);
        db.io_mut().reset_stats();
        let before = os_bytes("read_bytes:")?;
        for (wave, expected) in keys.chunks_exact(qd).zip(ids.chunks_exact(qd)) {
            let start = Instant::now();
            let answers = db.get_tx_numbers_by_hash_batch(wave)?;
            timings.push(start.elapsed());
            if !answers.into_iter().eq(expected.iter().copied().map(Some)) {
                return Err("tx number mismatch".into());
            }
        }
        report_reads(
            "cold_tx_hash_to_number",
            qd,
            cfg.reads,
            timings,
            db.io().stats(),
            os_bytes("read_bytes:")? - before,
        )?;
    }
    if I::URING {
        pool_bench(cfg, &mut db, &keys, &ids)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cfg = Config::parse()?;
    fs::create_dir_all(cfg.dir.parent().ok_or("need a fresh data path")?)?;
    fs::create_dir(&cfg.dir)?;
    let mode = probe(&cfg.dir)?;
    println!(
        "dir={} io_uring={} o_direct={} blocks={} txs_per_block={} commit_batch={} reads={} raw_mib={} tx_epoch_cap={} blocks_per_epoch={}",
        cfg.dir.display(),
        mode.uring,
        mode.direct,
        cfg.blocks,
        cfg.txs,
        cfg.batch,
        cfg.reads,
        cfg.raw_mib,
        cfg.engine.tx_epoch_capacity,
        cfg.engine.static_cfg.blocks_per_epoch
    );
    if !mode.direct {
        return Err(
            "512 B direct I/O unavailable; cannot measure a direct roofline or cold lookups".into(),
        );
    }
    if mode.uring {
        archive::<UringIo>(&cfg)
    } else if cfg.rings != 0 {
        Err("--rings requires io_uring and O_DIRECT".into())
    } else {
        eprintln!(
            "raw_uring_512B and pool sweep unavailable; archive uses synchronous PreadIo, not hardware QD128"
        );
        archive::<PreadIo>(&cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::ring_counts;

    #[test]
    fn sweep_caps_and_deduplicates_but_explicit_rings_are_exact() {
        assert_eq!(ring_counts(0, 1), [1]);
        assert_eq!(ring_counts(0, 3), [1, 3]);
        assert_eq!(ring_counts(0, 8), [1, 4, 8]);
        assert_eq!(ring_counts(0, 32), [1, 4, 8, 16]);
        assert_eq!(ring_counts(16, 4), [16]);
    }
}
