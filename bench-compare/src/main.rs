#[cfg(feature = "evmdb-archive")]
mod archive;
mod backend;
mod nippy;
mod os;
mod report;
mod rocks;
mod workload;

use backend::{Answer, BenchBackend, Query};
use os::{Files, Io};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{self, BufRead, Write},
    os::unix::process::ExitStatusExt,
    path::PathBuf,
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use workload::Generator;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const QD: usize = 128;
const TRANSCRIPT: &str = "_BENCH_COMPARE_TRANSCRIPT";
const CHILD: &str = "_BENCH_COMPARE_WRITER_DIR";
const HELP: &str = "bench-compare [--backend reth|evmdb-archive|both] [--dir NEW_DIRECTORY]
  --num-blocks 200      --txs-per-block 50      --slots-per-tx 3
  --hot-accounts 64     --cold-accounts 100000  --seed 42
  --reads 128           QD1 samples per operation; QD128 rounds up to full batches
  --commit-batch 1      blocks per durable commit (also syncs the final partial batch)
  --rings 1             archive hash batch rings (1..16; >1 requires io_uring + O_DIRECT)
  --tx-epoch-cap 1048576 --blocks-per-epoch 500000  (archive only)
  --format both         both | json | markdown

Linux only. Pick a fresh directory on the target NVMe. Data is retained.
Build with --features evmdb-archive for both arms (default when enabled).";

struct Config {
    dir: PathBuf,
    backend: String,
    num_blocks: u64,
    txs_per_block: usize,
    hot_accounts: u64,
    cold_accounts: u64,
    slots_per_tx: u64,
    seed: u64,
    reads: usize,
    commit_batch: u64,
    tx_epoch_cap: usize,
    rings: usize,
    blocks_per_epoch: u64,
    format: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            dir: format!("bench-data/run-{}", std::process::id()).into(),
            backend: if cfg!(feature = "evmdb-archive") {
                "both"
            } else {
                "reth"
            }
            .into(),
            num_blocks: 200,
            txs_per_block: 50,
            hot_accounts: 64,
            cold_accounts: 100_000,
            slots_per_tx: 3,
            seed: 42,
            reads: 128,
            commit_batch: 1,
            tx_epoch_cap: 1 << 20,
            rings: 1,
            blocks_per_epoch: 500_000,
            format: "both".into(),
        }
    }
}

impl Config {
    fn parse() -> Result<Self> {
        let mut c = Self::default();
        let mut args = env::args().skip(1);
        while let Some(key) = args.next() {
            if key == "--help" || key == "-h" {
                println!("{HELP}");
                std::process::exit(0);
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {key}"))?;
            match key.as_str() {
                "--backend" => c.backend = value,
                "--dir" => c.dir = value.into(),
                "--num-blocks" | "--blocks" => c.num_blocks = value.parse()?,
                "--txs-per-block" => c.txs_per_block = value.parse()?,
                "--hot-accounts" => c.hot_accounts = value.parse()?,
                "--cold-accounts" => c.cold_accounts = value.parse()?,
                "--slots-per-tx" => c.slots_per_tx = value.parse()?,
                "--seed" => c.seed = value.parse()?,
                "--commit-batch" => c.commit_batch = value.parse()?,
                "--rings" => c.rings = value.parse()?,
                "--tx-epoch-cap" => c.tx_epoch_cap = value.parse()?,
                "--blocks-per-epoch" => c.blocks_per_epoch = value.parse()?,
                "--reads" => c.reads = value.parse()?,
                "--format" if matches!(value.as_str(), "both" | "json" | "markdown") => {
                    c.format = value
                }
                _ => return Err(format!("invalid argument {key} {value}\n{HELP}").into()),
            }
        }
        if !(1..=16).contains(&c.rings) {
            return Err("--rings must be 1..=16".into());
        }
        if c.num_blocks == 0
            || c.txs_per_block == 0
            || c.hot_accounts == 0
            || c.slots_per_tx == 0
            || c.reads == 0
            || c.commit_batch == 0
            || c.tx_epoch_cap == 0
            || c.blocks_per_epoch == 0
        {
            return Err("workload sizes, epoch sizes and commit batch must be positive".into());
        }
        c.num_blocks
            .checked_mul(c.txs_per_block as u64)
            .ok_or("tx count overflow")?;
        c.num_blocks
            .checked_mul(16)
            .ok_or("changeset size overflow")?;
        c.hot_accounts
            .checked_add(c.cold_accounts)
            .ok_or("account count overflow")?;
        c.reads
            .checked_next_multiple_of(QD)
            .ok_or("sample count overflow")?;
        if let Some(dir) = env::var_os(CHILD) {
            c.dir = dir.into();
        }
        Ok(c)
    }
}

fn main() -> Result<()> {
    let cfg = Config::parse()?;
    match cfg.backend.as_str() {
        "reth" => run::<backend::Reth>(&cfg),
        #[cfg(feature = "evmdb-archive")]
        "evmdb-archive" => archive::run(&cfg),
        #[cfg(feature = "evmdb-archive")]
        "both" => compare(&cfg),
        #[cfg(not(feature = "evmdb-archive"))]
        "evmdb-archive" | "both" => Err("Arm B requires --features evmdb-archive".into()),
        _ => Err("unknown backend; see --help".into()),
    }
}

// Separate processes keep reader peak RSS and allocator state independent.
// Both workers must match every byte of the same seeded oracle, including
// repeated keys and the final padded QD128 batch, before we publish a pair.
#[cfg(feature = "evmdb-archive")]
fn compare(cfg: &Config) -> Result<()> {
    fs::create_dir_all(cfg.dir.parent().ok_or("missing parent")?)?;
    fs::create_dir(&cfg.dir)?;
    let arm = |name: &str| -> Result<(Value, Vec<u8>)> {
        let output = Command::new(env::current_exe()?)
            .args(env::args_os().skip(1))
            .args(["--backend", name, "--format", "json", "--dir"])
            .arg(cfg.dir.join(name))
            .env(TRANSCRIPT, "1")
            .stderr(Stdio::inherit())
            .output()?;
        if !output.status.success() {
            return Err(format!("{name} failed: {}", output.status).into());
        }
        // The child streams one exact query/answer record per probe, then
        // a single JSON report. Only this parent retains the transcripts.
        let mut bytes = output.stdout;
        if bytes.pop() != Some(b'\n') {
            return Err("truncated comparison output".into());
        }
        let end = bytes
            .iter()
            .rposition(|&c| c == b'\n')
            .ok_or("no answer records")?
            + 1;
        let report = serde_json::from_slice(&bytes[end..])?;
        bytes.truncate(end);
        Ok((report, bytes))
    };
    let (a, baseline) = arm("reth")?;
    let (b, archive) = arm("evmdb-archive")?;
    let pairs = baseline.iter().filter(|&&c| c == b'\n').count();
    if a["ingest"]["logical_bytes"] != b["ingest"]["logical_bytes"]
        || a["verified_answers"] != pairs
        || b["verified_answers"] != pairs
        || baseline != archive
    {
        return Err("head-to-head query/answer transcript mismatch".into());
    }
    if cfg.format != "markdown" {
        println!(
            "{}",
            json!({"reth": a, "evmdb-archive": b, "verified_pairs":a["verified_answers"]})
        );
    }
    if cfg.format != "json" {
        println!("\nVerified {pairs} exact query/answer pairs across both arms.");
        report::print(&a, "markdown");
        report::print(&b, "markdown");
    }
    Ok(())
}

fn writer<B: BenchBackend>(cfg: &Config) -> Result<()> {
    fs::create_dir_all(cfg.dir.parent().ok_or("need a fresh data path")?)?;
    fs::create_dir(&cfg.dir)?;
    let generator = Generator::new(cfg);
    let before = Io::now()?;
    let mut db = B::create(&cfg.dir, cfg)?;
    let mut logical = 0;
    let mut commit = Duration::ZERO;
    let wall = Instant::now();
    for first in (0..cfg.num_blocks).step_by(cfg.commit_batch.try_into()?) {
        let end = first.saturating_add(cfg.commit_batch).min(cfg.num_blocks);
        let blocks: Vec<_> = (first..end).map(|number| generator.block(number)).collect();
        logical += blocks
            .iter()
            .map(workload::Block::logical_bytes)
            .sum::<u64>();
        let start = Instant::now();
        B::commit(&mut db, &blocks)?;
        commit += start.elapsed();
    }
    let seconds = wall.elapsed().as_secs_f64();
    let io = before.delta()?;
    let (rss, peak) = os::rss()?;
    let t = commit.as_secs_f64();
    let ingest = json!({
        "mode":B::mode(cfg), "io_stats": B::writer_stats(&db), "read_bytes":io.read_bytes,
        "commits":cfg.num_blocks.div_ceil(cfg.commit_batch),
        "logical_bytes": logical, "write_bytes": io.write_bytes, "syscw": io.syscw,
        "write_amplification": io.write_bytes as f64/logical as f64,
        "commit_seconds": t, "wall_seconds_with_generation": seconds,
        "blocks_per_s": cfg.num_blocks as f64/t,
        "tx_per_s": (cfg.num_blocks * cfg.txs_per_block as u64) as f64/t,
        "logical_mb_per_s": logical as f64/1_000_000./t,
        "steady_rss_bytes":rss, "peak_rss_bytes":peak,
    });
    println!("{ingest}");
    io::stdout().flush()?;
    // Parent takes the writer down without Drop, DB::Close or implicit flush.
    loop {
        std::thread::park();
    }
}

fn ingest_and_kill(cfg: &Config) -> Result<Value> {
    let mut child = Command::new(env::current_exe()?)
        .args(env::args_os().skip(1))
        .env(CHILD, &cfg.dir)
        .stdout(Stdio::piped())
        .spawn()?;
    let mut line = String::new();
    let ready = io::BufReader::new(child.stdout.take().unwrap()).read_line(&mut line);
    let kill = child.kill();
    let status = child.wait()?;
    if ready? == 0 || status.signal() != Some(libc::SIGKILL) {
        return Err(format!("writer failed before crash boundary ({status})").into());
    }
    kill?;
    Ok(serde_json::from_str(&line)?)
}

fn cold<B: BenchBackend>(cfg: &Config, files: &Files, batch: Option<Query>) -> Result<B> {
    // The preceding reader (including mappings and LRU) has been dropped.
    // Re-evict after open so metadata readahead cannot warm SST data pages.
    files.evict()?;
    let mut db = B::open(&cfg.dir, cfg, false)?;
    if let Some(q) = batch {
        db.prepare_batch(q, cfg)?;
    }
    files.evict()?;
    Ok(db)
}

#[derive(Default)]
struct Counts {
    os_reads: u64,
    os_writes: u64,
    engine: Option<(u64, u64, u64)>,
}
impl Counts {
    fn add(&mut self, io: Io, db: &impl BenchBackend) {
        self.os_reads += io.read_bytes;
        self.os_writes += io.write_bytes;
        if let Some((reads, bytes, batches)) = db.read_counts() {
            let counter = self.engine.get_or_insert((0, 0, 0));
            counter.0 += reads;
            counter.1 += bytes;
            counter.2 += batches;
        }
    }
    fn report(&self, row: &mut Value, name: &str, qd: usize) -> Result<()> {
        row["read_bytes"] = self.os_reads.into();
        row["write_bytes"] = self.os_writes.into();
        row["io_stats"] = self.engine.map(|(reads,bytes,batches)|json!({"reads":reads,"read_bytes":bytes,"batches":batches})).into();
        let verified = self.os_reads > 0 && self.engine.is_none_or(|(r, b, _)| r > 0 && b > 0);
        row["cold_io_verified"] = verified.into();
        if !verified {
            return Err(format!(
                "{name} QD{qd}: unverified cold reads (OS read_bytes={}, engine={:?})",
                self.os_reads, self.engine
            )
            .into());
        }
        Ok(())
    }
}

fn reads<B: BenchBackend>(
    cfg: &Config,
    files: &Files,
    name: &str,
    probes: &[(Query, Answer)],
) -> Result<Value> {
    // All Query/Answer fields are derived Debug enums, integers or byte
    // arrays/vectors. The single-line representation retains every byte and
    // variant (no digest or sampling); both children run this same binary.
    let mut transcript = env::var_os(TRANSCRIPT).map(|_| io::BufWriter::new(io::stdout()));
    let mut ns = Vec::with_capacity(cfg.reads);
    let mut counts1 = Counts::default();
    let mut counts128 = Counts::default();
    let mut shared1 = if B::DIRECT_COLD {
        Some(cold::<B>(cfg, files, None)?)
    } else {
        None
    };
    for (q, expected) in &probes[..cfg.reads] {
        let owned;
        let db = if let Some(existing) = shared1.as_mut() {
            existing.reset_read_counts();
            &*existing
        } else {
            owned = cold::<B>(cfg, files, None)?;
            &owned
        };
        let io = Io::now()?;
        let start = Instant::now();
        let answer = db.lookup(*q)?;
        ns.push(start.elapsed().as_nanos() as u64);
        counts1.add(io.delta()?, db);
        if answer != *expected {
            return Err(format!("wrong QD1 answer for {q:?}").into());
        }
        if let Some(out) = &mut transcript {
            writeln!(out, "1 {q:?} {answer:?}")?;
        }
    }
    drop(shared1);
    let mut shared128 = if B::DIRECT_COLD && !probes.is_empty() {
        Some(cold::<B>(cfg, files, Some(probes[0].0))?)
    } else {
        None
    };
    let mut batched = Duration::ZERO;
    for batch in probes.as_chunks::<QD>().0 {
        let owned;
        let db = if let Some(existing) = shared128.as_mut() {
            existing.reset_read_counts();
            &*existing
        } else {
            owned = cold::<B>(cfg, files, Some(batch[0].0))?;
            &owned
        };
        let queries: Vec<_> = batch.iter().map(|p| p.0).collect();
        let io = Io::now()?;
        let (time, answers) = db.batch(&queries)?;
        counts128.add(io.delta()?, db);
        batched += time;
        if answers.len() != QD || !answers.iter().eq(batch.iter().map(|p| &p.1)) {
            return Err(format!("wrong QD128 answer for {name}").into());
        }
        if let Some(out) = &mut transcript {
            for (q, answer) in queries.iter().zip(&answers) {
                writeln!(out, "{QD} {q:?} {answer:?}")?;
            }
        }
    }
    if let Some(mut out) = transcript {
        out.flush()?;
    }
    ns.sort_unstable();
    let pct = |p: usize| ns[(p * ns.len()).div_ceil(100) - 1] as f64 / 1000.;
    let mut report = json!({"operation":name,
        "qd1":{"samples":ns.len(),"p50_us":pct(50),"p95_us":pct(95),"p99_us":pct(99),
        "lookups_per_s":ns.len() as f64*1_000_000_000./ns.iter().sum::<u64>() as f64},
        "qd128":{"samples":probes.len(),"lookups_per_s":probes.len() as f64/batched.as_secs_f64(),
        "mean_batch_us":batched.as_secs_f64()*1_000_000./(probes.len()/QD) as f64}});
    counts1.report(&mut report["qd1"], name, 1)?;
    counts128.report(&mut report["qd128"], name, QD)?;
    Ok(report)
}

fn run<B: BenchBackend>(cfg: &Config) -> Result<()> {
    if env::var_os(CHILD).is_some() {
        return writer::<B>(cfg);
    }
    let ingest = ingest_and_kill(cfg)?;
    if ingest["mode"] != B::mode(cfg) {
        return Err("writer/reader I/O mode mismatch".into());
    }
    let generator = Generator::new(cfg);
    let tip = generator.block(cfg.num_blocks - 1);
    let last = tip.txs.last().unwrap();
    let check = Query::FullTx(last.hash);
    let expected = Answer::Full(last.body.clone(), last.receipt.clone());
    drop(tip);
    Files::scan(&cfg.dir)?.evict()?;
    let io = Io::now()?;
    let start = Instant::now();
    let db = B::open(&cfg.dir, cfg, true)?;
    let recovery = start.elapsed().as_secs_f64() * 1000.;
    if db.lookup(check)? != expected {
        return Err("recovered tip mismatch".into());
    }
    db.checkpoint()?;
    let checkpoint = db.reader_stats();
    drop(db);
    let after = io.delta()?;
    let files = Files::scan(&cfg.dir)?;
    let logical = ingest["logical_bytes"].as_u64().unwrap();
    let total_writes = ingest["write_bytes"].as_u64().unwrap() + after.write_bytes;
    let mut measurements = Vec::new();
    for (name, probes) in [
        "tx_hash_to_number",
        "tx_hash_to_tx_receipt",
        "account_history",
        "storage_history",
        "account_changeset",
        "storage_changeset",
    ]
    .into_iter()
    .zip(generator.probes())
    {
        measurements.push(reads::<B>(cfg, &files, name, &probes)?);
    }
    let (rss, peak) = os::rss()?;
    let report = json!({
        "mode":B::mode(cfg), "commit_batch":cfg.commit_batch,
        "tx_epoch_cap":cfg.tx_epoch_cap,"blocks_per_epoch":cfg.blocks_per_epoch,
        "verified_answers":6*(cfg.reads+cfg.reads.next_multiple_of(QD)),
        "recovery_and_checkpoint_io_stats":checkpoint,
        "recovery_and_checkpoint_read_bytes":after.read_bytes,
        "backend":B::NAME, "directory":cfg.dir, "seed":cfg.seed,
        "num_blocks":cfg.num_blocks, "txs_per_block":cfg.txs_per_block, "slots_per_tx":cfg.slots_per_tx,
        "hot_accounts":cfg.hot_accounts, "cold_accounts":cfg.cold_accounts,
        "ingest":ingest, "disk_bytes":files.bytes, "allocated_bytes":files.allocated,
        "crash_reopen_ms": recovery, "recovery_and_checkpoint_write_bytes":after.write_bytes,
        "recovery_and_checkpoint_syscw":after.syscw,
        "total_write_bytes":total_writes,"total_write_amplification":total_writes as f64/logical as f64,
        "reader_end_rss_bytes":rss,"reader_peak_rss_bytes":peak,
        "cold_policy":if B::DIRECT_COLD {
            "O_DIRECT; persistent reader per operation and depth; application QD"
        } else {
            "fresh reader + POSIX_FADV_DONTNEED per point or batch; application QD"
        },
        "reads":measurements,
    });
    report::print(&report, &cfg.format);
    Ok(())
}

#[cfg(test)]
fn test_dir(name: &str) -> Result<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("test-{name}-{}", std::process::id()));
    fs::create_dir(&path)?;
    Ok(path)
}
