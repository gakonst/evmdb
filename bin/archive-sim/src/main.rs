use archive_sim::{SimConfig, SimResult, run_all_canaries, run_seed, verify_determinism};
use std::{collections::BTreeSet, env, process::ExitCode, time::Instant};

const USAGE: &str = "archive-sim [--seeds N] [--blocks B] [--double-run] [--canaries]";

fn run() -> SimResult<()> {
    let mut seeds = 1u64;
    let mut cfg = SimConfig::default();
    let mut double_run = false;
    let mut canaries = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seeds" => seeds = args.next().ok_or("missing seed count")?.parse()?,
            "--blocks" => cfg.blocks = args.next().ok_or("missing block count")?.parse()?,
            "--double-run" => double_run = true,
            "--canaries" => canaries = true,
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(format!("unknown option {arg}; usage: {USAGE}").into()),
        }
    }
    if seeds == 0 || cfg.blocks == 0 {
        return Err("seeds and blocks must be positive".into());
    }
    let start = Instant::now();
    let simulate = if double_run {
        verify_determinism
    } else {
        run_seed
    };
    let (mut mid, mut post, mut txs, mut digest) = (0, 0, 0, 0u64);
    for seed in 0..seeds {
        let r = simulate(seed, cfg).map_err(|e| format!("seed {seed}: {e}"))?;
        mid += r.mid_op_crashes;
        post += r.post_op_crashes;
        txs += r.tx_count;
        digest = digest.rotate_left(7) ^ r.digest;
    }
    println!(
        "{seeds} seeds x {} blocks, double-run={double_run}: {txs} txs, {mid} mid-operation and {post} post-operation recoveries per pass, digest={digest} ({:.3}s)",
        cfg.blocks,
        start.elapsed().as_secs_f64()
    );
    if canaries {
        let results = run_all_canaries();
        let caught = results.iter().filter(|c| c.caught).count();
        for result in &results {
            println!(
                "{} {}: {}",
                if result.caught { "caught" } else { "FAILED" },
                result.name,
                result.reason
            );
        }
        println!("{caught}/{} canaries caught", results.len());
        let names: BTreeSet<_> = results.iter().map(|c| c.name).collect();
        if caught != results.len() || names.len() != archive_sim::canaries::CANARY_COUNT {
            return Err("canary coverage failed".into());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("archive-sim: {e}");
            ExitCode::FAILURE
        }
    }
}
