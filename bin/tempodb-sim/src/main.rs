use tempodb_engine::Canary;
use tempodb_primitives::CountingAllocator;
use tempodb_sim_lib::{
    run_all_canaries, run_scale_check, run_seed, run_v2_rungs_dst, test_canary, verify_determinism,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut seeds: u64 = 100;
    let mut single_seed: Option<u64> = None;
    let mut blocks: u64 = 20;
    let mut do_canaries = false;
    let mut one_canary: Option<Canary> = None;
    let mut do_scale = false;
    let mut do_v2 = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" if i + 1 < args.len() => {
                seeds = args[i + 1].parse().unwrap_or(100);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                single_seed = args[i + 1].parse().ok();
                i += 2;
            }
            "--blocks" if i + 1 < args.len() => {
                blocks = args[i + 1].parse().unwrap_or(20);
                i += 2;
            }
            "--canaries" => {
                do_canaries = true;
                i += 1;
            }
            "--canary" if i + 1 < args.len() => {
                one_canary = Canary::from_name(&args[i + 1]);
                if one_canary.is_none() {
                    eprintln!("unknown canary: {}", args[i + 1]);
                    std::process::exit(2);
                }
                i += 2;
            }
            "--scale" => {
                do_scale = true;
                i += 1;
            }
            "--v2" => {
                do_v2 = true;
                i += 1;
            }
            "--all" => {
                do_canaries = true;
                do_scale = true;
                do_v2 = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if let Some(c) = one_canary {
        let r = test_canary(c);
        println!(
            "canary {:28} -> {} ({})",
            r.canary.name(),
            if r.caught { "CAUGHT" } else { "SURVIVED" },
            r.reason
        );
        std::process::exit(if r.caught { 0 } else { 1 });
    }

    let t0 = std::time::Instant::now();

    if let Some(s) = single_seed {
        match run_seed(s, blocks, Canary::None, true, true) {
            Ok(rep) => {
                println!(
                    "PASS seed={} blocks={} crashes={} root={:?} allocs={} ({:.2?})",
                    rep.seed,
                    rep.blocks_committed,
                    rep.crashes_recovered,
                    rep.final_root,
                    rep.hot_path_allocs,
                    t0.elapsed()
                );
            }
            Err(e) => {
                eprintln!("FAIL seed={s}: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    let mut total_blocks = 0u64;
    let mut total_crashes = 0u64;
    for s in 1..=seeds {
        match run_seed(s, blocks, Canary::None, true, true) {
            Ok(rep) => {
                total_blocks += rep.blocks_committed;
                total_crashes += rep.crashes_recovered;
            }
            Err(e) => {
                eprintln!(
                    "FAIL seed={s}: {e} (replay with: tempodb-sim --seed {s} --blocks {blocks})"
                );
                std::process::exit(1);
            }
        }
    }

    for s in 1..=seeds.min(10) {
        if let Err(e) = verify_determinism(s, blocks) {
            eprintln!("FAIL determinism seed={s}: {e}");
            std::process::exit(1);
        }
    }
    println!(
        "DST PASS: {seeds}/{seeds} seeds, {total_blocks} blocks, {total_crashes} crash-recoveries, 0 hot-path allocs, determinism 100% ({:.2?})",
        t0.elapsed()
    );

    if do_scale {
        match run_scale_check(Canary::None) {
            Ok(sr) => {
                println!(
                    "SCALE PASS: work/op 1x={:.2} 8x={:.2} 64x={:.2} (growth={:.2}x <= 2.00x)",
                    sr.work_per_op_1x, sr.work_per_op_8x, sr.work_per_op_64x, sr.growth_64x
                );
            }
            Err(e) => {
                eprintln!("SCALE FAIL: {e}");
                std::process::exit(1);
            }
        }
    }

    if do_v2 {
        let vt0 = std::time::Instant::now();
        let v2_seeds = seeds.clamp(1, 10);
        match run_v2_rungs_dst(v2_seeds, blocks) {
            Ok(vr) => {
                println!(
                    "V2 DST PASS: {}/{} seeds x {} rungs, {} blocks, {} txs ({} nonces rejected), {} aborts, {} folds, {} rogue-mat, {} L1-flushes ({} TIP-5 expired), {} L2-merges, {} crash-recoveries, {} fork-switches, {} hot-path allocs, T=1==T=4/16 bit-exact 100% ({:.2?})",
                    vr.seeds_run,
                    vr.seeds_run,
                    vr.rungs_tested,
                    vr.total_blocks,
                    vr.total_txs_accepted,
                    vr.total_nonces_rejected,
                    vr.total_aborts,
                    vr.total_delta_folds,
                    vr.total_rogue_materializations,
                    vr.total_l1_flushes,
                    vr.total_l1_expired_dropped,
                    vr.total_l2_merges,
                    vr.total_crashes_recovered,
                    vr.fork_switches_verified,
                    vr.hot_path_allocs,
                    vt0.elapsed()
                );
            }
            Err(e) => {
                eprintln!("V2 DST FAIL: {e}");
                std::process::exit(1);
            }
        }
    }

    if do_canaries {
        let ct0 = std::time::Instant::now();
        let results = run_all_canaries();
        let mut survived = 0usize;
        for r in &results {
            let tag = if r.caught { "KILLED  " } else { "SURVIVED" };
            println!("  [{tag}] {:28} ({})", r.canary.name(), r.reason);
            if !r.caught {
                survived += 1;
            }
        }
        println!(
            "CANARIES: {}/{} killed, {} survived ({:.2?})",
            results.len() - survived,
            results.len(),
            survived,
            ct0.elapsed()
        );
        if survived > 0 {
            std::process::exit(1);
        }
    }
}
