use serde_json::Value;

pub fn print(r: &Value, format: &str) {
    if format != "markdown" {
        println!("{r}");
    }
    if format == "json" {
        return;
    }
    let i = &r["ingest"];
    let f = |n: &Value| n.as_f64().unwrap();
    println!(
        "\n### {} — {} blocks × {} tx\n",
        r["backend"].as_str().unwrap(),
        r["num_blocks"],
        r["txs_per_block"]
    );
    println!(
        "Commit batch: {} ({} durable commits). io_uring: {}; O_DIRECT: {}. Verified {} answers against the oracle.\n",
        r["commit_batch"],
        i["commits"],
        r["mode"]["io_uring"],
        r["mode"]["o_direct"],
        r["verified_answers"]
    );
    if !i["io_stats"].is_null() {
        println!(
            "Archive: {} hash batch ring(s), tx epoch cap {}, blocks/epoch {}. Ingest OS read/write B: {}/{}; engine reads/read B/write B: {}/{}/{}. L0 entries after checkpoint: {}.\n",
            r["mode"]["rings"],
            r["tx_epoch_cap"],
            r["blocks_per_epoch"],
            i["read_bytes"],
            i["write_bytes"],
            i["io_stats"]["reads"],
            i["io_stats"]["read_bytes"],
            i["io_stats"]["write_bytes"],
            r["recovery_and_checkpoint_io_stats"]["l0_entries"]
        );
    }
    println!(
        "| Blocks/s | Tx/s | Logical MB/s | Logical B | OS write B | syscw | Ingest WA | Total WA |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    println!(
        "| {:.2} | {:.2} | {:.2} | {} | {} | {} | {:.3}× | {:.3}× |",
        f(&i["blocks_per_s"]),
        f(&i["tx_per_s"]),
        f(&i["logical_mb_per_s"]),
        i["logical_bytes"],
        i["write_bytes"],
        i["syscw"],
        f(&i["write_amplification"]),
        f(&r["total_write_amplification"])
    );
    println!(
        "\n| Disk B | Allocated B | Writer RSS MiB | Writer peak MiB | Reader peak MiB | SIGKILL reopen ms |"
    );
    println!("|---:|---:|---:|---:|---:|---:|");
    let mib = |n: &Value| f(n) / 1048576.;
    println!(
        "| {} | {} | {:.2} | {:.2} | {:.2} | {:.2} |",
        r["disk_bytes"],
        r["allocated_bytes"],
        mib(&i["steady_rss_bytes"]),
        mib(&i["peak_rss_bytes"]),
        mib(&r["reader_peak_rss_bytes"]),
        f(&r["crash_reopen_ms"])
    );
    println!(
        "\n| Cold lookup | QD1 p50 µs | p95 µs | p99 µs | QD1/s | QD128/s | QD1 OS read B | QD128 OS read B |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for row in r["reads"].as_array().unwrap() {
        let a = &row["qd1"];
        let b = &row["qd128"];
        println!(
            "| {} | {:.2} | {:.2} | {:.2} | {:.0} | {:.0} | {} | {} |",
            row["operation"].as_str().unwrap(),
            f(&a["p50_us"]),
            f(&a["p95_us"]),
            f(&a["p99_us"]),
            f(&a["lookups_per_s"]),
            f(&b["lookups_per_s"]),
            a["read_bytes"],
            b["read_bytes"]
        );
    }
    if !i["io_stats"].is_null() {
        println!(
            "\n| Cold lookup | QD | OS read/write B | Engine reads | Engine read B | Submissions | Cold I/O verified |"
        );
        println!("|---|---:|---:|---:|---:|---:|---|");
        for row in r["reads"].as_array().unwrap() {
            for qd in ["qd1", "qd128"] {
                let q = &row[qd];
                let s = &q["io_stats"];
                println!(
                    "| {} | {} | {}/{} | {} | {} | {} | {} |",
                    row["operation"].as_str().unwrap(),
                    qd,
                    q["read_bytes"],
                    q["write_bytes"],
                    s["reads"],
                    s["read_bytes"],
                    s["batches"],
                    q["cold_io_verified"]
                );
            }
        }
    }
    println!(
        "\n{}; OS bytes are process accounting, not NAND writes. Total WA includes recovery and checkpoint.",
        r["cold_policy"].as_str().unwrap()
    );
}
