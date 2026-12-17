//! Exercise the actual process boundary, not a clean Drop followed by open.
use serde_json::Value;
use std::{fs, path::PathBuf, process::Command};

#[test]
fn crash_reopen_and_all_six_read_paths() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("test-sigkill-{}", std::process::id()));
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_bench-compare"))
            .args(["--backend", "reth", "--dir"])
            .arg(&path)
            .args([
                "--num-blocks",
                "4",
                "--txs-per-block",
                "7",
                "--reads",
                "3",
                "--format",
                "json",
            ])
            .output()
            .unwrap()
    };
    let output = run();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let ingest = &report["ingest"];
    let wa = ingest["write_bytes"].as_f64().unwrap() / ingest["logical_bytes"].as_f64().unwrap();
    assert!((wa - ingest["write_amplification"].as_f64().unwrap()).abs() < 0.000001);
    assert!(report["crash_reopen_ms"].as_f64().unwrap() > 0.);
    assert!(report["disk_bytes"].as_u64().unwrap() > 0);
    let reads = report["reads"].as_array().unwrap();
    assert_eq!(reads.len(), 6);
    for r in reads {
        assert_eq!(r["qd1"]["samples"], 3);
        assert_eq!(r["qd128"]["samples"], 128);
        assert!(r["qd1"]["p50_us"].as_f64().unwrap() <= r["qd1"]["p99_us"].as_f64().unwrap());
    }
    assert!(!run().status.success(), "must refuse existing directories");
    fs::remove_dir_all(path).unwrap();
}

#[cfg(feature = "evmdb-archive")]
#[test]
fn both_arms_match_every_answer_across_commit_and_epoch_boundaries() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("test-pair-{}", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_bench-compare"))
        .arg("--dir")
        .arg(&path)
        .args([
            "--blocks",
            "9",
            "--txs-per-block",
            "12",
            "--hot-accounts",
            "1",
            "--cold-accounts",
            "0",
            "--commit-batch",
            "4",
            "--tx-epoch-cap",
            "32",
            "--blocks-per-epoch",
            "3",
            "--reads",
            "4",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["verified_pairs"], 6 * (4 + 128));
    let a = &report["reth"];
    let b = &report["evmdb-archive"];
    assert_eq!(a["ingest"]["logical_bytes"], b["ingest"]["logical_bytes"]);
    assert_eq!(b["recovery_and_checkpoint_io_stats"]["l0_entries"], 0);
    for arm in [a, b] {
        assert_eq!(arm["ingest"]["commits"], 3);
        let rows = arm["reads"].as_array().unwrap();
        assert_eq!(rows.len(), 6);
        for row in rows {
            for depth in ["qd1", "qd128"] {
                let q = &row[depth];
                assert_eq!(q["cold_io_verified"], true);
                assert!(q["read_bytes"].as_u64().unwrap() > 0);
                if arm["backend"] == "evmdb-archive" {
                    let io = &q["io_stats"];
                    assert!(io["read_bytes"].as_u64().unwrap() > 0);
                    assert!(io["reads"].as_u64().unwrap() > 0);
                    if depth == "qd128" && row["operation"].as_str().unwrap().ends_with("changeset")
                    {
                        assert!(io["batches"].as_u64().unwrap() < io["reads"].as_u64().unwrap());
                    }
                }
            }
        }
    }
    fs::remove_dir_all(path).unwrap();
}

#[cfg(feature = "evmdb-archive")]
#[test]
fn pooled_hash_counts_reset_between_batches_and_include_full_tx_data() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
    let mode = archive_bench::probe(&root).unwrap();
    if !(mode.uring && mode.direct) {
        return;
    }
    let path = root.join(format!("test-rings-{}", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_bench-compare"))
        .args(["--backend", "evmdb-archive", "--dir"])
        .arg(&path)
        .args([
            "--blocks",
            "12",
            "--txs-per-block",
            "20",
            "--commit-batch",
            "4",
            "--rings",
            "2",
            "--reads",
            "129",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["mode"]["rings"], 2);
    assert_eq!(report["tx_epoch_cap"], 1_048_576);
    assert_eq!(report["mode"]["history_epoch_capacity"], 1_048_576);
    let rows = report["reads"].as_array().unwrap();
    let hash = &rows[0]["qd128"];
    let full = &rows[1]["qd128"];
    // One sealed epoch: every known hit must read exactly one 512 B
    // sector. Two QD128 waves, each split over two QD64 workers.
    assert_eq!(hash["cold_io_verified"], true);
    assert_eq!(hash["io_stats"]["reads"], 256);
    assert_eq!(hash["io_stats"]["read_bytes"], 256 * 512);
    assert_eq!(hash["io_stats"]["batches"], 4);
    assert_eq!(full["cold_io_verified"], true);
    for key in ["reads", "read_bytes", "batches"] {
        assert!(full["io_stats"][key].as_u64().unwrap() > hash["io_stats"][key].as_u64().unwrap());
    }
    fs::remove_dir_all(path).unwrap();
}
