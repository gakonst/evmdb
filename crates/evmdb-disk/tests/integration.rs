#![allow(clippy::unwrap_used, clippy::expect_used)]

use evmdb_disk::{EvmdbDiskStore, StoreConfig, slab_path};
use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;
use tempodb_primitives::{Error, H256, PAGE_SIZE, Result, SECTOR_SIZE};

fn fresh_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "evmdb_disk_integ_{}_{}_{}",
        tag,
        std::process::id(),
        tempodb_primitives::fast_hash64(0x1337, tag.as_bytes())
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn empty_keys_empty_values_and_tombstones_roundtrip() {
    let dir = fresh_dir("empty_kv");
    let cfg = StoreConfig {
        max_batch_size: 64,
        o_direct: true,
        l1_compaction_trigger: 0,
        background_worker: false,
    };
    let store = EvmdbDiskStore::open_with_config(&dir, cfg.clone()).unwrap();

    store.put(0, Vec::new(), Vec::new()).unwrap();
    store.put(0, b"a".to_vec(), Vec::new()).unwrap();
    store.put(0, b"b".to_vec(), b"val_b".to_vec()).unwrap();
    store
        .flush_checkpoint(1, H256([1; 32]), H256([1; 32]), 1)
        .unwrap();

    // Tombstone "b" in L1 #2; leave "" and "a" as empty Some(vec![]).
    store.delete(0, b"b".to_vec()).unwrap();
    store
        .flush_checkpoint(2, H256([2; 32]), H256([2; 32]), 2)
        .unwrap();

    assert_eq!(store.get(0, b"").unwrap(), Some(Vec::new()));
    assert_eq!(store.get(0, b"a").unwrap(), Some(Vec::new()));
    assert_eq!(store.get(0, b"b").unwrap(), None);

    // Compact L1 -> L2, drop tombstone "b", preserve empty values.
    let stats = store.compact_l1_to_l2().unwrap().unwrap();
    assert_eq!(stats.live_entries, 2);
    assert_eq!(stats.tombstones_dropped, 1);

    drop(store);
    let reopened = EvmdbDiskStore::open_with_config(&dir, cfg).unwrap();
    let batch = reopened
        .get_batch(&[(0, b""), (0, b"a"), (0, b"b")])
        .unwrap();
    assert_eq!(batch, vec![Some(Vec::new()), Some(Vec::new()), None]);

    drop(reopened);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn more_than_16_active_slabs_multi_bank_io_and_full_compaction_gc() {
    let dir = fresh_dir("multi_bank_20_slabs");
    let cfg = StoreConfig {
        max_batch_size: 128,
        o_direct: true,
        l1_compaction_trigger: 0,
        background_worker: false,
    };
    let store = EvmdbDiskStore::open_with_config(&dir, cfg).unwrap();

    let mut slab_ids = Vec::new();
    for s in 0..20usize {
        for j in 0..10usize {
            let k = format!("s{s:02}_k{j:02}").into_bytes();
            let v = format!("val_{s:02}_{j:02}").into_bytes();
            store.put(1, k, v).unwrap();
        }
        let rcpt = store
            .flush_checkpoint(
                (s + 1) as u64,
                H256([(s + 1) as u8; 32]),
                H256([(s + 1) as u8; 32]),
                (s + 1) as u64,
            )
            .unwrap();
        slab_ids.push(rcpt.flushed_slab_id.unwrap());
    }

    assert_eq!(store.active_slab_descriptors().unwrap().len(), 20);

    // Batched O_DIRECT read spanning all 20 active slabs (> 16 UringIo fixed file slots!).
    let owned: Vec<(u8, Vec<u8>)> = (0..20)
        .flat_map(|s| (0..10).map(move |j| (1u8, format!("s{s:02}_k{j:02}").into_bytes())))
        .collect();
    let refs: Vec<(u8, &[u8])> = owned.iter().map(|(t, k)| (*t, k.as_slice())).collect();
    let batch = store.get_batch(&refs).unwrap();
    assert_eq!(batch.len(), 200);
    for s in 0..20usize {
        for j in 0..10usize {
            assert_eq!(
                batch[s * 10 + j],
                Some(format!("val_{s:02}_{j:02}").into_bytes())
            );
        }
    }

    // Compact all 20 L1 slabs into 1 L2 slab and verify every old slab file is GC'd.
    let stats = store.compact_l1_to_l2().unwrap().unwrap();
    assert_eq!(stats.input_slabs, 20);
    assert_eq!(stats.live_entries, 200);
    assert_eq!(stats.obsolete_slabs_gced, 20);
    for sid in slab_ids {
        assert!(!slab_path(&dir, sid).exists());
    }
    assert_eq!(store.active_slab_descriptors().unwrap().len(), 1);
    assert_eq!(store.get_batch(&refs).unwrap(), batch);

    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multithreaded_reads_async_flush_and_auto_compaction_stress() {
    let dir = fresh_dir("mt_stress");
    let cfg = StoreConfig {
        max_batch_size: 256,
        o_direct: true,
        l1_compaction_trigger: 3, // auto-compact in background every 3 L1 slabs
        background_worker: true,
    };
    let store = Arc::new(EvmdbDiskStore::open_with_config(&dir, cfg).unwrap());

    // Seed baseline keys and flush across 6 async checkpoints while reader threads hammer get_batch.
    for round in 0..6u64 {
        for i in 0..120u64 {
            let k = format!("key_{:04}", round * 100 + i).into_bytes();
            let v = format!("r{round}_v{i}").into_bytes();
            store.put(0, k, v).unwrap();
        }
        let handle = store
            .flush_checkpoint_async(
                (round + 1) * 10,
                H256([round as u8; 32]),
                H256([round as u8; 32]),
                (round + 1) * 10,
            )
            .unwrap();

        // Launch 4 concurrent reader threads hitting different UringIo rings while background flush + compaction run.
        let mut readers = Vec::new();
        for t in 0..4usize {
            let s = Arc::clone(&store);
            readers.push(std::thread::spawn(move || -> Result<()> {
                let owned: Vec<(u8, Vec<u8>)> = (0..64u64)
                    .map(|j| (0u8, format!("key_{:04}", (t as u64) * 10 + j).into_bytes()))
                    .collect();
                let refs: Vec<(u8, &[u8])> =
                    owned.iter().map(|(tb, k)| (*tb, k.as_slice())).collect();
                let vals = s.get_batch(&refs)?;
                assert_eq!(vals.len(), 64);
                Ok(())
            }));
        }
        for r in readers {
            r.join().unwrap().unwrap();
        }
        handle.wait().unwrap();
    }

    store.wait_background().unwrap();

    // Verify all keys from round 0..6 match the latest round that wrote each key.
    for idx in 0..620u64 {
        let k = format!("key_{idx:04}").into_bytes();
        let expected_round = (idx / 100).min(5);
        // Key idx was written by every round where round*100 <= idx < round*100 + 120.
        let last_round = (0..6u64)
            .rev()
            .find(|&r| idx >= r * 100 && idx < r * 100 + 120)
            .unwrap_or(expected_round);
        let expected_i = idx - last_round * 100;
        let expected = format!("r{last_round}_v{expected_i}").into_bytes();
        assert_eq!(store.get(0, &k).unwrap(), Some(expected));
    }

    let snap = store.telemetry();
    assert!(snap.compaction_bytes_written > 0);
    assert!(snap.flush_bytes_written > 0);
    assert!(snap.index_bytes > 0);
    assert!(snap.active_slabs >= 1);

    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_fence_large_slab_range_and_prefix_scan_accuracy() {
    let dir = fresh_dir("multi_fence_scan");
    let cfg = StoreConfig {
        max_batch_size: 256,
        o_direct: true,
        l1_compaction_trigger: 0,
        background_worker: false,
    };
    let store = EvmdbDiskStore::open_with_config(&dir, cfg).unwrap();

    // Insert 2,000 keys (~200 bytes each -> ~800 sectors -> 6+ fences at 128-sector stride).
    for i in 0..2_000usize {
        let prefix = if i < 1_000 { 0x10u8 } else { 0xFFu8 };
        let mut k = vec![prefix, 0xFF];
        k.extend_from_slice(&(i as u32).to_be_bytes());
        let v = vec![(i & 0xFF) as u8; 180];
        store.put(5, k, v).unwrap();
    }
    store
        .put(6, b"other_table".to_vec(), b"zzz".to_vec())
        .unwrap();
    store
        .flush_checkpoint(1, H256([1; 32]), H256([1; 32]), 1)
        .unwrap();

    // Prefix scan for [0xFF, 0xFF] (tests unbounded prefix_exclusive_end == None).
    let ff_entries: Vec<_> = store
        .scan_prefix(5, &[0xFF, 0xFF])
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(ff_entries.len(), 1_000);
    assert_eq!(ff_entries[0].0, [0xFF, 0xFF, 0, 0, 0x03, 0xE8]); // 1000
    assert_eq!(ff_entries[999].0, [0xFF, 0xFF, 0, 0, 0x07, 0xCF]); // 1999

    // Narrow range scan deep inside the slab (past multiple 64 KiB fences).
    let mut start = vec![0xFF, 0xFF];
    start.extend_from_slice(&1750u32.to_be_bytes());
    let mut end = vec![0xFF, 0xFF];
    end.extend_from_slice(&1760u32.to_be_bytes());
    let sub: Vec<_> = store
        .scan_range(5, &start, Some(&end))
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(sub.len(), 10);

    // Full table scan on table 6 only sees table 6.
    let t6: Vec<_> = store
        .scan_table(6)
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(t6, vec![(b"other_table".to_vec(), b"zzz".to_vec())]);

    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn header_trailer_and_large_value_crc_corruption_detected() {
    let dir = fresh_dir("crc_all_regions");
    let cfg = StoreConfig {
        max_batch_size: 64,
        o_direct: true,
        l1_compaction_trigger: 0,
        background_worker: false,
    };
    let store = EvmdbDiskStore::open_with_config(&dir, cfg.clone()).unwrap();
    let big = vec![0x42u8; 4_096];
    store.put(1, b"bytecode".to_vec(), big).unwrap();
    let rcpt = store
        .flush_checkpoint(5, H256([5; 32]), H256([5; 32]), 5)
        .unwrap();
    let sid = rcpt.flushed_slab_id.unwrap();
    let spath = slab_path(&dir, sid);

    // 1. Corrupt byte in sector 3 of the multi-sector large entry -> full_crc mismatch on get()!
    {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&spath)
            .unwrap();
        let off = (PAGE_SIZE as u64) + 3 * (SECTOR_SIZE as u64) + 10;
        let mut b = [0u8; 1];
        f.read_exact_at(&mut b, off).unwrap();
        b[0] ^= 0xAA;
        f.write_all_at(&b, off).unwrap();
        f.sync_all().unwrap();
    }
    assert!(matches!(
        store.get(1, b"bytecode"),
        Err(Error::ChecksumMismatch { .. })
    ));
    drop(store);

    // 2. Corrupt slab header byte -> reopen fails with ChecksumMismatch.
    {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&spath)
            .unwrap();
        f.write_all_at(&[0xEE], 32).unwrap();
        f.sync_all().unwrap();
    }
    assert!(matches!(
        EvmdbDiskStore::open_with_config(&dir, cfg),
        Err(Error::ChecksumMismatch { .. })
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deep_fork_promotion_drops_competing_siblings_and_keeps_descendants() {
    let dir = fresh_dir("deep_fork_reorg");
    let store = EvmdbDiskStore::open(&dir).unwrap();
    store.put(0, b"x".to_vec(), b"base".to_vec()).unwrap();

    let f1 = store.create_fork(None).unwrap();
    store
        .put_fork(f1, 0, b"x".to_vec(), Some(b"f1".to_vec()))
        .unwrap();

    let f2_win = store.create_fork(Some(f1)).unwrap();
    store
        .put_fork(f2_win, 0, b"y".to_vec(), Some(b"win".to_vec()))
        .unwrap();

    let f2_lose = store.create_fork(Some(f1)).unwrap();
    store
        .put_fork(f2_lose, 0, b"y".to_vec(), Some(b"lose".to_vec()))
        .unwrap();

    let f3_child = store.create_fork(Some(f2_win)).unwrap();
    store
        .put_fork(f3_child, 0, b"z".to_vec(), Some(b"child".to_vec()))
        .unwrap();

    // Promote f2_win -> merges f1 + f2_win into canonical, drops f2_lose, keeps f3_child.
    store.promote_fork(f2_win).unwrap();

    assert_eq!(store.get(0, b"x").unwrap(), Some(b"f1".to_vec()));
    assert_eq!(store.get(0, b"y").unwrap(), Some(b"win".to_vec()));
    assert_eq!(store.get(0, b"z").unwrap(), None);
    assert_eq!(
        store.get_fork(f3_child, 0, b"y").unwrap(),
        Some(b"win".to_vec())
    );
    assert_eq!(
        store.get_fork(f3_child, 0, b"z").unwrap(),
        Some(b"child".to_vec())
    );
    // Competing sibling f2_lose was automatically discarded on promotion!
    assert!(matches!(
        store.get_fork(f2_lose, 0, b"y"),
        Err(Error::NotFound)
    ));

    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}
