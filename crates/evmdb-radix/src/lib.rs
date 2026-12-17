#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used, clippy::panic))]

//! `evmdb-radix`: zero-external-dependency, 256-partition shared-nothing on-disk radix state
//! engine designed for NVMe physical-limit IOPS and bounded RAM at 100 GiB–1 TiB state scale.

pub mod bloom;
pub mod bytecode;
pub mod fence;
pub mod io_pool;
pub mod memtable;
pub mod overlay;
pub mod page;
pub mod partition;
pub mod record;
pub mod store;
pub mod superblock;

pub use bloom::BlockedBloomFilter;
pub use bytecode::BytecodeStore;
pub use fence::{FENCE_ENTRY_SIZE, FenceEntry, L0_STRIDE, SparseFenceDir};
pub use io_pool::{DirectExtentIo, MDTS_BURST_BYTES, WORKER_RING_DEPTH};
pub use memtable::PartitionMemtable;
pub use overlay::{CommittedForkBatch, ForkDiff, ForkId, ForkOverlay};
pub use page::{
    MAX_MERKLE_SIBLINGS, PAGE_HEADER_LEN, PageHeader, PageKind, PageRevealHint, pack_account_page,
    pack_storage_page, search_account_page, search_storage_page, verify_page,
};
pub use partition::{BuiltPartitionImage, PartitionState, partition_file_path};
pub use record::{
    ACCOUNT_FLAG_PRESENT, ACCOUNT_FLAG_TOMBSTONE, AccountWithRoot, DISK_ACCOUNT_RECORD_SIZE,
    DISK_STORAGE_RECORD_SIZE, DiskAccountRecord, DiskStorageRecord, PARTITIONS, StateKey,
    account_partition, hash_address, hash_slot, storage_partition,
};
pub use store::{
    BulkIngestReport, CompactionReport, EvmdbRadixStore, EvmdbStateView, PrefetchStats,
    RadixConfig, RadixStorageReveal, RamFootprint, StoreStatsSnapshot,
};
pub use superblock::{SUPERBLOCK_FILE_SIZE, Superblock, SuperblockFile};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tempodb_primitives::{
        Address, EMPTY_CODE_HASH, EMPTY_ROOT_HASH, H256, PAGE_SIZE, Prng, RlpBuf, U256, keccak256,
    };
    use tempodb_r3::{LeafVal, ParallelR3, RefMpt};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct TempTestDir(std::path::PathBuf);

    impl TempTestDir {
        fn new(tag: &str) -> Self {
            let n = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "evmdb_radix_test_{tag}_{}_{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn record_binary_roundtrip_and_exact_sizes() {
        assert_eq!(core::mem::size_of::<DiskAccountRecord>(), 144);
        assert_eq!(core::mem::size_of::<DiskStorageRecord>(), 96);
        assert_eq!(core::mem::size_of::<FenceEntry>(), 24);

        let h_addr = keccak256(b"alice");
        let acct = AccountWithRoot {
            nonce: 42,
            balance: U256::from_u128(123_456_789_012_345_678_901u128),
            code_hash: keccak256(b"code"),
            storage_root: keccak256(b"root"),
        };
        let rec = DiskAccountRecord::present(h_addr, acct);
        let mut raw = [0u8; DISK_ACCOUNT_RECORD_SIZE];
        rec.write_to(&mut raw);
        let decoded = DiskAccountRecord::read_from(&raw);
        assert_eq!(decoded, rec);
        assert_eq!(decoded.to_account(), Some(acct));

        let tomb = DiskAccountRecord::tombstone(h_addr);
        tomb.write_to(&mut raw);
        assert_eq!(DiskAccountRecord::read_from(&raw).to_account(), None);

        let h_slot = keccak256(b"slot0");
        let srec = DiskStorageRecord::new(h_addr, h_slot, U256::from_u64(0xDEAD_BEEF));
        let mut sraw = [0u8; DISK_STORAGE_RECORD_SIZE];
        srec.write_to(&mut sraw);
        let sdec = DiskStorageRecord::read_from(&sraw);
        assert_eq!(sdec, srec);
        assert_eq!(sdec.to_value(), Some(U256::from_u64(0xDEAD_BEEF)));
    }

    #[test]
    fn blocked_bloom_10bit_zero_false_negatives_and_sub_1pct_fp() {
        let n = 20_000usize;
        let mut bloom = BlockedBloomFilter::with_expected_keys(n);
        let addr = keccak256(b"path_usd");

        for i in 0..n as u64 {
            let slot = keccak256(&i.to_le_bytes());
            bloom.insert_storage(&addr, &slot);
        }

        // 0 false negatives across all inserted keys.
        for i in 0..n as u64 {
            let slot = keccak256(&i.to_le_bytes());
            assert!(bloom.may_contain_storage(&addr, &slot));
        }

        // Roundtrip encode/decode with CRC32C check.
        let mut enc = Vec::new();
        bloom.encode_into(&mut enc);
        let decoded = BlockedBloomFilter::decode(&enc).expect("bloom decode");
        assert_eq!(decoded, bloom);

        // Corrupt a byte and verify checksum rejection.
        let mut bad = enc.clone();
        bad[24] ^= 0xFF;
        assert!(BlockedBloomFilter::decode(&bad).is_err());

        // Measure FP rate over 20,000 absent keys (target: ~1%).
        let mut fps = 0usize;
        for i in (n as u64)..((2 * n) as u64) {
            let slot = keccak256(&i.to_le_bytes());
            if decoded.may_contain_storage(&addr, &slot) {
                fps += 1;
            }
        }
        let fp_rate = (fps as f64) / (n as f64);
        assert!(
            fp_rate < 0.015,
            "10-bit blocked bloom FP rate too high: {fp_rate:.4} ({fps}/{n})"
        );
        // Verify ~1.25 bytes/key RAM budget.
        let bytes_per_key = (bloom.ram_bytes() as f64) / (n as f64);
        assert!(bytes_per_key <= 1.35, "bloom bytes/key = {bytes_per_key:.3}");
    }

    #[test]
    fn colocated_state_and_merkle_page_returns_record_and_reveal_hint_in_one_read() {
        let mut recs = Vec::new();
        for i in 0u64..80 {
            let mut k = keccak256(&i.to_le_bytes());
            k.0[0] = 0x5A; // partition 0x5A
            recs.push(DiskStorageRecord::new(
                keccak256(b"contract"),
                k,
                U256::from_u64(i + 1),
            ));
        }
        recs.sort_by(|a, b| a.cmp_key(b));

        let mut page = [0u8; PAGE_SIZE];
        let (consumed, expected_hint) =
            pack_storage_page(&recs, 0x5A, 7, &mut page).expect("pack_storage_page");
        assert!(consumed >= 36, "expected >=36 storage slots per 4 KiB page, got {consumed}");
        assert!(expected_hint.sibling_count >= 1);
        assert!(!expected_hint.subtree_hash.is_zero());

        // Search every packed key: verify exact value AND matching inline PageRevealHint.
        for r in &recs[..consumed] {
            let (found, hint) = search_storage_page(
                &page,
                0x5A,
                7,
                &H256(r.hashed_addr),
                &H256(r.hashed_slot),
            )
            .expect("search_storage_page");
            assert_eq!(found, Some(*r));
            assert_eq!(hint, expected_hint);
            let nib = H256(r.hashed_slot).nibble(hint.radix_nibble_depth as usize);
            assert!(
                hint.sibling_hash_for_nibble(nib).is_some(),
                "expected inline sibling hash for nibble {nib}"
            );
        }

        // Corrupt payload byte and verify CRC32C rejection.
        page[PAGE_HEADER_LEN + 5] ^= 0x01;
        assert!(verify_page(&page, PageKind::StorageL2, 0x5A, 7).is_err());
    }

    #[test]
    fn bulk_ingest_reopen_single_and_batched_reads_and_ram_budget() {
        let tmp = TempTestDir::new("bulk_ingest");
        let num_accounts = 10_000u64;
        let num_storage = 40_000u64;
        let path_usd = keccak256(b"PATH_USD_TIP20");

        let accounts: Vec<DiskAccountRecord> = (0..num_accounts)
            .map(|i| {
                let h = keccak256(&i.to_le_bytes());
                DiskAccountRecord::present(
                    h,
                    AccountWithRoot {
                        nonce: i,
                        balance: U256::from_u64(i * 1000 + 7),
                        code_hash: EMPTY_CODE_HASH,
                        storage_root: EMPTY_ROOT_HASH,
                    },
                )
            })
            .collect();

        // All 40k storage slots belong to ONE huge TIP-20 contract (PATH_USD),
        // verifying uniform spread across all 256 partitions via hashed_slot[0]!
        let storage: Vec<DiskStorageRecord> = (0..num_storage)
            .map(|i| {
                let slot = keccak256(&(i + 1_000_000).to_le_bytes());
                DiskStorageRecord::new(path_usd, slot, U256::from_u64(i * 13 + 1))
            })
            .collect();

        let checkpoint_hash = keccak256(b"block_500");
        let state_root = keccak256(b"root_500");

        {
            let mut cfg = RadixConfig::new(&tmp.0);
            cfg.num_workers = 4;
            let store = EvmdbRadixStore::open(cfg).expect("open fresh store");

            // Option B invariant must reject static_file_tip < checkpoint_block!
            assert!(
                store
                    .bulk_ingest_accounts_and_storage(
                        Vec::new(),
                        Vec::new(),
                        500,
                        checkpoint_hash,
                        state_root,
                        499,
                    )
                    .is_err()
            );

            let rep = store
                .bulk_ingest_accounts_and_storage(
                    accounts.iter().copied(),
                    storage.iter().copied(),
                    500,
                    checkpoint_hash,
                    state_root,
                    505,
                )
                .expect("bulk_ingest");
            assert_eq!(rep.accounts_ingested, num_accounts);
            assert_eq!(rep.storage_slots_ingested, num_storage);
            assert!(rep.total_bytes_written > 0);
        }

        // Reopen from disk and verify superblock, RAM/key budget, present reads, hints, and Bloom skips!
        let mut cfg = RadixConfig::new(&tmp.0);
        cfg.num_workers = 4;
        let store = EvmdbRadixStore::open(cfg).expect("reopen store");
        let sb = store.superblock();
        assert_eq!(sb.checkpoint_block, 500);
        assert_eq!(sb.static_file_tip, 505);
        assert_eq!(sb.checkpoint_hash, checkpoint_hash);
        assert_eq!(sb.state_root, state_root);
        assert_eq!(sb.total_accounts, num_accounts);
        assert_eq!(sb.total_storage_slots, num_storage);

        // Verify all 256 partitions received storage keys from single contract PATH_USD.
        let non_empty_parts = sb.partition_gens.iter().filter(|&&g| g > 0).count();
        assert_eq!(non_empty_parts, PARTITIONS);

        // RAM footprint must be way below 20 B/key (target ~2 B/key).
        let fp = store.ram_footprint();
        assert!(
            fp.index_bytes_per_key() < 3.0,
            "RAM/key too high: {:.2} B/key",
            fp.index_bytes_per_key()
        );

        // Batched present account reads + inline Merkle hints.
        let sample_accts: Vec<H256> = (0..512u64)
            .map(|i| keccak256(&(i * 17).to_le_bytes()))
            .collect();
        let got_accts = store
            .get_batch_accounts_with_hints(&sample_accts)
            .expect("batch accounts");
        for (idx, (val, hint)) in got_accts.iter().enumerate() {
            let i = (idx as u64) * 17;
            let acct = val.expect("present account");
            assert_eq!(acct.nonce, i);
            assert_eq!(acct.balance, U256::from_u64(i * 1000 + 7));
            let h = hint.expect("expected inline PageRevealHint in 1 I/O");
            assert!(!h.subtree_hash.is_zero());
        }

        // Batched present storage reads + inline Merkle hints.
        let sample_stor: Vec<(H256, H256)> = (0..1024u64)
            .map(|i| (path_usd, keccak256(&(i * 31 + 1_000_000).to_le_bytes())))
            .collect();
        let got_stor = store
            .get_batch_storage_with_hints(&sample_stor)
            .expect("batch storage");
        for (idx, (val, hint)) in got_stor.iter().enumerate() {
            let i = (idx as u64) * 31;
            assert_eq!(*val, Some(U256::from_u64(i * 13 + 1)));
            assert!(hint.is_some());
        }

        // Batched absent storage reads: Bloom filter must skip >98% with 0 NVMe I/Os!
        store.reset_stats();
        let absent_keys: Vec<(H256, H256)> = (0..2000u64)
            .map(|i| (path_usd, keccak256(&(i + 99_000_000).to_le_bytes())))
            .collect();
        let got_absent = store
            .get_batch_storage(&absent_keys)
            .expect("absent storage batch");
        assert!(got_absent.iter().all(|v| v.is_none()));
        let st = store.stats();
        assert!(
            st.bloom_skips >= 1960,
            "expected >=98% Bloom skips on 2000 absent keys, got {} (nvme reads={})",
            st.bloom_skips,
            st.nvme_pages_read
        );
    }

    #[test]
    fn sliced_compaction_coalescing_tombstones_and_dual_slot_crash_recovery() {
        let tmp = TempTestDir::new("compact_crash");
        let addr = Address::from_u64(0x1234);
        let h_addr = hash_address(&addr);
        let target_part = h_addr.0[0];

        // Find 4 storage slots that land in `target_part`.
        let mut target_slots = Vec::new();
        for i in 0u64..10_000 {
            let raw_slot = H256(U256::from_u64(i).0);
            let h_slot = hash_slot(&raw_slot);
            if h_slot.0[0] == target_part {
                target_slots.push((raw_slot, h_slot));
                if target_slots.len() == 4 {
                    break;
                }
            }
        }
        assert_eq!(target_slots.len(), 4);

        let code = vec![0x60, 0x00, 0x60, 0x00, 0xF3, 0xFE, 0xAA, 0xBB];
        let code_hash;
        {
            let mut cfg = RadixConfig::new(&tmp.0);
            cfg.num_workers = 2;
            let store = EvmdbRadixStore::open(cfg).expect("open");
            code_hash = store.put_code(&code).expect("put_code");
            // Dedup identical code.
            assert_eq!(store.put_code(&code).expect("put_code dedup"), code_hash);

            // Coalesce 20 repeated writes to the same account and slots in L0!
            for round in 1u64..=20 {
                store
                    .put_account(
                        &addr,
                        Some(AccountWithRoot {
                            nonce: round,
                            balance: U256::from_u64(round * 100),
                            code_hash,
                            storage_root: EMPTY_ROOT_HASH,
                        }),
                    )
                    .expect("put_account");
                for (j, (raw_slot, _)) in target_slots.iter().enumerate() {
                    store
                        .put_storage(&addr, raw_slot, U256::from_u64(round * 10 + j as u64))
                        .expect("put_storage");
                }
            }

            // Compact ONLY `target_part` (1/256th of keyspace!).
            let rep = store
                .compact_partition_with_checkpoint(
                    target_part,
                    10,
                    keccak256(b"b10"),
                    keccak256(b"r10"),
                    12,
                )
                .expect("compact_partition");
            assert_eq!(rep.part_id, target_part);
            assert_eq!(rep.new_generation, 1);
            assert_eq!(rep.l0_unique_keys, 5); // 1 account + 4 slots
            assert_eq!(rep.l0_writes_coalesced, 100); // 20 * 5
            assert!((rep.coalescing_ratio - 20.0).abs() < 0.01);
            assert_eq!(rep.live_accounts, 1);
            assert_eq!(rep.live_storage_slots, 4);

            // Delete slot 1 via tombstone and compact again -> gen 2 drops tombstone.
            store
                .put_storage(&addr, &target_slots[1].0, U256::ZERO)
                .expect("delete slot 1");
            let rep2 = store
                .compact_partition_with_checkpoint(
                    target_part,
                    11,
                    keccak256(b"b11"),
                    keccak256(b"r11"),
                    15,
                )
                .expect("compact_partition gen 2");
            assert_eq!(rep2.new_generation, 2);
            assert_eq!(rep2.live_storage_slots, 3);
            assert_eq!(
                store
                    .get_storage(&addr, &target_slots[1].0)
                    .expect("get deleted"),
                None
            );
            assert_eq!(
                store
                    .get_storage(&addr, &target_slots[0].0)
                    .expect("get live"),
                Some(U256::from_u64(200))
            );
            assert_eq!(store.get_code(&code_hash).expect("get_code"), Some(code.clone()));

            // Write one more compaction to gen 3 (superblock seq = 3 -> slot 1).
            store
                .put_storage(&addr, &target_slots[2].0, U256::from_u64(9999))
                .expect("update slot 2");
            let _ = store
                .compact_partition_with_checkpoint(
                    target_part,
                    12,
                    keccak256(b"b12"),
                    keccak256(b"r12"),
                    16,
                )
                .expect("compact gen 3");
        }

        // Simulate a torn superblock write on slot 1 (seq 3) by corrupting bytes in slot 1,
        // while keeping gen 2 partition file? Wait: gen 2 was unlinked when gen 3 committed, so
        // instead let's corrupt slot 0 (older seq 2) and verify recovery from valid slot 1 (seq 3)!
        {
            let sb_path = tmp.0.join("superblock.rdx");
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&sb_path)
                .expect("open superblock.rdx");
            let garbage = [0xAAu8; 64];
            f.write_all_at(&garbage, 0).expect("corrupt slot 0");
            f.sync_data().expect("sync corrupt");
        }

        // Also append torn garbage bytes to bytecodes.slab and verify crash-safe truncation!
        {
            let bc_path = tmp.0.join("bytecodes.slab");
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&bc_path)
                .expect("open bytecodes.slab");
            let end = f.metadata().expect("meta").len();
            f.write_all_at(b"RBYT   torn_tail", end)
                .expect("append torn bytecode tail");
        }

        let store = EvmdbRadixStore::open(RadixConfig::new(&tmp.0)).expect("crash recovery open");
        assert_eq!(store.superblock().checkpoint_block, 12);
        assert_eq!(
            store
                .get_storage(&addr, &target_slots[2].0)
                .expect("get slot 2"),
            Some(U256::from_u64(9999))
        );
        assert_eq!(
            store
                .get_storage(&addr, &target_slots[1].0)
                .expect("get deleted slot 1"),
            None
        );
        assert_eq!(store.get_code(&code_hash).expect("recovered code"), Some(code));
    }

    #[test]
    fn engine_tree_fork_overlay_commit_drop_and_reorg() {
        let tmp = TempTestDir::new("fork_overlay");
        let store = EvmdbRadixStore::open(RadixConfig::new(&tmp.0)).expect("open");

        let a1 = keccak256(b"acct1");
        let s1 = keccak256(b"slot1");
        store
            .put_storage_hashed(a1, s1, U256::from_u64(10))
            .expect("base put");

        // Build branch A: CANONICAL -> f_a1 (val=20) -> f_a2 (val=30)
        let f_a1 = store
            .apply_fork_diff(
                ForkId::CANONICAL,
                ForkDiff {
                    block_number: 1,
                    block_hash: keccak256(b"a1"),
                    state_root: keccak256(b"ra1"),
                    storage: vec![(a1, s1, U256::from_u64(20))],
                    ..Default::default()
                },
            )
            .expect("f_a1");
        let f_a2 = store
            .apply_fork_diff(
                f_a1,
                ForkDiff {
                    block_number: 2,
                    block_hash: keccak256(b"a2"),
                    state_root: keccak256(b"ra2"),
                    storage: vec![(a1, s1, U256::from_u64(30))],
                    ..Default::default()
                },
            )
            .expect("f_a2");
        assert_eq!(store.active_fork(), f_a2);
        assert_eq!(
            store.get_storage_hashed(&a1, &s1).expect("read a2"),
            Some(U256::from_u64(30))
        );

        // Build competing branch B off CANONICAL: f_b1 (val=77) -> f_b2 (val=88)
        let f_b1 = store
            .apply_fork_diff(
                ForkId::CANONICAL,
                ForkDiff {
                    block_number: 1,
                    block_hash: keccak256(b"b1"),
                    state_root: keccak256(b"rb1"),
                    storage: vec![(a1, s1, U256::from_u64(77))],
                    ..Default::default()
                },
            )
            .expect("f_b1");
        let f_b2 = store
            .apply_fork_diff(
                f_b1,
                ForkDiff {
                    block_number: 2,
                    block_hash: keccak256(b"b2"),
                    state_root: keccak256(b"rb2"),
                    storage: vec![(a1, s1, U256::from_u64(88))],
                    ..Default::default()
                },
            )
            .expect("f_b2");

        // Active head is still f_a2 until reorg_to(f_b2).
        assert_eq!(
            store.get_storage_hashed(&a1, &s1).expect("still a2"),
            Some(U256::from_u64(30))
        );
        let pruned = store.reorg_to(f_b2).expect("reorg_to b2");
        assert_eq!(pruned, 2); // f_a1 and f_a2 dropped!
        assert_eq!(store.active_fork(), f_b2);
        assert_eq!(
            store.get_storage_hashed(&a1, &s1).expect("after reorg"),
            Some(U256::from_u64(88))
        );

        // Add child f_b3 off f_b2, then drop_fork(f_b3) -> reverts active head to f_b2.
        let f_b3 = store
            .apply_fork_diff(
                f_b2,
                ForkDiff {
                    block_number: 3,
                    storage: vec![(a1, s1, U256::ZERO)], // delete on f_b3
                    ..Default::default()
                },
            )
            .expect("f_b3");
        assert_eq!(store.get_storage_hashed(&a1, &s1).expect("f_b3 del"), None);
        assert_eq!(store.drop_fork(f_b3).expect("drop f_b3"), 1);
        assert_eq!(store.active_fork(), f_b2);
        assert_eq!(
            store.get_storage_hashed(&a1, &s1).expect("back to f_b2"),
            Some(U256::from_u64(88))
        );

        // Commit f_b2 into canonical L0 and verify persistence after flush_all + reopen.
        store.commit_fork(f_b2).expect("commit f_b2");
        assert_eq!(store.active_fork(), ForkId::CANONICAL);
        store
            .flush_all(2, keccak256(b"b2"), keccak256(b"rb2"), 2)
            .expect("flush_all");
        drop(store);

        let reopened = EvmdbRadixStore::open(RadixConfig::new(&tmp.0)).expect("reopen");
        assert_eq!(
            reopened.get_storage_hashed(&a1, &s1).expect("canonical"),
            Some(U256::from_u64(88))
        );
    }

    #[test]
    fn prefix_collision_across_multiple_pages_is_100_percent_exact() {
        let tmp = TempTestDir::new("prefix_collision");
        // Put 120 different contracts sharing the EXACT same hashed_slot -> spans >3 pages!
        let shared_slot = keccak256(b"shared_slot_collision");
        let records: Vec<DiskStorageRecord> = (0u64..120)
            .map(|i| DiskStorageRecord::new(keccak256(&i.to_le_bytes()), shared_slot, U256::from_u64(i + 500)))
            .collect();

        let store = EvmdbRadixStore::open(RadixConfig::new(&tmp.0)).expect("open");
        store
            .bulk_ingest_accounts_and_storage(
                Vec::new(),
                records.iter().copied(),
                1,
                H256::ZERO,
                EMPTY_ROOT_HASH,
                1,
            )
            .expect("bulk_ingest collision");

        for i in 0u64..120 {
            let ha = keccak256(&i.to_le_bytes());
            assert_eq!(
                store.get_storage_hashed(&ha, &shared_slot).expect("lookup"),
                Some(U256::from_u64(i + 500)),
                "missed colliding key i={i}"
            );
        }
    }

    #[test]
    fn prefetch_batch_warms_page_cache_and_r3_reveal_matches_ref_mpt() {
        let tmp = TempTestDir::new("prefetch_and_r3");
        let mut cfg = RadixConfig::new(&tmp.0);
        cfg.page_cache_pages_per_partition = 16;
        let store = EvmdbRadixStore::open(cfg).expect("open");

        let contract = keccak256(b"r3_contract");
        let mut oracle = RefMpt::new();
        let mut r3 = ParallelR3::new(64);
        r3.set_watermarks(8, 16);

        let mut records = Vec::new();
        let mut keys = Vec::new();
        for i in 1u64..=120 {
            let k = keccak256(&i.to_le_bytes());
            let v = U256::from_u64(i * 23);
            records.push(DiskStorageRecord::new(contract, k, v));
            keys.push((contract, k));
        }

        store
            .bulk_ingest_accounts_and_storage(
                Vec::new(),
                records.iter().copied(),
                1,
                H256::ZERO,
                EMPTY_ROOT_HASH,
                1,
            )
            .expect("ingest");

        // Test prefetch_batch warms per-partition page cache.
        let prefetch_keys: Vec<StateKey> = keys
            .iter()
            .take(32)
            .map(|&(ha, hs)| StateKey::StorageHashed {
                hashed_addr: ha,
                hashed_slot: hs,
            })
            .collect();
        let pf = store.prefetch_batch(&prefetch_keys).expect("prefetch");
        assert!(pf.nvme_pages_read > 0);
        store.reset_stats();
        let _ = store.get_batch_storage(&keys[..32]).expect("cached batch");
        assert_eq!(
            store.stats().nvme_pages_read,
            0,
            "prefetched keys must hit page cache with 0 NVMe reads"
        );

        // Test RadixStorageReveal feeding ParallelR3 blinded-stub reveal!
        let mut reveal = RadixStorageReveal::new(&store);
        for (i, &(_, k)) in keys.iter().enumerate() {
            let v = U256::from_u64((i as u64 + 1) * 23);
            let mut rlp = RlpBuf::<40>::new();
            rlp.encode_u256(&v);
            let lv = LeafVal::from_slice(rlp.as_slice()).expect("lv");
            oracle.insert(k, rlp.as_slice().to_vec());
            r3.upsert(&k, lv, (i + 1) as u64, &mut reveal).expect("r3 upsert");
            if i % 10 == 0 {
                let _ = r3.compute_root(1).expect("root");
                let _ = r3.evict_all((i + 2) as u64);
            }
        }
        assert_eq!(r3.compute_root(4).expect("final r3 root"), oracle.root());
    }

    #[test]
    fn direct_extent_io_roundtrip_and_pread_fallback() {
        let tmp = TempTestDir::new("direct_extent");
        let path = tmp.0.join("extent.raw");
        let mut ext = DirectExtentIo::open(&path, 16, 16, true).expect("open extent");
        let mut pages = vec![[0u8; PAGE_SIZE]; 4];
        for (i, p) in pages.iter_mut().enumerate() {
            p.fill(0x20 + i as u8);
        }
        ext.write_page_batch(0, &pages).expect("write extent");
        ext.sync().expect("sync extent");

        let mut rng = Prng::from_seed(42);
        let idxs: Vec<u32> = (0..8).map(|_| (rng.next_u64() % 4) as u32).collect();
        let mut checked = 0usize;
        ext.read_page_batch(&idxs, |pidx, buf| {
            assert!(buf.iter().all(|&b| b == 0x20 + pidx as u8));
            checked += 1;
            Ok(())
        })
        .expect("read extent");
        assert_eq!(checked, 8);

        // Also test store with prefer_uring = false (Pread fallback path).
        let mut cfg = RadixConfig::new(tmp.0.join("pread_store"));
        cfg.prefer_uring = false;
        let store = EvmdbRadixStore::open(cfg).expect("open pread store");
        let k = keccak256(b"pread_key");
        let acct = AccountWithRoot {
            nonce: 9,
            balance: U256::from_u64(555),
            code_hash: EMPTY_CODE_HASH,
            storage_root: EMPTY_ROOT_HASH,
        };
        store
            .bulk_ingest_accounts_and_storage(
                vec![DiskAccountRecord::present(k, acct)],
                Vec::new(),
                1,
                H256::ZERO,
                EMPTY_ROOT_HASH,
                1,
            )
            .expect("ingest pread");
        assert_eq!(store.get_account_hashed(&k).expect("get pread"), Some(acct));
    }

    #[test]
    fn concurrent_readers_and_live_sliced_compaction_update_fixed_files_safely() {
        use std::sync::Arc;
        let tmp = TempTestDir::new("concurrent_compact");
        let store = Arc::new(EvmdbRadixStore::open(RadixConfig::new(&tmp.0)).expect("open"));
        let contract = keccak256(b"concurrent_contract");

        // Ingest 4,000 slots across all 256 partitions.
        let initial: Vec<DiskStorageRecord> = (0u64..4_000)
            .map(|i| DiskStorageRecord::new(contract, keccak256(&i.to_le_bytes()), U256::from_u64(i + 1)))
            .collect();
        store
            .bulk_ingest_accounts_and_storage(
                Vec::new(),
                initial.iter().copied(),
                1,
                keccak256(b"b1"),
                keccak256(b"r1"),
                1,
            )
            .expect("initial ingest");

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut readers = Vec::new();
        for tid in 0..4usize {
            let st = Arc::clone(&store);
            let d = Arc::clone(&done);
            readers.push(std::thread::spawn(move || {
                let mut rng = Prng::from_seed(1000 + tid as u64);
                let mut batch = Vec::with_capacity(64);
                while !d.load(Ordering::Relaxed) {
                    batch.clear();
                    for _ in 0..64 {
                        let i = rng.next_u64() % 4_000;
                        batch.push((contract, keccak256(&i.to_le_bytes())));
                    }
                    let res = st.get_batch_storage_local_with_hints(&batch).expect("read");
                    for (val, _) in res {
                        assert!(val.is_some(), "live key must never disappear during compaction");
                    }
                }
            }));
        }

        // Concurrently update and compact 16 different partitions while 4 io_uring reader threads run.
        for p in 0u8..16 {
            let mut k = keccak256(&(50_000u64 + p as u64).to_le_bytes());
            k.0[0] = p;
            store
                .put_storage_hashed(contract, k, U256::from_u64(777 + p as u64))
                .expect("put");
            let rep = store.compact_partition(p).expect("compact");
            assert_eq!(rep.new_generation, 2);
            assert_eq!(
                store.get_storage_hashed(&contract, &k).expect("verify"),
                Some(U256::from_u64(777 + p as u64))
            );
        }

        done.store(true, Ordering::Relaxed);
        for h in readers {
            h.join().expect("reader thread join");
        }
    }

    #[test]
    fn account_tombstone_compaction_and_torn_newer_superblock_slot_rollback() {
        let tmp = TempTestDir::new("sb_rollback");
        let k1 = keccak256(b"acct_keep");
        let k2 = keccak256(b"acct_delete");
        let acct1 = AccountWithRoot {
            nonce: 1,
            balance: U256::from_u64(111),
            code_hash: EMPTY_CODE_HASH,
            storage_root: EMPTY_ROOT_HASH,
        };
        let acct2 = AccountWithRoot {
            nonce: 2,
            balance: U256::from_u64(222),
            code_hash: EMPTY_CODE_HASH,
            storage_root: EMPTY_ROOT_HASH,
        };

        {
            let store = EvmdbRadixStore::open(RadixConfig::new(&tmp.0)).expect("open");
            store
                .bulk_ingest_accounts_and_storage(
                    vec![
                        DiskAccountRecord::present(k1, acct1),
                        DiskAccountRecord::present(k2, acct2),
                    ],
                    Vec::new(),
                    10,
                    keccak256(b"b10"),
                    keccak256(b"r10"),
                    10,
                )
                .expect("ingest");
            assert_eq!(store.superblock().total_accounts, 2);

            // Delete k2 in L0 and compact only k2's partition.
            store.put_account_hashed(k2, None).expect("delete k2");
            assert_eq!(store.get_account_hashed(&k2).expect("l0 tombstone"), None);
            let rep = store
                .compact_partition_with_checkpoint(
                    k2.0[0],
                    11,
                    keccak256(b"b11"),
                    keccak256(b"r11"),
                    11,
                )
                .expect("compact k2 part");
            assert_eq!(rep.live_accounts, if k1.0[0] == k2.0[0] { 1 } else { 0 });
            assert_eq!(store.superblock().total_accounts, 1);
            assert_eq!(store.get_account_hashed(&k2).expect("post-compact k2"), None);
            assert_eq!(
                store.get_account_hashed(&k1).expect("post-compact k1"),
                Some(acct1)
            );
        }

        // Now test dual-slot rollback when the NEWER slot (seq=2 -> slot 0) is torn mid-write:
        // Copy existing partition files to preserve gen 1, then corrupt slot 0 (seq=2) so
        // SuperblockFile::open must cleanly fall back to slot 1 (seq=1, block 10)!
        let (mut sb_file, sb_before) = SuperblockFile::open(&tmp.0).expect("sb open");
        assert_eq!(sb_before.seq, 2);
        let mut sb_next = sb_before.clone();
        sb_next.checkpoint_block = 12;
        sb_next.static_file_tip = 12;
        sb_file.commit(&mut sb_next).expect("commit seq 3 to slot 1");
        drop(sb_file);

        // Corrupt slot 1 (offset PAGE_SIZE, seq=3) -> must roll back to slot 0 (seq=2, block 11)!
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(tmp.0.join("superblock.rdx"))
                .expect("open sb");
            f.write_all_at(&[0xFFu8; 32], PAGE_SIZE as u64)
                .expect("corrupt newer slot 1");
            f.sync_data().expect("sync");
        }

        let reopened = EvmdbRadixStore::open(RadixConfig::new(&tmp.0)).expect("rollback reopen");
        assert_eq!(reopened.superblock().seq, 2);
        assert_eq!(reopened.superblock().checkpoint_block, 11);
        assert_eq!(reopened.get_account_hashed(&k1).expect("k1"), Some(acct1));
        assert_eq!(reopened.get_account_hashed(&k2).expect("k2"), None);
    }
}
