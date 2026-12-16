#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod alloc;
pub mod codec;
pub mod compact_dir;
pub mod index;
pub mod l1;
pub mod machine;
pub mod page;
pub mod superblock;

pub use compact_dir::{
    COMPACT_ENTRY_BYTES, CompactDir, CompactDirEntry, PAGES_PER_SUPERBLOCK, SUPERBLOCK_BYTES,
    compact_fence_prefix,
};
pub use l1::{
    L1_BLOCK_HEADER_LEN, L1_BLOCK_MAGIC, L1_RECORD_FIXED_LEN, L1_RECORD_MAX_LEN, L1Bloom,
    L1BuildStats, L1LookupStats, L1Record, L1SortedRun, SUBPAGE_HEADER_LEN, SUBPAGE_MAGIC,
    SubPageReader, build_subpage,
};
pub use machine::{SuperblockCanaries, SuperblockMachine, SuperblockState};

pub use alloc::PageAllocator;
pub use codec::{
    ACCOUNT_ENCODED_LEN, decode_account, decode_slot_value, encode_account, encode_slot_value,
};
pub use index::{
    INDEX_ENTRY_BYTES, IndexEntry, MANIFEST_ENTRIES_PER_PAGE, PageIndex, decode_manifest_page,
    encode_manifest_page,
};
pub use page::{
    BuiltPageMeta, PAGE_HEADER_LEN, PAGE_MAGIC, PageBuilder, PageHeader, PageKind, PageReader,
    bloom_mask_for_key, bloom_may_contain, compute_page_crc,
};
pub use superblock::{
    FIRST_DATA_PAGE, MAX_SLICES, SUPERBLOCK_MAGIC, SUPERBLOCK_VERSION, SliceMeta, Superblock,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_primitives::{Account, Address, H256, PAGE_SIZE, StaticVec, U256, keccak256};

    #[test]
    fn page_build_read_and_crc_detection() {
        let mut buf = [0u8; PAGE_SIZE];
        let mut keys = Vec::new();
        for i in 0u64..40 {
            keys.push(keccak256(&i.to_le_bytes()));
        }
        keys.sort();

        let mut builder = PageBuilder::new(&mut buf, PageKind::Fs, 3, 7, H256::ZERO);
        let mut inserted = 0usize;
        for (i, &k) in keys.iter().enumerate() {
            let mut vbuf = [0u8; 32];
            let v = encode_slot_value(&U256::from_u64((i as u64) + 1), &mut vbuf);
            if builder.push(k, v) {
                inserted += 1;
            }
        }
        assert_eq!(inserted, 40);
        let meta = builder.finish();
        assert_eq!(meta.count, 40);

        let reader = PageReader::open(&buf, true).expect("valid page");
        for (i, &k) in keys.iter().enumerate() {
            let v = reader.get(&k).expect("get").expect("present");
            assert_eq!(
                decode_slot_value(v).expect("dec"),
                U256::from_u64((i as u64) + 1)
            );
        }
        let absent = keccak256(b"definitely-absent");
        assert_eq!(reader.get(&absent).expect("absent"), None);

        buf[200] ^= 0x04;
        assert!(matches!(
            PageReader::open(&buf, true),
            Err(tempodb_primitives::Error::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn superblock_and_manifest_roundtrip_and_double_buffered_index() {
        let mut sb = Superblock::new_empty(16, 1024);
        sb.generation = 5;
        sb.block_num = 42;
        sb.state_root = keccak256(b"root42");
        sb.slices[2] = SliceMeta {
            manifest_page: 11,
            merged_block: 40,
            page_count: 3,
            key_count: 90,
        };
        let mut p = [0u8; PAGE_SIZE];
        sb.encode(&mut p);
        let dec = Superblock::decode(&p, true).expect("decode sb");
        assert_eq!(dec, sb);
        assert_eq!(dec.target_page_id(), 1);

        let acc_key = keccak256(Address::from_u64(99).as_bytes());
        let entry = IndexEntry {
            kind: PageKind::Fa,
            page_id: 22,
            owner: H256::ZERO,
            key_low: acc_key,
            key_high: acc_key,
            bloom: bloom_mask_for_key(&acc_key),
        };
        let mut mp = [0u8; PAGE_SIZE];
        let s = H256::slice_for(&H256::ZERO, &acc_key, 16);
        encode_manifest_page(&mut mp, s, 5, 0, &[entry]);
        let mut out = StaticVec::with_capacity(64, "test_manifest");
        let next = decode_manifest_page(&mp, true, &mut out).expect("decode manifest");
        assert_eq!(next, 0);
        assert_eq!(out.as_slice(), &[entry]);

        let mut idx = PageIndex::new(16, 64);
        assert_eq!(idx.lookup(PageKind::Fa, &H256::ZERO, &acc_key), None);
        idx.stage_slice(s, out.as_slice()).expect("stage");
        assert_eq!(idx.lookup(PageKind::Fa, &H256::ZERO, &acc_key), None);
        idx.publish_slice(s);
        assert_eq!(idx.lookup(PageKind::Fa, &H256::ZERO, &acc_key), Some(22));

        let mut acc_buf = [0u8; ACCOUNT_ENCODED_LEN];
        let acc = Account {
            nonce: 7,
            balance: U256::from_u64(12345),
            storage_root: keccak256(b"sr"),
            code_hash: keccak256(b"ch"),
        };
        encode_account(&acc, &mut acc_buf);
        assert_eq!(decode_account(&acc_buf).expect("dec acc"), acc);
    }

    #[test]
    fn page_allocator_protects_active_until_commit() {
        let mut a = PageAllocator::new(8);
        let p1 = a.alloc_page().expect("p1");
        let p2 = a.alloc_page().expect("p2");
        assert_ne!(p1, p2);
        a.commit_generation();
        a.defer_free(p1);
        let mut got = Vec::new();
        while let Ok(p) = a.alloc_page() {
            assert_ne!(p, p1);
            got.push(p);
        }
        assert_eq!(got.len(), 4);
        a.commit_generation();
        assert_eq!(a.alloc_page().expect("reclaimed"), p1);
    }

    #[test]
    fn l1_bloom_false_positive_rate_under_1_5_percent() {
        const N_KEYS: usize = 2_000;
        const N_PROBES: usize = 20_000;

        let owner = keccak256(b"bloom-owner");
        let mut bloom = L1Bloom::with_key_capacity(N_KEYS);
        assert!(bloom.byte_len() >= (N_KEYS * 10) / 8);

        for i in 0..N_KEYS {
            let k = keccak256(&(i as u64).to_le_bytes());
            bloom.insert(&owner, &k);
        }
        // Zero false negatives.
        for i in 0..N_KEYS {
            let k = keccak256(&(i as u64).to_le_bytes());
            assert!(bloom.may_contain(&owner, &k));
        }
        // Measure FP rate on disjoint keys.
        let mut fp = 0usize;
        for i in 0..N_PROBES {
            let tag = (i as u64) + 1_000_000;
            let k = keccak256(&tag.to_le_bytes());
            if bloom.may_contain(&owner, &k) {
                fp += 1;
            }
        }
        let fp_rate = (fp as f64) / (N_PROBES as f64);
        assert!(
            fp_rate < 0.015,
            "expected L1Bloom FP rate < 1.5%, got {:.3}% ({fp}/{N_PROBES})",
            fp_rate * 100.0
        );

        bloom.clear();
        let k0 = keccak256(&0u64.to_le_bytes());
        assert!(!bloom.may_contain(&owner, &k0));
    }

    #[test]
    fn l1_sorted_run_dedup_and_tip5_expiry_sweep() {
        let owner = keccak256(b"tip5-owner");
        let k_immortal = keccak256(b"immortal");
        let k_expired = keccak256(b"expired");
        let k_boundary = keccak256(b"boundary");
        let k_future = keccak256(b"future");
        let k_refreshed = keccak256(b"refreshed");
        let k_deleted = keccak256(b"deleted");

        let mk_val = |v: u8| -> [u8; 32] {
            let mut b = [0u8; 32];
            b[0] = v;
            b
        };

        let mut input = vec![
            // Earlier expired record for k_refreshed, superseded later by future epoch.
            L1Record::new_put(owner, k_refreshed, mk_val(1), 1, 5),
            L1Record::new_put(owner, k_expired, mk_val(2), 1, 9),
            L1Record::new_put(owner, k_immortal, mk_val(3), 1, 0),
            L1Record::new_put(owner, k_boundary, mk_val(4), 1, 10),
            L1Record::new_put(owner, k_future, mk_val(5), 1, 11),
            // Duplicate update for k_immortal: latest (val=33) must win.
            L1Record::new_put(owner, k_immortal, mk_val(33), 1, 0),
            // Refresh k_refreshed to epoch 25 so it survives current_epoch=10.
            L1Record::new_put(owner, k_refreshed, mk_val(99), 1, 25),
            L1Record::new_delete(owner, k_deleted, 0),
        ];

        let mut run = L1SortedRun::with_capacity(64);
        let stats = run
            .build_from_unsorted(&mut input, 10, true)
            .expect("build with expiry");
        assert_eq!(stats.input_records, 8);
        assert_eq!(stats.expired_dropped, 2); // k_expired (9) and k_boundary (10)
        assert_eq!(stats.output_records, 4); // immortal, future, refreshed, deleted
        assert!(stats.serialized_bytes >= PAGE_SIZE);
        assert!(stats.write_amp_bytes_per_update > 0.0);

        assert_eq!(run.get(&owner, &k_expired), None);
        assert_eq!(run.get(&owner, &k_boundary), None);
        let r_imm = run.get(&owner, &k_immortal).expect("immortal present");
        assert_eq!(r_imm.value[0], 33);
        let r_ref = run.get(&owner, &k_refreshed).expect("refreshed present");
        assert_eq!(r_ref.value[0], 99);
        assert_eq!(r_ref.expiry_epoch, 25);
        let r_fut = run.get(&owner, &k_future).expect("future present");
        assert_eq!(r_fut.value[0], 5);
        let r_del = run.get(&owner, &k_deleted).expect("tombstone present");
        assert!(r_del.is_delete);
        assert_eq!(run.hits(), 4);

        // When enforce_expiry = false, expired records are retained.
        let stats_no_sweep = run
            .build_from_unsorted(&mut input, 10, false)
            .expect("build without expiry");
        assert_eq!(stats_no_sweep.expired_dropped, 0);
        assert_eq!(stats_no_sweep.output_records, 6);
        assert!(run.get(&owner, &k_expired).is_some());
        assert!(run.get(&owner, &k_boundary).is_some());
    }

    #[test]
    fn l1_encode_decode_blocks_and_crc32c_detection() {
        let owner = keccak256(b"l1-codec-owner");
        let mut recs = Vec::with_capacity(120);
        for i in 0u64..120 {
            let k = keccak256(&i.to_le_bytes());
            let mut val = [0u8; 32];
            val[0..8].copy_from_slice(&i.to_le_bytes());
            let vlen = ((i % 32) + 1) as u8;
            recs.push(L1Record {
                owner,
                key: k,
                value: val,
                value_len: vlen,
                is_delete: (i % 17) == 0,
                expiry_epoch: if i % 5 == 0 { 0 } else { (i as u32) + 100 },
            });
        }

        let mut run = L1SortedRun::with_capacity(128);
        let stats = run
            .build_from_unsorted(&mut recs, 50, true)
            .expect("build run");
        assert_eq!(stats.output_records, 120);
        assert!(run.encoded_block_count() >= 2);

        let mut buf = vec![0u8; run.encoded_len()];
        let wrote = run.encode_blocks(&mut buf).expect("encode blocks");
        assert_eq!(wrote, buf.len());
        assert_eq!(wrote % PAGE_SIZE, 0);

        let decoded = L1SortedRun::decode_blocks(&buf).expect("decode blocks");
        assert_eq!(decoded.len(), run.len());
        assert_eq!(decoded.records(), run.records());
        for rec in run.records() {
            assert_eq!(decoded.get(&rec.owner, &rec.key), Some(rec));
        }

        // Absent lookups exercise bloom pruning.
        for i in 10_000u64..10_200 {
            let absent = keccak256(&i.to_le_bytes());
            assert_eq!(decoded.get(&owner, &absent), None);
        }
        let lstats = decoded.lookup_stats();
        assert_eq!(lstats.hits, 120);
        assert!(lstats.bloom_pruned > 180);

        // Single bit flip in second block must fail CRC32C.
        buf[PAGE_SIZE + 64] ^= 0x10;
        assert!(matches!(
            L1SortedRun::decode_blocks(&buf),
            Err(tempodb_primitives::Error::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn compact_dir_16b_size_envelope_and_two_level_lookup() {
        assert_eq!(core::mem::size_of::<CompactDirEntry>(), COMPACT_ENTRY_BYTES);
        assert_eq!(COMPACT_ENTRY_BYTES, 16);

        // 1 TiB = 268,435,456 x 4 KiB pages; RAM envelope must be <= 6 GB.
        const PAGES_1_TIB: u64 = (1024u64 * 1024 * 1024 * 1024) / (PAGE_SIZE as u64);
        let est_1_tib = CompactDir::estimated_ram_bytes_for_pages(PAGES_1_TIB);
        assert!(
            est_1_tib <= 6_000_000_000,
            "1 TiB CompactDir RAM {est_1_tib} exceeds 6 GB"
        );

        let owner = H256::ZERO;
        let mut keys = Vec::with_capacity(80);
        for i in 0u64..80 {
            keys.push(keccak256(&(i + 77).to_le_bytes()));
        }
        keys.sort();

        let mut dir = CompactDir::with_capacity(128);
        for (i, k) in keys.iter().enumerate() {
            let entry = CompactDirEntry {
                fence_prefix: compact_fence_prefix(&owner, k),
                page_id: (i as u32) + 10,
                superblock_id: (i / PAGES_PER_SUPERBLOCK) as u16,
                key_count: 42,
            };
            dir.insert_sorted(entry).expect("insert sorted");
        }
        assert_eq!(dir.len(), 80);
        assert_eq!(dir.superblock_count(), 5);
        assert_eq!(
            dir.ram_bytes() as u64,
            CompactDir::estimated_ram_bytes_for_pages(80)
        );

        // Exact key lookups land on their owning page.
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(dir.lookup_candidate(&owner, k), Some((i as u32) + 10));
        }

        // Prefix strictly below the minimum fence returns None.
        let min_prefix = compact_fence_prefix(&owner, &keys[0]);
        if min_prefix > 0 {
            assert_eq!(dir.lookup_prefix(min_prefix - 1), None);
        }

        // Midpoint between consecutive fences maps to the lower page.
        let p0 = compact_fence_prefix(&owner, &keys[15]);
        let p1 = compact_fence_prefix(&owner, &keys[16]);
        if p1 > p0 + 1 {
            assert_eq!(dir.lookup_prefix(p0 + 1), Some(15 + 10));
        }
    }

    #[test]
    fn subpage_512b_roundtrip_and_crc32c_detection() {
        let owner = keccak256(b"subpage-owner");
        let mut recs = Vec::with_capacity(8);
        for i in 0u64..8 {
            let mut val = [0u8; 32];
            val[0..8].copy_from_slice(&(i + 1).to_le_bytes());
            recs.push(L1Record::new_put(
                owner,
                keccak256(&i.to_le_bytes()),
                val,
                8,
                (i as u32) + 5,
            ));
        }
        recs.sort_by_key(L1Record::sort_key);

        let mut sector = [0u8; tempodb_primitives::SUBPAGE_SIZE];
        let packed = build_subpage(&mut sector, &recs).expect("build subpage");
        assert!(packed >= 4 && packed <= recs.len());

        let reader = SubPageReader::open(&sector, true).expect("open subpage");
        assert_eq!(reader.count(), packed);
        for (i, rec) in recs.iter().take(packed).enumerate() {
            assert_eq!(reader.record_at(i).expect("record_at"), *rec);
            assert_eq!(reader.get(&rec.owner, &rec.key).expect("get"), Some(*rec));
        }
        let absent = keccak256(b"subpage-absent");
        assert_eq!(reader.get(&owner, &absent).expect("absent"), None);

        // Corrupt a payload byte and verify CRC32C catches it.
        sector[40] ^= 0x80;
        assert!(matches!(
            SubPageReader::open(&sector, true),
            Err(tempodb_primitives::Error::ChecksumMismatch { .. })
        ));
    }
}
