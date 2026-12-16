#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod alloc;
pub mod codec;
pub mod index;
pub mod machine;
pub mod page;
pub mod superblock;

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
}
