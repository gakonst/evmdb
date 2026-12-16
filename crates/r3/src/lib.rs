#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod hp;
pub mod oracle;
pub mod trie;

pub use hp::{NibblePath, common_prefix_len, encode_hp};
pub use oracle::{RefMpt, RefStateOracle};
pub use trie::{
    LeafVal, MAX_LEAF_VAL_LEN, NodeKind, NodeRef, NoopReveal, ParallelR3, R3Canaries, R3Shard,
    R3State, R3Stats, RevealProvider, TrieNode, is_slab_full,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempodb_primitives::{H256, Prng, RlpBuf, StaticVec, U256, keccak256};

    struct MapReveal(BTreeMap<H256, LeafVal>);

    impl RevealProvider for MapReveal {
        fn reveal_leaves(
            &mut self,
            prefix: &[u8],
            out: &mut StaticVec<(H256, LeafVal)>,
        ) -> tempodb_primitives::Result<()> {
            out.clear();
            for (&k, &v) in &self.0 {
                let p = NibblePath::from_h256(&k);
                if p.as_slice().starts_with(prefix) {
                    out.push((k, v))?;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn r3_matches_ref_mpt_across_insert_update_delete_and_threads() {
        let mut oracle = RefMpt::new();
        let mut r3_seq = ParallelR3::new(2048);
        let mut r3_par = ParallelR3::new(2048);
        let mut noop = NoopReveal;
        let mut rng = Prng::from_seed(1337);

        assert_eq!(r3_seq.compute_root(1).unwrap(), oracle.root());

        let mut keys = Vec::new();
        for i in 0u64..120 {
            keys.push(keccak256(&i.to_le_bytes()));
        }

        for step in 0u64..400 {
            let idx = (rng.next_u64() as usize) % keys.len();
            let k = keys[idx];
            let delete = rng.next_u64().is_multiple_of(5);
            if delete {
                oracle.remove(&k);
                r3_seq.upsert(&k, LeafVal::EMPTY, step, &mut noop).unwrap();
                r3_par.upsert(&k, LeafVal::EMPTY, step, &mut noop).unwrap();
            } else {
                let v = U256::from_u64(step + 1);
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&v);
                oracle.insert(k, rlp.as_slice().to_vec());
                let lv = LeafVal::from_slice(rlp.as_slice()).unwrap();
                r3_seq.upsert(&k, lv, step, &mut noop).unwrap();
                r3_par.upsert(&k, lv, step, &mut noop).unwrap();
            }
            if step % 25 == 0 || step < 5 {
                let expected = oracle.root();
                let got_seq = r3_seq.compute_root(1).unwrap();
                let got_par = r3_par.compute_root(4).unwrap();
                assert_eq!(got_seq, expected, "seq mismatch at step {step}");
                assert_eq!(got_par, expected, "par T=1 != T=4 mismatch at step {step}");
                r3_seq.check_invariants();
                r3_par.check_invariants();
            }
        }

        for (i, &k) in keys.iter().enumerate() {
            oracle.remove(&k);
            r3_seq
                .upsert(&k, LeafVal::EMPTY, 500 + i as u64, &mut noop)
                .unwrap();
        }
        assert_eq!(
            r3_seq.compute_root(1).unwrap(),
            tempodb_primitives::EMPTY_ROOT_HASH
        );
        assert_eq!(oracle.root(), tempodb_primitives::EMPTY_ROOT_HASH);
    }

    #[test]
    fn r3_bounded_clock_reblinding_and_reveal_preserves_exact_root() {
        let mut oracle = RefMpt::new();
        let mut store = MapReveal(BTreeMap::new());
        let mut r3 = ParallelR3::new(64);
        r3.set_watermarks(10, 18);

        for i in 1u64..=160 {
            let k = keccak256(&i.to_le_bytes());
            let mut rlp = RlpBuf::<40>::new();
            rlp.encode_u256(&U256::from_u64(i * 17));
            let lv = LeafVal::from_slice(rlp.as_slice()).unwrap();
            oracle.insert(k, rlp.as_slice().to_vec());
            r3.upsert(&k, lv, i, &mut store).unwrap();
            store.0.insert(k, lv);
            if i % 8 == 0 {
                let root = r3.compute_root(1).unwrap();
                assert_eq!(root, oracle.root(), "mismatch at i={i}");
                let _ = r3.evict_all(i + 1);
            }
        }
        // Now update earlier keys 1..=80 so blinded subtries MUST be revealed and hash-verified!
        for i in 1u64..=80 {
            let k = keccak256(&i.to_le_bytes());
            let mut rlp = RlpBuf::<40>::new();
            rlp.encode_u256(&U256::from_u64(i * 99 + 1));
            let lv = LeafVal::from_slice(rlp.as_slice()).unwrap();
            oracle.insert(k, rlp.as_slice().to_vec());
            r3.upsert(&k, lv, 200 + i, &mut store).unwrap();
            store.0.insert(k, lv);
        }
        assert_eq!(r3.compute_root(1).unwrap(), oracle.root());
        let stats = r3.total_stats();
        assert!(
            stats.nodes_reblinded > 0,
            "expected CLOCK re-blinding to trigger"
        );
        assert!(
            stats.stubs_revealed > 0,
            "expected blinded stubs to be revealed on subsequent writes"
        );
    }
}
