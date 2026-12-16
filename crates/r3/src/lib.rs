#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod blake3_tree;
pub mod committer;
pub mod hp;
pub mod oracle;
pub mod trie;

pub use blake3_tree::{
    Blake3Canaries, Blake3Stats, DEFAULT_BUCKET_BITS, FlatBinaryBlake3Committer, MAX_BUCKET_BITS,
    MIN_BUCKET_BITS, RefBinaryBlake3Tree, bucket_index, empty_blake3_root,
};
pub use committer::{
    BlockRootStep, DeferredRootPipeline, LeafHashCache, LeafHashCacheStats, UnifiedCommitter,
};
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
    use tempodb_primitives::{
        CommitmentMode, H256, Prng, RlpBuf, StaticVec, U256, blake3_hash_leaf, keccak256,
    };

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

    #[test]
    fn blake3_committer_matches_ref_oracle_t1_and_t16_across_churn_and_empty() {
        for &bucket_bits in &[4u32, 8u32, 10u32] {
            let mut oracle = RefBinaryBlake3Tree::new(bucket_bits);
            let mut c_t1 = FlatBinaryBlake3Committer::new(bucket_bits, 512);
            let mut c_t16 = FlatBinaryBlake3Committer::new(bucket_bits, 512);
            let mut rng = Prng::from_seed(0xB1A3_0000 + u64::from(bucket_bits));

            // Empty tree equality.
            let empty_expected = empty_blake3_root(bucket_bits);
            assert_eq!(oracle.root(), empty_expected);
            assert_eq!(c_t1.compute_root(1).unwrap(), empty_expected);
            assert_eq!(c_t16.compute_root(16).unwrap(), empty_expected);

            // Generate enough keys to trigger multi-entry buckets and SIMD x8/x16 parent batches.
            let mut keys = Vec::with_capacity(600);
            for i in 0u64..600 {
                keys.push(keccak256(&i.to_le_bytes()));
            }

            // Bulk insert wave to exercise x16 and x8 SIMD batches.
            for (i, &k) in keys.iter().enumerate() {
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&U256::from_u64((i as u64 + 1) * 31));
                let lv = LeafVal::from_slice(rlp.as_slice()).unwrap();
                oracle.upsert(k, lv);
                c_t1.upsert(&k, lv).unwrap();
                c_t16.upsert(&k, lv).unwrap();
            }

            let expected = oracle.root();
            let r1 = c_t1.compute_root(1).unwrap();
            let r16 = c_t16.compute_root(16).unwrap();
            assert_eq!(r1, expected, "bulk T=1 mismatch for bits={bucket_bits}");
            assert_eq!(r16, expected, "bulk T=16 mismatch for bits={bucket_bits}");
            c_t1.check_invariants();
            c_t16.check_invariants();

            if bucket_bits >= 10 {
                let st = c_t1.total_stats();
                assert!(
                    st.simd_x16_batches > 0,
                    "expected SIMD x16 batches on bulk insert"
                );
                assert!(
                    st.simd_x8_batches > 0,
                    "expected SIMD x8 batches on bulk insert"
                );
            }

            // Random updates + deletes across 500 steps.
            for step in 0u64..500 {
                let idx = (rng.next_u64() as usize) % keys.len();
                let k = keys[idx];
                if rng.next_u64().is_multiple_of(4) {
                    oracle.remove(&k);
                    c_t1.remove(&k).unwrap();
                    c_t16.remove(&k).unwrap();
                } else {
                    let mut rlp = RlpBuf::<40>::new();
                    rlp.encode_u256(&U256::from_u64(step * 13 + 7));
                    let lv = LeafVal::from_slice(rlp.as_slice()).unwrap();
                    oracle.upsert(k, lv);
                    c_t1.upsert(&k, lv).unwrap();
                    c_t16.upsert(&k, lv).unwrap();
                }

                if step % 50 == 0 {
                    let exp = oracle.root();
                    assert_eq!(c_t1.compute_root(1).unwrap(), exp);
                    assert_eq!(c_t16.compute_root(16).unwrap(), exp);
                    c_t1.check_invariants();
                    c_t16.check_invariants();
                }
            }

            // Delete all keys and verify return to exact empty root.
            for &k in &keys {
                oracle.remove(&k);
                c_t1.remove(&k).unwrap();
                c_t16.remove(&k).unwrap();
            }
            assert!(c_t1.is_empty());
            assert!(c_t16.is_empty());
            assert_eq!(oracle.root(), empty_expected);
            assert_eq!(c_t1.compute_root(1).unwrap(), empty_expected);
            assert_eq!(c_t16.compute_root(16).unwrap(), empty_expected);
        }
    }

    #[test]
    fn blake3_canaries_trigger_divergence_from_oracle() {
        // 1. wrong_leaf_order canary: force >= 2 keys in the same bucket.
        let bucket_bits = 4u32;
        let mut oracle = RefBinaryBlake3Tree::new(bucket_bits);
        let mut committer = FlatBinaryBlake3Committer::new(bucket_bits, 64);
        committer.set_canaries(Blake3Canaries {
            wrong_leaf_order: true,
            skip_parent_rehash: false,
        });

        let mut k1 = H256::ZERO;
        k1.0[0] = 0x30;
        k1.0[31] = 0x01;
        let mut k2 = H256::ZERO;
        k2.0[0] = 0x30;
        k2.0[31] = 0x02;
        let lv1 = LeafVal::from_slice(&[1, 2, 3]).unwrap();
        let lv2 = LeafVal::from_slice(&[4, 5, 6]).unwrap();

        oracle.upsert(k1, lv1);
        oracle.upsert(k2, lv2);
        committer.upsert(&k1, lv1).unwrap();
        committer.upsert(&k2, lv2).unwrap();
        assert_ne!(
            committer.compute_root(1).unwrap(),
            oracle.root(),
            "wrong_leaf_order canary must diverge from oracle"
        );

        // 2. skip_parent_rehash canary: root remains stale after insert.
        let mut committer2 = FlatBinaryBlake3Committer::new(8, 64);
        let initial = committer2.compute_root(1).unwrap();
        committer2.set_canaries(Blake3Canaries {
            wrong_leaf_order: false,
            skip_parent_rehash: true,
        });
        committer2.upsert(&k1, lv1).unwrap();
        let stale = committer2.compute_root(4).unwrap();
        assert_eq!(stale, initial);
        assert_ne!(
            stale,
            {
                let mut o = RefBinaryBlake3Tree::new(8);
                o.upsert(k1, lv1);
                o.root()
            },
            "skip_parent_rehash canary must diverge from oracle"
        );
    }

    #[test]
    fn unified_committer_both_modes_match_oracles() {
        let mut noop = NoopReveal;
        let mut cache = LeafHashCache::with_capacity_pow2(256);

        // EthMpt mode
        let mut mpt_oracle = RefMpt::new();
        let mut u_mpt = UnifiedCommitter::from_mode(CommitmentMode::EthMptKeccak, 512);
        assert_eq!(u_mpt.mode(), CommitmentMode::EthMptKeccak);

        // BinaryBlake3 mode
        let mut b3_oracle = RefBinaryBlake3Tree::with_default_buckets();
        let mut u_b3 = UnifiedCommitter::from_mode(CommitmentMode::FlatBinaryBlake3, 512);
        assert_eq!(u_b3.mode(), CommitmentMode::FlatBinaryBlake3);

        for i in 1u64..=80 {
            let k = keccak256(&i.to_le_bytes());
            let mut rlp = RlpBuf::<40>::new();
            rlp.encode_u256(&U256::from_u64(i * 42));
            let lv = LeafVal::from_slice(rlp.as_slice()).unwrap();

            mpt_oracle.insert(k, rlp.as_slice().to_vec());
            u_mpt.upsert(&k, lv, i, &mut noop).unwrap();

            b3_oracle.upsert(k, lv);
            u_b3.upsert_with_cache(&k, lv, i, &mut noop, &mut cache)
                .unwrap();
        }

        assert_eq!(u_mpt.compute_root(4).unwrap(), mpt_oracle.root());
        assert_eq!(u_b3.compute_root(4).unwrap(), b3_oracle.root());
        u_mpt.check_invariants();
        u_b3.check_invariants();
        assert_eq!(cache.len(), 80);
    }

    #[test]
    fn deferred_root_pipeline_enforces_exact_one_block_lag_sync_async_and_canary() {
        let genesis = empty_blake3_root(8);
        let mut oracle = RefBinaryBlake3Tree::new(8);

        let mut pipe_sync =
            DeferredRootPipeline::new(genesis, UnifiedCommitter::new_binary_blake3(8, 256));
        let mut pipe_async = DeferredRootPipeline::new_background(
            genesis,
            UnifiedCommitter::new_binary_blake3(8, 256),
            64,
        );

        let mut expected_prev_root = genesis;
        for blk in 1u64..=12 {
            let mut batch = Vec::new();
            for j in 0u64..10 {
                let k = keccak256(&(blk * 100 + j).to_le_bytes());
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&U256::from_u64(blk * 1000 + j + 1));
                let lv = LeafVal::from_slice(rlp.as_slice()).unwrap();
                oracle.upsert(k, lv);
                batch.push((k, lv));
            }
            let expected_post_root = oracle.root();

            let sync_step = pipe_sync.step_sync(blk, &batch, 4).unwrap();
            assert_eq!(
                sync_step.header_state_root,
                expected_prev_root,
                "sync header[{blk}] must equal post_state_root({})",
                blk - 1
            );
            assert_eq!(sync_step.post_state_root, expected_post_root);

            let async_header_root = pipe_async.submit_async(blk, &batch, 4).unwrap();
            assert_eq!(
                async_header_root,
                expected_prev_root,
                "async header[{blk}] must equal post_state_root({})",
                blk - 1
            );

            expected_prev_root = expected_post_root;
        }

        assert_eq!(pipe_async.flush_async().unwrap(), expected_prev_root);
        assert_eq!(pipe_sync.last_post_root(), expected_prev_root);

        // Canary test: wrong_delay_lag = true emits 0-block lag (post_state_root(N)) instead of N - 1.
        let mut pipe_canary =
            DeferredRootPipeline::new(genesis, UnifiedCommitter::new_binary_blake3(8, 256));
        pipe_canary.wrong_delay_lag = true;
        let k = keccak256(&999u64.to_le_bytes());
        let lv = LeafVal::from_slice(&[7, 8, 9]).unwrap();
        let bad = pipe_canary.step_sync(1, &[(k, lv)], 1).unwrap();
        assert_ne!(
            bad.header_state_root, genesis,
            "wrong_delay_lag canary must fail to emit genesis root for block 1"
        );
        assert_eq!(bad.header_state_root, bad.post_state_root);
    }

    #[test]
    fn leaf_hash_cache_hits_invalidations_and_bounded_evictions() {
        let mut cache = LeafHashCache::with_capacity_pow2(16);
        let k1 = keccak256(&1u64.to_le_bytes());
        let v1 = LeafVal::from_slice(&[10, 20, 30]).unwrap();
        let expected_h1 = blake3_hash_leaf(&k1, v1.as_slice());

        assert!(cache.get(&k1).is_none());
        let h1 = cache.get_or_compute(&k1, &v1);
        assert_eq!(h1, expected_h1);
        assert_eq!(cache.get(&k1), Some(expected_h1));
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 2);

        assert!(cache.invalidate(&k1));
        assert!(!cache.invalidate(&k1));
        assert!(cache.peek(&k1).is_none());

        // Churn beyond capacity must stay bounded and never panic or allocate.
        for i in 0u64..128 {
            let k = keccak256(&i.to_le_bytes());
            let h = blake3_hash_leaf(&k, &i.to_le_bytes());
            cache.put(k, h);
        }
        assert!(cache.len() <= cache.capacity());
        assert!(cache.stats().evictions > 0);
    }

    #[test]
    fn upsert_sharded_parallel_matches_sequential_for_both_committers() {
        let mut rng = Prng::from_seed(0xC0FFEE);
        let mut ref_mpt = RefMpt::new();
        let mut ref_b3 = RefBinaryBlake3Tree::new(DEFAULT_BUCKET_BITS);
        let mut seq_mpt = UnifiedCommitter::new_eth_mpt(4096);
        let mut par_mpt = UnifiedCommitter::new_eth_mpt(4096);
        let mut seq_b3 = UnifiedCommitter::new_binary_blake3(DEFAULT_BUCKET_BITS, 4096);
        let mut par_b3 = UnifiedCommitter::new_binary_blake3(DEFAULT_BUCKET_BITS, 4096);
        let mut noop = NoopReveal;

        let mut keys = Vec::with_capacity(512);
        for i in 0u64..512 {
            keys.push(keccak256(&i.to_le_bytes()));
        }

        for epoch in 1u64..=4 {
            let mut batches: [Vec<(H256, LeafVal)>; 16] = core::array::from_fn(|_| Vec::new());
            for _ in 0..256 {
                let k = keys[(rng.next_u64() as usize) % keys.len()];
                let delete = epoch > 1 && rng.next_u64().is_multiple_of(5);
                let lv = if delete {
                    ref_mpt.remove(&k);
                    ref_b3.remove(&k);
                    LeafVal::EMPTY
                } else {
                    let v = U256::from_u64(rng.next_u64());
                    let mut rlp = RlpBuf::<40>::new();
                    rlp.encode_u256(&v);
                    ref_mpt.insert(k, rlp.as_slice().to_vec());
                    let lv = LeafVal::from_slice(rlp.as_slice()).unwrap();
                    ref_b3.upsert(k, lv);
                    lv
                };
                seq_mpt.upsert(&k, lv, epoch, &mut noop).unwrap();
                seq_b3.upsert(&k, lv, epoch, &mut noop).unwrap();
                let shard = (k.0[0] >> 4) as usize;
                batches[shard].push((k, lv));
            }

            par_mpt.upsert_sharded_parallel(&batches, epoch).unwrap();
            par_b3.upsert_sharded_parallel(&batches, epoch).unwrap();

            assert_eq!(
                par_mpt.compute_root(8).unwrap(),
                seq_mpt.compute_root(1).unwrap()
            );
            assert_eq!(par_mpt.compute_root(8).unwrap(), ref_mpt.root());
            assert_eq!(
                par_b3.compute_root(8).unwrap(),
                seq_b3.compute_root(1).unwrap()
            );
            assert_eq!(par_b3.compute_root(8).unwrap(), ref_b3.root());
            par_mpt.check_invariants();
            par_b3.check_invariants();
        }

        // Verify misrouted key returns InvalidInput error.
        let mut bad_batches: [Vec<(H256, LeafVal)>; 16] = core::array::from_fn(|_| Vec::new());
        let k = keys[0];
        let wrong_shard = (((k.0[0] >> 4) as usize) + 1) & 15;
        bad_batches[wrong_shard].push((k, LeafVal::from_slice(&[1, 2, 3]).unwrap()));
        assert!(par_mpt.upsert_sharded_parallel(&bad_batches, 5).is_err());
        assert!(par_b3.upsert_sharded_parallel(&bad_batches, 5).is_err());
    }
}
