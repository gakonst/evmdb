//! Production ParallelR3 trie with flat Merkle slabs, bounded-RAM CLOCK re-blinding,
//! batched O_DIRECT cold reveals, and EngineTree fork overlays (zero external crates).

#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used, clippy::panic))]

pub mod evmdb_trie;
pub mod merkle_slab;
pub mod overlay;

pub use evmdb_trie::{
    CoLocatedRevealCache, CoLocatedRevealProvider, EvmdbTrie, EvmdbTrieConfig, EvmdbTrieStats,
    HashedStateDelta, ScopedRevealCacheProvider, StateDelta, UndoDelta, decode_account_rlp,
    decode_slot_rlp, encode_account_rlp, encode_slot_rlp,
};
pub use merkle_slab::{
    ACCOUNT_SCOPE_KEY, DiskMerkleSlabs, InMemoryMerkleSlabs, MerkleSlabBackend, MerkleSlabStats,
    PrefixNibbles, RevealQuery, SlabCheckpointMeta, SlabDirKey, SlabLoc, SubtreeSummary,
};
pub use overlay::EngineTreeOverlay;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tempodb_primitives::{
        Account, Address, EMPTY_CODE_HASH, EMPTY_ROOT_HASH, Error, Prng, SlotKey, U256, keccak256,
    };
    use tempodb_r3::RefStateOracle;

    fn temp_slab_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "evmdb_trie_test_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn apply_to_oracle(oracle: &mut RefStateOracle, delta: &StateDelta) {
        for &addr in &delta.destroyed_accounts {
            oracle.destroy_account(addr);
        }
        for &(addr, acc_opt) in &delta.accounts {
            oracle.put_account(addr, acc_opt);
        }
        for &(addr, slot, val) in &delta.storage {
            oracle.put_slot(addr, slot, val);
        }
    }

    fn make_account(rng: &mut Prng, nonce: u64) -> Account {
        let mut bal = [0u8; 32];
        let hi = rng.next_u64();
        let lo = rng.next_u64();
        bal[16..24].copy_from_slice(&hi.to_be_bytes());
        bal[24..32].copy_from_slice(&lo.to_be_bytes());
        let code_hash = if rng.next_u64().is_multiple_of(3) {
            keccak256(&nonce.to_le_bytes())
        } else {
            EMPTY_CODE_HASH
        };
        Account {
            nonce,
            balance: U256::from_be_bytes(bal),
            storage_root: EMPTY_ROOT_HASH,
            code_hash,
        }
    }

    fn random_delta(
        rng: &mut Prng,
        addrs: &[Address],
        slots: &[SlotKey],
        block_num: u64,
        account_ops: usize,
        storage_ops: usize,
        allow_selfdestruct: bool,
    ) -> StateDelta {
        let mut d = StateDelta::new();

        if allow_selfdestruct && block_num > 2 && rng.next_u64().is_multiple_of(3) {
            let sd_count = 1 + ((rng.next_u64() as usize) % 3);
            for _ in 0..sd_count {
                let addr = addrs[(rng.next_u64() as usize) % addrs.len()];
                d.destroy_account(addr);
            }
        }

        for i in 0..account_ops {
            let addr = addrs[(rng.next_u64() as usize) % addrs.len()];
            if rng.next_u64().is_multiple_of(9) {
                d.delete_account(addr);
            } else {
                let acc = make_account(rng, block_num * 100 + i as u64);
                d.put_account(addr, acc);
            }
        }

        for i in 0..storage_ops {
            let addr = addrs[(rng.next_u64() as usize) % addrs.len()];
            let slot = slots[(rng.next_u64() as usize) % slots.len()];
            if rng.next_u64().is_multiple_of(4) {
                // Zero-deletion
                d.put_slot(addr, slot, U256::ZERO);
            } else {
                let v = U256::from_u64(block_num * 10_000 + i as u64 + 1);
                d.put_slot(addr, slot, v);
            }
        }

        d
    }

    #[test]
    fn account_and_slot_rlp_roundtrip() {
        let cases = [
            Account::EMPTY,
            Account {
                nonce: 0,
                balance: U256::from_u64(1),
                storage_root: EMPTY_ROOT_HASH,
                code_hash: EMPTY_CODE_HASH,
            },
            Account {
                nonce: 0x7f,
                balance: U256::from_u64(0x80),
                storage_root: keccak256(b"sr1"),
                code_hash: keccak256(b"ch1"),
            },
            Account {
                nonce: u64::MAX,
                balance: U256([0xff; 32]),
                storage_root: keccak256(b"sr2"),
                code_hash: keccak256(b"ch2"),
            },
        ];
        for acc in cases {
            let lv = encode_account_rlp(&acc).unwrap();
            let decoded = decode_account_rlp(lv.as_slice()).unwrap();
            assert_eq!(decoded, acc);
        }

        for v in [
            U256::ZERO,
            U256::from_u64(1),
            U256::from_u64(0x7f),
            U256::from_u64(0x80),
            U256::from_u64(u64::MAX),
            U256([0xab; 32]),
        ] {
            let lv = encode_slot_rlp(&v).unwrap();
            let dec = decode_slot_rlp(lv.as_slice()).unwrap();
            assert_eq!(dec, v);
        }
    }

    /// Requirement 4(a): 100% bit-exact Ethereum MPT state_root vs tempodb_r3::oracle
    /// across thousands of account + storage inserts, updates, zero-deletions, selfdestructs.
    #[test]
    fn bit_exact_vs_oracle_thousands_of_accounts_storages_deletes_and_selfdestructs() {
        let mut rng = Prng::from_seed(0xE711_0001);
        let addrs: Vec<Address> = (1u64..=400).map(Address::from_u64).collect();
        let slots: Vec<SlotKey> = (1u64..=80).map(U256::from_u64).collect();

        let mut oracle = RefStateOracle::new();
        let cfg = EvmdbTrieConfig {
            max_ram_bytes: 64 * 1024 * 1024,
            worker_threads: 4,
            nodes_per_shard: 512,
            large_storage_threshold: 48, // Exercise ResidentLarge ParallelR3 promotion too!
        };
        let mut trie = EvmdbTrie::new(cfg, InMemoryMerkleSlabs::new()).unwrap();

        assert_eq!(trie.state_root().unwrap(), oracle.state_root());
        assert_eq!(trie.state_root().unwrap(), EMPTY_ROOT_HASH);

        // Seed 400 accounts + ~2400 storage slots, including one large contract with >60 slots.
        let mut genesis = StateDelta::new();
        for (i, &addr) in addrs.iter().enumerate() {
            genesis.put_account(addr, make_account(&mut rng, i as u64 + 1));
            let n_slots = if i == 0 { 64 } else { 5 };
            for (s, &slot) in slots.iter().enumerate().take(n_slots) {
                genesis.put_slot(addr, slot, U256::from_u64((i * 100 + s + 1) as u64));
            }
        }
        apply_to_oracle(&mut oracle, &genesis);
        let got_gen = trie.apply_delta(1, &genesis).unwrap();
        assert_eq!(got_gen, oracle.state_root(), "genesis state_root mismatch");

        // Run 40 blocks (~3,500+ total mutations: inserts, updates, zero-deletions, selfdestructs,
        // and same-block selfdestruct + recreate).
        for blk in 2u64..=41 {
            let mut delta = random_delta(&mut rng, &addrs, &slots, blk, 40, 60, true);
            // Explicitly test same-block selfdestruct + recreate on every 5th block.
            if blk % 5 == 0 {
                let target = addrs[(blk as usize) % addrs.len()];
                delta.destroy_account(target);
                delta.put_account(target, make_account(&mut rng, blk * 777));
                delta.put_slot(target, slots[0], U256::from_u64(blk * 999 + 1));
            }
            apply_to_oracle(&mut oracle, &delta);
            let got = trie.apply_delta(blk, &delta).unwrap();
            let expected = oracle.state_root();
            assert_eq!(got, expected, "bit-exact mismatch at block {blk}");
        }

        // Verify point lookups (get_account, get_slot, storage_root) match oracle on sample.
        for &addr in addrs.iter().take(40) {
            assert_eq!(trie.get_account(&addr).unwrap(), oracle.get_account(&addr));
            assert_eq!(
                trie.storage_root(&addr).unwrap(),
                oracle.storage_root(&addr)
            );
            for &slot in slots.iter().take(6) {
                assert_eq!(
                    trie.get_slot(&addr, &slot).unwrap(),
                    oracle.get_slot(&addr, &slot)
                );
            }
        }

        // Delete every single account and verify return to exact EMPTY_ROOT_HASH.
        let mut wipe = StateDelta::new();
        for &addr in &addrs {
            wipe.destroy_account(addr);
        }
        apply_to_oracle(&mut oracle, &wipe);
        let empty_got = trie.apply_delta(42, &wipe).unwrap();
        assert_eq!(empty_got, EMPTY_ROOT_HASH);
        assert_eq!(oracle.state_root(), EMPTY_ROOT_HASH);
    }

    /// Requirement 4(b): Aggressive CLOCK eviction (tiny max_ram_bytes forcing 80%+ subtrees
    /// to disk slabs) + reopen from disk + subsequent mutations -> 100% bit-exact vs full in-RAM oracle.
    #[test]
    fn aggressive_clock_eviction_disk_slabs_reopen_and_subsequent_mutations_bit_exact() {
        let dir = temp_slab_dir("clock_evict_reopen");
        let mut rng = Prng::from_seed(0xC10C_4002);
        let addrs: Vec<Address> = (1u64..=320).map(Address::from_u64).collect();
        let slots: Vec<SlotKey> = (1u64..=40).map(U256::from_u64).collect();

        let mut oracle = RefStateOracle::new();

        // Tiny max_ram_bytes (16 KiB) forces 80%+ of storage tries and account subtrees
        // onto immutable 512 B / 4 KiB CRC32C disk slabs!
        let tiny_cfg = EvmdbTrieConfig {
            max_ram_bytes: 16 * 1024,
            worker_threads: 4,
            nodes_per_shard: 256,
            large_storage_threshold: 32,
        };
        let backend = DiskMerkleSlabs::open(&dir).unwrap();
        let mut trie = EvmdbTrie::new(tiny_cfg, backend).unwrap();

        // Populate 320 accounts + storage across 16 blocks under extreme RAM pressure.
        for blk in 1u64..=16 {
            let mut delta = StateDelta::new();
            let base = ((blk - 1) * 20) as usize;
            for (i, &addr) in addrs.iter().enumerate().skip(base).take(20) {
                delta.put_account(addr, make_account(&mut rng, blk * 10 + i as u64));
                let n_slots = if i == 0 { 36 } else { 4 };
                for (s, &slot) in slots.iter().enumerate().take(n_slots) {
                    delta.put_slot(
                        addr,
                        slot,
                        U256::from_u64((blk * 1000 + i as u64 * 10 + s as u64) + 1),
                    );
                }
            }
            apply_to_oracle(&mut oracle, &delta);
            let got = trie.apply_delta(blk, &delta).unwrap();
            assert_eq!(
                got,
                oracle.state_root(),
                "mismatch during populate blk={blk}"
            );
        }

        // Verify aggressive eviction pushed 80%+ of subtrees to disk slabs!
        let st_before = trie.stats();
        let total_storage = st_before.storage_resident_tries + st_before.storage_blinded_tries;
        let total_buckets = st_before.account_resident_buckets + st_before.account_blinded_buckets;
        assert!(total_storage > 200);
        assert!(
            st_before.storage_blinded_tries * 100 / total_storage >= 80,
            "expected >= 80% storage tries blinded on disk, got {}/{}",
            st_before.storage_blinded_tries,
            total_storage
        );
        assert!(
            st_before.account_blinded_buckets * 100 / total_buckets.max(1) >= 80,
            "expected >= 80% account buckets blinded on disk, got {}/{}",
            st_before.account_blinded_buckets,
            total_buckets
        );
        assert!(st_before.subtrees_evicted > 0);
        assert!(st_before.slab_stats.slabs_written > 0);

        // Mutate cold blinded accounts + storages BEFORE checkpoint to verify batched O_DIRECT reveal!
        for blk in 17u64..=24 {
            let delta = random_delta(&mut rng, &addrs, &slots, blk, 35, 50, true);
            let batches_before = trie.stats().slab_stats.reveal_batches;
            apply_to_oracle(&mut oracle, &delta);
            let got = trie.apply_delta(blk, &delta).unwrap();
            assert_eq!(
                got,
                oracle.state_root(),
                "mismatch on cold reveal blk={blk}"
            );
            let batches_after = trie.stats().slab_stats.reveal_batches;
            // Every block touching blinded subtrees uses AT MOST 1 batched O_DIRECT reveal!
            assert!(
                batches_after <= batches_before + 1,
                "expected single batched reveal per block, saw {} -> {}",
                batches_before,
                batches_after
            );
        }

        // Checkpoint to disk slabs and drop the in-RAM trie completely.
        let ck_hash = keccak256(b"checkpoint_block_24");
        let meta = trie.checkpoint_to_slabs(24, ck_hash).unwrap();
        assert_eq!(meta.state_root, oracle.state_root());
        drop(trie);

        // Cold restart via DiskMerkleSlabs::load_checkpoint_meta + EvmdbTrie::reopen_from_slabs!
        let loaded_meta = DiskMerkleSlabs::load_checkpoint_meta(&dir)
            .unwrap()
            .unwrap();
        assert_eq!(loaded_meta, meta);
        let mut reopened = EvmdbTrie::reopen_from_slabs(&dir, &loaded_meta, tiny_cfg).unwrap();

        // Verify zero leaf reads occurred during reopen (fast cold restart without full-state scan)!
        assert_eq!(reopened.stats().slab_stats.summaries_read, 0);
        assert_eq!(reopened.state_root().unwrap(), oracle.state_root());
        assert_eq!(reopened.stats().account_live_shards, 0);
        assert!(reopened.stats().account_blinded_shards > 0);
        assert!(reopened.stats().storage_blinded_tries > 0);

        // Apply 15 more blocks of mutations (inserts, updates, zero-deletions, selfdestructs)
        // on the cold-reopened trie under tiny max_ram_bytes and verify 100% bit-exactness!
        for blk in 25u64..=39 {
            let delta = random_delta(&mut rng, &addrs, &slots, blk, 30, 45, true);
            apply_to_oracle(&mut oracle, &delta);
            let got = reopened.apply_delta(blk, &delta).unwrap();
            assert_eq!(
                got,
                oracle.state_root(),
                "mismatch after cold disk reopen at blk={blk}"
            );
        }

        assert!(reopened.stats().cold_reveal_batches > 0);
        assert!(reopened.stats().slab_stats.bytes_read > 0);

        // Verify point lookups after reopen + mutations match oracle.
        for &addr in addrs.iter().take(30) {
            assert_eq!(
                reopened.get_account(&addr).unwrap(),
                oracle.get_account(&addr)
            );
            assert_eq!(
                reopened.storage_root(&addr).unwrap(),
                oracle.storage_root(&addr)
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Requirement 4(c): Multi-branch EngineTree forks (A->B1->C1 vs A->B2->C2->D2)
    /// with reorg from C1 to D2 -> 100% bit-exact vs oracle!
    #[test]
    fn engine_tree_multi_branch_forks_and_reorg_c1_to_d2_bit_exact() {
        let dir = temp_slab_dir("overlay_reorg");
        let mut rng = Prng::from_seed(0xF02B_0003);
        let addrs: Vec<Address> = (1u64..=120).map(Address::from_u64).collect();
        let slots: Vec<SlotKey> = (1u64..=24).map(U256::from_u64).collect();

        let cfg = EvmdbTrieConfig {
            max_ram_bytes: 24 * 1024, // Also exercise CLOCK eviction + overlays together!
            worker_threads: 4,
            nodes_per_shard: 256,
            large_storage_threshold: 64,
        };
        let backend = DiskMerkleSlabs::open_with_pread(&dir).unwrap();
        let trie = EvmdbTrie::new(cfg, backend).unwrap();

        let h_gen = keccak256(b"G");
        let h_a = keccak256(b"A");
        let h_b1 = keccak256(b"B1");
        let h_c1 = keccak256(b"C1");
        let h_b2 = keccak256(b"B2");
        let h_c2 = keccak256(b"C2");
        let h_d2 = keccak256(b"D2");

        let mut overlay = EngineTreeOverlay::new(h_gen, trie);
        let mut oracle_a = RefStateOracle::new();

        // Build and promote common ancestor A.
        let delta_a = random_delta(&mut rng, &addrs, &slots, 1, 80, 120, false);
        apply_to_oracle(&mut oracle_a, &delta_a);
        let root_a = overlay.apply_on_parent(h_gen, h_a, delta_a).unwrap();
        assert_eq!(root_a, oracle_a.state_root());
        // Canonical must still be genesis before promotion!
        assert_eq!(overlay.canonical_head(), h_gen);
        assert_eq!(overlay.canonical_root(), EMPTY_ROOT_HASH);

        assert_eq!(overlay.promote_canonical(h_a).unwrap(), root_a);
        assert_eq!(overlay.canonical_head(), h_a);
        assert_eq!(overlay.in_flight_count(), 0);

        // Build competing fork branch 1: A -> B1 -> C1 (with selfdestructs + zero-deletions).
        let delta_b1 = random_delta(&mut rng, &addrs, &slots, 2, 30, 50, true);
        let delta_c1 = random_delta(&mut rng, &addrs, &slots, 3, 30, 50, true);
        let mut oracle_b1 = oracle_a.clone();
        apply_to_oracle(&mut oracle_b1, &delta_b1);
        let mut oracle_c1 = oracle_b1.clone();
        apply_to_oracle(&mut oracle_c1, &delta_c1);

        let root_b1 = overlay.apply_on_parent(h_a, h_b1, delta_b1).unwrap();
        let root_c1 = overlay.apply_on_parent(h_b1, h_c1, delta_c1).unwrap();
        assert_eq!(root_b1, oracle_b1.state_root());
        assert_eq!(root_c1, oracle_c1.state_root());

        // Build competing fork branch 2: A -> B2 -> C2 -> D2.
        let delta_b2 = random_delta(&mut rng, &addrs, &slots, 2, 35, 55, true);
        let delta_c2 = random_delta(&mut rng, &addrs, &slots, 3, 35, 55, true);
        let delta_d2 = random_delta(&mut rng, &addrs, &slots, 4, 35, 55, true);
        let mut oracle_b2 = oracle_a.clone();
        apply_to_oracle(&mut oracle_b2, &delta_b2);
        let mut oracle_c2 = oracle_b2.clone();
        apply_to_oracle(&mut oracle_c2, &delta_c2);
        let mut oracle_d2 = oracle_c2.clone();
        apply_to_oracle(&mut oracle_d2, &delta_d2);

        let root_b2 = overlay
            .apply_on_parent(h_a, h_b2, delta_b2.clone())
            .unwrap();
        let root_c2 = overlay
            .apply_on_parent(h_b2, h_c2, delta_c2.clone())
            .unwrap();
        let root_d2 = overlay
            .apply_on_parent(h_c2, h_d2, delta_d2.clone())
            .unwrap();
        assert_eq!(root_b2, oracle_b2.state_root());
        assert_eq!(root_c2, oracle_c2.state_root());
        assert_eq!(root_d2, oracle_d2.state_root());

        // Verify competing forks did NOT mutate canonical state (still at A!).
        assert_eq!(overlay.canonical_head(), h_a);
        assert_eq!(overlay.canonical_root(), root_a);
        assert_eq!(overlay.trie_mut().state_root().unwrap(), root_a);
        assert_eq!(overlay.in_flight_count(), 5);

        // Promote branch 1 (C1): commits B1->C1 in O(dirty) and drops orphaned B2->C2->D2 in O(1)!
        let promoted_c1 = overlay.promote_canonical(h_c1).unwrap();
        assert_eq!(promoted_c1, oracle_c1.state_root());
        assert_eq!(overlay.canonical_head(), h_c1);
        assert_eq!(overlay.in_flight_count(), 0);
        assert_eq!(
            overlay.trie_mut().state_root().unwrap(),
            oracle_c1.state_root()
        );

        // Now branch B2->C2->D2 off canonical ancestor A while canonical head is C1!
        let r_b2_again = overlay.apply_on_parent(h_a, h_b2, delta_b2).unwrap();
        let r_c2_again = overlay.apply_on_parent(h_b2, h_c2, delta_c2).unwrap();
        let r_d2_again = overlay.apply_on_parent(h_c2, h_d2, delta_d2).unwrap();
        assert_eq!(r_b2_again, oracle_b2.state_root());
        assert_eq!(r_c2_again, oracle_c2.state_root());
        assert_eq!(r_d2_again, oracle_d2.state_root());
        // Canonical must still be untouched at C1!
        assert_eq!(overlay.canonical_head(), h_c1);
        assert_eq!(
            overlay.trie_mut().state_root().unwrap(),
            oracle_c1.state_root()
        );

        // Reorg from C1 back to A via reorg_to(A), preserving fork B2->C2->D2 rooted at A!
        let rolled_a = overlay.reorg_to(h_a).unwrap();
        assert_eq!(rolled_a, oracle_a.state_root());
        assert_eq!(overlay.canonical_head(), h_a);
        assert_eq!(overlay.in_flight_count(), 3);

        // Promote winning heavier fork D2!
        let promoted_d2 = overlay.promote_canonical(h_d2).unwrap();
        assert_eq!(promoted_d2, oracle_d2.state_root());
        assert_eq!(overlay.canonical_head(), h_d2);
        assert_eq!(overlay.in_flight_count(), 0);
        assert_eq!(
            overlay.trie_mut().state_root().unwrap(),
            oracle_d2.state_root()
        );

        // Also test direct atomic reorg promotion: branch E1 off B2 while canonical is D2,
        // and call promote_canonical(E1) directly!
        let h_e1 = keccak256(b"E1");
        let delta_e1 = random_delta(&mut rng, &addrs, &slots, 3, 25, 40, true);
        let mut oracle_e1 = oracle_b2.clone();
        apply_to_oracle(&mut oracle_e1, &delta_e1);

        let root_e1 = overlay.apply_on_parent(h_b2, h_e1, delta_e1).unwrap();
        assert_eq!(root_e1, oracle_e1.state_root());
        assert_eq!(
            overlay.promote_canonical(h_e1).unwrap(),
            oracle_e1.state_root()
        );
        assert_eq!(overlay.canonical_head(), h_e1);
        assert_eq!(
            overlay.trie_mut().state_root().unwrap(),
            oracle_e1.state_root()
        );

        // Checkpoint E1 to slabs and cold reopen EngineTreeOverlay!
        let meta = overlay.checkpoint_to_slabs(3).unwrap();
        assert_eq!(meta.state_root, oracle_e1.state_root());
        drop(overlay);

        let (mut reopened, loaded_meta) = EngineTreeOverlay::reopen_from_dir(&dir, cfg).unwrap();
        assert_eq!(loaded_meta, meta);
        assert_eq!(reopened.canonical_head(), h_e1);
        assert_eq!(reopened.canonical_root(), oracle_e1.state_root());

        // Continue building a new block F1 on top of the reopened EngineTreeOverlay!
        let h_f1 = keccak256(b"F1");
        let delta_f1 = random_delta(&mut rng, &addrs, &slots, 4, 25, 40, true);
        let mut oracle_f1 = oracle_e1.clone();
        apply_to_oracle(&mut oracle_f1, &delta_f1);
        let root_f1 = reopened.apply_on_parent(h_e1, h_f1, delta_f1).unwrap();
        assert_eq!(root_f1, oracle_f1.state_root());
        assert_eq!(
            reopened.promote_canonical(h_f1).unwrap(),
            oracle_f1.state_root()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Verify pre-hashed HashedStateDelta pipeline matches RefStateOracle bit-exactly
    /// (for reth --storage.v2 migration & parallel BAL HashedPostState integration).
    #[test]
    fn pre_hashed_delta_and_overlay_bit_exact_vs_oracle() {
        let mut rng = Prng::from_seed(0x4A54_0004);
        let addrs: Vec<Address> = (1u64..=100).map(Address::from_u64).collect();
        let slots: Vec<SlotKey> = (1u64..=20).map(U256::from_u64).collect();

        let mut oracle = RefStateOracle::new();
        let cfg = EvmdbTrieConfig {
            max_ram_bytes: 16 * 1024,
            worker_threads: 4,
            nodes_per_shard: 256,
            large_storage_threshold: 32,
        };
        let trie = EvmdbTrie::new(cfg, InMemoryMerkleSlabs::new()).unwrap();
        let mut overlay = EngineTreeOverlay::new(keccak256(b"gen"), trie);
        let mut parent = keccak256(b"gen");

        for blk in 1u64..=12 {
            let raw = random_delta(&mut rng, &addrs, &slots, blk, 30, 45, true);
            apply_to_oracle(&mut oracle, &raw);

            // Convert raw delta into pre-hashed HashedStateDelta (no preimages passed to trie!).
            let mut hd = HashedStateDelta::new();
            for &a in &raw.destroyed_accounts {
                hd.destroy_account(keccak256(a.as_bytes()));
            }
            for &(a, acc_opt) in &raw.accounts {
                let ha = keccak256(a.as_bytes());
                match acc_opt {
                    Some(acc) => hd.put_account(ha, acc),
                    None => hd.delete_account(ha),
                }
            }
            for &(a, s, v) in &raw.storage {
                hd.put_slot(keccak256(a.as_bytes()), keccak256(s.as_be_bytes()), v);
            }

            let bh = keccak256(&blk.to_le_bytes());
            let r = overlay.apply_hashed_on_parent(parent, bh, hd).unwrap();
            assert_eq!(
                r,
                oracle.state_root(),
                "hashed overlay mismatch at blk={blk}"
            );
            let promoted = overlay.promote_canonical(bh).unwrap();
            assert_eq!(promoted, oracle.state_root());
            parent = bh;
        }
    }

    /// Verify CRC32C bit-flip corruption detection in flat Merkle summary slabs.
    #[test]
    fn merkle_slab_crc32c_detects_corruption() {
        let mut slabs = InMemoryMerkleSlabs::new();
        let k = keccak256(b"acct_corrupt");
        let lv = encode_account_rlp(&Account {
            nonce: 42,
            balance: U256::from_u64(1_000_000),
            storage_root: EMPTY_ROOT_HASH,
            code_hash: EMPTY_CODE_HASH,
        })
        .unwrap();
        let pref = PrefixNibbles::from_h256_prefix(&k, 2);
        let mut summaries = vec![SubtreeSummary {
            scope_key: ACCOUNT_SCOPE_KEY,
            prefix: pref,
            root_hash: keccak256(b"stub"),
            inline_len: 0,
            inline_bytes: [0u8; 32],
            child_mask: 1,
            leaves: vec![(k, lv)],
        }];
        let slab_id = slabs.write_slab(1, &mut summaries).unwrap();

        // Clean read succeeds.
        let q = [RevealQuery {
            scope_key: ACCOUNT_SCOPE_KEY,
            prefix: pref,
        }];
        let clean = slabs.read_batch(&q).unwrap();
        assert_eq!(clean[0], vec![(k, lv)]);

        // Flip a single bit in the first record payload (sector 8 = offset 4096).
        let bytes = slabs.slab_bytes_mut(slab_id).unwrap();
        bytes[4096 + 24] ^= 0x01;

        let err = slabs.read_batch(&q).unwrap_err();
        assert!(
            matches!(err, Error::ChecksumMismatch { .. }),
            "expected ChecksumMismatch on corrupted slab, got {err:?}"
        );
    }

    /// Exercise > 16 immutable slab files (24 slabs) to verify 16-slot FileId LRU
    /// rotation and batched O_DIRECT reads across both UringIo (when available) and PreadIo.
    #[test]
    fn disk_merkle_slabs_more_than_16_files_lru_rotation_and_coalesced_reads() {
        for use_pread in [false, true] {
            let tag = if use_pread { "gt16_pread" } else { "gt16_best" };
            let dir = temp_slab_dir(tag);
            let mut slabs = if use_pread {
                DiskMerkleSlabs::open_with_pread(&dir).unwrap()
            } else {
                DiskMerkleSlabs::open(&dir).unwrap()
            };

            let mut expected = Vec::new();
            let mut queries = Vec::new();

            // Write 24 separate immutable slab files (> MAX_OPEN_SLAB_FDS = 16).
            for s_idx in 1u64..=24 {
                let scope = keccak256(&s_idx.to_le_bytes()).0;
                let k1 = keccak256(&(s_idx * 100 + 1).to_le_bytes());
                let k2 = keccak256(&(s_idx * 100 + 2).to_le_bytes());
                let v1 = encode_slot_rlp(&U256::from_u64(s_idx * 10 + 1)).unwrap();
                let v2 = encode_slot_rlp(&U256::from_u64(s_idx * 10 + 2)).unwrap();
                let mut leaves = vec![(k1, v1), (k2, v2)];
                leaves.sort_by_key(|(k, _)| *k);

                let mut summaries = vec![SubtreeSummary {
                    scope_key: scope,
                    prefix: PrefixNibbles::EMPTY,
                    root_hash: keccak256(&scope),
                    inline_len: 0,
                    inline_bytes: [0u8; 32],
                    child_mask: 0xffff,
                    leaves: leaves.clone(),
                }];
                let sid = slabs.write_slab(s_idx, &mut summaries).unwrap();
                assert_eq!(sid, s_idx as u32);
                expected.push(leaves);
                queries.push(RevealQuery {
                    scope_key: scope,
                    prefix: PrefixNibbles::EMPTY,
                });
            }

            assert_eq!(slabs.active_slab_ids().len(), 24);
            // Single read_batch spanning all 24 slab files!
            let got = slabs.read_batch(&queries).unwrap();
            assert_eq!(got, expected);

            // Reopen from disk footers and verify all 24 slabs read back identically!
            drop(slabs);
            let mut reopened = if use_pread {
                DiskMerkleSlabs::open_with_pread(&dir).unwrap()
            } else {
                DiskMerkleSlabs::open(&dir).unwrap()
            };
            assert_eq!(reopened.dir_len(), 24);
            let got2 = reopened.read_batch(&queries).unwrap();
            assert_eq!(got2, expected);

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Verify cold reopen followed by deleting down to a single non-empty shard
    /// (exercising ColdBlinded hydration on single-shard collapse) and durable
    /// selfdestruct tombstones + account recreation across reopen.
    #[test]
    fn cold_reopen_single_shard_collapse_and_durable_selfdestruct_tombstones() {
        let dir = temp_slab_dir("tombstones_collapse");
        let mut rng = Prng::from_seed(0xD00D_0005);
        let addrs: Vec<Address> = (1u64..=64).map(Address::from_u64).collect();
        let slots: Vec<SlotKey> = (1u64..=8).map(U256::from_u64).collect();

        let cfg = EvmdbTrieConfig {
            max_ram_bytes: 8 * 1024,
            worker_threads: 4,
            nodes_per_shard: 128,
            large_storage_threshold: 32,
        };
        let mut oracle = RefStateOracle::new();
        let mut trie = EvmdbTrie::new(cfg, DiskMerkleSlabs::open(&dir).unwrap()).unwrap();

        let mut d1 = StateDelta::new();
        for (i, &addr) in addrs.iter().enumerate() {
            d1.put_account(addr, make_account(&mut rng, i as u64 + 1));
            d1.put_slot(addr, slots[0], U256::from_u64(i as u64 + 10));
            d1.put_slot(addr, slots[1], U256::from_u64(i as u64 + 20));
        }
        apply_to_oracle(&mut oracle, &d1);
        assert_eq!(trie.apply_delta(1, &d1).unwrap(), oracle.state_root());

        // Checkpoint & reopen cold.
        let meta1 = trie.checkpoint_to_slabs(1, keccak256(b"b1")).unwrap();
        drop(trie);
        let mut trie = EvmdbTrie::reopen_from_slabs(&dir, &meta1, cfg).unwrap();

        // Selfdestruct 63 of 64 accounts, leaving ONLY addrs[0] (single non-empty shard!).
        let mut d2 = StateDelta::new();
        for &addr in &addrs[1..] {
            d2.destroy_account(addr);
        }
        apply_to_oracle(&mut oracle, &d2);
        assert_eq!(trie.apply_delta(2, &d2).unwrap(), oracle.state_root());

        // Checkpoint tombstones and reopen again!
        let meta2 = trie.checkpoint_to_slabs(2, keccak256(b"b2")).unwrap();
        drop(trie);
        let (mut trie, loaded) = EvmdbTrie::reopen_from_dir(&dir, cfg).unwrap();
        assert_eq!(loaded, meta2);
        assert_eq!(trie.state_root().unwrap(), oracle.state_root());
        assert_eq!(
            trie.get_account(&addrs[0]).unwrap(),
            oracle.get_account(&addrs[0])
        );
        for &addr in &addrs[1..10] {
            assert_eq!(trie.get_account(&addr).unwrap(), None);
            assert_eq!(trie.get_slot(&addr, &slots[0]).unwrap(), U256::ZERO);
            assert_eq!(trie.storage_root(&addr).unwrap(), EMPTY_ROOT_HASH);
        }

        // Recreate a previously tombstoned account and verify bit-exact root!
        let mut d3 = StateDelta::new();
        d3.put_account(addrs[5], make_account(&mut rng, 999));
        d3.put_slot(addrs[5], slots[2], U256::from_u64(4242));
        apply_to_oracle(&mut oracle, &d3);
        assert_eq!(trie.apply_delta(3, &d3).unwrap(), oracle.state_root());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Verify multi-checkpoint DST randomized stress test with aggressive eviction,
    /// multiple cold reopens, and competing EngineTree forks.
    #[test]
    fn multi_checkpoint_randomized_dst_stress_bit_exact() {
        let mut rng = Prng::from_seed(0x572E_5506);
        let addrs: Vec<Address> = (1u64..=180).map(Address::from_u64).collect();
        let slots: Vec<SlotKey> = (1u64..=30).map(U256::from_u64).collect();
        let cfg = EvmdbTrieConfig {
            max_ram_bytes: 12 * 1024,
            worker_threads: 4,
            nodes_per_shard: 256,
            large_storage_threshold: 32,
        };

        let mut oracle = RefStateOracle::new();
        let mut trie = EvmdbTrie::new(cfg, InMemoryMerkleSlabs::new()).unwrap();

        for cycle in 0u64..3 {
            for step in 1u64..=10 {
                let blk = cycle * 10 + step;
                let delta = random_delta(&mut rng, &addrs, &slots, blk, 25, 40, true);
                apply_to_oracle(&mut oracle, &delta);
                let got = trie.apply_delta(blk, &delta).unwrap();
                assert_eq!(
                    got,
                    oracle.state_root(),
                    "DST mismatch at cycle={cycle} blk={blk}"
                );
            }
            let ck_blk = (cycle + 1) * 10;
            let meta = trie
                .checkpoint_to_slabs(ck_blk, keccak256(&ck_blk.to_le_bytes()))
                .unwrap();
            assert_eq!(meta.state_root, oracle.state_root());

            // Simulate full cold restart from immutable in-memory slab footers!
            let reopened_backend = trie.backend().reopen_from_existing().unwrap();
            trie = EvmdbTrie::reopen_with_backend(cfg, reopened_backend, &meta).unwrap();
            assert_eq!(trie.state_root().unwrap(), oracle.state_root());
        }
    }

    /// Build ground-truth co-located SubtreeSummary hints from RefStateOracle for a set of
    /// addresses and slots (simulating co-located 4 KiB radix pages containing leaf state).
    fn build_oracle_hints_for_shards_and_storages(
        oracle: &RefStateOracle,
        all_addrs: &[Address],
        all_slots: &[SlotKey],
        target_shards: &[u8],
        target_storages: &[Address],
    ) -> Vec<(tempodb_primitives::H256, Vec<SubtreeSummary>)> {
        use std::collections::BTreeMap;
        use tempodb_primitives::H256;
        use tempodb_r3::LeafVal;

        let mut hints: Vec<(H256, Vec<SubtreeSummary>)> = Vec::new();

        // Account 2-nibble bucket summaries for every bucket in target_shards.
        let mut buckets: BTreeMap<(u8, u8), Vec<(H256, LeafVal)>> = BTreeMap::new();
        for &addr in all_addrs {
            let ha = keccak256(addr.as_bytes());
            let n0 = ha.nibble(0);
            if !target_shards.contains(&n0) {
                continue;
            }
            if let Some(acc) = oracle.get_account(&addr) {
                let n1 = ha.nibble(1);
                let lv = encode_account_rlp(&acc).unwrap();
                buckets.entry((n0, n1)).or_default().push((ha, lv));
            }
        }
        let mut acct_summaries = Vec::new();
        for ((n0, n1), mut leaves) in buckets {
            leaves.sort_by_key(|(k, _)| *k);
            acct_summaries.push(SubtreeSummary {
                scope_key: ACCOUNT_SCOPE_KEY,
                prefix: PrefixNibbles::from_two_nibbles(n0, n1),
                root_hash: H256::ZERO,
                inline_len: 0,
                inline_bytes: [0u8; 32],
                child_mask: 0,
                leaves,
            });
        }
        hints.push((H256(ACCOUNT_SCOPE_KEY), acct_summaries));

        // Storage summaries for each target contract (full scope EMPTY prefix).
        for &addr in target_storages {
            let ha = keccak256(addr.as_bytes());
            let mut leaves = Vec::new();
            for &slot in all_slots {
                let v = oracle.get_slot(&addr, &slot);
                if !v.is_zero() {
                    let hs = keccak256(slot.as_be_bytes());
                    let lv = encode_slot_rlp(&v).unwrap();
                    leaves.push((hs, lv));
                }
            }
            leaves.sort_by_key(|(k, _)| *k);
            let sr = oracle.storage_root(&addr);
            hints.push((
                ha,
                vec![SubtreeSummary {
                    scope_key: ha.0,
                    prefix: PrefixNibbles::EMPTY,
                    root_hash: sr,
                    inline_len: 0,
                    inline_bytes: [0u8; 32],
                    child_mask: 0,
                    leaves,
                }],
            ));
        }

        hints
    }

    /// Requirement (c): EvmdbTrie consumes pre-populated co-located reveal hints from RAM with
    /// ZERO additional disk reads to DiskMerkleSlabs and matches RefStateOracle bit-for-bit!
    #[test]
    fn colocated_reveal_hints_zero_extra_disk_io_bit_exact_vs_oracle() {
        let dir = temp_slab_dir("colocated_zero_io");
        let mut rng = Prng::from_seed(0xC010_CA7E);
        let addrs: Vec<Address> = (1u64..=120).map(Address::from_u64).collect();
        let slots: Vec<SlotKey> = (1u64..=64).map(U256::from_u64).collect();

        let mut oracle = RefStateOracle::new();
        let cfg = EvmdbTrieConfig {
            max_ram_bytes: 32 * 1024,
            worker_threads: 4,
            nodes_per_shard: 256,
            large_storage_threshold: 32,
        };

        // Seed 120 accounts + storage (including addrs[0] as a ResidentLarge contract with 48 slots).
        {
            let backend = DiskMerkleSlabs::open(&dir).unwrap();
            let mut trie = EvmdbTrie::new(cfg, backend).unwrap();
            let mut genesis = StateDelta::new();
            for (i, &addr) in addrs.iter().enumerate() {
                genesis.put_account(addr, make_account(&mut rng, i as u64 + 1));
                let n_slots = if i == 0 { 48 } else { 4 };
                for (s, &slot) in slots.iter().enumerate().take(n_slots) {
                    genesis.put_slot(addr, slot, U256::from_u64((i * 100 + s + 1) as u64));
                }
            }
            apply_to_oracle(&mut oracle, &genesis);
            let r1 = trie.apply_delta(1, &genesis).unwrap();
            assert_eq!(r1, oracle.state_root());

            let meta = trie.checkpoint_to_slabs(1, keccak256(b"blk1")).unwrap();
            assert_eq!(meta.state_root, oracle.state_root());
        }

        // Cold reopen from DiskMerkleSlabs: every shard & storage trie starts ColdBlinded/Blinded!
        let (mut reopened, _meta) = EvmdbTrie::reopen_from_dir(&dir, cfg).unwrap();
        assert_eq!(reopened.state_root().unwrap(), oracle.state_root());
        assert_eq!(reopened.backend().stats().reveal_batches, 0);
        assert_eq!(reopened.backend().stats().io_ops_submitted, 0);
        assert_eq!(reopened.backend().stats().bytes_read, 0);

        // Pick target accounts spanning both ResidentLarge (addrs[0]) and ResidentSmall contracts.
        let targets = [addrs[0], addrs[1], addrs[7], addrs[19], addrs[42]];
        let mut target_shards: Vec<u8> = targets
            .iter()
            .map(|a| keccak256(a.as_bytes()).nibble(0))
            .collect();
        target_shards.sort_unstable();
        target_shards.dedup();

        // Pre-populate co-located reveal hints for those shards & contracts.
        let hints = build_oracle_hints_for_shards_and_storages(
            &oracle,
            &addrs,
            &slots,
            &target_shards,
            &targets,
        );
        reopened.prepopulate_reveal_hints(&hints);
        assert!(reopened.reveal_cache().ram_bytes() > 0);

        // 1. Cold point lookups (accounts + large & small storage slots) MUST hit 0 disk IO!
        for &addr in &targets {
            assert_eq!(
                reopened.get_account(&addr).unwrap(),
                oracle.get_account(&addr)
            );
            assert_eq!(
                reopened.get_slot(&addr, &slots[0]).unwrap(),
                oracle.get_slot(&addr, &slots[0])
            );
        }
        assert_eq!(reopened.backend().stats().reveal_batches, 0);
        assert_eq!(reopened.backend().stats().io_ops_submitted, 0);
        assert_eq!(reopened.backend().stats().bytes_read, 0);
        assert_eq!(reopened.backend().stats().summaries_read, 0);

        // 2. Apply a mutating block touching all 5 target accounts (including large storage slot
        // updates, zero-deletion, and account balance/nonce updates) with ZERO disk reads!
        let mut d2 = StateDelta::new();
        d2.put_account(targets[0], make_account(&mut rng, 9001));
        d2.put_slot(targets[0], slots[0], U256::from_u64(0xDEAD_BEEF));
        d2.put_slot(targets[0], slots[5], U256::ZERO); // zero-delete on large storage
        d2.put_slot(targets[0], slots[60], U256::from_u64(777_777)); // new slot on large storage
        d2.put_account(targets[1], make_account(&mut rng, 9002));
        d2.put_slot(targets[1], slots[1], U256::from_u64(123_456));
        d2.put_slot(targets[2], slots[2], U256::ZERO);
        d2.destroy_account(targets[3]);
        d2.put_account(targets[4], make_account(&mut rng, 9005));

        apply_to_oracle(&mut oracle, &d2);
        let got_r2 = reopened.apply_delta(2, &d2).unwrap();
        assert_eq!(
            got_r2,
            oracle.state_root(),
            "bit-exact mismatch after co-located hint reveal + apply_delta"
        );

        // ZERO disk reads to DiskMerkleSlabs occurred throughout the entire reveal + mutation!
        let slab_stats = reopened.backend().stats();
        assert_eq!(slab_stats.reveal_batches, 0);
        assert_eq!(slab_stats.reveal_queries, 0);
        assert_eq!(slab_stats.summaries_read, 0);
        assert_eq!(slab_stats.io_ops_submitted, 0);
        assert_eq!(slab_stats.bytes_read, 0);

        let trie_stats = reopened.stats();
        assert_eq!(trie_stats.cold_reveal_batches, 0);
        assert!(trie_stats.reveal_cache_hits > 0);
        assert!(trie_stats.resident_ram_bytes <= cfg.max_ram_bytes);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Verify bounded-RAM CLOCK eviction works cleanly with pre-populated reveal hints
    /// (evicting unused hints with zero disk writes) AND stale hints are invalidated on mutation.
    #[test]
    fn colocated_reveal_cache_bounded_ram_clock_eviction_and_stale_invalidation() {
        let mut rng = Prng::from_seed(0xC10C_4147);
        let addrs: Vec<Address> = (1u64..=80).map(Address::from_u64).collect();
        let slots: Vec<SlotKey> = (1u64..=12).map(U256::from_u64).collect();

        let mut oracle = RefStateOracle::new();
        let cfg = EvmdbTrieConfig {
            max_ram_bytes: 16 * 1024,
            worker_threads: 2,
            nodes_per_shard: 256,
            large_storage_threshold: 32,
        };
        let mut trie = EvmdbTrie::new(cfg, InMemoryMerkleSlabs::new()).unwrap();

        let mut d1 = StateDelta::new();
        for (i, &addr) in addrs.iter().enumerate() {
            d1.put_account(addr, make_account(&mut rng, i as u64 + 1));
            for (s, &slot) in slots.iter().enumerate().take(3) {
                d1.put_slot(addr, slot, U256::from_u64((i * 10 + s + 1) as u64));
            }
        }
        apply_to_oracle(&mut oracle, &d1);
        assert_eq!(trie.apply_delta(1, &d1).unwrap(), oracle.state_root());
        assert!(trie.resident_ram_bytes() <= cfg.max_ram_bytes);

        // Pre-populate a large batch of speculative hints pushing RAM well above max_ram_bytes.
        let all_shards: Vec<u8> = (0u8..16).collect();
        let hints = build_oracle_hints_for_shards_and_storages(
            &oracle,
            &addrs,
            &slots,
            &all_shards,
            &addrs,
        );
        trie.prepopulate_reveal_hints(&hints);
        assert!(trie.resident_ram_bytes() > cfg.max_ram_bytes);
        let slabs_before = trie.backend().stats().slabs_written;

        // CLOCK eviction must shed unused hints first and strictly restore max_ram_bytes.
        let evicted = trie.enforce_ram_budget(1).unwrap();
        assert!(evicted > 0);
        assert!(trie.resident_ram_bytes() <= cfg.max_ram_bytes);
        assert!(trie.stats().reveal_cache_evictions > 0);
        // Dropping pure read-only hints must not write extra slabs when resident trie already fit.
        assert_eq!(trie.backend().stats().slabs_written, slabs_before);

        // Now test stale-hint invalidation:
        // 1. Pre-populate hints for addrs[0]'s shard + storage.
        let target = addrs[0];
        let target_shard = keccak256(target.as_bytes()).nibble(0);
        let pre_mut_hints = build_oracle_hints_for_shards_and_storages(
            &oracle,
            &addrs,
            &slots,
            &[target_shard],
            &[target],
        );
        trie.prepopulate_reveal_hints(&pre_mut_hints);

        // 2. Mutate addrs[0] -> must invalidate the pre-mutation hints for addrs[0]!
        let mut d2 = StateDelta::new();
        d2.put_account(target, make_account(&mut rng, 55_555));
        d2.put_slot(target, slots[0], U256::from_u64(999_999));
        apply_to_oracle(&mut oracle, &d2);
        assert_eq!(trie.apply_delta(2, &d2).unwrap(), oracle.state_root());

        // 3. Checkpoint and cold reopen; then mutate addrs[0] again WITHOUT re-populating hints
        //    and verify fresh post-block-2 state is loaded bit-for-bit!
        let meta = trie.checkpoint_to_slabs(2, keccak256(b"b2")).unwrap();
        let reopened_backend = trie.backend().reopen_from_existing().unwrap();
        let mut reopened = EvmdbTrie::reopen_with_backend(cfg, reopened_backend, &meta).unwrap();

        let mut d3 = StateDelta::new();
        d3.put_slot(target, slots[1], U256::from_u64(888_888));
        apply_to_oracle(&mut oracle, &d3);
        assert_eq!(reopened.apply_delta(3, &d3).unwrap(), oracle.state_root());
        assert_eq!(
            reopened.get_slot(&target, &slots[0]).unwrap(),
            U256::from_u64(999_999)
        );
        assert_eq!(
            reopened.get_slot(&target, &slots[1]).unwrap(),
            U256::from_u64(888_888)
        );
    }

    /// Verify ParallelR3 directly consumes CoLocatedRevealCache::scoped_provider with zero disk I/O
    /// and computes bit-exact Ethereum MPT roots.
    #[test]
    fn parallel_r3_consumes_scoped_colocated_reveal_provider_bit_exact() {
        use std::collections::BTreeMap;
        use tempodb_primitives::H256;
        use tempodb_r3::{LeafVal, NoopReveal, ParallelR3};

        let mut rng = Prng::from_seed(0xA3C0_10CA);
        let addrs: Vec<Address> = (1u64..=64).map(Address::from_u64).collect();
        let mut oracle = RefStateOracle::new();

        let mut r3 = ParallelR3::new(256);
        let mut noop = NoopReveal;
        let mut per_nibble: [BTreeMap<H256, LeafVal>; 16] =
            core::array::from_fn(|_| BTreeMap::new());

        for (i, &addr) in addrs.iter().enumerate() {
            let acc = make_account(&mut rng, i as u64 + 1);
            oracle.put_account(addr, Some(acc));
            let ha = keccak256(addr.as_bytes());
            let lv = encode_account_rlp(&acc).unwrap();
            r3.upsert(&ha, lv, 1, &mut noop).unwrap();
            per_nibble[ha.nibble(0) as usize].insert(ha, lv);
        }
        assert_eq!(r3.compute_root(2).unwrap(), oracle.state_root());

        // Evict cold subtrees inside ParallelR3 into 32-byte blinded stubs!
        r3.set_watermarks(1, 2);
        let evicted = r3.evict_all(2);
        assert!(evicted > 0);

        // Populate CoLocatedRevealCache with 1-nibble summaries (simulating co-located radix pages).
        let mut cache = CoLocatedRevealCache::new();
        let mut summaries = Vec::new();
        for (n0, map) in per_nibble.into_iter().enumerate() {
            if !map.is_empty() {
                summaries.push(SubtreeSummary {
                    scope_key: ACCOUNT_SCOPE_KEY,
                    prefix: PrefixNibbles::from_one_nibble(n0 as u8),
                    root_hash: H256::ZERO,
                    inline_len: 0,
                    inline_bytes: [0u8; 32],
                    child_mask: 0,
                    leaves: map.into_iter().collect(),
                });
            }
        }
        cache.insert_hints(&[(H256(ACCOUNT_SCOPE_KEY), summaries)]);

        // Upsert mutations into blinded ParallelR3 using CoLocatedRevealCache::scoped_provider!
        let mut provider = cache.scoped_provider(ACCOUNT_SCOPE_KEY);
        for &addr in addrs.iter().take(12) {
            let acc = make_account(&mut rng, 9999);
            oracle.put_account(addr, Some(acc));
            let ha = keccak256(addr.as_bytes());
            let lv = encode_account_rlp(&acc).unwrap();
            r3.upsert(&ha, lv, 3, &mut provider).unwrap();
        }
        assert_eq!(r3.compute_root(2).unwrap(), oracle.state_root());
        assert!(cache.hits() > 0);
    }

    #[cfg(target_os = "linux")]
    fn read_proc_rss_mib() -> (f64, f64) {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let mut hwm_kib = 0u64;
        let mut rss_kib = 0u64;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                hwm_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("VmRSS:") {
                rss_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            }
        }
        (hwm_kib as f64 / 1024.0, rss_kib as f64 / 1024.0)
    }

    /// Measure Peak RSS (< 500 MiB) and 10 blocks x 1,000 txs root_ms on 500k storage slots.
    #[test]
    fn scale_500k_slots_peak_rss_and_10_blocks_root_ms() {
        use std::time::Instant;
        use tempodb_primitives::H256;

        let dir = temp_slab_dir("scale_500k");
        let n_slots = 500_000usize;
        let contract = Address::from_u64(0x5000_0001);
        let h_contract = keccak256(contract.as_bytes());

        // Precompute 500k hashed slots once (using compact hashed delta for fast ingest).
        let mut hashed_slots = Vec::with_capacity(n_slots);
        for i in 0..n_slots as u64 {
            hashed_slots.push(keccak256(&i.to_le_bytes()));
        }

        let cfg = EvmdbTrieConfig {
            max_ram_bytes: 512 * 1024 * 1024,
            worker_threads: 16,
            nodes_per_shard: 1024,
            large_storage_threshold: 256,
        };
        let backend = DiskMerkleSlabs::open(&dir).unwrap();
        let mut trie = EvmdbTrie::new(cfg, backend).unwrap();

        let t_seed = Instant::now();
        let mut genesis = HashedStateDelta::new();
        genesis.put_account(
            h_contract,
            Account {
                nonce: 1,
                balance: U256::from_u64(1_000_000),
                storage_root: EMPTY_ROOT_HASH,
                code_hash: EMPTY_CODE_HASH,
            },
        );
        genesis.storage.reserve(n_slots);
        for (i, &hs) in hashed_slots.iter().enumerate() {
            genesis.put_slot(h_contract, hs, U256::from_u64(i as u64 + 1));
        }
        let gen_root = trie.apply_hashed_delta(1, &genesis).unwrap();
        drop(genesis);
        let seed_ms = t_seed.elapsed().as_secs_f64() * 1000.0;
        assert_ne!(gen_root, EMPTY_ROOT_HASH);

        // Pre-build 10 blocks x 1,000 txs (2 dirty storage slots per tx = 2,000 slot updates/block
        // + 1 contract account update/block).
        let mut rng = Prng::from_seed(0x500B_10CC);
        let mut blocks: Vec<HashedStateDelta> = Vec::with_capacity(10);
        for blk in 2u64..=11 {
            let mut d = HashedStateDelta::new();
            for t in 0..1_000usize {
                let s1 = hashed_slots[(rng.next_u64() as usize) % n_slots];
                let s2 = hashed_slots[(rng.next_u64() as usize) % n_slots];
                d.put_slot(h_contract, s1, U256::from_u64(blk * 100_000 + t as u64 + 1));
                d.put_slot(h_contract, s2, U256::from_u64(blk * 100_000 + t as u64 + 50_001));
            }
            blocks.push(d);
        }

        let t_blocks = Instant::now();
        let mut last_root = H256::ZERO;
        for (i, d) in blocks.iter().enumerate() {
            last_root = trie.apply_hashed_delta(2 + i as u64, d).unwrap();
        }
        let blocks_ms = t_blocks.elapsed().as_secs_f64() * 1000.0;
        assert_ne!(last_root, gen_root);

        #[cfg(target_os = "linux")]
        let (hwm_mib, rss_mib) = read_proc_rss_mib();
        #[cfg(not(target_os = "linux"))]
        let (hwm_mib, rss_mib) = (0.0, 0.0);

        let logical_mib = trie.resident_ram_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "500k slots warm: seed={seed_ms:.1}ms, 10x1000tx root_ms={blocks_ms:.2}ms ({:.2}ms/blk), VmHWM={hwm_mib:.1}MiB, VmRSS={rss_mib:.1}MiB, logical={logical_mib:.1}MiB",
            blocks_ms / 10.0
        );

        // Also verify checkpoint -> cold reopen -> hydrate_blinded_storage -> 10 more blocks
        // keeps Peak RSS strictly bounded (< 500 MiB) and fast!
        let meta = trie
            .checkpoint_to_slabs(11, keccak256(b"ckpt_500k"))
            .unwrap();
        drop(trie);

        let mut reopened = EvmdbTrie::reopen_from_slabs(&dir, &meta, cfg).unwrap();
        let t_reopen_blocks = Instant::now();
        let mut r2 = H256::ZERO;
        for (i, d) in blocks.iter().enumerate() {
            r2 = reopened.apply_hashed_delta(12 + i as u64, d).unwrap();
        }
        let reopen_blocks_ms = t_reopen_blocks.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(r2, last_root);

        #[cfg(target_os = "linux")]
        let (hwm_after_mib, rss_after_mib) = read_proc_rss_mib();
        #[cfg(not(target_os = "linux"))]
        let (hwm_after_mib, rss_after_mib) = (0.0, 0.0);

        println!(
            "500k slots cold-reopen+hydrate+10x1000tx: total={reopen_blocks_ms:.2}ms, VmHWM={hwm_after_mib:.1}MiB, VmRSS={rss_after_mib:.1}MiB"
        );

        assert!(
            hwm_after_mib < 500.0,
            "Peak RSS {hwm_after_mib:.1} MiB exceeded 500 MiB budget!"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
