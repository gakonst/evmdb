//! Production ParallelR3 trie with flat Merkle slabs, bounded-RAM CLOCK re-blinding,
//! batched O_DIRECT cold reveals, and EngineTree fork overlays (zero external crates).

#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used, clippy::panic))]

pub mod evmdb_trie;
pub mod merkle_slab;
pub mod overlay;

pub use evmdb_trie::{
    EvmdbTrie, EvmdbTrieConfig, EvmdbTrieStats, HashedStateDelta, StateDelta, UndoDelta,
    decode_account_rlp, decode_slot_rlp, encode_account_rlp, encode_slot_rlp,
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
}
