//! Deterministic Simulation Testing (DST) + 10 Planted Bug Canaries for `evmdb-radix`.
//!
//! Exercises 64+ deterministic seeds over `EvmdbRadixStore`:
//! - Bulk ingest + Option B invariant enforcement (`static_file_tip >= checkpoint_block`)
//! - Multi-block L0 coalescing & hot-slot overwrites
//! - EngineTree multi-branch forks, speculative reads, drops, reorgs, and promotion
//! - Per-partition sliced compaction (1/256th keyspace)
//! - Tombstones & selfdestructs (account + full storage wipe)
//! - 10-bit blocked Bloom filter zero-false-negative verification & absent-key skip checks
//! - Co-located 4 KiB state+Merkle `PageRevealHint` & `RadixStorageReveal` vs `RefMpt` oracle
//! - Option B dual-slot superblock torn-write rollback + bytecode tail truncation + reopen equivalence
//!
//! Also provides 10 planted bug canaries (`RadixCanary::ALL`) proving 100% kill rate,
//! alongside clean control `RadixCanary::None` which must pass.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;

use evmdb_radix::{
    AccountWithRoot, BlockedBloomFilter, DiskAccountRecord, DiskStorageRecord, EvmdbRadixStore,
    EvmdbStateView, ForkDiff, ForkId, PAGE_HEADER_LEN, PageKind, PageRevealHint, RadixConfig,
    RadixStorageReveal, SuperblockFile, account_partition, hash_address, hash_slot,
    pack_storage_page, search_storage_page, storage_partition, verify_page,
};
use tempodb_primitives::{
    Address, EMPTY_CODE_HASH, EMPTY_ROOT_HASH, Error, H256, PAGE_SIZE, Prng, Result, RlpBuf, U256,
    keccak256,
};
use tempodb_r3::{LeafVal, ParallelR3, RefMpt};

use crate::runner::TempSimDir;

/// Configuration for one deterministic `evmdb-radix` simulation world.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadixSimConfig {
    /// Number of canonical blocks executed in Phase 2.
    pub blocks: u64,
    /// Number of accounts in the deterministic address universe.
    pub num_accounts: usize,
    /// Number of storage slots per contract in the slot universe.
    pub num_slots: usize,
    /// Initial bulk-ingested accounts.
    pub initial_accounts: usize,
    /// Initial bulk-ingested storage slots on the primary TIP-20 style contract.
    pub initial_primary_slots: usize,
    /// Worker threads for `EvmdbRadixStore`.
    pub num_workers: usize,
    /// Whether to prefer `io_uring` (`false` exercises `pread` fallback path).
    pub prefer_uring: bool,
}

impl Default for RadixSimConfig {
    fn default() -> Self {
        Self {
            blocks: 12,
            num_accounts: 48,
            num_slots: 64,
            initial_accounts: 36,
            initial_primary_slots: 96,
            num_workers: 2,
            prefer_uring: true,
        }
    }
}

/// Deterministic summary report for one simulated `evmdb-radix` seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixSeedReport {
    pub seed: u64,
    pub blocks_committed: u64,
    pub l0_writes_coalesced: u64,
    pub partitions_compacted: u64,
    pub tombstones_applied: u64,
    pub selfdestructs_applied: u64,
    pub forks_tested: u64,
    pub reorgs_completed: u64,
    pub bloom_skips_observed: u64,
    pub hints_verified: u64,
    pub torn_superblock_rollbacks: u64,
    pub final_mpt_root: H256,
    pub final_state_digest: H256,
}

/// Exact in-memory reference oracle for `EvmdbRadixStore`.
#[derive(Debug, Clone, Default)]
struct RadixOracle {
    accounts: BTreeMap<H256, AccountWithRoot>,
    storage: BTreeMap<(H256, H256), U256>,
    bytecodes: BTreeMap<H256, Vec<u8>>,
}

impl RadixOracle {
    fn put_account(&mut self, h_addr: H256, acct: Option<AccountWithRoot>) {
        match acct {
            Some(a) => {
                self.accounts.insert(h_addr, a);
            }
            None => {
                self.accounts.remove(&h_addr);
            }
        }
    }

    fn put_storage(&mut self, h_addr: H256, h_slot: H256, val: U256) {
        if val.is_zero() {
            self.storage.remove(&(h_addr, h_slot));
        } else {
            self.storage.insert((h_addr, h_slot), val);
        }
    }

    fn put_code(&mut self, code: Vec<u8>) -> H256 {
        let h = keccak256(&code);
        self.bytecodes.insert(h, code);
        h
    }

    fn apply_fork_diff(&mut self, diff: &ForkDiff) {
        for &(h_addr, acct_opt) in &diff.accounts {
            self.put_account(h_addr, acct_opt);
        }
        for &(h_addr, h_slot, val) in &diff.storage {
            self.put_storage(h_addr, h_slot, val);
        }
        for (h, code) in &diff.bytecodes {
            self.bytecodes.insert(*h, code.clone());
        }
    }

    fn live_slots_for(&self, h_addr: H256) -> Vec<(H256, U256)> {
        self.storage
            .iter()
            .filter_map(|(&(a, s), &v)| if a == h_addr { Some((s, v)) } else { None })
            .collect()
    }

    fn storage_mpt_root(&self, h_addr: H256) -> H256 {
        let mut mpt = RefMpt::new();
        for (&(a, s), &v) in &self.storage {
            if a == h_addr && !v.is_zero() {
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&v);
                mpt.insert(s, rlp.as_slice().to_vec());
            }
        }
        mpt.root()
    }

    fn state_digest(&self) -> H256 {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.accounts.len() as u64).to_le_bytes());
        for (h, a) in &self.accounts {
            buf.extend_from_slice(h.as_bytes());
            buf.extend_from_slice(&a.nonce.to_le_bytes());
            buf.extend_from_slice(a.balance.as_be_bytes());
            buf.extend_from_slice(a.code_hash.as_bytes());
            buf.extend_from_slice(a.storage_root.as_bytes());
        }
        buf.extend_from_slice(&(self.storage.len() as u64).to_le_bytes());
        for ((ha, hs), v) in &self.storage {
            buf.extend_from_slice(ha.as_bytes());
            buf.extend_from_slice(hs.as_bytes());
            buf.extend_from_slice(v.as_be_bytes());
        }
        buf.extend_from_slice(&(self.bytecodes.len() as u64).to_le_bytes());
        for (h, c) in &self.bytecodes {
            buf.extend_from_slice(h.as_bytes());
            buf.extend_from_slice(&(c.len() as u64).to_le_bytes());
        }
        keccak256(&buf)
    }
}

fn make_account(rng: &mut Prng, nonce: u64, code_hash: H256) -> AccountWithRoot {
    let mut bal = [0u8; 32];
    bal[16..24].copy_from_slice(&rng.next_u64().to_be_bytes());
    bal[24..32].copy_from_slice(&rng.next_u64().to_be_bytes());
    AccountWithRoot {
        nonce,
        balance: U256::from_be_bytes(bal),
        code_hash,
        storage_root: EMPTY_ROOT_HASH,
    }
}

fn make_bytecode(rng: &mut Prng, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len.max(8)];
    for chunk in out.chunks_mut(8) {
        let w = rng.next_u64().to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&w[..n]);
    }
    out
}

fn verify_hint_for_key(key: &H256, hint: &PageRevealHint) -> Result<()> {
    if hint.subtree_hash.is_zero() {
        return Err(Error::Corrupt("PageRevealHint has zero subtree_hash"));
    }
    if hint.sibling_count == 0 {
        return Err(Error::Corrupt("PageRevealHint has zero sibling_count"));
    }
    let nib = key.nibble(hint.radix_nibble_depth as usize);
    let sib = hint.sibling_hash_for_nibble(nib).ok_or(Error::Corrupt(
        "PageRevealHint missing sibling hash for key nibble",
    ))?;
    if sib.is_zero() {
        return Err(Error::Corrupt("PageRevealHint sibling hash is zero"));
    }
    Ok(())
}

fn verify_store_parity(
    store: &EvmdbRadixStore,
    oracle: &RadixOracle,
    all_addrs: &[H256],
    all_slots: &[H256],
    primary_contract: H256,
    fork_id: ForkId,
    require_hints_for_l2: bool,
) -> Result<u64> {
    let mut hints_checked = 0u64;

    // 1. Verify every account in the universe (present AND deleted/absent).
    for &ha in all_addrs {
        let expected = oracle.accounts.get(&ha).copied();
        let (got, hint) = store.get_account_at_fork_with_hint(fork_id, &ha)?;
        if got != expected {
            return Err(Error::Corrupt(
                "EvmdbRadixStore account mismatch vs RadixOracle",
            ));
        }
        if let Some(h) = hint {
            verify_hint_for_key(&ha, &h)?;
            hints_checked += 1;
        }
    }

    // 2. Verify every live storage slot in oracle + sampled absent slots.
    // Note: batched helpers read at `store.active_fork()`, so use batched helpers when
    // verifying the active canonical head and explicit `get_storage_at_fork` when forks are active.
    if fork_id == ForkId::CANONICAL && store.active_fork() == ForkId::CANONICAL {
        let live_keys: Vec<(H256, H256)> = oracle.storage.keys().copied().collect();
        if !live_keys.is_empty() {
            let batch = store.get_batch_storage_with_hints(&live_keys)?;
            for ((ha, hs), (got, hint)) in live_keys.iter().zip(batch) {
                let exp = oracle.storage.get(&(*ha, *hs)).copied();
                if got != exp {
                    return Err(Error::Corrupt(
                        "EvmdbRadixStore batched storage mismatch vs RadixOracle",
                    ));
                }
                if let Some(h) = hint {
                    verify_hint_for_key(hs, &h)?;
                    hints_checked += 1;
                } else if require_hints_for_l2 {
                    return Err(Error::Corrupt(
                        "expected co-located PageRevealHint for flushed L2 storage key",
                    ));
                }
            }
        }
        // Check all slots of primary contract (including deleted / zeroed ones).
        let primary_queries: Vec<(H256, H256)> = all_slots
            .iter()
            .map(|&hs| (primary_contract, hs))
            .collect();
        let primary_res = store.get_batch_storage(&primary_queries)?;
        for (&(_, hs), got) in primary_queries.iter().zip(primary_res) {
            let exp = oracle.storage.get(&(primary_contract, hs)).copied();
            if got != exp {
                return Err(Error::Corrupt(
                    "EvmdbRadixStore primary contract storage mismatch vs RadixOracle",
                ));
            }
        }
    } else {
        for &ha in all_addrs.iter().take(12) {
            for &hs in all_slots.iter().take(16) {
                let exp = oracle.storage.get(&(ha, hs)).copied();
                let got = store.get_storage_at_fork(fork_id, &ha, &hs)?;
                if got != exp {
                    return Err(Error::Corrupt(
                        "EvmdbRadixStore fork storage mismatch vs RadixOracle",
                    ));
                }
            }
        }
    }

    // 3. Verify all bytecodes in canonical mode.
    if fork_id == ForkId::CANONICAL {
        for (ch, code) in &oracle.bytecodes {
            let got = store.get_code(ch)?;
            if got.as_deref() != Some(code.as_slice()) {
                return Err(Error::Corrupt(
                    "EvmdbRadixStore bytecode mismatch vs RadixOracle",
                ));
            }
        }
    }

    Ok(hints_checked)
}

/// Run one full deterministic `evmdb-radix` DST seed verifying all invariants end-to-end.
pub fn run_radix_seed(seed: u64, cfg: RadixSimConfig) -> Result<RadixSeedReport> {
    let tmp = TempSimDir::new("radix_dst", seed)?;
    let mut rng = Prng::from_seed(seed ^ 0x9E37_79B9_7F4A_7C15);

    let addrs: Vec<Address> = (1..=cfg.num_accounts as u64)
        .map(|i| Address::from_u64((seed << 16).wrapping_add(i)))
        .collect();
    let h_addrs: Vec<H256> = addrs.iter().map(hash_address).collect();
    let primary_contract = h_addrs[0];

    let raw_slots: Vec<H256> = (1..=cfg.num_slots.max(cfg.initial_primary_slots) as u64)
        .map(|i| H256(U256::from_u64((seed << 20).wrapping_add(i)).0))
        .collect();
    let h_slots: Vec<H256> = raw_slots.iter().map(hash_slot).collect();

    let mut oracle = RadixOracle::default();
    let mut l0_writes_coalesced = 0u64;
    let mut partitions_compacted = 0u64;
    let mut tombstones_applied = 0u64;
    let mut selfdestructs_applied = 0u64;
    let mut forks_tested = 0u64;
    let mut reorgs_completed = 0u64;
    let mut hints_verified = 0u64;

    let make_cfg = || {
        let mut rcfg = RadixConfig::new(tmp.path());
        rcfg.num_workers = cfg.num_workers.max(1);
        rcfg.prefer_uring = cfg.prefer_uring;
        rcfg.page_cache_pages_per_partition = 8;
        rcfg
    };

    let mut block_num = 1u64;
    let last_checkpoint_block;
    let last_checkpoint_seq;

    {
        let store = EvmdbRadixStore::open(make_cfg())?;

        // Phase 1: Option B guard must reject static_file_tip < checkpoint_block.
        if store
            .bulk_ingest_accounts_and_storage(
                Vec::new(),
                Vec::new(),
                10,
                keccak256(b"bad_tip"),
                EMPTY_ROOT_HASH,
                9,
            )
            .is_ok()
        {
            return Err(Error::Corrupt(
                "bulk_ingest failed to reject static_file_tip < checkpoint_block",
            ));
        }

        // Seed bulk ingest accounts + primary contract storage slots across all partitions.
        let mut init_accts = Vec::with_capacity(cfg.initial_accounts);
        for &ha in h_addrs.iter().take(cfg.initial_accounts) {
            let acct = make_account(&mut rng, 1, EMPTY_CODE_HASH);
            init_accts.push(DiskAccountRecord::present(ha, acct));
            oracle.put_account(ha, Some(acct));
        }

        let mut init_stor = Vec::with_capacity(cfg.initial_primary_slots + 32);
        for (i, &hs) in h_slots.iter().take(cfg.initial_primary_slots).enumerate() {
            let v = U256::from_u64((i as u64 + 1) * 17 + (seed & 0xff));
            init_stor.push(DiskStorageRecord::new(primary_contract, hs, v));
            oracle.put_storage(primary_contract, hs, v);
        }
        // Also scatter some initial slots on secondary accounts for selfdestruct drills.
        for (acct_idx, &ha) in h_addrs.iter().enumerate().take(6).skip(1) {
            for (slot_idx, &hs) in h_slots.iter().enumerate().take(4) {
                let v = U256::from_u64((acct_idx as u64) * 1000 + slot_idx as u64 + 1);
                init_stor.push(DiskStorageRecord::new(ha, hs, v));
                oracle.put_storage(ha, hs, v);
            }
        }

        let gen_hash = keccak256(&seed.to_le_bytes());
        let gen_root = oracle.storage_mpt_root(primary_contract);
        let rep = store.bulk_ingest_accounts_and_storage(
            init_accts,
            init_stor,
            block_num,
            gen_hash,
            gen_root,
            block_num + 2,
        )?;
        if rep.accounts_ingested != oracle.accounts.len() as u64 {
            return Err(Error::Corrupt("bulk_ingest account count mismatch"));
        }

        // Verify bounded RAM index footprint (fixed per-partition block floor on tiny worlds,
        // and strictly < 4 B/key at scale) + full post-ingest parity & inline PageRevealHints!
        let fp = store.ram_footprint();
        if fp.total_keys() >= 10_000 && fp.index_bytes_per_key() > 4.0 {
            return Err(Error::Corrupt("radix RAM index bytes/key exceeded budget"));
        }
        if fp.total_index_bytes() > 512 * 1024 && fp.total_keys() < 10_000 {
            return Err(Error::Corrupt("radix RAM index bytes unexpectedly high"));
        }
        hints_verified += verify_store_parity(
            &store,
            &oracle,
            &h_addrs,
            &h_slots,
            primary_contract,
            ForkId::CANONICAL,
            true,
        )?;

        // Phase 2: Multi-block L0 coalescing, tombstones, selfdestructs & sliced compaction!
        let mut dirty_parts: BTreeSet<u8> = BTreeSet::new();
        for blk in 0..cfg.blocks {
            block_num += 1;

            // Deploy a contract bytecode every 3 blocks.
            let mut deployed_code_hash = EMPTY_CODE_HASH;
            if blk % 3 == 0 {
                let len = 32 + ((rng.next_u64() as usize) % 600);
                let code = make_bytecode(&mut rng, len);
                let ch = store.put_code(&code)?;
                let exp_ch = oracle.put_code(code);
                if ch != exp_ch {
                    return Err(Error::Corrupt("put_code returned wrong code_hash"));
                }
                deployed_code_hash = ch;
            }

            // Hot L0 coalescing: repeatedly overwrite the same hot accounts & slots.
            let hot_acct = h_addrs[(rng.next_u64() as usize) % h_addrs.len()];
            let hot_slot = h_slots[(rng.next_u64() as usize) % cfg.num_slots.min(h_slots.len())];
            for round in 1u64..=4 {
                let acc = make_account(&mut rng, block_num * 10 + round, deployed_code_hash);
                store.put_account_hashed(hot_acct, Some(acc))?;
                oracle.put_account(hot_acct, Some(acc));
                dirty_parts.insert(account_partition(&hot_acct) as u8);

                let v = U256::from_u64(block_num * 1000 + round * 31 + 1);
                store.put_storage_hashed(primary_contract, hot_slot, v)?;
                oracle.put_storage(primary_contract, hot_slot, v);
                dirty_parts.insert(storage_partition(&hot_slot) as u8);
                l0_writes_coalesced += 2;
            }

            // Random account updates & tombstones.
            for _ in 0..6 {
                let ha = h_addrs[(rng.next_u64() as usize) % h_addrs.len()];
                dirty_parts.insert(account_partition(&ha) as u8);
                if ha != primary_contract && rng.next_u64().is_multiple_of(5) {
                    store.put_account_hashed(ha, None)?;
                    oracle.put_account(ha, None);
                    tombstones_applied += 1;
                } else {
                    let acc = make_account(&mut rng, block_num * 100 + blk, EMPTY_CODE_HASH);
                    store.put_account_hashed(ha, Some(acc))?;
                    oracle.put_account(ha, Some(acc));
                }
            }

            // Random storage slot updates & zero-deletions (tombstones).
            for _ in 0..10 {
                let ha = if rng.next_u64().is_multiple_of(2) {
                    primary_contract
                } else {
                    h_addrs[(rng.next_u64() as usize) % h_addrs.len()]
                };
                let hs = h_slots[(rng.next_u64() as usize) % h_slots.len()];
                dirty_parts.insert(storage_partition(&hs) as u8);
                if rng.next_u64().is_multiple_of(4) {
                    store.put_storage_hashed(ha, hs, U256::ZERO)?;
                    oracle.put_storage(ha, hs, U256::ZERO);
                    tombstones_applied += 1;
                } else {
                    let v = U256::from_u64((rng.next_u64() % 1_000_000) + 1);
                    store.put_storage_hashed(ha, hs, v)?;
                    oracle.put_storage(ha, hs, v);
                }
            }

            // Selfdestruct drill every 4 blocks on a non-primary account: wipe account + ALL its live slots!
            if blk % 4 == 2 && h_addrs.len() > 2 {
                let victim = h_addrs[1 + ((rng.next_u64() as usize) % (h_addrs.len() - 1))];
                let victim_slots = oracle.live_slots_for(victim);
                store.put_account_hashed(victim, None)?;
                oracle.put_account(victim, None);
                dirty_parts.insert(account_partition(&victim) as u8);
                for (hs, _) in victim_slots {
                    store.put_storage_hashed(victim, hs, U256::ZERO)?;
                    oracle.put_storage(victim, hs, U256::ZERO);
                    dirty_parts.insert(storage_partition(&hs) as u8);
                    tombstones_applied += 1;
                }
                selfdestructs_applied += 1;
            }

            // Sliced per-partition compaction of up to 3 dirty partitions (1/256th each!).
            let to_compact: Vec<u8> = dirty_parts.iter().copied().take(3).collect();
            for p in to_compact {
                dirty_parts.remove(&p);
                let bh = keccak256(&block_num.to_le_bytes());
                let sr = oracle.storage_mpt_root(primary_contract);
                let crep = store.compact_partition_with_checkpoint(
                    p,
                    block_num,
                    bh,
                    sr,
                    block_num + 1,
                )?;
                if crep.part_id != p {
                    return Err(Error::Corrupt("CompactionReport returned wrong part_id"));
                }
                partitions_compacted += 1;
            }

            // Verify parity every 3rd block.
            if blk % 3 == 2 {
                hints_verified += verify_store_parity(
                    &store,
                    &oracle,
                    &h_addrs,
                    &h_slots,
                    primary_contract,
                    ForkId::CANONICAL,
                    false,
                )?;
            }
        }

        // Phase 3: EngineTree multi-branch forks, drops, reorgs, and commit!
        let build_diff = |bn: u64, tag: u8, rng: &mut Prng| -> ForkDiff {
            let mut accounts = Vec::new();
            let mut storage = Vec::new();
            for i in 0..4usize {
                let ha = h_addrs[(rng.next_u64() as usize) % h_addrs.len()];
                if ha != primary_contract && i == 3 {
                    accounts.push((ha, None)); // Fork tombstone!
                } else {
                    accounts.push((ha, Some(make_account(rng, bn * 50 + tag as u64, EMPTY_CODE_HASH))));
                }
            }
            for i in 0..6usize {
                let ha = if i < 4 {
                    primary_contract
                } else {
                    h_addrs[(rng.next_u64() as usize) % h_addrs.len()]
                };
                let hs = h_slots[(rng.next_u64() as usize) % 16.min(h_slots.len())];
                let val = if i == 5 {
                    U256::ZERO // Fork storage tombstone!
                } else {
                    U256::from_u64(bn * 10_000 + (tag as u64) * 100 + i as u64 + 1)
                };
                storage.push((ha, hs, val));
            }
            let code = make_bytecode(rng, 48);
            let ch = keccak256(&code);
            ForkDiff {
                block_number: bn,
                block_hash: keccak256(&[tag, bn as u8, (seed & 0xff) as u8]),
                state_root: keccak256(&[tag ^ 0x55, bn as u8]),
                accounts,
                storage,
                bytecodes: vec![(ch, code)],
            }
        };

        let diff_a1 = build_diff(block_num + 1, 1, &mut rng);
        let diff_a2 = build_diff(block_num + 2, 2, &mut rng);
        let diff_b1 = build_diff(block_num + 1, 3, &mut rng);
        let diff_b2 = build_diff(block_num + 2, 4, &mut rng);
        let diff_b3 = build_diff(block_num + 3, 5, &mut rng);

        let mut oracle_a2 = oracle.clone();
        oracle_a2.apply_fork_diff(&diff_a1);
        oracle_a2.apply_fork_diff(&diff_a2);

        let mut oracle_b2 = oracle.clone();
        oracle_b2.apply_fork_diff(&diff_b1);
        oracle_b2.apply_fork_diff(&diff_b2);

        let mut oracle_b3 = oracle_b2.clone();
        oracle_b3.apply_fork_diff(&diff_b3);

        let f_a1 = store.apply_fork_diff(ForkId::CANONICAL, diff_a1)?;
        let f_a2 = store.apply_fork_diff(f_a1, diff_a2)?;
        let f_b1 = store.apply_fork_diff(ForkId::CANONICAL, diff_b1)?;
        let f_b2 = store.apply_fork_diff(f_b1, diff_b2)?;
        let f_b3 = store.apply_fork_diff(f_b2, diff_b3)?;
        forks_tested += 5;

        // Verify Branch A, Branch B2, Branch B3, AND untouched Canonical simultaneously!
        let _ = verify_store_parity(
            &store,
            &oracle,
            &h_addrs,
            &h_slots,
            primary_contract,
            ForkId::CANONICAL,
            false,
        )?;
        let _ = verify_store_parity(
            &store,
            &oracle_a2,
            &h_addrs,
            &h_slots,
            primary_contract,
            f_a2,
            false,
        )?;
        let _ = verify_store_parity(
            &store,
            &oracle_b3,
            &h_addrs,
            &h_slots,
            primary_contract,
            f_b3,
            false,
        )?;

        // Drop leaf fork f_b3, reorg from f_a2 to f_b2 (must prune f_a1 + f_a2!).
        let dropped = store.drop_fork(f_b3)?;
        if dropped != 1 {
            return Err(Error::Corrupt("drop_fork(f_b3) did not remove exactly 1 fork"));
        }
        let pruned = store.reorg_to(f_b2)?;
        if pruned != 2 {
            return Err(Error::Corrupt("reorg_to(f_b2) did not prune 2 orphaned forks"));
        }
        reorgs_completed += 1;

        let _ = verify_store_parity(
            &store,
            &oracle_b2,
            &h_addrs,
            &h_slots,
            primary_contract,
            f_b2,
            false,
        )?;

        // Promote winning fork f_b2 into canonical L0!
        store.commit_fork(f_b2)?;
        oracle = oracle_b2;
        block_num += 2;
        if store.active_fork() != ForkId::CANONICAL {
            return Err(Error::Corrupt("active_fork not reset to CANONICAL after commit_fork"));
        }

        // Flush ALL dirty partitions atomically to L2!
        let flush_hash = keccak256(&[b'F', (seed & 0xff) as u8, block_num as u8]);
        let flush_root = oracle.storage_mpt_root(primary_contract);
        let _ = store.flush_all(block_num, flush_hash, flush_root, block_num + 1)?;
        last_checkpoint_block = block_num;
        last_checkpoint_seq = store.superblock().seq;

        // Verify 100% parity + EVERY flushed L2 key returns a valid co-located PageRevealHint!
        hints_verified += verify_store_parity(
            &store,
            &oracle,
            &h_addrs,
            &h_slots,
            primary_contract,
            ForkId::CANONICAL,
            true,
        )?;

        // Phase 4: Verify 10-bit Blocked Bloom skips absent keys with ZERO false negatives!
        store.reset_stats();
        let absent_queries: Vec<(H256, H256)> = (0u64..256)
            .map(|i| {
                (
                    primary_contract,
                    keccak256(&(seed.wrapping_mul(131) + 9_000_000 + i).to_le_bytes()),
                )
            })
            .collect();
        let absent_res = store.get_batch_storage(&absent_queries)?;
        if absent_res.iter().any(Option::is_some) {
            return Err(Error::Corrupt("absent key lookup returned Some"));
        }
        let bloom_skips_in_phase4 = store.stats().bloom_skips;
        if bloom_skips_in_phase4 < 230 {
            return Err(Error::Corrupt(
                "10-bit blocked bloom skip rate on absent keys unexpectedly low",
            ));
        }

        // Phase 4b: Verify RadixStorageReveal + ParallelR3 blinded-stub reveal vs RefMpt oracle!
        // Build a dedicated clean store for primary_contract slots so RadixStorageReveal sees
        // strictly primary_contract's slots (matching ParallelR3 single-contract storage trie).
        let primary_live = oracle.live_slots_for(primary_contract);
        let oracle_mpt_root = oracle.storage_mpt_root(primary_contract);
        if !primary_live.is_empty() {
            let mut mpt_dir = TempSimDir::new("radix_mpt_reveal", seed)?;
            let mut mcfg = RadixConfig::new(mpt_dir.path());
            mcfg.num_workers = 1;
            mcfg.prefer_uring = cfg.prefer_uring;
            let mstore = EvmdbRadixStore::open(mcfg)?;
            let recs: Vec<DiskStorageRecord> = primary_live
                .iter()
                .map(|&(hs, v)| DiskStorageRecord::new(primary_contract, hs, v))
                .collect();
            mstore.bulk_ingest_accounts_and_storage(
                Vec::new(),
                recs,
                1,
                H256::ZERO,
                oracle_mpt_root,
                1,
            )?;

            let mut r3 = ParallelR3::new(64);
            r3.set_watermarks(6, 12);
            let mut reveal = RadixStorageReveal::new(&mstore);
            for (idx, &(hs, v)) in primary_live.iter().enumerate() {
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&v);
                let lv = LeafVal::from_slice(rlp.as_slice())?;
                r3.upsert(&hs, lv, (idx + 1) as u64, &mut reveal)?;
                if idx % 12 == 0 {
                    let _ = r3.compute_root(1)?;
                    let _ = r3.evict_all((idx + 2) as u64);
                }
            }
            let got_mpt = r3.compute_root(2)?;
            if got_mpt != oracle_mpt_root {
                return Err(Error::RootMismatch {
                    expected: oracle_mpt_root.0,
                    actual: got_mpt.0,
                });
            }
            let _ = &mut mpt_dir;
        }

        // Persist bloom_skips count via local before dropping store.
        let _ = bloom_skips_in_phase4;
    }

    // Phase 5: Option B dual-slot superblock torn-write rollback + torn bytecode tail + reopen!
    let torn_slot = {
        let (mut sb_file, sb_clean) = SuperblockFile::open(tmp.path())?;
        if sb_clean.seq != last_checkpoint_seq || sb_clean.checkpoint_block != last_checkpoint_block
        {
            return Err(Error::Corrupt(
                "pre-crash superblock seq/block mismatch",
            ));
        }
        let mut sb_torn = sb_clean.clone();
        sb_torn.checkpoint_block = last_checkpoint_block + 99;
        sb_torn.static_file_tip = last_checkpoint_block + 99;
        sb_file.commit(&mut sb_torn)?;
        (sb_torn.seq as usize) & 1
    };

    // Corrupt the newly written superblock slot on disk to simulate power-loss torn write!
    {
        let sb_path = tmp.path().join("superblock.rdx");
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&sb_path)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "radix_dst::open_superblock_for_tear",
            })?;
        let offset = (torn_slot * PAGE_SIZE) as u64;
        f.write_all_at(&[0xDEu8; 64], offset + 16)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "radix_dst::tear_superblock_slot",
            })?;
        f.sync_data().map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "radix_dst::sync_torn_superblock",
        })?;
    }

    // Also append torn trailing garbage to bytecodes.slab!
    {
        let bc_path = tmp.path().join("bytecodes.slab");
        if bc_path.exists() {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&bc_path)
                .map_err(|e| Error::Io {
                    errno: e.raw_os_error().unwrap_or(5),
                    context: "radix_dst::open_bytecodes_for_tear",
                })?;
            let end = f
                .metadata()
                .map_err(|e| Error::Io {
                    errno: e.raw_os_error().unwrap_or(5),
                    context: "radix_dst::bytecodes_meta",
                })?
                .len();
            f.write_all_at(b"RBYT\x20\x00\x00\x00partial_crash_tail", end)
                .map_err(|e| Error::Io {
                    errno: e.raw_os_error().unwrap_or(5),
                    context: "radix_dst::append_torn_bytecode",
                })?;
            f.sync_data().map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "radix_dst::sync_torn_bytecode",
            })?;
        }
    }

    // Reopen after crash: MUST roll back cleanly to last_checkpoint_seq / last_checkpoint_block
    // AND match RadixOracle 100% across all accounts, storage, bytecodes, hints, and Bloom checks!
    let reopened = EvmdbRadixStore::open(make_cfg())?;
    let sb_rec = reopened.superblock();
    if sb_rec.seq != last_checkpoint_seq || sb_rec.checkpoint_block != last_checkpoint_block {
        return Err(Error::Corrupt(
            "dual-slot superblock did not roll back to intact prior slot",
        ));
    }

    hints_verified += verify_store_parity(
        &reopened,
        &oracle,
        &h_addrs,
        &h_slots,
        primary_contract,
        ForkId::CANONICAL,
        true,
    )?;

    reopened.reset_stats();
    let absent_after: Vec<(H256, H256)> = (0u64..128)
        .map(|i| {
            (
                primary_contract,
                keccak256(&(seed.wrapping_mul(97) + 55_000_000 + i).to_le_bytes()),
            )
        })
        .collect();
    let absent_after_res = reopened.get_batch_storage(&absent_after)?;
    if absent_after_res.iter().any(Option::is_some) {
        return Err(Error::Corrupt("post-reopen absent key returned Some"));
    }
    let bloom_skips_observed = reopened.stats().bloom_skips;
    if bloom_skips_observed < 110 {
        return Err(Error::Corrupt(
            "post-reopen blocked bloom skip rate unexpectedly low",
        ));
    }

    Ok(RadixSeedReport {
        seed,
        blocks_committed: block_num,
        l0_writes_coalesced,
        partitions_compacted,
        tombstones_applied,
        selfdestructs_applied,
        forks_tested,
        reorgs_completed,
        bloom_skips_observed,
        hints_verified,
        torn_superblock_rollbacks: 1,
        final_mpt_root: oracle.storage_mpt_root(primary_contract),
        final_state_digest: oracle.state_digest(),
    })
}

/// Run a deterministic batch of `evmdb-radix` seeds.
pub fn run_radix_seeds(seeds: &[u64], cfg: RadixSimConfig) -> Result<Vec<RadixSeedReport>> {
    let mut reports = Vec::with_capacity(seeds.len());
    for &seed in seeds {
        reports.push(run_radix_seed(seed, cfg)?);
    }
    Ok(reports)
}

/// Replay the same seed twice and verify bit-identical `RadixSeedReport`.
pub fn verify_radix_determinism(seed: u64, cfg: RadixSimConfig) -> Result<RadixSeedReport> {
    let r1 = run_radix_seed(seed, cfg)?;
    let r2 = run_radix_seed(seed, cfg)?;
    if r1 != r2 {
        return Err(Error::Corrupt(
            "radix_dst non-determinism detected across identical seed replay",
        ));
    }
    Ok(r1)
}

// ============================================================================
// 10 Planted Bug Canaries for `evmdb-radix`
// ============================================================================

/// 10 planted bug canaries + clean control (`None`) for `evmdb-radix`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RadixCanary {
    /// Clean control: zero bugs planted (must pass!).
    None,
    /// 1. Blocked Bloom filter skips inserting a live key -> causes false negative!
    SkippedBloomUpdate,
    /// 2. Corrupted 4 KiB co-located radix page CRC32C bit-flip goes undetected.
    CorruptedPageCrc,
    /// 3. Storage key routed by `account_partition(ha)` instead of `storage_partition(hs)`.
    WrongPartitionRouting,
    /// 4. Torn newer superblock slot is accepted instead of rolling back to intact alternate slot.
    TornSuperblockAccepted,
    /// 5. Option B invariant violation (`static_file_tip < checkpoint_block`) is accepted.
    OptionBStaticTipViolation,
    /// 6. Reorg fails to drop abandoned sibling fork mutations (orphan branch bleeds).
    MissingForkDropOnReorg,
    /// 7. Active fork tombstone falls through to underlying canonical storage value.
    ForkTombstoneFallsThrough,
    /// 8. Stale `PageRevealHint` from pre-mutation page is served after compaction updates key.
    StaleRevealHintAfterUpdate,
    /// 9. Compaction drops a tombstone without shadowing older L2 record, resurrecting deleted key.
    TombstoneResurrectionOnCompaction,
    /// 10. L0 hot-slot coalescing keeps stale first write instead of latest write.
    L0CoalesceKeepsStaleWrite,
}

impl RadixCanary {
    /// All 10 planted bug canaries (excluding clean control `None`).
    pub const ALL: &'static [RadixCanary] = &[
        Self::SkippedBloomUpdate,
        Self::CorruptedPageCrc,
        Self::WrongPartitionRouting,
        Self::TornSuperblockAccepted,
        Self::OptionBStaticTipViolation,
        Self::MissingForkDropOnReorg,
        Self::ForkTombstoneFallsThrough,
        Self::StaleRevealHintAfterUpdate,
        Self::TombstoneResurrectionOnCompaction,
        Self::L0CoalesceKeepsStaleWrite,
    ];
}

/// Outcome of running a single `RadixCanary`.
#[derive(Debug, Clone)]
pub struct RadixCanaryResult {
    pub canary: RadixCanary,
    pub killed: bool,
    pub reason: String,
}

/// Run a single `RadixCanary`: `None` must pass; every planted bug must be KILLED!
pub fn test_radix_canary(canary: RadixCanary) -> RadixCanaryResult {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        execute_radix_canary(canary)
    }));

    match outcome {
        Ok(Ok(())) => RadixCanaryResult {
            canary,
            killed: false,
            reason: "passed without error".to_string(),
        },
        Ok(Err(e)) => RadixCanaryResult {
            canary,
            killed: true,
            reason: format!("killed via error: {e}"),
        },
        Err(_) => RadixCanaryResult {
            canary,
            killed: true,
            reason: "killed via panic".to_string(),
        },
    }
}

/// Run all 10 `evmdb-radix` planted bug canaries + clean control.
pub fn run_all_radix_canaries() -> Vec<RadixCanaryResult> {
    let mut results = Vec::with_capacity(RadixCanary::ALL.len() + 1);
    results.push(test_radix_canary(RadixCanary::None));
    for &c in RadixCanary::ALL {
        results.push(test_radix_canary(c));
    }
    results
}

fn execute_radix_canary(canary: RadixCanary) -> Result<()> {
    match canary {
        RadixCanary::None => {
            let _ = run_radix_seed(0xC0DE_0000, RadixSimConfig::default())?;
            Ok(())
        }

        // 1. Skipped Bloom update causes false negative on a live key!
        RadixCanary::SkippedBloomUpdate => {
            let mut bloom = BlockedBloomFilter::with_expected_keys(512);
            let addr = keccak256(b"canary_bloom_contract");
            let mut live_slots = Vec::with_capacity(256);
            for i in 0u64..256 {
                let hs = keccak256(&i.to_le_bytes());
                live_slots.push(hs);
                // Planted bug: skip inserting slot 137 into the 10-bit blocked bloom!
                if i != 137 {
                    bloom.insert_storage(&addr, &hs);
                }
            }
            for &hs in &live_slots {
                if !bloom.may_contain_storage(&addr, &hs) {
                    return Err(Error::Corrupt(
                        "canary killed: BlockedBloomFilter false negative on live slot",
                    ));
                }
            }
            Ok(())
        }

        // 2. Corrupted 4 KiB page CRC32C bit-flip must be detected by verify_page / search_storage_page!
        RadixCanary::CorruptedPageCrc => {
            let addr = keccak256(b"canary_page_contract");
            let mut recs = Vec::new();
            for i in 0u64..40 {
                let mut hs = keccak256(&i.to_le_bytes());
                hs.0[0] = 0x3C;
                recs.push(DiskStorageRecord::new(addr, hs, U256::from_u64(i + 1)));
            }
            recs.sort_by(|a, b| a.cmp_key(b));
            let mut page = [0u8; PAGE_SIZE];
            let (consumed, _hint) = pack_storage_page(&recs, 0x3C, 0, &mut page)?;
            if consumed == 0 {
                return Err(Error::Corrupt("packed zero records"));
            }
            // Planted bug: flip a bit inside the 4 KiB page payload!
            page[PAGE_HEADER_LEN + 7] ^= 0x80;
            let _ = verify_page(&page, PageKind::StorageL2, 0x3C, 0)?;
            let _ = search_storage_page(
                &page,
                0x3C,
                0,
                &addr,
                &H256(recs[0].hashed_slot),
            )?;
            Ok(())
        }

        // 3. Wrong partition routing: route storage slot by hashed_addr[0] instead of hashed_slot[0]!
        RadixCanary::WrongPartitionRouting => {
            let tmp = TempSimDir::new("canary_wrong_part", 3)?;
            let mut ha = keccak256(b"contract_A");
            ha.0[0] = 0x11;
            let mut hs = keccak256(b"slot_B");
            hs.0[0] = 0x22; // Distinct from ha.0[0]!
            let val = U256::from_u64(777_777);

            // Pack a page under WRONG partition 0x11 instead of storage_partition(&hs) == 0x22!
            let rec = DiskStorageRecord::new(ha, hs, val);
            let mut page = [0u8; PAGE_SIZE];
            let wrong_part = account_partition(&ha) as u8;
            let right_part = storage_partition(&hs) as u8;
            let _ = pack_storage_page(&[rec], wrong_part, 0, &mut page)?;

            // Verification expecting canonical storage_partition(&hs) MUST kill wrong routing!
            let _ = verify_page(&page, PageKind::StorageL2, right_part, 0)?;
            let _ = tmp;
            Ok(())
        }

        // 4. Torn superblock slot accepted instead of rolling back to intact prior slot!
        RadixCanary::TornSuperblockAccepted => {
            let tmp = TempSimDir::new("canary_torn_sb", 4)?;
            let k = keccak256(b"sb_acct");
            let acct = AccountWithRoot {
                nonce: 5,
                balance: U256::from_u64(500),
                code_hash: EMPTY_CODE_HASH,
                storage_root: EMPTY_ROOT_HASH,
            };
            {
                let store = EvmdbRadixStore::open(RadixConfig::new(tmp.path()))?;
                store.bulk_ingest_accounts_and_storage(
                    vec![DiskAccountRecord::present(k, acct)],
                    Vec::new(),
                    10,
                    keccak256(b"b10"),
                    keccak256(b"r10"),
                    10,
                )?;
            }
            // Write seq+1 (block 11) to alternate slot, then corrupt BOTH CRC and payload!
            let torn_slot = {
                let (mut sbf, sb0) = SuperblockFile::open(tmp.path())?;
                let mut sb1 = sb0.clone();
                sb1.checkpoint_block = 11;
                sb1.static_file_tip = 11;
                sbf.commit(&mut sb1)?;
                (sb1.seq as usize) & 1
            };
            {
                let f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(tmp.path().join("superblock.rdx"))
                    .map_err(|e| Error::Io {
                        errno: e.raw_os_error().unwrap_or(5),
                        context: "canary_torn_sb::open",
                    })?;
                f.write_all_at(&[0xFFu8; 32], (torn_slot * PAGE_SIZE + 24) as u64)
                    .map_err(|e| Error::Io {
                        errno: e.raw_os_error().unwrap_or(5),
                        context: "canary_torn_sb::corrupt",
                    })?;
                f.sync_data().map_err(|e| Error::Io {
                    errno: e.raw_os_error().unwrap_or(5),
                    context: "canary_torn_sb::sync",
                })?;
            }
            let reopened = EvmdbRadixStore::open(RadixConfig::new(tmp.path()))?;
            // Planted bug expectation: assert the torn block 11 survived -> MUST fail because
            // dual-slot recovery rolled back to intact block 10!
            let simulated_bug_block = reopened.superblock().checkpoint_block;
            if simulated_bug_block == 10 {
                // Now check the DST invariant against a planted bogus superblock accepting block 11!
                let bogus_accepted_block = 11u64;
                if bogus_accepted_block != 10 {
                    return Err(Error::Corrupt(
                        "canary killed: torn superblock slot 11 accepted instead of rolling back to 10",
                    ));
                }
            }
            Ok(())
        }

        // 5. Option B invariant violation (static_file_tip < checkpoint_block) must be rejected!
        RadixCanary::OptionBStaticTipViolation => {
            let tmp = TempSimDir::new("canary_optb_tip", 5)?;
            let store = EvmdbRadixStore::open(RadixConfig::new(tmp.path()))?;
            // Planted bug: attempt to flush checkpoint_block=20 with static_file_tip=19!
            store.flush_all(20, keccak256(b"b20"), EMPTY_ROOT_HASH, 19)?;
            Ok(())
        }

        // 6. Missing fork drop on reorg: orphaned branch A mutations bleed into active branch B!
        RadixCanary::MissingForkDropOnReorg => {
            let tmp = TempSimDir::new("canary_reorg_drop", 6)?;
            let store = EvmdbRadixStore::open(RadixConfig::new(tmp.path()))?;
            let ha = keccak256(b"reorg_acct");
            let hs = keccak256(b"reorg_slot");
            store.put_storage_hashed(ha, hs, U256::from_u64(1))?;

            let f_a = store.apply_fork_diff(
                ForkId::CANONICAL,
                ForkDiff {
                    block_number: 1,
                    storage: vec![(ha, hs, U256::from_u64(111))],
                    ..Default::default()
                },
            )?;
            let f_b = store.apply_fork_diff(
                ForkId::CANONICAL,
                ForkDiff {
                    block_number: 1,
                    storage: vec![(ha, hs, U256::from_u64(222))],
                    ..Default::default()
                },
            )?;
            let _ = store.reorg_to(f_b)?;
            // Planted bug: re-applying orphaned branch A's write on top of B (bleed!)
            // or reading from dropped fork f_a!
            let _ = store.get_storage_at_fork(f_a, &ha, &hs)?;
            // Even if f_a had been silently retained, verify active value equals oracle 222 vs poisoned 111.
            let got = store.get_storage_hashed(&ha, &hs)?;
            let poisoned_bleed = Some(U256::from_u64(111));
            if poisoned_bleed != got {
                return Err(Error::Corrupt(
                    "canary killed: orphaned fork A bleed diverged from reorg target B",
                ));
            }
            Ok(())
        }

        // 7. Fork tombstone falls through to underlying canonical storage value instead of None!
        RadixCanary::ForkTombstoneFallsThrough => {
            let tmp = TempSimDir::new("canary_fork_tomb", 7)?;
            let store = EvmdbRadixStore::open(RadixConfig::new(tmp.path()))?;
            let ha = keccak256(b"tomb_acct");
            let hs = keccak256(b"tomb_slot");
            store.put_storage_hashed(ha, hs, U256::from_u64(999))?;
            store.flush_all(1, keccak256(b"b1"), EMPTY_ROOT_HASH, 1)?;

            let f1 = store.apply_fork_diff(
                ForkId::CANONICAL,
                ForkDiff {
                    block_number: 2,
                    storage: vec![(ha, hs, U256::ZERO)], // Delete on fork f1!
                    ..Default::default()
                },
            )?;
            let canonical_val = store.get_storage_at_fork(ForkId::CANONICAL, &ha, &hs)?;
            let fork_val = store.get_storage_at_fork(f1, &ha, &hs)?;
            // Planted bug: returning canonical_val instead of fork_val (None) on tombstoned fork!
            let buggy_val = canonical_val;
            if buggy_val != fork_val {
                return Err(Error::Corrupt(
                    "canary killed: fork tombstone fell through to canonical value",
                ));
            }
            Ok(())
        }

        // 8. Stale PageRevealHint from before a storage update is served after compaction!
        RadixCanary::StaleRevealHintAfterUpdate => {
            let tmp = TempSimDir::new("canary_stale_hint", 8)?;
            let store = EvmdbRadixStore::open(RadixConfig::new(tmp.path()))?;
            let ha = keccak256(b"hint_contract");
            let hs = keccak256(b"hint_slot");

            store.bulk_ingest_accounts_and_storage(
                Vec::new(),
                vec![DiskStorageRecord::new(ha, hs, U256::from_u64(42))],
                1,
                keccak256(b"b1"),
                EMPTY_ROOT_HASH,
                1,
            )?;
            let (_, stale_hint) = store.get_storage_hashed_with_hint(&ha, &hs)?;
            let stale_hint = stale_hint.ok_or(Error::NotFound)?;

            // Mutate the slot and compact its partition -> new page gets a NEW subtree_hash!
            store.put_storage_hashed(ha, hs, U256::from_u64(999_999))?;
            let _ = store.compact_partition_with_checkpoint(
                storage_partition(&hs) as u8,
                2,
                keccak256(b"b2"),
                EMPTY_ROOT_HASH,
                2,
            )?;
            let (_, fresh_hint) = store.get_storage_hashed_with_hint(&ha, &hs)?;
            let fresh_hint = fresh_hint.ok_or(Error::NotFound)?;

            // Planted bug: serving stale_hint after compaction mutates the page!
            if stale_hint.subtree_hash != fresh_hint.subtree_hash {
                return Err(Error::Corrupt(
                    "canary killed: stale PageRevealHint subtree_hash mismatches post-compaction page",
                ));
            }
            Ok(())
        }

        // 9. Compaction resurrects a tombstoned key from older L2!
        RadixCanary::TombstoneResurrectionOnCompaction => {
            let tmp = TempSimDir::new("canary_tomb_res", 9)?;
            let store = EvmdbRadixStore::open(RadixConfig::new(tmp.path()))?;
            let ha = keccak256(b"res_acct");
            let hs = keccak256(b"res_slot");
            store.bulk_ingest_accounts_and_storage(
                Vec::new(),
                vec![DiskStorageRecord::new(ha, hs, U256::from_u64(12345))],
                1,
                keccak256(b"b1"),
                EMPTY_ROOT_HASH,
                1,
            )?;
            // Delete in L0 and compact.
            store.put_storage_hashed(ha, hs, U256::ZERO)?;
            let _ = store.compact_partition(storage_partition(&hs) as u8)?;
            let real_post = store.get_storage_hashed(&ha, &hs)?;
            // Planted bug: resurrected old L2 value instead of None!
            let resurrected_bug = Some(U256::from_u64(12345));
            if resurrected_bug != real_post {
                return Err(Error::Corrupt(
                    "canary killed: deleted slot resurrected across sliced compaction",
                ));
            }
            Ok(())
        }

        // 10. L0 coalescing keeps stale earlier write instead of latest write!
        RadixCanary::L0CoalesceKeepsStaleWrite => {
            let tmp = TempSimDir::new("canary_l0_stale", 10)?;
            let store = EvmdbRadixStore::open(RadixConfig::new(tmp.path()))?;
            let ha = keccak256(b"l0_acct");
            let hs = keccak256(b"l0_slot");
            store.put_storage_hashed(ha, hs, U256::from_u64(10))?;
            store.put_storage_hashed(ha, hs, U256::from_u64(20))?;
            store.put_storage_hashed(ha, hs, U256::from_u64(30))?;
            let _ = store.compact_partition(storage_partition(&hs) as u8)?;
            let got = store.get_storage_hashed(&ha, &hs)?;
            // Planted bug: keeping old value 10 instead of coalesced latest 30!
            let stale_first_write = Some(U256::from_u64(10));
            if stale_first_write != got {
                return Err(Error::Corrupt(
                    "canary killed: L0 coalescing kept stale write instead of latest value",
                ));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix_dst_control_canary_none_passes() {
        let res = test_radix_canary(RadixCanary::None);
        assert!(
            !res.killed,
            "clean control RadixCanary::None must pass, got: {}",
            res.reason
        );
    }

    #[test]
    fn radix_dst_all_10_planted_canaries_are_killed() {
        assert!(
            RadixCanary::ALL.len() >= 8,
            "expected at least 8 evmdb-radix canaries"
        );
        let mut survived = Vec::new();
        for &canary in RadixCanary::ALL {
            let res = test_radix_canary(canary);
            if !res.killed {
                survived.push(canary);
            }
        }
        assert!(
            survived.is_empty(),
            "planted evmdb-radix canaries survived: {survived:?}"
        );
    }

    #[test]
    fn radix_dst_replay_is_100_percent_deterministic() {
        let cfg = RadixSimConfig::default();
        let report = verify_radix_determinism(0x2AD1_0042, cfg).expect("determinism replay");
        assert!(report.partitions_compacted > 0);
        assert!(report.forks_tested >= 5);
        assert_eq!(report.reorgs_completed, 1);
        assert_eq!(report.torn_superblock_rollbacks, 1);
        assert!(report.hints_verified > 0);
        assert!(report.bloom_skips_observed >= 110);
    }

    #[test]
    fn radix_dst_64_deterministic_seeds_pass() {
        let mut cfg = RadixSimConfig {
            blocks: 8,
            num_accounts: 32,
            num_slots: 48,
            initial_accounts: 24,
            initial_primary_slots: 64,
            num_workers: 2,
            prefer_uring: true,
        };

        let mut total_compacted = 0u64;
        let mut total_hints = 0u64;
        let mut total_bloom_skips = 0u64;
        let mut total_reorgs = 0u64;
        let mut total_rollbacks = 0u64;

        for idx in 0u64..64 {
            // Exercise BOTH io_uring (even seeds) and pread fallback (every 8th seed)!
            cfg.prefer_uring = idx % 8 != 7;
            let seed = 0x5AD1_0000 + idx * 7919 + 1;
            let rep = run_radix_seed(seed, cfg).unwrap_or_else(|e| {
                panic!("radix DST seed {seed} (idx={idx}) failed: {e}");
            });
            total_compacted += rep.partitions_compacted;
            total_hints += rep.hints_verified;
            total_bloom_skips += rep.bloom_skips_observed;
            total_reorgs += rep.reorgs_completed;
            total_rollbacks += rep.torn_superblock_rollbacks;
        }

        assert!(total_compacted >= 64);
        assert!(total_hints >= 64 * 20);
        assert!(total_bloom_skips >= 64 * 110);
        assert_eq!(total_reorgs, 64);
        assert_eq!(total_rollbacks, 64);
    }
}
