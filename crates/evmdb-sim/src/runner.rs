#![allow(clippy::needless_range_loop)]
//! Full deterministic simulation lifecycle runner for `evmdb-disk` + `evmdb-trie`.
//!
//! Tests multi-block Ethereum + TIP-20 state/KV mutations, EngineTree multi-branch forks
//! & arbitrary-depth reorgs (inside L0 and across checkpoints), aggressive bounded-RAM
//! CLOCK eviction + batched cold disk slab reveals, concurrent L1->L2 compaction reads,
//! disk fault injection (torn superblocks, slab CRC32C bit-flips, SIGKILL orphans), and
//! Option B crash recovery via BOTH BAL replay and full tx-replay fallback.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use evmdb_disk::{
    DiskSuperblock, EvmdbDiskStore, SUPERBLOCK_FILENAME, StoreConfig, open_slab, slab_path,
};
use evmdb_trie::{DiskMerkleSlabs, EngineTreeOverlay, EvmdbTrie, EvmdbTrieConfig};
use tempodb_primitives::{
    Address, Error, H256, PAGE_SIZE, Prng, Result, SECTOR_SIZE, U256, keccak256,
};
use tempodb_r3::RefStateOracle;

use crate::recovery::{RecoveryMode, StaticFileBlock, StaticFilesStore, recover_option_b};
use crate::workload::{
    KvOracle, KvUndo, OracleStateView, TABLE_ACCOUNTS, TABLE_STORAGE, WorldParams,
    apply_delta_to_oracle, apply_kv_ops_canonical, apply_kv_ops_fork, execute_txs,
    generate_block_txs, make_block_hash, storage_kv_key, to_hashed_delta, verify_fork_kv_parity,
    verify_full_parity,
};

static DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

/// RAII temporary simulation directory automatically cleaned up on drop.
#[derive(Debug)]
pub struct TempSimDir {
    path: PathBuf,
}

impl TempSimDir {
    pub fn new(tag: &str, seed: u64) -> Result<Self> {
        let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "evmdb_sim_{}_{}_{}_{}",
            tag,
            seed,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "create TempSimDir",
        })?;
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn subdir(&self, name: &str) -> Result<PathBuf> {
        let p = self.path.join(name);
        fs::create_dir_all(&p).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "create TempSimDir subdir",
        })?;
        Ok(p)
    }
}

impl Drop for TempSimDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Configuration for a deterministic simulated world run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimConfig {
    /// Number of canonical epochs/steps to advance (each world also injects forks & reorgs).
    pub blocks: u64,
    /// Number of Ethereum accounts in the world address pool.
    pub num_accounts: usize,
    /// Number of storage slots in the world slot pool.
    pub num_slots: usize,
    /// Transactions generated per block.
    pub txs_per_block: usize,
    /// Tiny RAM budget for `EvmdbTrie` to force aggressive CLOCK eviction to disk slabs.
    pub max_ram_bytes: usize,
    /// Worker threads for `EvmdbTrie` parallel Keccak-256 hashing.
    pub trie_worker_threads: usize,
    /// L1 slab count that triggers compaction (0 = manual compaction drills only).
    pub l1_compaction_trigger: usize,
    /// Enable `O_DIRECT` on `EvmdbDiskStore`.
    pub o_direct: bool,
    /// Enable fault injection (torn superblocks, CRC32C probes, SIGKILL orphans, crashes).
    pub inject_faults: bool,
    /// Enable concurrent reader threads hammering `EvmdbDiskStore` during L1->L2 compaction.
    pub concurrent_compaction_reads: bool,
    /// Verify full table scans on every single block (otherwise every 4th block + milestones).
    pub full_scan_every_block: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            blocks: 20,
            num_accounts: 64,
            num_slots: 20,
            txs_per_block: 14,
            max_ram_bytes: 20 * 1024, // 20 KiB forces heavy CLOCK eviction & cold reveals!
            trie_worker_threads: 1,
            l1_compaction_trigger: 0, // Driven deterministically in the runner with concurrent reads
            o_direct: true,
            inject_faults: true,
            concurrent_compaction_reads: true,
            full_scan_every_block: false,
        }
    }
}

/// Deterministic summary report for one simulated seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedReport {
    pub seed: u64,
    pub blocks_committed: u64,
    pub forks_tested: u64,
    pub reorgs_completed: u64,
    pub checkpoints_flushed: u64,
    pub compactions_run: u64,
    pub crashes_recovered_bal: u64,
    pub crashes_recovered_hashed_bal: u64,
    pub crashes_recovered_tx_fallback: u64,
    pub torn_superblocks_recovered: u64,
    pub crc_faults_detected: u64,
    pub subtrees_evicted: u64,
    pub cold_reveal_batches: u64,
    pub concurrent_compaction_reads: u64,
    pub coalesced_writes: u64,
    pub final_state_root: H256,
    pub final_kv_digest: H256,
}

#[derive(Debug)]
struct CanonicalUndoEntry {
    block_num: u64,
    block_hash: H256,
    kv_undo: KvUndo,
    oracle_snapshot: RefStateOracle,
}

#[derive(Debug)]
struct StagedForkBlock {
    block_hash: H256,
    parent_hash: H256,
    block_num: u64,
    txs: Vec<crate::workload::SimTx>,
    delta: evmdb_trie::StateDelta,
    kv_ops: Vec<crate::workload::KvOp>,
    expected_root: H256,
}

type KvRows = Vec<(Vec<u8>, Vec<u8>)>;

/// Run one complete deterministic simulated world for `seed`.
pub fn run_seed(seed: u64, config: SimConfig) -> Result<SeedReport> {
    let temp = TempSimDir::new("world", seed)?;
    let disk_dir = temp.subdir("disk")?;
    let trie_dir = temp.subdir("trie")?;

    let store_cfg = StoreConfig {
        max_batch_size: 256,
        o_direct: config.o_direct,
        l1_compaction_trigger: config.l1_compaction_trigger,
        background_worker: true,
    };
    let trie_cfg = EvmdbTrieConfig {
        max_ram_bytes: config.max_ram_bytes,
        worker_threads: config.trie_worker_threads,
        nodes_per_shard: 256,
        large_storage_threshold: 20,
    };

    let mut disk = EvmdbDiskStore::open_with_config(&disk_dir, store_cfg.clone())?;
    let genesis_hash = make_block_hash(seed, 0, 0);
    let trie_backend = DiskMerkleSlabs::open_with_pread(&trie_dir)?;
    let trie = EvmdbTrie::new(trie_cfg, trie_backend)?;
    let mut overlay = EngineTreeOverlay::new(genesis_hash, trie);

    let params = WorldParams::generate(seed, config.num_accounts, config.num_slots);
    let mut rng = Prng::from_seed(seed ^ 0xD570_1234_ABCD_9876u64);
    let mut oracle = RefStateOracle::new();
    let mut kv_oracle = KvOracle::new();
    let mut static_files = StaticFilesStore::new();
    let mut undo_stack: Vec<CanonicalUndoEntry> = Vec::new();

    // Backup of prior merkle_meta.bin so we can simulate a torn evmdb.superblock flip
    // right before merkle_meta.bin updates (authentic atomic commit ordering!).
    let mut prev_merkle_meta_bytes: Option<Vec<u8>> = None;
    let mut last_checkpoint_block = 0u64;
    let mut prev_checkpoint_block = 0u64;
    let pre_checkpoint_hash: Option<H256>;

    let mut report = SeedReport {
        seed,
        blocks_committed: 0,
        forks_tested: 0,
        reorgs_completed: 0,
        checkpoints_flushed: 0,
        compactions_run: 0,
        crashes_recovered_bal: 0,
        crashes_recovered_hashed_bal: 0,
        crashes_recovered_tx_fallback: 0,
        torn_superblocks_recovered: 0,
        crc_faults_detected: 0,
        subtrees_evicted: 0,
        cold_reveal_batches: 0,
        concurrent_compaction_reads: 0,
        coalesced_writes: 0,
        final_state_root: H256::ZERO,
        final_kv_digest: H256::ZERO,
    };

    // Helper closure-style function to commit a canonical block through all layers.
    let mut canonical_num = 0u64;
    let mut branch_nonce = 1u64;

    // Seed initial accounts & TIP-20 contracts in block 1 so CLOCK eviction & forks have rich state.
    {
        canonical_num += 1;
        let parent_hash = overlay.canonical_head();
        let block_hash = make_block_hash(seed, canonical_num, 0);
        let mut init_txs =
            Vec::with_capacity(params.addresses.len() + params.tip20_tokens.len() * 4);
        for (idx, &addr) in params.addresses.iter().enumerate() {
            let deploy = if idx.is_multiple_of(10) {
                Some((seed ^ (idx as u64 + 1), 700 + (idx % 5) * 120))
            } else {
                None
            };
            init_txs.push(crate::workload::SimTx::AccountUpdate {
                addr,
                balance_add: 100_000 + (idx as u64) * 13,
                bump_nonce: true,
                deploy_code_seed: deploy,
            });
            // Give first 24 accounts initial storage slots to pressure CLOCK eviction early.
            if idx < 24 {
                for s in 0..3.min(params.slots.len()) {
                    init_txs.push(crate::workload::SimTx::StorageWrite {
                        addr,
                        slot: params.slots[s],
                        value: U256::from_u64(((idx + 1) * 100 + s + 1) as u64),
                    });
                }
            }
        }
        // Populate TIP-20 transfers so hot slots exist immediately.
        for (ti, &tok) in params.tip20_tokens.iter().enumerate() {
            for h in 0..4.min(params.addresses.len()) {
                let to = params.addresses[(h + 1) % params.addresses.len()];
                init_txs.push(crate::workload::SimTx::Tip20Transfer {
                    token: tok,
                    from: params.addresses[h],
                    to,
                    amount: 50 + (ti as u64 + 1) * 10,
                    fee: 5,
                    hot_fee_slot: params.hot_slots[ti % params.hot_slots.len()],
                });
            }
        }

        let (delta, kv_ops) = {
            let mut view = OracleStateView {
                oracle: &oracle,
                kv: &kv_oracle,
            };
            execute_txs(&mut view, canonical_num, &init_txs)?
        };
        let oracle_snap = oracle.clone();
        apply_delta_to_oracle(&mut oracle, &delta);
        let kv_undo = kv_oracle.apply_ops(&kv_ops);
        apply_kv_ops_canonical(&disk, &kv_ops)?;
        let spec_root = overlay.apply_on_parent(parent_hash, block_hash, delta.clone())?;
        let canon_root = overlay.promote_canonical(block_hash)?;
        if spec_root != canon_root || canon_root != oracle.state_root() {
            return Err(Error::RootMismatch {
                expected: oracle.state_root().0,
                actual: canon_root.0,
            });
        }
        static_files.append_block(StaticFileBlock {
            block_num: canonical_num,
            block_hash,
            parent_hash,
            expected_state_root: canon_root,
            txs: init_txs,
            bal_delta: Some(delta),
            bal_kv_ops: Some(kv_ops),
        })?;
        undo_stack.push(CanonicalUndoEntry {
            block_num: canonical_num,
            block_hash,
            kv_undo,
            oracle_snapshot: oracle_snap,
        });
        pre_checkpoint_hash = Some(block_hash);
        verify_full_parity(
            overlay.trie_mut(),
            &disk,
            &oracle,
            &kv_oracle,
            &params,
            true,
        )?;
        report.blocks_committed += 1;
    }

    // Main lifecycle loop.
    let target_steps = config.blocks.max(12);
    for step in 2..=target_steps {
        // (1) Advance one canonical block (alternating raw StateDelta and pre-hashed HashedStateDelta).
        canonical_num += 1;
        let parent_hash = overlay.canonical_head();
        let block_hash = make_block_hash(seed, canonical_num, 0);
        let txs = generate_block_txs(&mut rng, &params, canonical_num, config.txs_per_block, true);
        let (delta, kv_ops) = {
            let mut view = OracleStateView {
                oracle: &oracle,
                kv: &kv_oracle,
            };
            execute_txs(&mut view, canonical_num, &txs)?
        };
        let oracle_snap = oracle.clone();
        apply_delta_to_oracle(&mut oracle, &delta);
        let kv_undo = kv_oracle.apply_ops(&kv_ops);
        apply_kv_ops_canonical(&disk, &kv_ops)?;

        let spec_root = if step.is_multiple_of(3) {
            overlay.apply_hashed_on_parent(parent_hash, block_hash, to_hashed_delta(&delta))?
        } else {
            overlay.apply_on_parent(parent_hash, block_hash, delta.clone())?
        };
        let canon_root = overlay.promote_canonical(block_hash)?;
        if spec_root != canon_root || canon_root != oracle.state_root() {
            return Err(Error::RootMismatch {
                expected: oracle.state_root().0,
                actual: canon_root.0,
            });
        }
        static_files.append_block(StaticFileBlock {
            block_num: canonical_num,
            block_hash,
            parent_hash,
            expected_state_root: canon_root,
            txs,
            bal_delta: Some(delta),
            bal_kv_ops: Some(kv_ops),
        })?;
        undo_stack.push(CanonicalUndoEntry {
            block_num: canonical_num,
            block_hash,
            kv_undo,
            oracle_snapshot: oracle_snap,
        });
        report.blocks_committed += 1;

        let do_full = config.full_scan_every_block || step.is_multiple_of(4);
        verify_full_parity(
            overlay.trie_mut(),
            &disk,
            &oracle,
            &kv_oracle,
            &params,
            do_full,
        )?;

        // (2) Multi-branch EngineTree Fork & Arbitrary-Depth Reorg Drill:
        //     - First at step 3 (inside L0 before any checkpoint),
        //     - Again at step 11 (after checkpoints & across cold blinded subtrees!).
        if step == 3 || step == 11 {
            branch_nonce += 100;
            let lca_hash = overlay.canonical_head();
            let lca_num = canonical_num;
            let lca_root = overlay.canonical_root();

            // Build competing branches off LCA:
            //   Branch 1: LCA -> B1 -> C1 (and abandoned leaf B1 -> E1)
            //   Branch 2: LCA -> B2 -> C2 -> D2 (longer winning branch!)
            let mut oracle_b1 = oracle.clone();
            let mut kv_b1 = kv_oracle.clone();
            let fk_b1 = disk.create_fork(None)?;
            let h_b1 = make_block_hash(seed, lca_num + 1, branch_nonce + 1);
            let txs_b1 = generate_block_txs(&mut rng, &params, lca_num + 1, 10, true);
            let (d_b1, ops_b1) = {
                let mut v = OracleStateView {
                    oracle: &oracle_b1,
                    kv: &kv_b1,
                };
                execute_txs(&mut v, lca_num + 1, &txs_b1)?
            };
            apply_delta_to_oracle(&mut oracle_b1, &d_b1);
            let _ = kv_b1.apply_ops(&ops_b1);
            apply_kv_ops_fork(&disk, fk_b1, &ops_b1)?;
            let r_b1 = overlay.apply_on_parent(lca_hash, h_b1, d_b1.clone())?;
            if r_b1 != oracle_b1.state_root() {
                return Err(Error::RootMismatch {
                    expected: oracle_b1.state_root().0,
                    actual: r_b1.0,
                });
            }

            // Extend Branch 1 -> C1
            let mut oracle_c1 = oracle_b1.clone();
            let mut kv_c1 = kv_b1.clone();
            let fk_c1 = disk.create_fork(Some(fk_b1))?;
            let h_c1 = make_block_hash(seed, lca_num + 2, branch_nonce + 2);
            let txs_c1 = generate_block_txs(&mut rng, &params, lca_num + 2, 10, true);
            let (d_c1, ops_c1) = {
                let mut v = OracleStateView {
                    oracle: &oracle_c1,
                    kv: &kv_c1,
                };
                execute_txs(&mut v, lca_num + 2, &txs_c1)?
            };
            apply_delta_to_oracle(&mut oracle_c1, &d_c1);
            let _ = kv_c1.apply_ops(&ops_c1);
            apply_kv_ops_fork(&disk, fk_c1, &ops_c1)?;
            let r_c1 = overlay.apply_on_parent(h_b1, h_c1, d_c1.clone())?;
            if r_c1 != oracle_c1.state_root() {
                return Err(Error::RootMismatch {
                    expected: oracle_c1.state_root().0,
                    actual: r_c1.0,
                });
            }

            // Abandoned side leaf B1 -> E1 (tests O(1) drop_fork on EvmdbDiskStore)
            let mut oracle_e1 = oracle_b1.clone();
            let mut kv_e1 = kv_b1.clone();
            let fk_e1 = disk.create_fork(Some(fk_b1))?;
            let h_e1 = make_block_hash(seed, lca_num + 2, branch_nonce + 9);
            let txs_e1 = generate_block_txs(&mut rng, &params, lca_num + 2, 6, false);
            let (d_e1, ops_e1) = {
                let mut v = OracleStateView {
                    oracle: &oracle_e1,
                    kv: &kv_e1,
                };
                execute_txs(&mut v, lca_num + 2, &txs_e1)?
            };
            apply_delta_to_oracle(&mut oracle_e1, &d_e1);
            let _ = kv_e1.apply_ops(&ops_e1);
            apply_kv_ops_fork(&disk, fk_e1, &ops_e1)?;
            let r_e1 = overlay.apply_on_parent(h_b1, h_e1, d_e1)?;
            if r_e1 != oracle_e1.state_root() {
                return Err(Error::RootMismatch {
                    expected: oracle_e1.state_root().0,
                    actual: r_e1.0,
                });
            }

            // Verify fork isolation BEFORE promotion: C1 and E1 see their own KV,
            // canonical L0 and canonical trie are completely untouched!
            verify_fork_kv_parity(&disk, fk_c1, &kv_c1, &kv_oracle, &params)?;
            verify_fork_kv_parity(&disk, fk_e1, &kv_e1, &kv_oracle, &params)?;
            if overlay.canonical_root() != lca_root {
                return Err(Error::RootMismatch {
                    expected: lca_root.0,
                    actual: overlay.canonical_root().0,
                });
            }
            disk.drop_fork(fk_e1)?;

            // Build competing longer Branch 2: LCA -> B2 -> C2 -> D2
            let mut b2_chain: Vec<StagedForkBlock> = Vec::new();
            let mut cur_oracle2 = oracle.clone();
            let mut cur_kv2 = kv_oracle.clone();
            let mut cur_parent_h = lca_hash;
            let mut cur_fork_id: Option<evmdb_disk::ForkId> = None;
            let mut fk_b2_root = 0u64;
            for depth in 1u64..=3 {
                let bnum = lca_num + depth;
                let bh = make_block_hash(seed, bnum, branch_nonce + 20 + depth);
                let fk = disk.create_fork(cur_fork_id)?;
                if depth == 1 {
                    fk_b2_root = fk;
                }
                let txs_f = generate_block_txs(&mut rng, &params, bnum, 10, true);
                let (d_f, ops_f) = {
                    let mut v = OracleStateView {
                        oracle: &cur_oracle2,
                        kv: &cur_kv2,
                    };
                    execute_txs(&mut v, bnum, &txs_f)?
                };
                apply_delta_to_oracle(&mut cur_oracle2, &d_f);
                let _ = cur_kv2.apply_ops(&ops_f);
                apply_kv_ops_fork(&disk, fk, &ops_f)?;
                let rf = overlay.apply_on_parent(cur_parent_h, bh, d_f.clone())?;
                if rf != cur_oracle2.state_root() {
                    return Err(Error::RootMismatch {
                        expected: cur_oracle2.state_root().0,
                        actual: rf.0,
                    });
                }
                verify_fork_kv_parity(&disk, fk, &cur_kv2, &kv_oracle, &params)?;
                b2_chain.push(StagedForkBlock {
                    block_hash: bh,
                    parent_hash: cur_parent_h,
                    block_num: bnum,
                    txs: txs_f,
                    delta: d_f,
                    kv_ops: ops_f,
                    expected_root: rf,
                });
                cur_parent_h = bh;
                cur_fork_id = Some(fk);
            }
            report.forks_tested += 6;

            // Phase A: Promote Branch 1 (C1) to canonical!
            // Capture KV undos for B1 and C1 before promoting so we can cleanly reorg canonical L0!
            let oracle_pre_b1 = oracle.clone();
            let undo_b1 = kv_oracle.apply_ops(&ops_b1);
            let oracle_pre_c1 = oracle_b1.clone();
            let undo_c1 = kv_oracle.apply_ops(&ops_c1);
            oracle = oracle_c1.clone();

            // Promote C1 in disk (this drops sibling fk_b2_root inside ForkOverlayStack, which
            // we re-stage cleanly after rolling back to LCA, mirroring EngineTree fork replay).
            let _ = disk.promote_fork(fk_c1)?;
            let _ = fk_b2_root;
            let promoted_c1_root = overlay.promote_canonical(h_c1)?;
            if promoted_c1_root != oracle.state_root() {
                return Err(Error::RootMismatch {
                    expected: oracle.state_root().0,
                    actual: promoted_c1_root.0,
                });
            }
            static_files.append_block(StaticFileBlock {
                block_num: lca_num + 1,
                block_hash: h_b1,
                parent_hash: lca_hash,
                expected_state_root: r_b1,
                txs: txs_b1,
                bal_delta: Some(d_b1),
                bal_kv_ops: Some(ops_b1),
            })?;
            static_files.append_block(StaticFileBlock {
                block_num: lca_num + 2,
                block_hash: h_c1,
                parent_hash: h_b1,
                expected_state_root: r_c1,
                txs: txs_c1,
                bal_delta: Some(d_c1),
                bal_kv_ops: Some(ops_c1),
            })?;
            undo_stack.push(CanonicalUndoEntry {
                block_num: lca_num + 1,
                block_hash: h_b1,
                kv_undo: undo_b1,
                oracle_snapshot: oracle_pre_b1,
            });
            undo_stack.push(CanonicalUndoEntry {
                block_num: lca_num + 2,
                block_hash: h_c1,
                kv_undo: undo_c1,
                oracle_snapshot: oracle_pre_c1,
            });
            verify_full_parity(
                overlay.trie_mut(),
                &disk,
                &oracle,
                &kv_oracle,
                &params,
                true,
            )?;

            // Phase B: Reorg canonical head back from C1 -> LCA (depth-2 rollback)!
            let reorg_root = overlay.reorg_to(lca_hash)?;
            while let Some(top) = undo_stack.last() {
                if top.block_hash == lca_hash {
                    break;
                }
                let entry = undo_stack
                    .pop()
                    .ok_or(Error::Corrupt("undo_stack underflow during reorg"))?;
                apply_kv_ops_canonical(&disk, &entry.kv_undo.prior)?;
                kv_oracle.apply_undo(&entry.kv_undo);
                oracle = entry.oracle_snapshot;
                let _ = entry.block_num;
            }
            static_files.truncate_to(lca_num)?;
            if reorg_root != lca_root || reorg_root != oracle.state_root() {
                return Err(Error::RootMismatch {
                    expected: lca_root.0,
                    actual: reorg_root.0,
                });
            }
            verify_full_parity(
                overlay.trie_mut(),
                &disk,
                &oracle,
                &kv_oracle,
                &params,
                true,
            )?;
            report.reorgs_completed += 1;

            // Phase C: Apply and promote the longer winning branch B2 -> C2 -> D2!
            let mut win_fork: Option<evmdb_disk::ForkId> = None;
            for StagedForkBlock {
                block_hash: bh,
                parent_hash: ph,
                block_num: bnum,
                txs: txs_f,
                delta: d_f,
                kv_ops: ops_f,
                expected_root: exp_r,
            } in b2_chain
            {
                let fk = disk.create_fork(win_fork)?;
                apply_kv_ops_fork(&disk, fk, &ops_f)?;
                let _ = disk.promote_fork(fk)?;
                win_fork = None;

                let snap = oracle.clone();
                apply_delta_to_oracle(&mut oracle, &d_f);
                let ku = kv_oracle.apply_ops(&ops_f);
                let spec_r = overlay.apply_on_parent(ph, bh, d_f.clone())?;
                let prom_r = overlay.promote_canonical(bh)?;
                if spec_r != exp_r || prom_r != exp_r || prom_r != oracle.state_root() {
                    return Err(Error::RootMismatch {
                        expected: oracle.state_root().0,
                        actual: prom_r.0,
                    });
                }
                static_files.append_block(StaticFileBlock {
                    block_num: bnum,
                    block_hash: bh,
                    parent_hash: ph,
                    expected_state_root: prom_r,
                    txs: txs_f,
                    bal_delta: Some(d_f),
                    bal_kv_ops: Some(ops_f),
                })?;
                undo_stack.push(CanonicalUndoEntry {
                    block_num: bnum,
                    block_hash: bh,
                    kv_undo: ku,
                    oracle_snapshot: snap,
                });
                canonical_num = bnum;
                report.blocks_committed += 1;
            }
            verify_full_parity(
                overlay.trie_mut(),
                &disk,
                &oracle,
                &kv_oracle,
                &params,
                true,
            )?;
        }

        // (3) Periodic Option B Checkpoint (enforcing S >= C invariant!).
        if step == 4 || step == 8 || step == 13 || step == 17 {
            let s_tip = static_files.tip();
            let c_block = overlay.canonical_block_num();
            let c_hash = overlay.canonical_head();
            let c_root = overlay.canonical_root();

            // Verify hard Option B S >= C guard rejects checkpoint_block > static_file_tip!
            if disk
                .flush_checkpoint(s_tip + 1, c_hash, c_root, s_tip)
                .is_ok()
            {
                return Err(Error::Corrupt(
                    "EvmdbDiskStore accepted checkpoint_block > static_file_tip (S < C)!",
                ));
            }

            // Snapshot prior merkle_meta.bin before flipping to c_block (for torn superblock test).
            let meta_path = trie_dir.join("merkle_meta.bin");
            if meta_path.exists() {
                prev_merkle_meta_bytes = Some(fs::read(&meta_path).map_err(|e| Error::Io {
                    errno: e.raw_os_error().unwrap_or(5),
                    context: "backup merkle_meta.bin",
                })?);
                prev_checkpoint_block = last_checkpoint_block;
            }

            // Alternate synchronous and non-blocking async checkpoint flushes!
            let receipt = if step == 8 || step == 17 {
                let handle = disk.flush_checkpoint_async(c_block, c_hash, c_root, s_tip)?;
                handle.wait()?
            } else {
                disk.flush_checkpoint(c_block, c_hash, c_root, s_tip)?
            };
            if receipt.checkpoint_block != c_block || receipt.state_root != c_root {
                return Err(Error::Corrupt("checkpoint receipt mismatch"));
            }

            let trie_meta = overlay.checkpoint_to_slabs(c_block)?;
            if trie_meta.state_root != c_root || trie_meta.block_num != c_block {
                return Err(Error::Corrupt("trie SlabCheckpointMeta mismatch"));
            }
            last_checkpoint_block = c_block;

            // Verify reorg past finalized checkpoint is rejected by EngineTreeOverlay!
            if let Some(old_h) = pre_checkpoint_hash
                && old_h != c_hash
                && overlay.reorg_to(old_h).is_ok()
            {
                return Err(Error::Corrupt(
                    "EngineTreeOverlay allowed reorg past finalized checkpoint!",
                ));
            }

            // Accumulate eviction & reveal telemetry before any reopen resets counters.
            let ts = overlay.trie().stats();
            report.subtrees_evicted = report.subtrees_evicted.max(ts.subtrees_evicted);
            report.cold_reveal_batches += ts.cold_reveal_batches;
            report.checkpoints_flushed += 1;

            // After 3+ checkpoints, exercise L1 -> L2 compaction WITH concurrent reader threads!
            if step == 13 || step == 17 {
                let conc_reads = if config.concurrent_compaction_reads {
                    run_compaction_with_concurrent_reads(&disk, &kv_oracle, &params)?
                } else {
                    let _ = disk.compact_l1_to_l2()?;
                    0
                };
                report.concurrent_compaction_reads += conc_reads;
                report.compactions_run += 1;

                verify_full_parity(
                    overlay.trie_mut(),
                    &disk,
                    &oracle,
                    &kv_oracle,
                    &params,
                    true,
                )?;
            }
        }

        // (4) Fault Injection + Option B Crash Recovery across BOTH BAL replay & TX-replay fallback!
        //     - step 6:  SIGKILL crash with unflushed L0 (S > C) + orphaned .tmp/.slab -> BAL replay
        //     - step 10: Torn superblock write on newer slot -> fallback to C_prev + Hashed BAL replay!
        //     - step 15: SIGKILL crash with BAL stripped from Static Files -> Full TX-Replay Fallback!
        //     - step 19: Non-destructive CRC32C bit-flip probes on disk slab + merkle slab + TX-Replay Fallback!
        if config.inject_faults && (step == 6 || step == 10 || step == 15 || step == 19) {
            // Capture telemetry before dropping live instances.
            let ts_pre = overlay.trie().stats();
            report.subtrees_evicted += ts_pre.subtrees_evicted;
            report.cold_reveal_batches += ts_pre.cold_reveal_batches;
            report.coalesced_writes += disk.telemetry().coalesced_writes;

            let gen_before_crash = disk.superblock_generation();
            let active_slabs_before = disk.active_slab_descriptors()?;

            // Simulate SIGKILL: drop live disk & trie while blocks (C+1)..=S sit unflushed in L0!
            drop(overlay);
            drop(disk);

            // Plant orphaned temp & unreferenced slab files to verify reopen cleans them up!
            let orphan_tmp = disk_dir.join("slab_000000000000dead.slab.tmp");
            let orphan_slab = disk_dir.join("slab_000000000000beef.slab");
            fs::write(&orphan_tmp, b"partial-sigkill-flush").map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "write orphan tmp file",
            })?;
            fs::write(&orphan_slab, b"unreferenced-slab-bytes").map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "write orphan slab file",
            })?;

            // At step 10: inject a REAL torn write on the newer 4 KiB slot of evmdb.superblock!
            if step == 10
                && gen_before_crash >= 2
                && let Some(ref prev_meta) = prev_merkle_meta_bytes
            {
                corrupt_superblock_slot(&disk_dir, gen_before_crash)?;
                // Model crash happening during superblock flip BEFORE merkle_meta.bin updated:
                fs::write(trie_dir.join("merkle_meta.bin"), prev_meta).map_err(|e| Error::Io {
                    errno: e.raw_os_error().unwrap_or(5),
                    context: "restore prior merkle_meta.bin for torn superblock drill",
                })?;
                report.torn_superblocks_recovered += 1;
                let _ = prev_checkpoint_block;
            }

            // At step 19: perform non-destructive CRC32C bit-flip probes on BOTH evmdb-disk
            // slab sector AND DiskMerkleSlabs merkle_meta.bin, asserting deterministic rejection!
            if step == 19 {
                if let Some(desc) = active_slabs_before.first() {
                    probe_disk_slab_crc_fault(&disk_dir, desc.slab_id)?;
                    report.crc_faults_detected += 1;
                }
                probe_merkle_meta_crc_fault(&trie_dir)?;
                report.crc_faults_detected += 1;
            }

            // Choose recovery mode & Static Files view.
            let (mode, recovery_sf) = match step {
                6 => (RecoveryMode::BalReplay, static_files.clone()),
                10 => (RecoveryMode::HashedBalReplay, static_files.clone()),
                15 | 19 => (
                    RecoveryMode::TxReplayFallback,
                    // Strip BAL diffs after prev_checkpoint_block so fallback MUST re-execute txs!
                    static_files.clone_without_bal_after(0),
                ),
                _ => (RecoveryMode::BalReplay, static_files.clone()),
            };

            let (reopened_disk, reopened_overlay, rec_rep) = recover_option_b(
                &disk_dir,
                &trie_dir,
                store_cfg.clone(),
                trie_cfg,
                &recovery_sf,
                mode,
            )?;

            // Confirm orphaned crash files were cleaned up on reopen!
            if orphan_tmp.exists() || orphan_slab.exists() {
                return Err(Error::Corrupt(
                    "EvmdbDiskStore::open did not clean up orphaned crash files",
                ));
            }
            if rec_rep.blocks_replayed == 0 {
                return Err(Error::Corrupt(
                    "expected post-checkpoint tail blocks (S > C) to be replayed during crash recovery",
                ));
            }
            if rec_rep.recovered_root != oracle.state_root() {
                return Err(Error::RootMismatch {
                    expected: oracle.state_root().0,
                    actual: rec_rep.recovered_root.0,
                });
            }

            match mode {
                RecoveryMode::BalReplay => report.crashes_recovered_bal += 1,
                RecoveryMode::HashedBalReplay => report.crashes_recovered_hashed_bal += 1,
                RecoveryMode::TxReplayFallback => report.crashes_recovered_tx_fallback += 1,
            }

            disk = reopened_disk;
            overlay = reopened_overlay;
            last_checkpoint_block = rec_rep.recovered_checkpoint_block;

            verify_full_parity(
                overlay.trie_mut(),
                &disk,
                &oracle,
                &kv_oracle,
                &params,
                true,
            )?;
        }
    }

    // Final telemetry & full parity check.
    verify_full_parity(
        overlay.trie_mut(),
        &disk,
        &oracle,
        &kv_oracle,
        &params,
        true,
    )?;

    let ts_final = overlay.trie().stats();
    report.subtrees_evicted += ts_final.subtrees_evicted;
    report.cold_reveal_batches += ts_final.cold_reveal_batches;
    report.coalesced_writes += disk.telemetry().coalesced_writes;
    report.final_state_root = oracle.state_root();
    report.final_kv_digest = kv_oracle.digest();

    Ok(report)
}

/// Run L1 -> L2 compaction while concurrent reader threads hammer `get`, `get_batch`,
/// and `scan_prefix` on `disk`, asserting zero errors and 100% exact KV parity!
fn run_compaction_with_concurrent_reads(
    disk: &EvmdbDiskStore,
    kv_oracle: &KvOracle,
    params: &WorldParams,
) -> Result<u64> {
    // Snapshot expected values for a sample of live & absent keys.
    let mut expected_map: Vec<(u8, Vec<u8>, Option<Vec<u8>>)> = Vec::new();
    for &addr in params.addresses.iter().take(24.min(params.addresses.len())) {
        let ak = addr.as_bytes().to_vec();
        let av = kv_oracle.get(TABLE_ACCOUNTS, &ak).map(<[u8]>::to_vec);
        expected_map.push((TABLE_ACCOUNTS, ak, av));
        for &slot in params.hot_slots.iter().take(2.min(params.hot_slots.len())) {
            let sk = storage_kv_key(&addr, &slot);
            let sv = kv_oracle.get(TABLE_STORAGE, &sk).map(<[u8]>::to_vec);
            expected_map.push((TABLE_STORAGE, sk, sv));
        }
    }
    let expected_prefixes: HashMap<Address, KvRows> = params
        .tip20_tokens
        .iter()
        .map(|&tok| (tok, kv_oracle.scan_prefix(TABLE_STORAGE, tok.as_bytes())))
        .collect();

    let stop = AtomicBool::new(false);
    let read_ops = AtomicU64::new(0);
    let reader_err = std::sync::Mutex::new(None::<Error>);

    std::thread::scope(|scope| {
        for worker_id in 0..2usize {
            let stop_ref = &stop;
            let ops_ref = &read_ops;
            let err_ref = &reader_err;
            let exp_ref = &expected_map;
            let pref_ref = &expected_prefixes;
            let tokens_ref = &params.tip20_tokens;
            scope.spawn(move || {
                let mut iter_n = 0u64;
                // Run at least 4 passes even if compaction finishes quickly.
                while !stop_ref.load(Ordering::Acquire) || iter_n < 4 {
                    iter_n += 1;
                    // Batched multi-get check.
                    let batch_refs: Vec<(u8, &[u8])> =
                        exp_ref.iter().map(|(t, k, _)| (*t, k.as_slice())).collect();
                    match disk.get_batch(&batch_refs) {
                        Ok(vals) => {
                            for (i, (_, _, exp_v)) in exp_ref.iter().enumerate() {
                                if vals.get(i) != Some(exp_v) {
                                    if let Ok(mut g) = err_ref.lock()
                                        && g.is_none()
                                    {
                                        *g = Some(Error::Corrupt(
                                            "concurrent reader get_batch mismatch during compaction",
                                        ));
                                    }
                                    return;
                                }
                            }
                            ops_ref.fetch_add(batch_refs.len() as u64, Ordering::Relaxed);
                        }
                        Err(e) => {
                            if let Ok(mut g) = err_ref.lock()
                                && g.is_none()
                            {
                                *g = Some(e);
                            }
                            return;
                        }
                    }

                    // Prefix scan check on a TIP-20 token contract.
                    if let Some(&tok) = tokens_ref.get((worker_id + iter_n as usize) % tokens_ref.len().max(1)) {
                        match disk.scan_prefix(TABLE_STORAGE, tok.as_bytes()) {
                            Ok(it) => {
                                let mut got = Vec::new();
                                for item in it {
                                    match item {
                                        Ok(kv) => got.push(kv),
                                        Err(e) => {
                                            if let Ok(mut g) = err_ref.lock()
                                                && g.is_none()
                                            {
                                                *g = Some(e);
                                            }
                                            return;
                                        }
                                    }
                                }
                                if pref_ref.get(&tok) != Some(&got) {
                                    if let Ok(mut g) = err_ref.lock()
                                        && g.is_none()
                                    {
                                        *g = Some(Error::Corrupt(
                                            "concurrent reader scan_prefix mismatch during compaction",
                                        ));
                                    }
                                    return;
                                }
                                ops_ref.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => {
                                if let Ok(mut g) = err_ref.lock()
                                    && g.is_none()
                                {
                                    *g = Some(e);
                                }
                                return;
                            }
                        }
                    }
                }
            });
        }

        // Main thread triggers synchronous L1 -> L2 compaction while readers are active!
        let compact_res = disk.compact_l1_to_l2();
        stop.store(true, Ordering::Release);
        if let Err(e) = compact_res
            && let Ok(mut g) = reader_err.lock()
            && g.is_none()
        {
            *g = Some(e);
        }
    });

    if let Ok(mut g) = reader_err.lock()
        && let Some(e) = g.take()
    {
        return Err(e);
    }

    Ok(read_ops.load(Ordering::Relaxed))
}

/// Inject a simulated torn write into the 4 KiB slot holding `generation` in `evmdb.superblock`.
pub fn corrupt_superblock_slot(disk_dir: &Path, generation: u64) -> Result<()> {
    let sb_path = disk_dir.join(SUPERBLOCK_FILENAME);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&sb_path)
        .map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "open evmdb.superblock for torn-write fault",
        })?;
    let slot_off = DiskSuperblock::slot_offset(generation);
    let mut page = [0u8; PAGE_SIZE];
    file.read_exact_at(&mut page, slot_off)
        .map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "read superblock slot for torn-write fault",
        })?;
    // Simulate torn write across the second half of the 4 KiB slot (corrupts payload + CRC).
    for b in &mut page[2048..2112] {
        *b ^= 0xA5;
    }
    file.write_all_at(&page, slot_off).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "write torn superblock slot",
    })?;
    file.sync_all().map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "fsync torn superblock slot",
    })?;
    Ok(())
}

/// Non-destructive bit-flip probe on an `evmdb-disk` slab file: flips a bit in the header
/// and data sector, asserts CRC32C detection rejects both, then restores original bytes!
fn probe_disk_slab_crc_fault(disk_dir: &Path, slab_id: u64) -> Result<()> {
    let path = slab_path(disk_dir, slab_id);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "open disk slab for CRC fault probe",
        })?;

    // 1. Flip a byte in the 4 KiB header page -> open_slab must fail with ChecksumMismatch/Corrupt!
    let mut orig_hdr = [0u8; 1];
    file.read_exact_at(&mut orig_hdr, 32)
        .map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "read disk slab header byte",
        })?;
    let bad_hdr = [orig_hdr[0] ^ 0x40];
    file.write_all_at(&bad_hdr, 32).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "corrupt disk slab header byte",
    })?;
    let hdr_res = open_slab(disk_dir, slab_id);
    // Always restore immediately!
    file.write_all_at(&orig_hdr, 32).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "restore disk slab header byte",
    })?;
    if hdr_res.is_ok() {
        return Err(Error::Corrupt(
            "open_slab failed to reject bit-flipped slab header CRC32C",
        ));
    }

    // 2. Read sector 0 (offset 4096), flip a byte in memory, and verify lookup_in_sector rejects CRC!
    let mut sector = [0u8; SECTOR_SIZE];
    file.read_exact_at(&mut sector, PAGE_SIZE as u64)
        .map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "read disk slab sector 0",
        })?;
    sector[24] ^= 0x80;
    if evmdb_disk::lookup_in_sector(&sector, TABLE_ACCOUNTS, &[0u8; 20]).is_ok() {
        return Err(Error::Corrupt(
            "lookup_in_sector failed to reject bit-flipped sector CRC32C",
        ));
    }

    Ok(())
}

/// Non-destructive bit-flip probe on `merkle_meta.bin`, asserting CRC32C rejects corruption.
fn probe_merkle_meta_crc_fault(trie_dir: &Path) -> Result<()> {
    let meta_path = trie_dir.join("merkle_meta.bin");
    let orig = fs::read(&meta_path).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "read merkle_meta.bin for CRC probe",
    })?;
    if orig.len() < 64 {
        return Err(Error::Corrupt("merkle_meta.bin unexpectedly small"));
    }
    let mut bad = orig.clone();
    bad[40] ^= 0x20;
    fs::write(&meta_path, &bad).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "write corrupted merkle_meta.bin",
    })?;
    let load_res = DiskMerkleSlabs::load_checkpoint_meta(trie_dir);
    fs::write(&meta_path, &orig).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "restore merkle_meta.bin",
    })?;
    if load_res.is_ok() {
        return Err(Error::Corrupt(
            "DiskMerkleSlabs::load_checkpoint_meta failed to reject bit-flipped CRC32C",
        ));
    }
    Ok(())
}

/// Run `count` deterministic seeds starting from `start_seed` in parallel across `workers` threads.
pub fn run_seeds(
    start_seed: u64,
    count: u64,
    config: SimConfig,
    workers: usize,
) -> Result<Vec<SeedReport>> {
    let workers = workers.max(1).min(count.max(1) as usize);
    let next_idx = AtomicU64::new(0);
    let results: std::sync::Mutex<Vec<Option<SeedReport>>> =
        std::sync::Mutex::new(vec![None; count as usize]);
    let first_err: std::sync::Mutex<Option<Error>> = std::sync::Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next_ref = &next_idx;
            let res_ref = &results;
            let err_ref = &first_err;
            scope.spawn(move || {
                loop {
                    if err_ref.lock().map(|g| g.is_some()).unwrap_or(true) {
                        return;
                    }
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        return;
                    }
                    let seed = start_seed + i;
                    match run_seed(seed, config) {
                        Ok(rep) => {
                            if let Ok(mut g) = res_ref.lock() {
                                g[i as usize] = Some(rep);
                            }
                        }
                        Err(e) => {
                            if let Ok(mut g) = err_ref.lock()
                                && g.is_none()
                            {
                                *g = Some(e);
                            }
                            return;
                        }
                    }
                }
            });
        }
    });

    if let Ok(mut g) = first_err.lock()
        && let Some(e) = g.take()
    {
        return Err(e);
    }

    let mut out = Vec::with_capacity(count as usize);
    let mut guard = results
        .lock()
        .map_err(|_| Error::Corrupt("results mutex poisoned"))?;
    for slot in guard.drain(..) {
        let rep = slot.ok_or(Error::Corrupt("missing SeedReport slot"))?;
        out.push(rep);
    }
    Ok(out)
}

/// Prove 100% determinism: running the exact same `seed` twice produces identical
/// `final_state_root` and `final_kv_digest`.
pub fn verify_determinism(seed: u64, config: SimConfig) -> Result<SeedReport> {
    let r1 = run_seed(seed, config)?;
    let r2 = run_seed(seed, config)?;
    if r1.final_state_root != r2.final_state_root {
        return Err(Error::RootMismatch {
            expected: r1.final_state_root.0,
            actual: r2.final_state_root.0,
        });
    }
    if r1.final_kv_digest != r2.final_kv_digest {
        return Err(Error::Corrupt(
            "non-determinism detected: final_kv_digest differed across identical seed runs",
        ));
    }
    let _ = keccak256(&seed.to_le_bytes());
    Ok(r1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_simulation_128_seeds() {
        let cfg = SimConfig {
            blocks: 20,
            num_accounts: 64,
            num_slots: 20,
            txs_per_block: 14,
            max_ram_bytes: 20 * 1024,
            trie_worker_threads: 1,
            l1_compaction_trigger: 0,
            o_direct: true,
            inject_faults: true,
            concurrent_compaction_reads: true,
            full_scan_every_block: false,
        };
        let reports = run_seeds(1, 128, cfg, 16).unwrap();
        assert_eq!(reports.len(), 128);

        let total_blocks: u64 = reports.iter().map(|r| r.blocks_committed).sum();
        let total_forks: u64 = reports.iter().map(|r| r.forks_tested).sum();
        let total_reorgs: u64 = reports.iter().map(|r| r.reorgs_completed).sum();
        let total_bal: u64 = reports.iter().map(|r| r.crashes_recovered_bal).sum();
        let total_hbal: u64 = reports.iter().map(|r| r.crashes_recovered_hashed_bal).sum();
        let total_txfb: u64 = reports
            .iter()
            .map(|r| r.crashes_recovered_tx_fallback)
            .sum();
        let total_torn: u64 = reports.iter().map(|r| r.torn_superblocks_recovered).sum();
        let total_crc: u64 = reports.iter().map(|r| r.crc_faults_detected).sum();
        let total_evicted: u64 = reports.iter().map(|r| r.subtrees_evicted).sum();
        let total_reveals: u64 = reports.iter().map(|r| r.cold_reveal_batches).sum();
        let total_conc: u64 = reports.iter().map(|r| r.concurrent_compaction_reads).sum();
        let total_coal: u64 = reports.iter().map(|r| r.coalesced_writes).sum();

        assert!(total_blocks >= 128 * 20);
        assert!(total_forks >= 128 * 10);
        assert_eq!(total_reorgs, 128 * 2);
        assert_eq!(total_bal, 128);
        assert_eq!(total_hbal, 128);
        assert_eq!(total_txfb, 128 * 2);
        assert_eq!(total_torn, 128);
        assert!(total_crc >= 128 * 2);
        assert!(total_evicted > 0, "expected aggressive CLOCK eviction");
        assert!(total_reveals > 0, "expected cold disk slab reveals");
        assert!(
            total_conc > 0,
            "expected concurrent reads during compaction"
        );
        assert!(total_coal > 0, "expected hot-slot L0 write coalescing");
    }

    #[test]
    fn seed_replay_is_100_percent_deterministic() {
        let cfg = SimConfig::default();
        let rep = verify_determinism(0xE711_5EED, cfg).unwrap();
        assert!(rep.blocks_committed >= 20);
        assert!(rep.reorgs_completed >= 2);
        assert!(rep.crashes_recovered_bal >= 1);
        assert!(rep.crashes_recovered_tx_fallback >= 2);
    }

    #[test]
    fn deep_reorg_and_heavy_clock_eviction_world() {
        let cfg = SimConfig {
            blocks: 24,
            num_accounts: 160,
            num_slots: 32,
            txs_per_block: 24,
            max_ram_bytes: 16 * 1024, // 16 KiB extreme RAM pressure!
            trie_worker_threads: 4,
            l1_compaction_trigger: 0,
            o_direct: true,
            inject_faults: true,
            concurrent_compaction_reads: true,
            full_scan_every_block: true,
        };
        let rep = run_seed(4242, cfg).unwrap();
        assert!(rep.subtrees_evicted > 50);
        assert!(rep.cold_reveal_batches > 5);
        assert!(rep.compactions_run >= 2);
        assert!(rep.torn_superblocks_recovered >= 1);
        assert!(rep.crashes_recovered_tx_fallback >= 2);
    }

    #[test]
    fn arbitrary_depth_reorg_inside_l0_and_across_checkpoint_boundary() {
        let temp = TempSimDir::new("arb_depth_reorg", 9001).unwrap();
        let disk_dir = temp.subdir("disk").unwrap();
        let trie_dir = temp.subdir("trie").unwrap();
        let params = WorldParams::generate(9001, 48, 16);
        let mut rng = Prng::from_seed(9001 ^ 0x55AA_1122);

        let store_cfg = StoreConfig {
            max_batch_size: 128,
            o_direct: true,
            l1_compaction_trigger: 0,
            background_worker: false,
        };
        let trie_cfg = EvmdbTrieConfig {
            max_ram_bytes: 16 * 1024,
            worker_threads: 2,
            nodes_per_shard: 256,
            large_storage_threshold: 24,
        };

        let disk = EvmdbDiskStore::open_with_config(&disk_dir, store_cfg.clone()).unwrap();
        let gen_h = make_block_hash(9001, 0, 0);
        let trie = EvmdbTrie::new(
            trie_cfg,
            DiskMerkleSlabs::open_with_pread(&trie_dir).unwrap(),
        )
        .unwrap();
        let mut overlay = EngineTreeOverlay::new(gen_h, trie);
        let mut oracle = RefStateOracle::new();
        let mut kv_oracle = KvOracle::new();
        let mut sf = StaticFilesStore::new();
        let mut undos: Vec<CanonicalUndoEntry> = Vec::new();

        // Phase 1: Advance 3 blocks and checkpoint at block 3.
        for b in 1u64..=3 {
            let ph = overlay.canonical_head();
            let bh = make_block_hash(9001, b, 0);
            let txs = generate_block_txs(&mut rng, &params, b, 12, true);
            let (d, ops) = {
                let mut v = OracleStateView {
                    oracle: &oracle,
                    kv: &kv_oracle,
                };
                execute_txs(&mut v, b, &txs).unwrap()
            };
            let snap = oracle.clone();
            apply_delta_to_oracle(&mut oracle, &d);
            let ku = kv_oracle.apply_ops(&ops);
            apply_kv_ops_canonical(&disk, &ops).unwrap();
            let _ = overlay.apply_on_parent(ph, bh, d.clone()).unwrap();
            let r = overlay.promote_canonical(bh).unwrap();
            sf.append_block(StaticFileBlock {
                block_num: b,
                block_hash: bh,
                parent_hash: ph,
                expected_state_root: r,
                txs,
                bal_delta: Some(d),
                bal_kv_ops: Some(ops),
            })
            .unwrap();
            undos.push(CanonicalUndoEntry {
                block_num: b,
                block_hash: bh,
                kv_undo: ku,
                oracle_snapshot: snap,
            });
        }
        let cp3_hash = overlay.canonical_head();
        let cp3_root = overlay.canonical_root();
        let _ = disk
            .flush_checkpoint(3, cp3_hash, cp3_root, sf.tip())
            .unwrap();
        let _ = overlay.checkpoint_to_slabs(3).unwrap();
        let cp3_meta_bytes = fs::read(trie_dir.join("merkle_meta.bin")).unwrap();
        let oracle_at_cp3 = oracle.clone();
        let kv_at_cp3 = kv_oracle.clone();

        // Phase 2: Depth-7 canonical chain inside L0 (blocks 4..=10), then reorg ALL 7 blocks back to block 3!
        for b in 4u64..=10 {
            let ph = overlay.canonical_head();
            let bh = make_block_hash(9001, b, 10);
            let txs = generate_block_txs(&mut rng, &params, b, 12, true);
            let (d, ops) = {
                let mut v = OracleStateView {
                    oracle: &oracle,
                    kv: &kv_oracle,
                };
                execute_txs(&mut v, b, &txs).unwrap()
            };
            let snap = oracle.clone();
            apply_delta_to_oracle(&mut oracle, &d);
            let ku = kv_oracle.apply_ops(&ops);
            apply_kv_ops_canonical(&disk, &ops).unwrap();
            let _ = overlay.apply_on_parent(ph, bh, d.clone()).unwrap();
            let r = overlay.promote_canonical(bh).unwrap();
            sf.append_block(StaticFileBlock {
                block_num: b,
                block_hash: bh,
                parent_hash: ph,
                expected_state_root: r,
                txs,
                bal_delta: Some(d),
                bal_kv_ops: Some(ops),
            })
            .unwrap();
            undos.push(CanonicalUndoEntry {
                block_num: b,
                block_hash: bh,
                kv_undo: ku,
                oracle_snapshot: snap,
            });
        }
        verify_full_parity(
            overlay.trie_mut(),
            &disk,
            &oracle,
            &kv_oracle,
            &params,
            true,
        )
        .unwrap();

        // Depth-7 rollback back to checkpoint block 3!
        let rolled = overlay.reorg_to(cp3_hash).unwrap();
        while let Some(top) = undos.last() {
            if top.block_hash == cp3_hash {
                break;
            }
            let e = undos.pop().unwrap();
            apply_kv_ops_canonical(&disk, &e.kv_undo.prior).unwrap();
            kv_oracle.apply_undo(&e.kv_undo);
            oracle = e.oracle_snapshot;
        }
        sf.truncate_to(3).unwrap();
        assert_eq!(rolled, cp3_root);
        assert_eq!(oracle.state_root(), cp3_root);
        verify_full_parity(
            overlay.trie_mut(),
            &disk,
            &oracle,
            &kv_oracle,
            &params,
            true,
        )
        .unwrap();

        // Phase 3: Advance an alternate chain 4..=7, checkpoint at 7, then simulate an
        // across-checkpoint reorg back to checkpoint 3 (via superblock slot fallback + Static Files)!
        for b in 4u64..=7 {
            let ph = overlay.canonical_head();
            let bh = make_block_hash(9001, b, 20);
            let txs = generate_block_txs(&mut rng, &params, b, 10, true);
            let (d, ops) = {
                let mut v = OracleStateView {
                    oracle: &oracle,
                    kv: &kv_oracle,
                };
                execute_txs(&mut v, b, &txs).unwrap()
            };
            apply_delta_to_oracle(&mut oracle, &d);
            let _ = kv_oracle.apply_ops(&ops);
            apply_kv_ops_canonical(&disk, &ops).unwrap();
            let _ = overlay.apply_on_parent(ph, bh, d.clone()).unwrap();
            let r = overlay.promote_canonical(bh).unwrap();
            sf.append_block(StaticFileBlock {
                block_num: b,
                block_hash: bh,
                parent_hash: ph,
                expected_state_root: r,
                txs,
                bal_delta: Some(d),
                bal_kv_ops: Some(ops),
            })
            .unwrap();
        }
        let cp7_hash = overlay.canonical_head();
        let cp7_root = overlay.canonical_root();
        let _ = disk
            .flush_checkpoint(7, cp7_hash, cp7_root, sf.tip())
            .unwrap();
        let _ = overlay.checkpoint_to_slabs(7).unwrap();
        let gen7 = disk.superblock_generation();
        // Verify EngineTreeOverlay forbids in-place reorg past finalized cp7.
        assert!(overlay.reorg_to(cp3_hash).is_err());
        drop(overlay);
        drop(disk);

        // Simulate fallback to cp3 + reorged canonical chain 4..=9 in Static Files!
        corrupt_superblock_slot(&disk_dir, gen7).unwrap();
        fs::write(trie_dir.join("merkle_meta.bin"), &cp3_meta_bytes).unwrap();
        sf.truncate_to(3).unwrap();
        let mut oracle_win = oracle_at_cp3;
        let mut kv_win = kv_at_cp3;
        let mut ph = cp3_hash;
        for b in 4u64..=9 {
            let bh = make_block_hash(9001, b, 30);
            let txs = generate_block_txs(&mut rng, &params, b, 10, true);
            let (d, ops) = {
                let mut v = OracleStateView {
                    oracle: &oracle_win,
                    kv: &kv_win,
                };
                execute_txs(&mut v, b, &txs).unwrap()
            };
            apply_delta_to_oracle(&mut oracle_win, &d);
            let _ = kv_win.apply_ops(&ops);
            sf.append_block(StaticFileBlock {
                block_num: b,
                block_hash: bh,
                parent_hash: ph,
                expected_state_root: oracle_win.state_root(),
                txs,
                bal_delta: Some(d),
                bal_kv_ops: Some(ops),
            })
            .unwrap();
            ph = bh;
        }
        let (rec_disk, mut rec_overlay, rec_rep) = recover_option_b(
            &disk_dir,
            &trie_dir,
            store_cfg,
            trie_cfg,
            &sf.clone_without_bal_after(0),
            RecoveryMode::TxReplayFallback,
        )
        .unwrap();
        assert_eq!(rec_rep.recovered_checkpoint_block, 3);
        assert_eq!(rec_rep.blocks_replayed, 6);
        verify_full_parity(
            rec_overlay.trie_mut(),
            &rec_disk,
            &oracle_win,
            &kv_win,
            &params,
            true,
        )
        .unwrap();
    }

    #[test]
    fn option_b_bal_and_tx_replay_fallback_bit_exact_equivalence() {
        let temp = TempSimDir::new("optb_equiv", 9002).unwrap();
        let disk_dir = temp.subdir("disk").unwrap();
        let trie_dir = temp.subdir("trie").unwrap();
        let params = WorldParams::generate(9002, 40, 14);
        let mut rng = Prng::from_seed(9002 ^ 0x1357_2468);

        let store_cfg = StoreConfig {
            max_batch_size: 128,
            o_direct: true,
            l1_compaction_trigger: 0,
            background_worker: false,
        };
        let trie_cfg = EvmdbTrieConfig {
            max_ram_bytes: 16 * 1024,
            worker_threads: 2,
            nodes_per_shard: 256,
            large_storage_threshold: 24,
        };

        let disk = EvmdbDiskStore::open_with_config(&disk_dir, store_cfg.clone()).unwrap();
        let gen_h = make_block_hash(9002, 0, 0);
        let trie = EvmdbTrie::new(
            trie_cfg,
            DiskMerkleSlabs::open_with_pread(&trie_dir).unwrap(),
        )
        .unwrap();
        let mut overlay = EngineTreeOverlay::new(gen_h, trie);
        let mut oracle = RefStateOracle::new();
        let mut kv_oracle = KvOracle::new();
        let mut sf = StaticFilesStore::new();

        for b in 1u64..=10 {
            let ph = overlay.canonical_head();
            let bh = make_block_hash(9002, b, 0);
            let txs = generate_block_txs(&mut rng, &params, b, 14, true);
            let (d, ops) = {
                let mut v = OracleStateView {
                    oracle: &oracle,
                    kv: &kv_oracle,
                };
                execute_txs(&mut v, b, &txs).unwrap()
            };
            apply_delta_to_oracle(&mut oracle, &d);
            let _ = kv_oracle.apply_ops(&ops);
            apply_kv_ops_canonical(&disk, &ops).unwrap();
            let _ = overlay.apply_on_parent(ph, bh, d.clone()).unwrap();
            let r = overlay.promote_canonical(bh).unwrap();
            sf.append_block(StaticFileBlock {
                block_num: b,
                block_hash: bh,
                parent_hash: ph,
                expected_state_root: r,
                txs,
                bal_delta: Some(d),
                bal_kv_ops: Some(ops),
            })
            .unwrap();
            if b == 4 {
                let _ = disk.flush_checkpoint(b, bh, r, sf.tip()).unwrap();
                let _ = overlay.checkpoint_to_slabs(b).unwrap();
            }
        }
        drop(overlay);
        drop(disk);

        // Recover the exact same crashed disk+trie via all 3 Option B modes:
        // (1) BAL StateDelta replay, (2) Hashed BAL replay, (3) Full TX-Replay Fallback (BAL stripped)!
        for mode in [
            RecoveryMode::BalReplay,
            RecoveryMode::HashedBalReplay,
            RecoveryMode::TxReplayFallback,
        ] {
            let sf_view = if mode == RecoveryMode::TxReplayFallback {
                sf.clone_without_bal_after(4)
            } else {
                sf.clone()
            };
            let (rec_disk, mut rec_overlay, rep) = recover_option_b(
                &disk_dir,
                &trie_dir,
                store_cfg.clone(),
                trie_cfg,
                &sf_view,
                mode,
            )
            .unwrap();
            assert_eq!(rep.recovered_checkpoint_block, 4);
            assert_eq!(rep.static_file_tip, 10);
            assert_eq!(rep.blocks_replayed, 6);
            assert_eq!(rep.recovered_root, oracle.state_root());
            verify_full_parity(
                rec_overlay.trie_mut(),
                &rec_disk,
                &oracle,
                &kv_oracle,
                &params,
                true,
            )
            .unwrap();
        }
    }
}
