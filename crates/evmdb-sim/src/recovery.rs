//! Option B Crash Recovery (Static Files = WAL, `S >= C` invariant) supporting BOTH:
//! (a) BAL / post-state-diff replay recovery (`StateDelta` & `HashedStateDelta`), and
//! (b) Full tx-replay fallback recovery (re-executing persisted `SimTx` directly against
//!     the cold-reopened `EvmdbTrie` + `EvmdbDiskStore` when BAL diffs are unavailable).

use std::path::Path;

use evmdb_disk::{EvmdbDiskStore, StoreConfig};
use evmdb_trie::{DiskMerkleSlabs, EngineTreeOverlay, EvmdbTrieConfig, StateDelta};
use tempodb_primitives::{Error, H256, Result};

use crate::workload::{
    KvOp, LiveStateView, SimTx, apply_kv_ops_canonical, execute_txs, to_hashed_delta,
};

/// Durable canonical block record persisted in Reth-style Static Files (= WAL).
#[derive(Debug, Clone)]
pub struct StaticFileBlock {
    pub block_num: u64,
    pub block_hash: H256,
    pub parent_hash: H256,
    pub expected_state_root: H256,
    /// Full transactions persisted in Static Files for tx-replay fallback.
    pub txs: Vec<SimTx>,
    /// Optional BAL / post-state-diff persisted alongside the block.
    pub bal_delta: Option<StateDelta>,
    /// Optional pre-computed KV ops matching `bal_delta` (absent when BAL is stripped).
    pub bal_kv_ops: Option<Vec<KvOp>>,
}

/// Durable append-only Static Files log acting as the Option B WAL (`static_file_tip = S`).
#[derive(Debug, Default, Clone)]
pub struct StaticFilesStore {
    blocks: Vec<StaticFileBlock>,
}

impl StaticFilesStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current durable Static Files tip `S` (0 when empty).
    #[inline]
    pub fn tip(&self) -> u64 {
        self.blocks.last().map_or(0, |b| b.block_num)
    }

    pub fn append_block(&mut self, block: StaticFileBlock) -> Result<()> {
        let expected_next = self.tip() + 1;
        if block.block_num != expected_next {
            return Err(Error::InvalidInput(
                "StaticFilesStore blocks must be appended contiguously",
            ));
        }
        self.blocks.push(block);
        Ok(())
    }

    /// Truncate Static Files back to `ancestor_block` on canonical reorg.
    pub fn truncate_to(&mut self, ancestor_block: u64) -> Result<()> {
        if ancestor_block > self.tip() {
            return Err(Error::InvalidInput(
                "cannot truncate StaticFilesStore past tip",
            ));
        }
        self.blocks.truncate(ancestor_block as usize);
        Ok(())
    }

    /// Return all blocks strictly after `checkpoint_block` (i.e. `(C + 1)..=S`).
    pub fn blocks_after(&self, checkpoint_block: u64) -> Result<&[StaticFileBlock]> {
        if checkpoint_block > self.tip() {
            return Err(Error::Corrupt(
                "Option B invariant violated: checkpoint_block C > static_file_tip S",
            ));
        }
        Ok(&self.blocks[checkpoint_block as usize..])
    }

    /// Return a clone with BAL diffs stripped after `after_block` to simulate nodes
    /// where only raw transactions exist in Static Files (forcing full tx-replay fallback).
    pub fn clone_without_bal_after(&self, after_block: u64) -> Self {
        let mut cloned = self.clone();
        for blk in &mut cloned.blocks {
            if blk.block_num > after_block {
                blk.bal_delta = None;
                blk.bal_kv_ops = None;
            }
        }
        cloned
    }

    pub fn block(&self, block_num: u64) -> Option<&StaticFileBlock> {
        if block_num == 0 {
            return None;
        }
        self.blocks.get((block_num - 1) as usize)
    }
}

/// Option B crash-recovery replay strategy for blocks `(C + 1)..=S`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryMode {
    /// Fast path (a): replay persisted BAL / post-state-diff `StateDelta`.
    BalReplay,
    /// Fast path (a2): replay pre-hashed BAL `HashedStateDelta` via `apply_hashed_on_parent`.
    HashedBalReplay,
    /// Fallback path (b): ignore BAL diffs and deterministically re-execute `SimTx`
    /// directly against the reopened `EvmdbTrie` + `EvmdbDiskStore` from checkpoint `C`.
    TxReplayFallback,
}

/// Telemetry returned by `recover_option_b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptionBRecoveryReport {
    pub recovered_checkpoint_block: u64,
    pub static_file_tip: u64,
    pub blocks_replayed: u64,
    pub mode: RecoveryMode,
    pub recovered_root: H256,
}

/// Full Option B crash recovery from `disk_dir` + `trie_dir` + durable `StaticFilesStore`.
///
/// Enforces:
/// 1. `EvmdbDiskStore` reopens from the latest valid CRC32C `evmdb.superblock` slot `C`
///    and cleans up any orphaned `.tmp` or unreferenced `.slab` files.
/// 2. `EvmdbTrie` cold-reopens from `DiskMerkleSlabs` (`merkle_meta.bin`) with zero
///    full-state leaf scans.
/// 3. Cross-layer checkpoint parity: `disk.checkpoint_block() == trie_meta.block_num == C`,
///    `disk.checkpoint_hash() == trie_meta.block_hash`, `disk.state_root() == trie_meta.state_root`,
///    and `static_files.tip() >= C` (`S >= C` invariant!).
/// 4. Replays blocks `(C + 1)..=S` via either BAL replay or full tx-replay fallback,
///    verifying every block's computed `state_root` matches `block.expected_state_root`.
pub fn recover_option_b(
    disk_dir: &Path,
    trie_dir: &Path,
    store_cfg: StoreConfig,
    trie_cfg: EvmdbTrieConfig,
    static_files: &StaticFilesStore,
    mode: RecoveryMode,
) -> Result<(
    EvmdbDiskStore,
    EngineTreeOverlay<DiskMerkleSlabs>,
    OptionBRecoveryReport,
)> {
    // 1. Reopen EvmdbDiskStore from dual-slot superblock.
    let disk = EvmdbDiskStore::open_with_config(disk_dir, store_cfg)?;
    let disk_c = disk.checkpoint_block();
    let disk_hash = disk.checkpoint_hash();
    let disk_root = disk.state_root();

    // 2. Cold-reopen EvmdbTrie + EngineTreeOverlay from DiskMerkleSlabs.
    let (mut overlay, trie_meta) = EngineTreeOverlay::reopen_from_dir(trie_dir, trie_cfg)?;
    if overlay.trie().stats().slab_stats.summaries_read != 0 {
        return Err(Error::Corrupt(
            "cold reopen performed unexpected full-state leaf reads",
        ));
    }

    // 3. Enforce cross-layer checkpoint parity and Option B S >= C invariant!
    if disk_c != trie_meta.block_num {
        return Err(Error::Corrupt(
            "Option B checkpoint desync: disk.checkpoint_block != trie_meta.block_num",
        ));
    }
    if disk_hash != trie_meta.block_hash {
        return Err(Error::Corrupt(
            "Option B checkpoint desync: disk.checkpoint_hash != trie_meta.block_hash",
        ));
    }
    if disk_root != trie_meta.state_root {
        return Err(Error::RootMismatch {
            expected: disk_root.0,
            actual: trie_meta.state_root.0,
        });
    }
    let trie_live_root = overlay.trie_mut().state_root()?;
    if trie_live_root != trie_meta.state_root {
        return Err(Error::RootMismatch {
            expected: trie_meta.state_root.0,
            actual: trie_live_root.0,
        });
    }

    let s = static_files.tip();
    if s < disk_c {
        return Err(Error::Corrupt(
            "Option B invariant violated on recovery: S < C",
        ));
    }

    // 4. Replay blocks (C + 1)..=S using requested mode (falling back to tx-replay if BAL is None).
    let tail = static_files.blocks_after(disk_c)?;
    let mut replayed = 0u64;

    for blk in tail {
        let effective_mode = match mode {
            RecoveryMode::BalReplay if blk.bal_delta.is_some() && blk.bal_kv_ops.is_some() => {
                RecoveryMode::BalReplay
            }
            RecoveryMode::HashedBalReplay
                if blk.bal_delta.is_some() && blk.bal_kv_ops.is_some() =>
            {
                RecoveryMode::HashedBalReplay
            }
            _ => RecoveryMode::TxReplayFallback,
        };

        let got_root = match effective_mode {
            RecoveryMode::BalReplay => {
                let delta = blk
                    .bal_delta
                    .as_ref()
                    .ok_or(Error::Corrupt("missing BAL delta"))?;
                let kv_ops = blk
                    .bal_kv_ops
                    .as_ref()
                    .ok_or(Error::Corrupt("missing BAL kv_ops"))?;
                apply_kv_ops_canonical(&disk, kv_ops)?;
                let _ = overlay.apply_on_parent(blk.parent_hash, blk.block_hash, delta.clone())?;
                overlay.promote_canonical(blk.block_hash)?
            }
            RecoveryMode::HashedBalReplay => {
                let delta = blk
                    .bal_delta
                    .as_ref()
                    .ok_or(Error::Corrupt("missing BAL delta"))?;
                let kv_ops = blk
                    .bal_kv_ops
                    .as_ref()
                    .ok_or(Error::Corrupt("missing BAL kv_ops"))?;
                apply_kv_ops_canonical(&disk, kv_ops)?;
                let hdelta = to_hashed_delta(delta);
                let _ = overlay.apply_hashed_on_parent(blk.parent_hash, blk.block_hash, hdelta)?;
                overlay.promote_canonical(blk.block_hash)?
            }
            RecoveryMode::TxReplayFallback => {
                // Authentic full tx-replay fallback: read pre-state directly from reopened
                // EvmdbTrie + EvmdbDiskStore and execute blk.txs sequentially!
                let (delta, kv_ops) = {
                    let mut live_view = LiveStateView {
                        trie: overlay.trie_mut(),
                        disk: &disk,
                    };
                    execute_txs(&mut live_view, blk.block_num, &blk.txs)?
                };
                apply_kv_ops_canonical(&disk, &kv_ops)?;
                let _ = overlay.apply_on_parent(blk.parent_hash, blk.block_hash, delta)?;
                overlay.promote_canonical(blk.block_hash)?
            }
        };

        if got_root != blk.expected_state_root {
            return Err(Error::RootMismatch {
                expected: blk.expected_state_root.0,
                actual: got_root.0,
            });
        }
        replayed += 1;
    }

    let recovered_root = overlay.canonical_root();
    let report = OptionBRecoveryReport {
        recovered_checkpoint_block: disk_c,
        static_file_tip: s,
        blocks_replayed: replayed,
        mode,
        recovered_root,
    };

    Ok((disk, overlay, report))
}
