//! EngineTree fork and reorg overlays over EvmdbTrie.
//!
//! Supports branching arbitrary competing forks off any committed canonical block
//! or in-flight fork block without mutating canonical state:
//! - apply_on_parent(parent_hash, block_hash, delta) -> Result<H256>
//! - apply_hashed_on_parent(parent_hash, block_hash, hashed_delta) -> Result<H256>
//! - promote_canonical(block_hash) commits the winning branch in O(dirty) and drops orphaned forks in O(1)
//! - reorg_to(ancestor_hash) rolls back canonical state cleanly in O(dirty)
//! - checkpoint_to_slabs(block_num) and reopen_from_slabs(dir, meta) for fast cold restart

use std::collections::{HashMap, HashSet};
use std::path::Path;

use tempodb_primitives::{BlockNum, Error, H256, Result};

use crate::evmdb_trie::{EvmdbTrie, EvmdbTrieConfig, HashedStateDelta, StateDelta, UndoDelta};
use crate::merkle_slab::{DiskMerkleSlabs, MerkleSlabBackend, SlabCheckpointMeta};

/// Metadata for a committed canonical block retained for O(dirty) reorg rollback.
#[derive(Debug, Clone)]
struct CanonicalEntry {
    block_hash: H256,
    block_num: BlockNum,
    state_root: H256,
    /// Undo delta reverting this block back to its parent (None for the finalized base).
    undo: Option<UndoDelta>,
}

#[derive(Debug, Clone)]
enum ForkDelta {
    Raw(StateDelta),
    Hashed(HashedStateDelta),
}

/// An unpromoted in-flight fork block node.
#[derive(Debug, Clone)]
struct ForkNode {
    block_hash: H256,
    parent_hash: H256,
    block_num: BlockNum,
    state_root: H256,
    delta: ForkDelta,
    children: Vec<H256>,
}

/// EngineTree multi-branch fork and reorg manager wrapping EvmdbTrie.
#[derive(Debug)]
pub struct EngineTreeOverlay<B: MerkleSlabBackend> {
    trie: EvmdbTrie<B>,
    /// Ordered canonical chain from finalized base (index 0) to current canonical head (last).
    canonical_chain: Vec<CanonicalEntry>,
    /// Fast O(1) lookup from canonical block hash -> index in canonical_chain.
    canonical_index: HashMap<H256, usize>,
    /// Unpromoted in-flight fork blocks keyed by block_hash.
    in_flight: HashMap<H256, ForkNode>,
}

impl<B: MerkleSlabBackend> EngineTreeOverlay<B> {
    /// Create a new EngineTree overlay rooted at genesis_hash (block 0).
    pub fn new(genesis_hash: H256, trie: EvmdbTrie<B>) -> Self {
        let root = trie.cached_state_root();
        let base = CanonicalEntry {
            block_hash: genesis_hash,
            block_num: 0,
            state_root: root,
            undo: None,
        };
        let mut canonical_index = HashMap::new();
        canonical_index.insert(genesis_hash, 0);
        Self {
            trie,
            canonical_chain: vec![base],
            canonical_index,
            in_flight: HashMap::new(),
        }
    }

    /// Create an overlay from a cold-reopened EvmdbTrie and SlabCheckpointMeta.
    pub fn from_checkpoint(trie: EvmdbTrie<B>, meta: &SlabCheckpointMeta) -> Self {
        let base = CanonicalEntry {
            block_hash: meta.block_hash,
            block_num: meta.block_num,
            state_root: meta.state_root,
            undo: None,
        };
        let mut canonical_index = HashMap::new();
        canonical_index.insert(meta.block_hash, 0);
        Self {
            trie,
            canonical_chain: vec![base],
            canonical_index,
            in_flight: HashMap::new(),
        }
    }

    #[inline]
    pub fn trie(&self) -> &EvmdbTrie<B> {
        &self.trie
    }

    #[inline]
    pub fn trie_mut(&mut self) -> &mut EvmdbTrie<B> {
        &mut self.trie
    }

    #[inline]
    pub fn canonical_head(&self) -> H256 {
        self.canonical_chain
            .last()
            .map(|e| e.block_hash)
            .unwrap_or(H256::ZERO)
    }

    #[inline]
    pub fn canonical_block_num(&self) -> BlockNum {
        self.canonical_chain
            .last()
            .map(|e| e.block_num)
            .unwrap_or(0)
    }

    #[inline]
    pub fn canonical_root(&self) -> H256 {
        self.canonical_chain
            .last()
            .map(|e| e.state_root)
            .unwrap_or(self.trie.cached_state_root())
    }

    #[inline]
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Look up the computed state root of any canonical or in-flight block hash.
    pub fn block_state_root(&self, block_hash: &H256) -> Option<H256> {
        if let Some(&idx) = self.canonical_index.get(block_hash) {
            return self.canonical_chain.get(idx).map(|e| e.state_root);
        }
        self.in_flight.get(block_hash).map(|n| n.state_root)
    }

    /// Apply delta on top of parent_hash (canonical head, retained canonical ancestor,
    /// or any in-flight fork block) and return the exact Ethereum MPT state_root for
    /// block_hash WITHOUT mutating canonical state.
    pub fn apply_on_parent(
        &mut self,
        parent_hash: H256,
        block_hash: H256,
        delta: StateDelta,
    ) -> Result<H256> {
        self.apply_fork_delta_on_parent(parent_hash, block_hash, ForkDelta::Raw(delta))
    }

    /// Apply a pre-hashed HashedStateDelta on top of parent_hash WITHOUT mutating canonical state.
    pub fn apply_hashed_on_parent(
        &mut self,
        parent_hash: H256,
        block_hash: H256,
        delta: HashedStateDelta,
    ) -> Result<H256> {
        self.apply_fork_delta_on_parent(parent_hash, block_hash, ForkDelta::Hashed(delta))
    }

    fn apply_fork_delta_on_parent(
        &mut self,
        parent_hash: H256,
        block_hash: H256,
        delta: ForkDelta,
    ) -> Result<H256> {
        if self.canonical_index.contains_key(&block_hash)
            || self.in_flight.contains_key(&block_hash)
        {
            return Err(Error::InvalidInput("block_hash already exists in overlay"));
        }

        let (lca_idx, parent_block_num, forward_chain) =
            self.resolve_path_to_canonical(parent_hash)?;
        let block_num = parent_block_num + 1;

        let head_idx = self.canonical_chain.len().saturating_sub(1);
        let mut rollback_undos: Vec<(BlockNum, UndoDelta)> = Vec::new();
        if lca_idx < head_idx {
            for idx in (lca_idx + 1..=head_idx).rev() {
                let entry = &self.canonical_chain[idx];
                let u = entry.undo.clone().ok_or(Error::InvalidInput(
                    "cannot fork before finalized checkpoint",
                ))?;
                rollback_undos.push((entry.block_num, u));
            }
        }

        let mut forward_deltas: Vec<(BlockNum, ForkDelta)> =
            Vec::with_capacity(forward_chain.len() + 1);
        for fh in &forward_chain {
            let node = self
                .in_flight
                .get(fh)
                .ok_or(Error::Corrupt("missing fork node on path"))?;
            forward_deltas.push((node.block_num, node.delta.clone()));
        }
        forward_deltas.push((block_num, delta.clone()));

        let mut applied_speculative_undos: Vec<(BlockNum, UndoDelta)> = Vec::new();
        let mut canonical_reapply_undos: Vec<(BlockNum, UndoDelta)> = Vec::new();

        let eval_result: Result<H256> = (|| {
            for (bnum, u) in &rollback_undos {
                let forward_undo = self.apply_undo_capturing_inverse(*bnum, u)?;
                canonical_reapply_undos.push((*bnum, forward_undo));
            }

            let mut last_root = self.canonical_chain[lca_idx].state_root;
            for (bnum, d) in &forward_deltas {
                let (r, u) = match d {
                    ForkDelta::Raw(sd) => self.trie.apply_delta_speculative(*bnum, sd)?,
                    ForkDelta::Hashed(hd) => self.trie.apply_hashed_delta_speculative(*bnum, hd)?,
                };
                applied_speculative_undos.push((*bnum, u));
                last_root = r;
            }
            Ok(last_root)
        })();

        // ALWAYS restore canonical EvmdbTrie back to canonical_head bit-for-bit!
        for (bnum, u) in applied_speculative_undos.into_iter().rev() {
            let _ = self.trie.apply_undo(bnum, &u)?;
        }
        for (bnum, inv) in canonical_reapply_undos.into_iter().rev() {
            let _ = self.trie.apply_undo(bnum, &inv)?;
        }

        let computed_root = eval_result?;
        debug_assert_eq!(
            self.trie.cached_state_root(),
            self.canonical_root(),
            "speculative apply_on_parent must leave canonical state bit-exact"
        );

        if let Some(parent_node) = self.in_flight.get_mut(&parent_hash) {
            parent_node.children.push(block_hash);
        }
        self.in_flight.insert(
            block_hash,
            ForkNode {
                block_hash,
                parent_hash,
                block_num,
                state_root: computed_root,
                delta,
                children: Vec::new(),
            },
        );

        Ok(computed_root)
    }

    /// Promote block_hash to canonical head in O(dirty) and drop orphaned forks in O(1).
    ///
    /// Supports both forward promotion (descending from current canonical head) and
    /// atomic reorg promotion (descending from an earlier canonical ancestor).
    pub fn promote_canonical(&mut self, block_hash: H256) -> Result<H256> {
        if let Some(&idx) = self.canonical_index.get(&block_hash) {
            if idx + 1 == self.canonical_chain.len() {
                return Ok(self.canonical_root());
            }
            return self.reorg_to(block_hash);
        }

        let (lca_idx, _, mut path_to_parent) = {
            let node = self.in_flight.get(&block_hash).ok_or(Error::NotFound)?;
            self.resolve_path_to_canonical(node.parent_hash)?
        };
        path_to_parent.push(block_hash);

        let head_idx = self.canonical_chain.len().saturating_sub(1);
        if lca_idx < head_idx {
            let lca_hash = self.canonical_chain[lca_idx].block_hash;
            self.rollback_canonical_to_index(lca_idx)?;
            debug_assert_eq!(self.canonical_head(), lca_hash);
        }

        for bh in &path_to_parent {
            let node = self
                .in_flight
                .remove(bh)
                .ok_or(Error::Corrupt("missing fork node during promote_canonical"))?;
            let (got_root, undo) = match &node.delta {
                ForkDelta::Raw(sd) => self.trie.apply_delta_with_undo(node.block_num, sd)?,
                ForkDelta::Hashed(hd) => {
                    self.trie.apply_hashed_delta_with_undo(node.block_num, hd)?
                }
            };
            if got_root != node.state_root {
                return Err(Error::RootMismatch {
                    expected: node.state_root.0,
                    actual: got_root.0,
                });
            }
            let new_idx = self.canonical_chain.len();
            self.canonical_chain.push(CanonicalEntry {
                block_hash: node.block_hash,
                block_num: node.block_num,
                state_root: got_root,
                undo: Some(undo),
            });
            self.canonical_index.insert(node.block_hash, new_idx);
        }

        // Drop all orphaned forks in O(1) when promoting a tip (zero descendants),
        // or retain only descendants of the newly promoted canonical head.
        let has_children = self.in_flight.values().any(|n| n.parent_hash == block_hash);
        if !has_children {
            let _dropped = core::mem::take(&mut self.in_flight);
        } else {
            let kept = self.extract_descendants(block_hash);
            let _dropped = core::mem::replace(&mut self.in_flight, kept);
        }

        Ok(self.canonical_root())
    }

    /// Roll back canonical state cleanly to ancestor_hash in O(dirty).
    /// Drops any in-flight forks that branched off rolled-back blocks while preserving
    /// any in-flight forks branching off ancestor_hash or its retained ancestors.
    pub fn reorg_to(&mut self, ancestor_hash: H256) -> Result<H256> {
        let &target_idx = self
            .canonical_index
            .get(&ancestor_hash)
            .ok_or(Error::NotFound)?;

        let rolled_back = self.rollback_canonical_to_index(target_idx)?;

        if !rolled_back.is_empty() && !self.in_flight.is_empty() {
            let mut valid_roots: HashSet<H256> = self.canonical_index.keys().copied().collect();
            let mut kept = HashMap::new();
            let mut pending: Vec<H256> = self
                .in_flight
                .values()
                .filter(|n| valid_roots.contains(&n.parent_hash))
                .map(|n| n.block_hash)
                .collect();
            while let Some(h) = pending.pop() {
                if let Some(node) = self.in_flight.remove(&h) {
                    valid_roots.insert(h);
                    for &c in &node.children {
                        pending.push(c);
                    }
                    kept.insert(h, node);
                }
            }
            self.in_flight = kept;
        }

        Ok(self.canonical_root())
    }

    /// Flush canonical state to immutable flat CRC32C Merkle slabs at block_num
    /// and prune finalized undo history older than canonical head.
    pub fn checkpoint_to_slabs(&mut self, block_num: BlockNum) -> Result<SlabCheckpointMeta> {
        let head_hash = self.canonical_head();
        let meta = self.trie.checkpoint_to_slabs(block_num, head_hash)?;

        let finalized = CanonicalEntry {
            block_hash: head_hash,
            block_num,
            state_root: meta.state_root,
            undo: None,
        };
        self.canonical_chain.clear();
        self.canonical_index.clear();
        self.canonical_chain.push(finalized);
        self.canonical_index.insert(head_hash, 0);
        self.in_flight = self.extract_descendants(head_hash);
        Ok(meta)
    }

    /// Cold reopen with a generic MerkleSlabBackend (e.g. InMemoryMerkleSlabs for DST).
    pub fn reopen_with_backend(
        config: EvmdbTrieConfig,
        backend: B,
        meta: &SlabCheckpointMeta,
    ) -> Result<Self> {
        let trie = EvmdbTrie::reopen_with_backend(config, backend, meta)?;
        Ok(Self::from_checkpoint(trie, meta))
    }

    fn rollback_canonical_to_index(&mut self, target_idx: usize) -> Result<Vec<H256>> {
        let mut rolled_back = Vec::new();
        while self.canonical_chain.len() > target_idx + 1 {
            let entry = self
                .canonical_chain
                .pop()
                .ok_or(Error::Corrupt("canonical chain underflow"))?;
            let undo = entry.undo.ok_or(Error::InvalidInput(
                "cannot reorg past finalized checkpoint",
            ))?;
            let _ = self.trie.apply_undo(entry.block_num, &undo)?;
            self.canonical_index.remove(&entry.block_hash);
            rolled_back.push(entry.block_hash);
        }
        let expected = self.canonical_chain[target_idx].state_root;
        let got = self.trie.state_root()?;
        if got != expected {
            return Err(Error::RootMismatch {
                expected: expected.0,
                actual: got.0,
            });
        }
        Ok(rolled_back)
    }

    fn resolve_path_to_canonical(&self, mut cursor: H256) -> Result<(usize, BlockNum, Vec<H256>)> {
        let mut rev_path = Vec::new();
        let mut parent_block_num = None;
        let mut steps = 0usize;
        let max_steps = self.in_flight.len() + 1;

        loop {
            if let Some(&idx) = self.canonical_index.get(&cursor) {
                rev_path.reverse();
                let bnum = parent_block_num.unwrap_or(self.canonical_chain[idx].block_num);
                return Ok((idx, bnum, rev_path));
            }
            let node = self.in_flight.get(&cursor).ok_or(Error::NotFound)?;
            if parent_block_num.is_none() {
                parent_block_num = Some(node.block_num);
            }
            rev_path.push(cursor);
            cursor = node.parent_hash;
            steps += 1;
            if steps > max_steps {
                return Err(Error::Corrupt("cycle detected in EngineTree fork graph"));
            }
        }
    }

    fn extract_descendants(&mut self, root_hash: H256) -> HashMap<H256, ForkNode> {
        let mut kept = HashMap::new();
        let mut queue: Vec<H256> = self
            .in_flight
            .values()
            .filter(|n| n.parent_hash == root_hash)
            .map(|n| n.block_hash)
            .collect();
        while let Some(h) = queue.pop() {
            if let Some(node) = self.in_flight.remove(&h) {
                for &c in &node.children {
                    queue.push(c);
                }
                kept.insert(h, node);
            }
        }
        kept
    }

    /// Apply undo while capturing an exact inverse UndoDelta to re-apply the undone block.
    fn apply_undo_capturing_inverse(
        &mut self,
        block_num: BlockNum,
        undo: &UndoDelta,
    ) -> Result<UndoDelta> {
        let mut rev_accounts = Vec::with_capacity(undo.prior_accounts.len());
        for &(ha, _) in &undo.prior_accounts {
            let cur = self.trie.read_hashed_account_leaf(ha)?;
            rev_accounts.push((ha, cur));
        }

        let wiped_set: HashSet<H256> = undo.wiped_storages.iter().copied().collect();
        let mut rev_storage =
            Vec::with_capacity(undo.prior_storage.len() + undo.wiped_storages.len());

        for (ha, slots) in &undo.prior_storage {
            if wiped_set.contains(ha) {
                continue;
            }
            let mut cur_slots = Vec::with_capacity(slots.len());
            for &(hs, _) in slots {
                let cur = self.trie.read_hashed_slot_leaf(*ha, hs)?;
                cur_slots.push((hs, cur));
            }
            rev_storage.push((*ha, cur_slots));
        }

        let mut extra_wiped = Vec::with_capacity(undo.wiped_storages.len());
        for &ha in &undo.wiped_storages {
            let post_wipe_slots = self.trie.snapshot_all_hashed_storage_leaves(ha)?;
            if !post_wipe_slots.is_empty() {
                rev_storage.push((
                    ha,
                    post_wipe_slots
                        .into_iter()
                        .map(|(k, v)| (k, Some(v)))
                        .collect(),
                ));
            }
            extra_wiped.push(ha);
        }

        let inv = UndoDelta {
            prior_accounts: rev_accounts,
            prior_storage: rev_storage,
            wiped_storages: extra_wiped,
        };

        let _ = self.trie.apply_undo(block_num, undo)?;
        Ok(inv)
    }
}

impl EngineTreeOverlay<DiskMerkleSlabs> {
    /// Fast cold restart of EngineTreeOverlay from disk slabs and SlabCheckpointMeta
    /// without full-state scan.
    pub fn reopen_from_slabs(
        dir: &Path,
        meta: &SlabCheckpointMeta,
        config: EvmdbTrieConfig,
    ) -> Result<Self> {
        let trie = EvmdbTrie::reopen_from_slabs(dir, meta, config)?;
        Ok(Self::from_checkpoint(trie, meta))
    }

    /// Convenience cold restart loading merkle_meta.bin automatically from dir.
    pub fn reopen_from_dir(
        dir: &Path,
        config: EvmdbTrieConfig,
    ) -> Result<(Self, SlabCheckpointMeta)> {
        let (trie, meta) = EvmdbTrie::reopen_from_dir(dir, config)?;
        Ok((Self::from_checkpoint(trie, &meta), meta))
    }
}
