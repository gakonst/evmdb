//! EngineTree ForkOverlay for speculative uncommitted execution forks, commits, and reorgs.

use crate::record::{AccountWithRoot, DiskAccountRecord, DiskStorageRecord};
use std::collections::{HashMap, HashSet};
use tempodb_primitives::{BlockNum, Error, H256, Result, U256};

/// Identifier of an uncommitted fork in the EngineTree overlay (`ForkId::CANONICAL` = 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ForkId(pub u64);

impl ForkId {
    pub const CANONICAL: Self = Self(0);
}

/// State diff applied as one block/fork step in the EngineTree overlay.
#[derive(Debug, Clone, Default)]
pub struct ForkDiff {
    pub block_number: BlockNum,
    pub block_hash: H256,
    pub state_root: H256,
    /// Account mutations: `Some(acct)` = upsert, `None` = delete/tombstone.
    pub accounts: Vec<(H256, Option<AccountWithRoot>)>,
    /// Storage mutations: `(hashed_addr, hashed_slot, value)` where `U256::ZERO` = delete.
    pub storage: Vec<(H256, H256, U256)>,
    /// Newly deployed contract bytecodes: `(code_hash, bytes)`.
    pub bytecodes: Vec<(H256, Vec<u8>)>,
}

/// Committed fork bundle returned when `commit_fork` promotes a fork chain into canonical L0.
#[derive(Debug)]
pub struct CommittedForkBatch {
    pub tip_block_number: BlockNum,
    pub tip_block_hash: H256,
    pub tip_state_root: H256,
    pub accounts: Vec<DiskAccountRecord>,
    pub storage: Vec<DiskStorageRecord>,
    pub bytecodes: Vec<(H256, Vec<u8>)>,
}

#[derive(Debug, Clone)]
struct ForkNode {
    id: ForkId,
    parent: ForkId,
    block_number: BlockNum,
    block_hash: H256,
    state_root: H256,
    accounts: HashMap<H256, DiskAccountRecord>,
    storage: HashMap<(H256, H256), DiskStorageRecord>,
    bytecodes: HashMap<H256, Vec<u8>>,
}

/// In-memory tree of uncommitted forks rooted at `ForkId::CANONICAL`.
#[derive(Debug)]
pub struct ForkOverlay {
    next_id: u64,
    active_fork: ForkId,
    nodes: HashMap<ForkId, ForkNode>,
}

impl Default for ForkOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl ForkOverlay {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            active_fork: ForkId::CANONICAL,
            nodes: HashMap::new(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn active_fork(&self) -> ForkId {
        self.active_fork
    }

    #[inline]
    pub fn fork_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn contains(&self, fork_id: ForkId) -> bool {
        fork_id == ForkId::CANONICAL || self.nodes.contains_key(&fork_id)
    }

    /// Apply a new fork diff on top of `parent`.
    ///
    /// If `parent == self.active_fork`, advances `active_fork` to the newly created fork.
    /// Side-branch forks leave `active_fork` unchanged until `reorg_to` or `set_active_fork`.
    pub fn apply_fork_diff(&mut self, parent: ForkId, diff: ForkDiff) -> Result<ForkId> {
        if !self.contains(parent) {
            return Err(Error::InvalidInput("fork parent does not exist"));
        }
        let id = ForkId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        let mut accounts = HashMap::with_capacity(diff.accounts.len());
        for (h_addr, acct_opt) in diff.accounts {
            let rec = match acct_opt {
                Some(acct) => DiskAccountRecord::present(h_addr, acct),
                None => DiskAccountRecord::tombstone(h_addr),
            };
            accounts.insert(h_addr, rec);
        }

        let mut storage = HashMap::with_capacity(diff.storage.len());
        for (h_addr, h_slot, val) in diff.storage {
            storage.insert((h_addr, h_slot), DiskStorageRecord::new(h_addr, h_slot, val));
        }

        let mut bytecodes = HashMap::with_capacity(diff.bytecodes.len());
        for (ch, code) in diff.bytecodes {
            bytecodes.insert(ch, code);
        }

        self.nodes.insert(
            id,
            ForkNode {
                id,
                parent,
                block_number: diff.block_number,
                block_hash: diff.block_hash,
                state_root: diff.state_root,
                accounts,
                storage,
                bytecodes,
            },
        );
        if parent == self.active_fork {
            self.active_fork = id;
        }
        Ok(id)
    }

    /// Explicitly point the active read head at `fork_id` without dropping other branches.
    pub fn set_active_fork(&mut self, fork_id: ForkId) -> Result<()> {
        if !self.contains(fork_id) {
            return Err(Error::InvalidInput("unknown fork_id"));
        }
        self.active_fork = fork_id;
        Ok(())
    }

    /// Look up a hashed account along the fork chain from `fork_id` down to `CANONICAL`.
    pub fn get_account(&self, fork_id: ForkId, hashed_addr: &H256) -> Option<DiskAccountRecord> {
        let mut cur = fork_id;
        while cur != ForkId::CANONICAL {
            let node = self.nodes.get(&cur)?;
            if let Some(&rec) = node.accounts.get(hashed_addr) {
                return Some(rec);
            }
            cur = node.parent;
        }
        None
    }

    /// Look up a hashed storage slot along the fork chain from `fork_id` down to `CANONICAL`.
    pub fn get_storage(
        &self,
        fork_id: ForkId,
        hashed_addr: &H256,
        hashed_slot: &H256,
    ) -> Option<DiskStorageRecord> {
        let mut cur = fork_id;
        while cur != ForkId::CANONICAL {
            let node = self.nodes.get(&cur)?;
            if let Some(&rec) = node.storage.get(&(*hashed_addr, *hashed_slot)) {
                return Some(rec);
            }
            cur = node.parent;
        }
        None
    }

    /// Look up bytecode deployed on an uncommitted fork.
    pub fn get_code(&self, fork_id: ForkId, code_hash: &H256) -> Option<Vec<u8>> {
        let mut cur = fork_id;
        while cur != ForkId::CANONICAL {
            let node = self.nodes.get(&cur)?;
            if let Some(code) = node.bytecodes.get(code_hash) {
                return Some(code.clone());
            }
            cur = node.parent;
        }
        None
    }

    /// Collect ancestor chain from oldest child of `CANONICAL` down to `fork_id`.
    fn chain_to(&self, fork_id: ForkId) -> Result<Vec<ForkId>> {
        if !self.contains(fork_id) {
            return Err(Error::InvalidInput("unknown fork_id"));
        }
        let mut chain = Vec::new();
        let mut cur = fork_id;
        while cur != ForkId::CANONICAL {
            let node = self
                .nodes
                .get(&cur)
                .ok_or(Error::Corrupt("broken fork parent chain"))?;
            chain.push(node.id);
            cur = node.parent;
        }
        chain.reverse();
        Ok(chain)
    }

    /// Return whether `candidate` is a descendant of `ancestor` (or equal to it).
    fn is_descendant_of(&self, candidate: ForkId, ancestor: ForkId) -> bool {
        let mut cur = candidate;
        while cur != ForkId::CANONICAL {
            if cur == ancestor {
                return true;
            }
            let Some(node) = self.nodes.get(&cur) else {
                return false;
            };
            cur = node.parent;
        }
        ancestor == ForkId::CANONICAL
    }

    /// Commit `fork_id` (and its uncommitted ancestors) into canonical state.
    ///
    /// Returns the merged canonical batch to apply into per-partition L0 memtables,
    /// reparents direct children of `fork_id` to `CANONICAL`, and drops abandoned sibling branches.
    pub fn commit_fork(&mut self, fork_id: ForkId) -> Result<CommittedForkBatch> {
        if fork_id == ForkId::CANONICAL {
            return Err(Error::InvalidInput("CANONICAL fork is already committed"));
        }
        let chain = self.chain_to(fork_id)?;
        let mut merged_accounts: HashMap<H256, DiskAccountRecord> = HashMap::new();
        let mut merged_storage: HashMap<(H256, H256), DiskStorageRecord> = HashMap::new();
        let mut merged_bytecodes: HashMap<H256, Vec<u8>> = HashMap::new();
        let mut tip_block_number = 0u64;
        let mut tip_block_hash = H256::ZERO;
        let mut tip_state_root = H256::ZERO;

        for id in &chain {
            if let Some(node) = self.nodes.get(id) {
                tip_block_number = node.block_number;
                tip_block_hash = node.block_hash;
                tip_state_root = node.state_root;
                for (&k, &v) in &node.accounts {
                    merged_accounts.insert(k, v);
                }
                for (&k, &v) in &node.storage {
                    merged_storage.insert(k, v);
                }
                for (k, v) in &node.bytecodes {
                    merged_bytecodes.insert(*k, v.clone());
                }
            }
        }

        // Keep only strict descendants of fork_id; reparent direct children to CANONICAL.
        let keep: HashSet<ForkId> = self
            .nodes
            .keys()
            .copied()
            .filter(|&id| id != fork_id && self.is_descendant_of(id, fork_id))
            .collect();
        self.nodes.retain(|id, _| keep.contains(id));
        for node in self.nodes.values_mut() {
            if node.parent == fork_id {
                node.parent = ForkId::CANONICAL;
            }
        }

        if !self.contains(self.active_fork) {
            self.active_fork = ForkId::CANONICAL;
        }

        Ok(CommittedForkBatch {
            tip_block_number,
            tip_block_hash,
            tip_state_root,
            accounts: merged_accounts.into_values().collect(),
            storage: merged_storage.into_values().collect(),
            bytecodes: merged_bytecodes.into_iter().collect(),
        })
    }

    /// Drop `fork_id` and all of its descendant forks.
    pub fn drop_fork(&mut self, fork_id: ForkId) -> Result<usize> {
        if fork_id == ForkId::CANONICAL {
            return Err(Error::InvalidInput("cannot drop CANONICAL fork"));
        }
        let parent = self
            .nodes
            .get(&fork_id)
            .ok_or(Error::InvalidInput("unknown fork_id"))?
            .parent;
        let to_remove: Vec<ForkId> = self
            .nodes
            .keys()
            .copied()
            .filter(|&id| self.is_descendant_of(id, fork_id))
            .collect();
        let removed = to_remove.len();
        for id in to_remove {
            self.nodes.remove(&id);
        }
        if !self.contains(self.active_fork) {
            self.active_fork = parent;
        }
        Ok(removed)
    }

    /// Reorganize the active head to `target_fork` and prune abandoned sibling branches.
    pub fn reorg_to(&mut self, target_fork: ForkId) -> Result<usize> {
        if !self.contains(target_fork) {
            return Err(Error::InvalidInput("reorg target fork does not exist"));
        }
        let ancestors: HashSet<ForkId> = self.chain_to(target_fork)?.into_iter().collect();
        let keep: HashSet<ForkId> = self
            .nodes
            .keys()
            .copied()
            .filter(|&id| ancestors.contains(&id) || self.is_descendant_of(id, target_fork))
            .collect();
        let before = self.nodes.len();
        self.nodes.retain(|id, _| keep.contains(id));
        self.active_fork = target_fork;
        Ok(before.saturating_sub(self.nodes.len()))
    }
}
