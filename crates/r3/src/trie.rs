use tempodb_primitives::{
    EMPTY_ROOT_HASH, Epoch, Error, H256, Refusal, Result, RlpBuf, StaticSlab, StaticVec,
    WorkerPool, keccak256, keccak256_x8,
};

use crate::hp::{NibblePath, common_prefix_len, encode_hp};

pub const MAX_LEAF_VAL_LEN: usize = 144;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum R3State {
    Clean,
    Ingesting,
    RevealingStubs,
    HashingBatch,
    RootReady,
    EvictingClock,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct R3Canaries {
    pub wrong_hp_prefix: bool,
    pub inline_threshold_bug: bool,
    pub evict_dirty_node: bool,
    pub skip_epoch_pin: bool,
    pub skip_reveal_hash_check: bool,
}

pub trait RevealProvider {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()>;
}

#[derive(Debug, Default)]
pub struct NoopReveal;

impl RevealProvider for NoopReveal {
    fn reveal_leaves(
        &mut self,
        _prefix: &[u8],
        out: &mut StaticVec<(H256, LeafVal)>,
    ) -> Result<()> {
        out.clear();
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafVal {
    pub bytes: [u8; MAX_LEAF_VAL_LEN],
    pub len: u8,
}

impl LeafVal {
    pub const EMPTY: Self = Self {
        bytes: [0u8; MAX_LEAF_VAL_LEN],
        len: 0,
    };

    #[inline]
    pub fn from_slice(s: &[u8]) -> Result<Self> {
        if s.len() > MAX_LEAF_VAL_LEN {
            return Err(Error::InvalidInput(
                "R3 leaf value exceeds MAX_LEAF_VAL_LEN",
            ));
        }
        let mut bytes = [0u8; MAX_LEAF_VAL_LEN];
        bytes[..s.len()].copy_from_slice(s);
        Ok(Self {
            bytes,
            len: s.len() as u8,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeRef {
    Empty,
    Live(u32),
    Blinded {
        hash: H256,
        inline_len: u8,
        inline_bytes: [u8; 32],
    },
}

#[derive(Debug, Clone, Copy)]
#[allow(clippy::large_enum_variant)]
pub enum NodeKind {
    Leaf {
        tail: [u8; 64],
        tail_len: u8,
        val: LeafVal,
    },
    Extension {
        prefix: [u8; 64],
        prefix_len: u8,
        child: NodeRef,
    },
    Branch {
        children: [NodeRef; 16],
        val: LeafVal,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct TrieNode {
    pub kind: NodeKind,
    pub dirty: bool,
    pub clock_ref: bool,
    pub last_epoch: Epoch,
    pub hash: H256,
    pub inline_len: u8,
    pub inline_bytes: [u8; 32],
}

impl TrieNode {
    fn new_leaf(tail: &[u8], val: LeafVal, epoch: Epoch) -> Self {
        let mut t = [0u8; 64];
        t[..tail.len()].copy_from_slice(tail);
        Self {
            kind: NodeKind::Leaf {
                tail: t,
                tail_len: tail.len() as u8,
                val,
            },
            dirty: true,
            clock_ref: true,
            last_epoch: epoch,
            hash: H256::ZERO,
            inline_len: 0,
            inline_bytes: [0u8; 32],
        }
    }

    fn new_extension(prefix: &[u8], child: NodeRef, epoch: Epoch) -> Self {
        let mut p = [0u8; 64];
        p[..prefix.len()].copy_from_slice(prefix);
        Self {
            kind: NodeKind::Extension {
                prefix: p,
                prefix_len: prefix.len() as u8,
                child,
            },
            dirty: true,
            clock_ref: true,
            last_epoch: epoch,
            hash: H256::ZERO,
            inline_len: 0,
            inline_bytes: [0u8; 32],
        }
    }

    fn new_branch(children: [NodeRef; 16], val: LeafVal, epoch: Epoch) -> Self {
        Self {
            kind: NodeKind::Branch { children, val },
            dirty: true,
            clock_ref: true,
            last_epoch: epoch,
            hash: H256::ZERO,
            inline_len: 0,
            inline_bytes: [0u8; 32],
        }
    }

    #[inline]
    fn as_blinded(&self) -> NodeRef {
        NodeRef::Blinded {
            hash: self.hash,
            inline_len: self.inline_len,
            inline_bytes: self.inline_bytes,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct R3Stats {
    pub hashes_computed: u64,
    pub simd_x8_batches: u64,
    pub nodes_reblinded: u64,
    pub stubs_revealed: u64,
}

#[derive(Debug)]
pub struct R3Shard {
    pub nibble: u8,
    state: R3State,
    slab: StaticSlab<TrieNode>,
    root: NodeRef,
    high_watermark: u32,
    low_watermark: u32,
    clock_hand: u32,
    hash_order: StaticVec<u32>,
    reveal_scratch: StaticVec<(H256, LeafVal)>,
    pub stats: R3Stats,
    pub canaries: R3Canaries,
}

impl R3Shard {
    pub fn new(nibble: u8, node_capacity: usize) -> Self {
        assert!(node_capacity >= 16);
        let high = ((node_capacity * 3) / 4).max(8) as u32;
        let low = (node_capacity / 2).max(4) as u32;
        Self {
            nibble,
            state: R3State::Clean,
            slab: StaticSlab::with_capacity(node_capacity, "r3_trie_slab"),
            root: NodeRef::Empty,
            high_watermark: high,
            low_watermark: low,
            clock_hand: 0,
            hash_order: StaticVec::with_capacity(node_capacity, "r3_hash_order"),
            reveal_scratch: StaticVec::with_capacity(node_capacity.max(256), "r3_reveal_scratch"),
            stats: R3Stats::default(),
            canaries: R3Canaries::default(),
        }
    }

    pub fn set_watermarks(&mut self, low: u32, high: u32) {
        assert!(low < high && (high as usize) <= self.slab.capacity());
        self.low_watermark = low;
        self.high_watermark = high;
    }

    #[inline]
    pub fn state(&self) -> R3State {
        self.state
    }

    #[inline]
    pub fn live_nodes(&self) -> u32 {
        self.slab.live_count()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slab.capacity()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self.root, NodeRef::Empty)
    }

    #[inline]
    pub fn root_ref(&self) -> NodeRef {
        self.root
    }

    pub fn clear(&mut self) {
        self.slab.clear();
        self.root = NodeRef::Empty;
        self.state = R3State::Clean;
        self.clock_hand = 0;
    }

    pub fn upsert<P: RevealProvider>(
        &mut self,
        hashed_key: &H256,
        val: LeafVal,
        start_depth: usize,
        epoch: Epoch,
        reveal: &mut P,
    ) -> Result<()> {
        self.state = R3State::Ingesting;
        let path = NibblePath::from_h256(hashed_key);
        let key_slice = &path.as_slice()[start_depth..];
        let mut prefix_buf = [0u8; 64];
        prefix_buf[..start_depth].copy_from_slice(&path.as_slice()[..start_depth]);

        if val.is_empty() {
            let new_root = self.delete_at(
                self.root,
                key_slice,
                &mut prefix_buf,
                start_depth,
                epoch,
                reveal,
            )?;
            self.root = new_root;
        } else {
            let new_root = self.insert_at(
                self.root,
                key_slice,
                val,
                &mut prefix_buf,
                start_depth,
                epoch,
                reveal,
            )?;
            self.root = new_root;
        }
        Ok(())
    }

    fn materialize_blinded<P: RevealProvider>(
        &mut self,
        blinded: NodeRef,
        prefix: &[u8],
        epoch: Epoch,
        reveal: &mut P,
    ) -> Result<NodeRef> {
        let (expected_hash, expected_inline_len, expected_inline) = match blinded {
            NodeRef::Blinded {
                hash,
                inline_len,
                inline_bytes,
            } => (hash, inline_len, inline_bytes),
            other => return Ok(other),
        };
        self.state = R3State::RevealingStubs;
        self.reveal_scratch.clear();
        reveal.reveal_leaves(prefix, &mut self.reveal_scratch)?;
        self.stats.stubs_revealed += 1;

        let depth = prefix.len();
        let mut sub_root = NodeRef::Empty;
        let count = self.reveal_scratch.len();
        for i in 0..count {
            let (hk, lv) = self.reveal_scratch.as_slice()[i];
            let p = NibblePath::from_h256(&hk);
            let mut pbuf = [0u8; 64];
            pbuf[..depth].copy_from_slice(prefix);
            let mut noop = NoopReveal;
            sub_root = self.insert_at(
                sub_root,
                &p.as_slice()[depth..],
                lv,
                &mut pbuf,
                depth,
                epoch,
                &mut noop,
            )?;
        }

        if let NodeRef::Live(id) = sub_root {
            self.hash_subtree_node(id)?;
            if !self.canaries.skip_reveal_hash_check {
                let node = self
                    .slab
                    .get(id)
                    .ok_or(Error::Corrupt("revealed root missing from slab"))?;
                let matches = if expected_inline_len > 0 {
                    node.inline_len == expected_inline_len
                        && node.inline_bytes[..expected_inline_len as usize]
                            == expected_inline[..expected_inline_len as usize]
                } else {
                    node.hash == expected_hash
                };
                if !matches {
                    return Err(Error::RootMismatch {
                        expected: expected_hash.0,
                        actual: node.hash.0,
                    });
                }
            }
        } else if !self.canaries.skip_reveal_hash_check {
            return Err(Error::Corrupt(
                "revealed empty subtrie for non-empty blinded stub",
            ));
        }

        self.state = R3State::Ingesting;
        Ok(sub_root)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_at<P: RevealProvider>(
        &mut self,
        node_ref: NodeRef,
        key: &[u8],
        val: LeafVal,
        prefix_buf: &mut [u8; 64],
        prefix_len: usize,
        epoch: Epoch,
        reveal: &mut P,
    ) -> Result<NodeRef> {
        let cur = match node_ref {
            NodeRef::Empty => {
                let id = self.slab.alloc(TrieNode::new_leaf(key, val, epoch))?;
                return Ok(NodeRef::Live(id));
            }
            NodeRef::Blinded { .. } => {
                self.materialize_blinded(node_ref, &prefix_buf[..prefix_len], epoch, reveal)?
            }
            NodeRef::Live(id) => NodeRef::Live(id),
        };

        let NodeRef::Live(id) = cur else {
            let new_id = self.slab.alloc(TrieNode::new_leaf(key, val, epoch))?;
            return Ok(NodeRef::Live(new_id));
        };

        let existing = *self
            .slab
            .get(id)
            .ok_or(Error::Corrupt("dangling trie node ref"))?;

        match existing.kind {
            NodeKind::Leaf {
                tail,
                tail_len,
                val: old_val,
            } => {
                let old_tail = &tail[..tail_len as usize];
                let cpl = common_prefix_len(old_tail, key);
                if cpl == old_tail.len() && cpl == key.len() {
                    if let Some(n) = self.slab.get_mut(id) {
                        n.kind = NodeKind::Leaf {
                            tail,
                            tail_len,
                            val,
                        };
                        n.dirty = true;
                        n.clock_ref = true;
                        n.last_epoch = epoch;
                    }
                    return Ok(NodeRef::Live(id));
                }

                let mut children = [NodeRef::Empty; 16];
                let mut branch_val = LeafVal::EMPTY;

                if cpl == old_tail.len() {
                    branch_val = old_val;
                } else {
                    let old_nib = old_tail[cpl] as usize;
                    let old_rem = &old_tail[cpl + 1..];
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_leaf(old_rem, old_val, epoch);
                    }
                    children[old_nib] = NodeRef::Live(id);
                }

                if cpl == key.len() {
                    branch_val = val;
                } else {
                    let new_nib = key[cpl] as usize;
                    let new_rem = &key[cpl + 1..];
                    let new_leaf_id = self.slab.alloc(TrieNode::new_leaf(new_rem, val, epoch))?;
                    children[new_nib] = NodeRef::Live(new_leaf_id);
                }

                if cpl == old_tail.len() {
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_branch(children, branch_val, epoch);
                    }
                    let branch_ref = NodeRef::Live(id);
                    if cpl > 0 {
                        let ext_id = self.slab.alloc(TrieNode::new_extension(
                            &key[..cpl],
                            branch_ref,
                            epoch,
                        ))?;
                        return Ok(NodeRef::Live(ext_id));
                    }
                    return Ok(branch_ref);
                }

                let branch_id = self
                    .slab
                    .alloc(TrieNode::new_branch(children, branch_val, epoch))?;
                let branch_ref = NodeRef::Live(branch_id);
                if cpl > 0 {
                    let ext_id =
                        self.slab
                            .alloc(TrieNode::new_extension(&key[..cpl], branch_ref, epoch))?;
                    Ok(NodeRef::Live(ext_id))
                } else {
                    Ok(branch_ref)
                }
            }

            NodeKind::Extension {
                prefix,
                prefix_len: plen,
                child,
            } => {
                let ext = &prefix[..plen as usize];
                let cpl = common_prefix_len(ext, key);
                if cpl == ext.len() {
                    prefix_buf[prefix_len..prefix_len + cpl].copy_from_slice(ext);
                    let new_child = self.insert_at(
                        child,
                        &key[cpl..],
                        val,
                        prefix_buf,
                        prefix_len + cpl,
                        epoch,
                        reveal,
                    )?;
                    if let Some(n) = self.slab.get_mut(id) {
                        n.kind = NodeKind::Extension {
                            prefix,
                            prefix_len: plen,
                            child: new_child,
                        };
                        n.dirty = true;
                        n.clock_ref = true;
                        n.last_epoch = epoch;
                    }
                    return Ok(NodeRef::Live(id));
                }

                let mut children = [NodeRef::Empty; 16];
                let mut branch_val = LeafVal::EMPTY;

                let old_nib = ext[cpl] as usize;
                let old_rem = &ext[cpl + 1..];
                if old_rem.is_empty() {
                    children[old_nib] = child;
                } else {
                    let rem_ext_id = self
                        .slab
                        .alloc(TrieNode::new_extension(old_rem, child, epoch))?;
                    children[old_nib] = NodeRef::Live(rem_ext_id);
                }

                if cpl == key.len() {
                    branch_val = val;
                } else {
                    let new_nib = key[cpl] as usize;
                    let new_leaf_id =
                        self.slab
                            .alloc(TrieNode::new_leaf(&key[cpl + 1..], val, epoch))?;
                    children[new_nib] = NodeRef::Live(new_leaf_id);
                }

                if cpl == 0 {
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_branch(children, branch_val, epoch);
                    }
                    Ok(NodeRef::Live(id))
                } else {
                    let branch_id = self
                        .slab
                        .alloc(TrieNode::new_branch(children, branch_val, epoch))?;
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_extension(&ext[..cpl], NodeRef::Live(branch_id), epoch);
                    }
                    Ok(NodeRef::Live(id))
                }
            }

            NodeKind::Branch {
                mut children,
                val: bval,
            } => {
                if key.is_empty() {
                    if let Some(n) = self.slab.get_mut(id) {
                        n.kind = NodeKind::Branch { children, val };
                        n.dirty = true;
                        n.clock_ref = true;
                        n.last_epoch = epoch;
                    }
                    return Ok(NodeRef::Live(id));
                }
                let nib = key[0] as usize;
                prefix_buf[prefix_len] = key[0];
                let new_child = self.insert_at(
                    children[nib],
                    &key[1..],
                    val,
                    prefix_buf,
                    prefix_len + 1,
                    epoch,
                    reveal,
                )?;
                children[nib] = new_child;
                if let Some(n) = self.slab.get_mut(id) {
                    n.kind = NodeKind::Branch {
                        children,
                        val: bval,
                    };
                    n.dirty = true;
                    n.clock_ref = true;
                    n.last_epoch = epoch;
                }
                Ok(NodeRef::Live(id))
            }
        }
    }

    fn delete_at<P: RevealProvider>(
        &mut self,
        node_ref: NodeRef,
        key: &[u8],
        prefix_buf: &mut [u8; 64],
        prefix_len: usize,
        epoch: Epoch,
        reveal: &mut P,
    ) -> Result<NodeRef> {
        let cur = match node_ref {
            NodeRef::Empty => return Ok(NodeRef::Empty),
            NodeRef::Blinded { .. } => {
                self.materialize_blinded(node_ref, &prefix_buf[..prefix_len], epoch, reveal)?
            }
            NodeRef::Live(id) => NodeRef::Live(id),
        };
        let NodeRef::Live(id) = cur else {
            return Ok(NodeRef::Empty);
        };
        let existing = *self
            .slab
            .get(id)
            .ok_or(Error::Corrupt("dangling trie node ref on delete"))?;

        match existing.kind {
            NodeKind::Leaf { tail, tail_len, .. } => {
                if &tail[..tail_len as usize] == key {
                    let _ = self.slab.free(id);
                    Ok(NodeRef::Empty)
                } else {
                    Ok(NodeRef::Live(id))
                }
            }
            NodeKind::Extension {
                prefix,
                prefix_len: plen,
                child,
            } => {
                let ext = &prefix[..plen as usize];
                if key.len() < ext.len() || &key[..ext.len()] != ext {
                    return Ok(NodeRef::Live(id));
                }
                prefix_buf[prefix_len..prefix_len + ext.len()].copy_from_slice(ext);
                let new_child = self.delete_at(
                    child,
                    &key[ext.len()..],
                    prefix_buf,
                    prefix_len + ext.len(),
                    epoch,
                    reveal,
                )?;
                match new_child {
                    NodeRef::Empty => {
                        let _ = self.slab.free(id);
                        Ok(NodeRef::Empty)
                    }
                    NodeRef::Live(cid) => {
                        let cnode = *self
                            .slab
                            .get(cid)
                            .ok_or(Error::Corrupt("missing extension child"))?;
                        match cnode.kind {
                            NodeKind::Leaf {
                                tail,
                                tail_len,
                                val,
                            } => {
                                let mut combined = [0u8; 64];
                                combined[..ext.len()].copy_from_slice(ext);
                                combined[ext.len()..ext.len() + tail_len as usize]
                                    .copy_from_slice(&tail[..tail_len as usize]);
                                let _ = self.slab.free(cid);
                                if let Some(n) = self.slab.get_mut(id) {
                                    *n = TrieNode::new_leaf(
                                        &combined[..ext.len() + tail_len as usize],
                                        val,
                                        epoch,
                                    );
                                }
                                Ok(NodeRef::Live(id))
                            }
                            NodeKind::Extension {
                                prefix: cp,
                                prefix_len: cplen,
                                child: grand,
                            } => {
                                let mut combined = [0u8; 64];
                                combined[..ext.len()].copy_from_slice(ext);
                                combined[ext.len()..ext.len() + cplen as usize]
                                    .copy_from_slice(&cp[..cplen as usize]);
                                let _ = self.slab.free(cid);
                                if let Some(n) = self.slab.get_mut(id) {
                                    *n = TrieNode::new_extension(
                                        &combined[..ext.len() + cplen as usize],
                                        grand,
                                        epoch,
                                    );
                                }
                                Ok(NodeRef::Live(id))
                            }
                            NodeKind::Branch { .. } => {
                                if let Some(n) = self.slab.get_mut(id) {
                                    n.kind = NodeKind::Extension {
                                        prefix,
                                        prefix_len: plen,
                                        child: NodeRef::Live(cid),
                                    };
                                    n.dirty = true;
                                    n.clock_ref = true;
                                    n.last_epoch = epoch;
                                }
                                Ok(NodeRef::Live(id))
                            }
                        }
                    }
                    NodeRef::Blinded { .. } => {
                        if let Some(n) = self.slab.get_mut(id) {
                            n.kind = NodeKind::Extension {
                                prefix,
                                prefix_len: plen,
                                child: new_child,
                            };
                            n.dirty = true;
                            n.clock_ref = true;
                            n.last_epoch = epoch;
                        }
                        Ok(NodeRef::Live(id))
                    }
                }
            }
            NodeKind::Branch {
                mut children,
                mut val,
            } => {
                if key.is_empty() {
                    val = LeafVal::EMPTY;
                } else {
                    let nib = key[0] as usize;
                    prefix_buf[prefix_len] = key[0];
                    children[nib] = self.delete_at(
                        children[nib],
                        &key[1..],
                        prefix_buf,
                        prefix_len + 1,
                        epoch,
                        reveal,
                    )?;
                }

                let mut live_children = 0usize;
                let mut only_nib = 0usize;
                for (i, c) in children.iter().enumerate() {
                    if !matches!(c, NodeRef::Empty) {
                        live_children += 1;
                        only_nib = i;
                    }
                }

                if live_children == 0 && val.is_empty() {
                    let _ = self.slab.free(id);
                    return Ok(NodeRef::Empty);
                }
                if live_children == 0 && !val.is_empty() {
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_leaf(&[], val, epoch);
                    }
                    return Ok(NodeRef::Live(id));
                }
                if live_children == 1 && val.is_empty() {
                    prefix_buf[prefix_len] = only_nib as u8;
                    let sole = match children[only_nib] {
                        NodeRef::Blinded { .. } => self.materialize_blinded(
                            children[only_nib],
                            &prefix_buf[..prefix_len + 1],
                            epoch,
                            reveal,
                        )?,
                        other => other,
                    };
                    if let NodeRef::Live(cid) = sole {
                        let cnode = *self
                            .slab
                            .get(cid)
                            .ok_or(Error::Corrupt("missing sole branch child"))?;
                        match cnode.kind {
                            NodeKind::Leaf {
                                tail,
                                tail_len,
                                val: lv,
                            } => {
                                let mut combined = [0u8; 64];
                                combined[0] = only_nib as u8;
                                combined[1..1 + tail_len as usize]
                                    .copy_from_slice(&tail[..tail_len as usize]);
                                let _ = self.slab.free(cid);
                                if let Some(n) = self.slab.get_mut(id) {
                                    *n = TrieNode::new_leaf(
                                        &combined[..1 + tail_len as usize],
                                        lv,
                                        epoch,
                                    );
                                }
                                return Ok(NodeRef::Live(id));
                            }
                            NodeKind::Extension {
                                prefix: cp,
                                prefix_len: cplen,
                                child: grand,
                            } => {
                                let mut combined = [0u8; 64];
                                combined[0] = only_nib as u8;
                                combined[1..1 + cplen as usize]
                                    .copy_from_slice(&cp[..cplen as usize]);
                                let _ = self.slab.free(cid);
                                if let Some(n) = self.slab.get_mut(id) {
                                    *n = TrieNode::new_extension(
                                        &combined[..1 + cplen as usize],
                                        grand,
                                        epoch,
                                    );
                                }
                                return Ok(NodeRef::Live(id));
                            }
                            NodeKind::Branch { .. } => {
                                if let Some(n) = self.slab.get_mut(id) {
                                    *n = TrieNode::new_extension(
                                        &[only_nib as u8],
                                        NodeRef::Live(cid),
                                        epoch,
                                    );
                                }
                                return Ok(NodeRef::Live(id));
                            }
                        }
                    }
                }

                if let Some(n) = self.slab.get_mut(id) {
                    n.kind = NodeKind::Branch { children, val };
                    n.dirty = true;
                    n.clock_ref = true;
                    n.last_epoch = epoch;
                }
                Ok(NodeRef::Live(id))
            }
        }
    }

    fn encode_node_rlp(&self, id: u32, out: &mut RlpBuf<660>) -> Result<()> {
        out.clear();
        let node = self
            .slab
            .get(id)
            .ok_or(Error::Corrupt("encode_node_rlp missing node"))?;

        match node.kind {
            NodeKind::Leaf {
                tail,
                tail_len,
                val,
            } => {
                let mut hp_buf = [0u8; 33];
                let hp = encode_hp(
                    &tail[..tail_len as usize],
                    true,
                    self.canaries.wrong_hp_prefix,
                    &mut hp_buf,
                );
                let mut payload = RlpBuf::<256>::new();
                payload.encode_bytes(hp);
                payload.encode_bytes(val.as_slice());
                out.encode_list_header(payload.len());
                out.push_raw_slice(payload.as_slice());
            }
            NodeKind::Extension {
                prefix,
                prefix_len,
                child,
            } => {
                let mut hp_buf = [0u8; 33];
                let hp = encode_hp(
                    &prefix[..prefix_len as usize],
                    false,
                    self.canaries.wrong_hp_prefix,
                    &mut hp_buf,
                );
                let mut payload = RlpBuf::<640>::new();
                payload.encode_bytes(hp);
                self.push_child_ref(child, &mut payload)?;
                out.encode_list_header(payload.len());
                out.push_raw_slice(payload.as_slice());
            }
            NodeKind::Branch { children, val } => {
                let mut payload = RlpBuf::<640>::new();
                for c in children {
                    self.push_child_ref(c, &mut payload)?;
                }
                if val.is_empty() {
                    payload.push_raw_byte(0x80);
                } else {
                    payload.encode_bytes(val.as_slice());
                }
                out.encode_list_header(payload.len());
                out.push_raw_slice(payload.as_slice());
            }
        }
        Ok(())
    }

    fn push_child_ref(&self, child: NodeRef, out: &mut RlpBuf<640>) -> Result<()> {
        match child {
            NodeRef::Empty => {
                out.push_raw_byte(0x80);
            }
            NodeRef::Blinded {
                hash,
                inline_len,
                inline_bytes,
            } => {
                if inline_len > 0 {
                    out.push_raw_slice(&inline_bytes[..inline_len as usize]);
                } else {
                    out.encode_bytes(hash.as_bytes());
                }
            }
            NodeRef::Live(cid) => {
                let cn = self
                    .slab
                    .get(cid)
                    .ok_or(Error::Corrupt("child missing during encode"))?;
                assert!(!cn.dirty, "child must be hashed before parent");
                if cn.inline_len > 0 {
                    out.push_raw_slice(&cn.inline_bytes[..cn.inline_len as usize]);
                } else {
                    out.encode_bytes(cn.hash.as_bytes());
                }
            }
        }
        Ok(())
    }

    fn collect_dirty_postorder(&mut self, node_ref: NodeRef) -> Result<()> {
        let NodeRef::Live(id) = node_ref else {
            return Ok(());
        };
        let node = *self
            .slab
            .get(id)
            .ok_or(Error::Corrupt("missing node in collect_dirty"))?;
        if !node.dirty {
            return Ok(());
        }
        match node.kind {
            NodeKind::Leaf { .. } => {}
            NodeKind::Extension { child, .. } => {
                self.collect_dirty_postorder(child)?;
            }
            NodeKind::Branch { children, .. } => {
                for c in children {
                    self.collect_dirty_postorder(c)?;
                }
            }
        }
        self.hash_order.push(id)?;
        Ok(())
    }

    fn is_ready_to_hash(&self, id: u32) -> bool {
        let Some(n) = self.slab.get(id) else {
            return false;
        };
        if !n.dirty {
            return false;
        }
        match n.kind {
            NodeKind::Leaf { .. } => true,
            NodeKind::Extension { child, .. } => !self.is_dirty_ref(child),
            NodeKind::Branch { children, .. } => children.iter().all(|&c| !self.is_dirty_ref(c)),
        }
    }

    #[inline]
    fn is_dirty_ref(&self, r: NodeRef) -> bool {
        match r {
            NodeRef::Live(cid) => self.slab.get(cid).is_some_and(|n| n.dirty),
            _ => false,
        }
    }

    pub fn hash_subtree_node(&mut self, root_id: u32) -> Result<()> {
        self.state = R3State::HashingBatch;
        self.hash_order.clear();
        self.collect_dirty_postorder(NodeRef::Live(root_id))?;

        let inline_thresh = if self.canaries.inline_threshold_bug {
            33usize
        } else {
            32usize
        };

        let mut remaining = self.hash_order.len();
        let mut rlp_bufs: [RlpBuf<660>; 8] = core::array::from_fn(|_| RlpBuf::new());
        let mut batch_ids = [0u32; 8];

        while remaining > 0 {
            let mut batch_len = 0usize;
            let total = self.hash_order.len();
            for idx in 0..total {
                let id = self.hash_order.as_slice()[idx];
                if self.is_ready_to_hash(id) {
                    batch_ids[batch_len] = id;
                    batch_len += 1;
                    if batch_len == 8 {
                        break;
                    }
                }
            }
            assert!(batch_len > 0, "dirty trie cycle detected");

            for i in 0..batch_len {
                self.encode_node_rlp(batch_ids[i], &mut rlp_bufs[i])?;
            }

            if batch_len == 8 {
                let slices: [&[u8]; 8] = [
                    rlp_bufs[0].as_slice(),
                    rlp_bufs[1].as_slice(),
                    rlp_bufs[2].as_slice(),
                    rlp_bufs[3].as_slice(),
                    rlp_bufs[4].as_slice(),
                    rlp_bufs[5].as_slice(),
                    rlp_bufs[6].as_slice(),
                    rlp_bufs[7].as_slice(),
                ];
                let hashes = keccak256_x8(slices);
                self.stats.simd_x8_batches += 1;
                self.stats.hashes_computed += 8;
                for i in 0..8 {
                    let rlp = rlp_bufs[i].as_slice();
                    if let Some(n) = self.slab.get_mut(batch_ids[i]) {
                        n.hash = hashes[i];
                        if rlp.len() < inline_thresh {
                            n.inline_len = rlp.len() as u8;
                            n.inline_bytes[..rlp.len()].copy_from_slice(rlp);
                        } else {
                            n.inline_len = 0;
                        }
                        n.dirty = false;
                    }
                }
            } else {
                for i in 0..batch_len {
                    let rlp = rlp_bufs[i].as_slice();
                    let h = keccak256(rlp);
                    self.stats.hashes_computed += 1;
                    if let Some(n) = self.slab.get_mut(batch_ids[i]) {
                        n.hash = h;
                        if rlp.len() < inline_thresh {
                            n.inline_len = rlp.len() as u8;
                            n.inline_bytes[..rlp.len()].copy_from_slice(rlp);
                        } else {
                            n.inline_len = 0;
                        }
                        n.dirty = false;
                    }
                }
            }
            remaining -= batch_len;
        }
        self.state = R3State::RootReady;
        Ok(())
    }

    pub fn compute_root(&mut self) -> Result<H256> {
        match self.root {
            NodeRef::Empty => {
                self.state = R3State::RootReady;
                Ok(EMPTY_ROOT_HASH)
            }
            NodeRef::Blinded { hash, .. } => {
                self.state = R3State::RootReady;
                Ok(hash)
            }
            NodeRef::Live(id) => {
                self.hash_subtree_node(id)?;
                let n = self
                    .slab
                    .get(id)
                    .ok_or(Error::Corrupt("missing root after hash"))?;
                Ok(n.hash)
            }
        }
    }

    pub fn compute_root_with_leading_nibble(&mut self, nib: u8) -> Result<H256> {
        let _ = self.compute_root()?;
        let r = self.root;
        match r {
            NodeRef::Empty => Ok(EMPTY_ROOT_HASH),
            NodeRef::Live(id) => {
                let node = *self
                    .slab
                    .get(id)
                    .ok_or(Error::Corrupt("missing single-shard root"))?;
                let mut out = RlpBuf::<660>::new();
                match node.kind {
                    NodeKind::Leaf {
                        tail,
                        tail_len,
                        val,
                    } => {
                        let mut combined = [0u8; 64];
                        combined[0] = nib;
                        combined[1..1 + tail_len as usize]
                            .copy_from_slice(&tail[..tail_len as usize]);
                        let mut hp_buf = [0u8; 33];
                        let hp = encode_hp(
                            &combined[..1 + tail_len as usize],
                            true,
                            self.canaries.wrong_hp_prefix,
                            &mut hp_buf,
                        );
                        let mut payload = RlpBuf::<256>::new();
                        payload.encode_bytes(hp);
                        payload.encode_bytes(val.as_slice());
                        out.encode_list_header(payload.len());
                        out.push_raw_slice(payload.as_slice());
                    }
                    NodeKind::Extension {
                        prefix,
                        prefix_len,
                        child,
                    } => {
                        let mut combined = [0u8; 64];
                        combined[0] = nib;
                        combined[1..1 + prefix_len as usize]
                            .copy_from_slice(&prefix[..prefix_len as usize]);
                        let mut hp_buf = [0u8; 33];
                        let hp = encode_hp(
                            &combined[..1 + prefix_len as usize],
                            false,
                            self.canaries.wrong_hp_prefix,
                            &mut hp_buf,
                        );
                        let mut payload = RlpBuf::<640>::new();
                        payload.encode_bytes(hp);
                        self.push_child_ref(child, &mut payload)?;
                        out.encode_list_header(payload.len());
                        out.push_raw_slice(payload.as_slice());
                    }
                    NodeKind::Branch { .. } => {
                        let mut hp_buf = [0u8; 33];
                        let hp =
                            encode_hp(&[nib], false, self.canaries.wrong_hp_prefix, &mut hp_buf);
                        let mut payload = RlpBuf::<640>::new();
                        payload.encode_bytes(hp);
                        self.push_child_ref(NodeRef::Live(id), &mut payload)?;
                        out.encode_list_header(payload.len());
                        out.push_raw_slice(payload.as_slice());
                    }
                }
                Ok(keccak256(out.as_slice()))
            }
            NodeRef::Blinded {
                hash,
                inline_len,
                inline_bytes,
            } => {
                let mut hp_buf = [0u8; 33];
                let hp = encode_hp(&[nib], false, self.canaries.wrong_hp_prefix, &mut hp_buf);
                let mut payload = RlpBuf::<640>::new();
                payload.encode_bytes(hp);
                if inline_len > 0 {
                    payload.push_raw_slice(&inline_bytes[..inline_len as usize]);
                } else {
                    payload.encode_bytes(hash.as_bytes());
                }
                let mut out = RlpBuf::<660>::new();
                out.encode_list_header(payload.len());
                out.push_raw_slice(payload.as_slice());
                Ok(keccak256(out.as_slice()))
            }
        }
    }

    fn free_subtree(&mut self, r: NodeRef) -> u64 {
        let NodeRef::Live(id) = r else {
            return 0;
        };
        let Some(n) = self.slab.free(id) else {
            return 0;
        };
        let mut freed = 1u64;
        match n.kind {
            NodeKind::Leaf { .. } => {}
            NodeKind::Extension { child, .. } => {
                freed += self.free_subtree(child);
            }
            NodeKind::Branch { children, .. } => {
                for c in children {
                    freed += self.free_subtree(c);
                }
            }
        }
        freed
    }

    fn can_evict_subtree(&self, r: NodeRef, min_reader_epoch: Epoch) -> bool {
        let NodeRef::Live(id) = r else {
            return false;
        };
        let Some(n) = self.slab.get(id) else {
            return false;
        };
        if n.dirty && !self.canaries.evict_dirty_node {
            return false;
        }
        if n.last_epoch >= min_reader_epoch && !self.canaries.skip_epoch_pin {
            return false;
        }
        match n.kind {
            NodeKind::Leaf { .. } => true,
            NodeKind::Extension { child, .. } => match child {
                NodeRef::Live(_) => self.can_evict_subtree(child, min_reader_epoch),
                _ => true,
            },
            NodeKind::Branch { children, .. } => children.iter().all(|&c| match c {
                NodeRef::Live(_) => self.can_evict_subtree(c, min_reader_epoch),
                _ => true,
            }),
        }
    }

    pub fn evict_to_watermark(&mut self, min_reader_epoch: Epoch) -> u64 {
        if self.slab.live_count() <= self.high_watermark {
            self.state = R3State::Clean;
            return 0;
        }
        self.state = R3State::EvictingClock;
        let cap = self.slab.capacity() as u32;
        let mut total_freed = 0u64;

        for _ in 0..(cap * 2) {
            if self.slab.live_count() <= self.low_watermark {
                break;
            }
            let pid = self.clock_hand;
            self.clock_hand = if pid + 1 < cap { pid + 1 } else { 0 };

            let Some(parent) = self.slab.get(pid).copied() else {
                continue;
            };
            if parent.dirty && !self.canaries.evict_dirty_node {
                continue;
            }

            match parent.kind {
                NodeKind::Branch { mut children, val } => {
                    let mut changed = false;
                    for c in &mut children {
                        if let NodeRef::Live(cid) = *c {
                            if self.slab.live_count() <= self.low_watermark {
                                break;
                            }
                            if let Some(cn) = self.slab.get_mut(cid)
                                && cn.clock_ref
                            {
                                cn.clock_ref = false;
                                continue;
                            }
                            if self.can_evict_subtree(*c, min_reader_epoch)
                                && let Some(cn) = self.slab.get(cid).copied()
                            {
                                let blinded = cn.as_blinded();
                                let freed = self.free_subtree(*c);
                                *c = blinded;
                                total_freed += freed;
                                self.stats.nodes_reblinded += freed;
                                changed = true;
                            }
                        }
                    }
                    if changed && let Some(p) = self.slab.get_mut(pid) {
                        p.kind = NodeKind::Branch { children, val };
                    }
                }
                NodeKind::Extension {
                    prefix,
                    prefix_len,
                    child,
                } => {
                    if let NodeRef::Live(cid) = child {
                        if let Some(cn) = self.slab.get_mut(cid)
                            && cn.clock_ref
                        {
                            cn.clock_ref = false;
                            continue;
                        }
                        if self.can_evict_subtree(child, min_reader_epoch)
                            && let Some(cn) = self.slab.get(cid).copied()
                        {
                            let blinded = cn.as_blinded();
                            let freed = self.free_subtree(child);
                            total_freed += freed;
                            self.stats.nodes_reblinded += freed;
                            if let Some(p) = self.slab.get_mut(pid) {
                                p.kind = NodeKind::Extension {
                                    prefix,
                                    prefix_len,
                                    child: blinded,
                                };
                            }
                        }
                    }
                }
                NodeKind::Leaf { .. } => {}
            }
        }
        self.state = R3State::Clean;
        total_freed
    }

    pub fn check_invariants(&self) {
        assert!((self.slab.live_count() as usize) <= self.slab.capacity());
        if (self.state == R3State::Clean || self.state == R3State::RootReady)
            && let NodeRef::Live(id) = self.root
        {
            let n = self.slab.get(id);
            assert!(n.is_some());
            if let Some(node) = n {
                assert!(
                    !node.dirty,
                    "root must not be dirty in Clean/RootReady state"
                );
            }
        }
    }
}

#[derive(Debug)]
pub struct ParallelR3 {
    shards: Box<[R3Shard]>,
    pub canaries: R3Canaries,
}

impl ParallelR3 {
    pub fn new(nodes_per_shard: usize) -> Self {
        let mut shards = Vec::with_capacity(16);
        for nib in 0u8..16 {
            shards.push(R3Shard::new(nib, nodes_per_shard));
        }
        Self {
            shards: shards.into_boxed_slice(),
            canaries: R3Canaries::default(),
        }
    }

    pub fn set_canaries(&mut self, c: R3Canaries) {
        self.canaries = c;
        for s in &mut self.shards {
            s.canaries = c;
        }
    }

    pub fn set_watermarks(&mut self, low_per_shard: u32, high_per_shard: u32) {
        for s in &mut self.shards {
            s.set_watermarks(low_per_shard, high_per_shard);
        }
    }

    pub fn clear(&mut self) {
        for s in &mut self.shards {
            s.clear();
        }
    }

    pub fn total_live_nodes(&self) -> u64 {
        self.shards.iter().map(|s| s.live_nodes() as u64).sum()
    }

    pub fn total_stats(&self) -> R3Stats {
        let mut out = R3Stats::default();
        for s in &self.shards {
            out.hashes_computed += s.stats.hashes_computed;
            out.simd_x8_batches += s.stats.simd_x8_batches;
            out.nodes_reblinded += s.stats.nodes_reblinded;
            out.stubs_revealed += s.stats.stubs_revealed;
        }
        out
    }

    pub fn upsert<P: RevealProvider>(
        &mut self,
        hashed_key: &H256,
        val: LeafVal,
        epoch: Epoch,
        reveal: &mut P,
    ) -> Result<()> {
        let nib = hashed_key.nibble(0) as usize;
        self.shards[nib].upsert(hashed_key, val, 1, epoch, reveal)
    }

    /// Upsert pre-sharded batches across all 16 nibble shards in parallel using `NoopReveal`.
    ///
    /// Each `shard_batches[s]` must contain only keys with top nibble `key.0[0] >> 4 == s`.
    pub fn upsert_sharded_parallel(
        &mut self,
        shard_batches: &[Vec<(H256, LeafVal)>; 16],
        epoch: u64,
    ) -> Result<()> {
        let non_empty = shard_batches.iter().filter(|b| !b.is_empty()).count();
        if non_empty == 0 {
            return Ok(());
        }
        if non_empty == 1 {
            let mut reveal = NoopReveal;
            for (s, batch) in shard_batches.iter().enumerate() {
                if batch.is_empty() {
                    continue;
                }
                let shard = &mut self.shards[s];
                for &(key, val) in batch {
                    if (key.0[0] >> 4) as usize != s {
                        return Err(Error::InvalidInput(
                            "r3 upsert_sharded_parallel key routed to wrong shard",
                        ));
                    }
                    shard.upsert(&key, val, 1, epoch, &mut reveal)?;
                }
            }
            return Ok(());
        }

        let mut results = [Ok(()); 16];
        std::thread::scope(|scope| {
            for ((s, shard), (batch, res)) in self
                .shards
                .iter_mut()
                .enumerate()
                .zip(shard_batches.iter().zip(results.iter_mut()))
            {
                if batch.is_empty() {
                    continue;
                }
                scope.spawn(move || {
                    let mut reveal = NoopReveal;
                    for &(key, val) in batch {
                        if (key.0[0] >> 4) as usize != s {
                            *res = Err(Error::InvalidInput(
                                "r3 upsert_sharded_parallel key routed to wrong shard",
                            ));
                            return;
                        }
                        if let Err(e) = shard.upsert(&key, val, 1, epoch, &mut reveal) {
                            *res = Err(e);
                            return;
                        }
                    }
                });
            }
        });
        for r in results {
            r?;
        }
        Ok(())
    }

    /// Upsert pre-sharded batches across all 16 shards using a persistent [WorkerPool]
    /// (zero OS thread spawns and zero hot-path heap allocations).
    pub fn upsert_sharded_with_pool(
        &mut self,
        shard_batches: &[Vec<(H256, LeafVal)>; 16],
        epoch: u64,
        pool: &WorkerPool,
    ) -> Result<()> {
        let non_empty = shard_batches.iter().filter(|b| !b.is_empty()).count();
        if non_empty == 0 {
            return Ok(());
        }
        if non_empty == 1 || pool.num_threads() <= 1 {
            let mut reveal = NoopReveal;
            for (s, batch) in shard_batches.iter().enumerate() {
                if batch.is_empty() {
                    continue;
                }
                let shard = &mut self.shards[s];
                for &(key, val) in batch {
                    if (key.0[0] >> 4) as usize != s {
                        return Err(Error::InvalidInput(
                            "r3 upsert_sharded_with_pool key routed to wrong shard",
                        ));
                    }
                    shard.upsert(&key, val, 1, epoch, &mut reveal)?;
                }
            }
            return Ok(());
        }

        struct SyncPtr<T>(*mut T);
        // SAFETY: Workers access strictly disjoint shard indices.
        unsafe impl<T: Send> Sync for SyncPtr<T> {}
        impl<T> SyncPtr<T> {
            #[inline]
            fn ptr(&self) -> *mut T {
                self.0
            }
        }

        let mut results: [Result<()>; 16] = core::array::from_fn(|_| Ok(()));
        let shards_ptr = SyncPtr(self.shards.as_mut_ptr());
        let res_ptr = SyncPtr(results.as_mut_ptr());

        pool.execute_n(16, |w, nw| {
            let chunk = 16usize.div_ceil(nw);
            let base = w * chunk;
            let end = (base + chunk).min(16);
            let mut reveal = NoopReveal;
            for (s, batch) in shard_batches.iter().enumerate().take(end).skip(base) {
                if batch.is_empty() {
                    continue;
                }
                // SAFETY: `s` is unique to this worker `w` and within `0..16`.
                let shard = unsafe { &mut *shards_ptr.ptr().add(s) };
                // SAFETY: `s` is unique to this worker `w` and within `0..16`.
                let res = unsafe { &mut *res_ptr.ptr().add(s) };
                for &(key, val) in batch {
                    if (key.0[0] >> 4) as usize != s {
                        *res = Err(Error::InvalidInput(
                            "r3 upsert_sharded_with_pool key routed to wrong shard",
                        ));
                        break;
                    }
                    if let Err(e) = shard.upsert(&key, val, 1, epoch, &mut reveal) {
                        *res = Err(e);
                        break;
                    }
                }
            }
        });
        for r in results {
            r?;
        }
        Ok(())
    }

    pub fn compute_root_with_pool(&mut self, pool: &WorkerPool) -> Result<H256> {
        let mut non_empty = 0usize;
        let mut sole_nib = 0usize;
        for (i, s) in self.shards.iter().enumerate() {
            if !s.is_empty() {
                non_empty += 1;
                sole_nib = i;
            }
        }
        if non_empty == 0 {
            return Ok(EMPTY_ROOT_HASH);
        }
        if non_empty == 1 {
            return self.shards[sole_nib].compute_root_with_leading_nibble(sole_nib as u8);
        }

        let worker_count = pool.num_threads().clamp(1, 16);
        if worker_count > 1 {
            struct SyncPtr<T>(*mut T);
            // SAFETY: Workers access strictly disjoint shard indices.
            unsafe impl<T: Send> Sync for SyncPtr<T> {}
            impl<T> SyncPtr<T> {
                #[inline]
                fn ptr(&self) -> *mut T {
                    self.0
                }
            }

            let mut results: [Result<()>; 16] = core::array::from_fn(|_| Ok(()));
            let shards_ptr = SyncPtr(self.shards.as_mut_ptr());
            let res_ptr = SyncPtr(results.as_mut_ptr());

            pool.execute_n(worker_count, |w, nw| {
                let chunk = 16usize.div_ceil(nw);
                let base = w * chunk;
                let end = (base + chunk).min(16);
                for s in base..end {
                    // SAFETY: `s` is unique to this worker `w` and within `0..16`.
                    let shard = unsafe { &mut *shards_ptr.ptr().add(s) };
                    // SAFETY: `s` is unique to this worker `w` and within `0..16`.
                    let res = unsafe { &mut *res_ptr.ptr().add(s) };
                    *res = shard.compute_root().map(|_| ());
                }
            });
            for r in results {
                r?;
            }
        } else {
            for s in &mut self.shards {
                let _ = s.compute_root()?;
            }
        }

        self.combine_shard_roots()
    }

    pub fn compute_root(&mut self, threads: usize) -> Result<H256> {
        let mut non_empty = 0usize;
        let mut sole_nib = 0usize;
        for (i, s) in self.shards.iter().enumerate() {
            if !s.is_empty() {
                non_empty += 1;
                sole_nib = i;
            }
        }
        if non_empty == 0 {
            return Ok(EMPTY_ROOT_HASH);
        }
        if non_empty == 1 {
            return self.shards[sole_nib].compute_root_with_leading_nibble(sole_nib as u8);
        }

        if threads > 1 {
            let chunk = 16usize.div_ceil(threads.min(16));
            let mut first_err: Option<Error> = None;
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for group in self.shards.chunks_mut(chunk) {
                    handles.push(scope.spawn(move || -> Result<()> {
                        for s in group {
                            let _ = s.compute_root()?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                        Err(_) => {
                            if first_err.is_none() {
                                first_err = Some(Error::Corrupt("r3 worker thread panicked"));
                            }
                        }
                    }
                }
            });
            if let Some(e) = first_err {
                return Err(e);
            }
        } else {
            for s in &mut self.shards {
                let _ = s.compute_root()?;
            }
        }

        self.combine_shard_roots()
    }

    fn combine_shard_roots(&self) -> Result<H256> {
        let mut payload = RlpBuf::<640>::new();
        for s in &self.shards {
            match s.root_ref() {
                NodeRef::Empty => payload.push_raw_byte(0x80),
                NodeRef::Blinded {
                    hash,
                    inline_len,
                    inline_bytes,
                } => {
                    if inline_len > 0 {
                        payload.push_raw_slice(&inline_bytes[..inline_len as usize]);
                    } else {
                        payload.encode_bytes(hash.as_bytes());
                    }
                }
                NodeRef::Live(id) => {
                    let n = s
                        .slab
                        .get(id)
                        .ok_or(Error::Corrupt("shard root missing during top branch"))?;
                    if n.inline_len > 0 {
                        payload.push_raw_slice(&n.inline_bytes[..n.inline_len as usize]);
                    } else {
                        payload.encode_bytes(n.hash.as_bytes());
                    }
                }
            }
        }
        payload.push_raw_byte(0x80);

        let mut out = RlpBuf::<660>::new();
        out.encode_list_header(payload.len());
        out.push_raw_slice(payload.as_slice());
        Ok(keccak256(out.as_slice()))
    }

    pub fn evict_all(&mut self, min_reader_epoch: Epoch) -> u64 {
        let mut freed = 0u64;
        for s in &mut self.shards {
            freed += s.evict_to_watermark(min_reader_epoch);
        }
        freed
    }

    pub fn check_invariants(&self) {
        for s in &self.shards {
            s.check_invariants();
        }
    }
}

pub fn is_slab_full(e: &Error) -> bool {
    matches!(e, Error::Refusal(Refusal::Full { .. }))
}
