use tempodb_primitives::{
    EMPTY_ROOT_HASH, Epoch, Error, H256, Refusal, Result, RlpBuf, StaticSlab, StaticVec,
    WorkerPool, keccak256, keccak256_x8,
};

use crate::hp::{NibblePath, common_prefix_len, encode_hp};

pub const MAX_LEAF_VAL_LEN: usize = 144;
const INLINE_VAL_CAP: usize = 34;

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

/// Compact 4-byte node reference so `[NodeRef; 16]` fits in one single 64-byte cache line!
///
/// Encoding:
/// - `0` = Empty
/// - `1..=0x7FFF_FFFF` = Live slab node ID `raw - 1`
/// - `0x8000_0000..=0xFFFF_FFFF` = Blinded stub ID `raw & 0x7FFF_FFFF` in `blinded_slab`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NodeRef(u32);

const BLINDED_TAG: u32 = 0x8000_0000;

impl NodeRef {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn live(id: u32) -> Self {
        debug_assert!(id < (BLINDED_TAG - 1));
        Self(id + 1)
    }

    #[inline]
    pub const fn blinded(id: u32) -> Self {
        debug_assert!(id < BLINDED_TAG);
        Self(id | BLINDED_TAG)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn as_live(self) -> Option<u32> {
        if self.0 != 0 && (self.0 & BLINDED_TAG) == 0 {
            Some(self.0 - 1)
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_blinded(self) -> Option<u32> {
        if (self.0 & BLINDED_TAG) != 0 {
            Some(self.0 & !BLINDED_TAG)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlindedStub {
    /// When `inline_len == 0`, holds the 32-byte Keccak-256 hash.
    /// When `inline_len > 0`, holds the raw inline RLP bytes in `data[..inline_len]`.
    data: [u8; 32],
    inline_len: u8,
}

impl BlindedStub {
    #[inline]
    fn hash(&self) -> H256 {
        if self.inline_len > 0 {
            keccak256(&self.data[..self.inline_len as usize])
        } else {
            H256(self.data)
        }
    }
}

/// Compact 36-byte stored leaf value: stores <= 34 bytes inline (100% of Ethereum storage
/// slots!), and spills larger values (e.g. Account RLP tuples) into `R3Shard::val_slab`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredVal {
    Empty,
    Inline { bytes: [u8; INLINE_VAL_CAP], len: u8 },
    Spilled(u32),
}

impl StoredVal {
    #[inline]
    const fn is_empty(self) -> bool {
        matches!(self, Self::Empty)
    }
}

#[inline]
fn pack_nibbles(nibbles: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, &n) in nibbles.iter().enumerate() {
        if (i & 1) == 0 {
            out[i >> 1] = (n & 0x0f) << 4;
        } else {
            out[i >> 1] |= n & 0x0f;
        }
    }
    out
}

#[inline]
fn unpack_nibbles(packed: &[u8; 32], len: usize, out: &mut [u8; 64]) {
    for (i, dst) in out.iter_mut().enumerate().take(len) {
        let b = packed[i >> 1];
        *dst = if (i & 1) == 0 { b >> 4 } else { b & 0x0f };
    }
}

#[derive(Debug, Clone, Copy)]
pub enum NodeKind {
    Leaf {
        tail: [u8; 32],
        tail_len: u8,
        val: StoredVal,
    },
    Extension {
        prefix: [u8; 32],
        prefix_len: u8,
        child: NodeRef,
    },
    Branch {
        /// Index into `R3Shard::branch_slab` holding the 64-byte `[NodeRef; 16]` child table.
        children_idx: u32,
        val: StoredVal,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct TrieNode {
    pub kind: NodeKind,
    pub dirty: bool,
    pub clock_ref: bool,
    pub inline_len: u8,
    pub last_epoch: Epoch,
    /// When `inline_len == 0`, holds the 32-byte Keccak-256 hash.
    /// When `inline_len > 0`, holds the inline RLP bytes in `hash_or_inline[..inline_len]`.
    pub hash_or_inline: [u8; 32],
}

impl TrieNode {
    fn new_leaf(tail: &[u8], val: StoredVal, epoch: Epoch) -> Self {
        Self {
            kind: NodeKind::Leaf {
                tail: pack_nibbles(tail),
                tail_len: tail.len() as u8,
                val,
            },
            dirty: true,
            clock_ref: true,
            inline_len: 0,
            last_epoch: epoch,
            hash_or_inline: [0u8; 32],
        }
    }

    fn new_extension(prefix: &[u8], child: NodeRef, epoch: Epoch) -> Self {
        Self {
            kind: NodeKind::Extension {
                prefix: pack_nibbles(prefix),
                prefix_len: prefix.len() as u8,
                child,
            },
            dirty: true,
            clock_ref: true,
            inline_len: 0,
            last_epoch: epoch,
            hash_or_inline: [0u8; 32],
        }
    }

    fn new_branch(children_idx: u32, val: StoredVal, epoch: Epoch) -> Self {
        Self {
            kind: NodeKind::Branch { children_idx, val },
            dirty: true,
            clock_ref: true,
            inline_len: 0,
            last_epoch: epoch,
            hash_or_inline: [0u8; 32],
        }
    }

    #[inline]
    fn as_blinded_stub(&self) -> BlindedStub {
        BlindedStub {
            data: self.hash_or_inline,
            inline_len: self.inline_len,
        }
    }

    #[inline]
    fn node_hash(&self) -> H256 {
        if self.inline_len > 0 {
            keccak256(&self.hash_or_inline[..self.inline_len as usize])
        } else {
            H256(self.hash_or_inline)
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
    branch_slab: StaticSlab<[NodeRef; 16]>,
    val_slab: StaticSlab<LeafVal>,
    blinded_slab: StaticSlab<BlindedStub>,
    auto_grow: bool,
    root: NodeRef,
    high_watermark: u32,
    low_watermark: u32,
    clock_hand: u32,
    /// Height-grouped dirty node IDs for strict O(N) bottom-up `keccak256_x8` hashing.
    height_levels: Vec<Vec<u32>>,
    reveal_scratch: StaticVec<(H256, LeafVal)>,
    pub stats: R3Stats,
    pub canaries: R3Canaries,
}

impl R3Shard {
    pub fn new(nibble: u8, node_capacity: usize) -> Self {
        Self::new_with_mode(nibble, node_capacity, false)
    }

    pub fn new_auto_grow(nibble: u8, initial_node_capacity: usize) -> Self {
        Self::new_with_mode(nibble, initial_node_capacity.max(16), true)
    }

    fn new_with_mode(nibble: u8, node_capacity: usize, auto_grow: bool) -> Self {
        assert!(node_capacity >= 16);
        let high = ((node_capacity * 3) / 4).max(8) as u32;
        let low = (node_capacity / 2).max(4) as u32;
        let branch_cap = if auto_grow {
            (node_capacity / 3).max(16)
        } else {
            (node_capacity / 2).max(16)
        };
        let val_cap = if auto_grow { 16 } else { node_capacity };
        let blinded_cap = if auto_grow { 16 } else { node_capacity };
        let reveal_init = if auto_grow {
            256
        } else {
            node_capacity.clamp(256, 4096)
        };
        Self {
            nibble,
            state: R3State::Clean,
            slab: StaticSlab::with_capacity(node_capacity, "r3_trie_slab"),
            branch_slab: StaticSlab::with_capacity(branch_cap, "r3_branch_slab"),
            val_slab: StaticSlab::with_capacity(val_cap, "r3_val_slab"),
            blinded_slab: StaticSlab::with_capacity(blinded_cap, "r3_blinded_slab"),
            auto_grow,
            root: NodeRef::EMPTY,
            high_watermark: high,
            low_watermark: low,
            clock_hand: 0,
            height_levels: Vec::new(),
            reveal_scratch: StaticVec::with_capacity(reveal_init, "r3_reveal_scratch"),
            stats: R3Stats::default(),
            canaries: R3Canaries::default(),
        }
    }

    #[inline]
    pub fn set_auto_grow(&mut self, enable: bool) {
        self.auto_grow = enable;
    }

    #[inline]
    pub fn auto_grow(&self) -> bool {
        self.auto_grow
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
    pub fn live_branches(&self) -> u32 {
        self.branch_slab.live_count()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slab.capacity()
    }

    /// Exact live RAM bytes held by active trie nodes, branch tables, spilled values, and blinded stubs.
    #[inline]
    pub fn live_ram_bytes(&self) -> usize {
        (self.slab.live_count() as usize) * core::mem::size_of::<TrieNode>()
            + (self.branch_slab.live_count() as usize) * core::mem::size_of::<[NodeRef; 16]>()
            + (self.val_slab.live_count() as usize) * core::mem::size_of::<LeafVal>()
            + (self.blinded_slab.live_count() as usize) * core::mem::size_of::<BlindedStub>()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.root.is_empty()
    }

    #[inline]
    pub fn root_ref(&self) -> NodeRef {
        self.root
    }

    pub fn clear(&mut self) {
        self.slab.clear();
        self.branch_slab.clear();
        self.val_slab.clear();
        self.blinded_slab.clear();
        self.root = NodeRef::EMPTY;
        self.state = R3State::Clean;
        self.clock_hand = 0;
    }

    #[inline]
    fn alloc_node(&mut self, node: TrieNode) -> Result<u32> {
        if self.auto_grow && self.slab.is_full() {
            let old = self.slab.capacity();
            let grown = old + (old / 2).max(256);
            self.slab.grow(grown);
        }
        Ok(self.slab.alloc(node)?)
    }

    #[inline]
    fn alloc_branch_children(&mut self, children: [NodeRef; 16]) -> Result<u32> {
        if self.auto_grow && self.branch_slab.is_full() {
            let old = self.branch_slab.capacity();
            let grown = old + (old / 2).max(128);
            self.branch_slab.grow(grown);
        }
        Ok(self.branch_slab.alloc(children)?)
    }

    #[inline]
    fn store_val(&mut self, lv: LeafVal) -> Result<StoredVal> {
        if lv.is_empty() {
            return Ok(StoredVal::Empty);
        }
        let s = lv.as_slice();
        if s.len() <= INLINE_VAL_CAP {
            let mut bytes = [0u8; INLINE_VAL_CAP];
            bytes[..s.len()].copy_from_slice(s);
            return Ok(StoredVal::Inline {
                bytes,
                len: s.len() as u8,
            });
        }
        if self.auto_grow && self.val_slab.is_full() {
            let old = self.val_slab.capacity();
            let grown = old + (old / 2).max(128);
            self.val_slab.grow(grown);
        }
        let vid = self.val_slab.alloc(lv)?;
        Ok(StoredVal::Spilled(vid))
    }

    #[inline]
    fn free_stored_val(&mut self, sv: StoredVal) {
        if let StoredVal::Spilled(vid) = sv {
            let _ = self.val_slab.free(vid);
        }
    }

    #[inline]
    fn read_stored_val<'a>(&'a self, sv: &'a StoredVal) -> Result<&'a [u8]> {
        match sv {
            StoredVal::Empty => Ok(&[]),
            StoredVal::Inline { bytes, len } => Ok(&bytes[..*len as usize]),
            StoredVal::Spilled(vid) => Ok(self
                .val_slab
                .get(*vid)
                .ok_or(Error::Corrupt("missing spilled leaf value"))?
                .as_slice()),
        }
    }

    #[inline]
    fn alloc_blinded_stub(&mut self, stub: BlindedStub) -> Result<NodeRef> {
        if self.blinded_slab.is_full() {
            let old = self.blinded_slab.capacity();
            let grown = old + (old / 2).max(128);
            self.blinded_slab.grow(grown);
        }
        let bid = self.blinded_slab.alloc(stub)?;
        Ok(NodeRef::blinded(bid))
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
        let Some(bid) = blinded.as_blinded() else {
            return Ok(blinded);
        };
        let stub = *self
            .blinded_slab
            .get(bid)
            .ok_or(Error::Corrupt("missing blinded stub in slab"))?;

        self.state = R3State::RevealingStubs;
        loop {
            self.reveal_scratch.clear();
            match reveal.reveal_leaves(prefix, &mut self.reveal_scratch) {
                Ok(()) => break,
                Err(e) if is_slab_full(&e) => {
                    let next_cap = (self.reveal_scratch.capacity() * 2).max(512);
                    self.reveal_scratch =
                        StaticVec::with_capacity(next_cap, "r3_reveal_scratch");
                }
                Err(e) => return Err(e),
            }
        }
        self.stats.stubs_revealed += 1;

        let depth = prefix.len();
        let mut sub_root = NodeRef::EMPTY;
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

        if let Some(id) = sub_root.as_live() {
            self.hash_subtree_node(id)?;
            if !self.canaries.skip_reveal_hash_check {
                let node = self
                    .slab
                    .get(id)
                    .ok_or(Error::Corrupt("revealed root missing from slab"))?;
                let matches = if stub.inline_len > 0 {
                    node.inline_len == stub.inline_len
                        && node.hash_or_inline[..stub.inline_len as usize]
                            == stub.data[..stub.inline_len as usize]
                } else {
                    node.node_hash().0 == stub.data
                };
                if !matches {
                    return Err(Error::RootMismatch {
                        expected: stub.hash().0,
                        actual: node.node_hash().0,
                    });
                }
            }
        } else if !self.canaries.skip_reveal_hash_check {
            return Err(Error::Corrupt(
                "revealed empty subtrie for non-empty blinded stub",
            ));
        }

        let _ = self.blinded_slab.free(bid);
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
        let cur = if node_ref.is_empty() {
            let sv = self.store_val(val)?;
            let id = self.alloc_node(TrieNode::new_leaf(key, sv, epoch))?;
            return Ok(NodeRef::live(id));
        } else if node_ref.as_blinded().is_some() {
            self.materialize_blinded(node_ref, &prefix_buf[..prefix_len], epoch, reveal)?
        } else {
            node_ref
        };

        let Some(id) = cur.as_live() else {
            let sv = self.store_val(val)?;
            let new_id = self.alloc_node(TrieNode::new_leaf(key, sv, epoch))?;
            return Ok(NodeRef::live(new_id));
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
                let mut old_buf = [0u8; 64];
                let tlen = tail_len as usize;
                unpack_nibbles(&tail, tlen, &mut old_buf);
                let old_tail = &old_buf[..tlen];
                let cpl = common_prefix_len(old_tail, key);
                if cpl == old_tail.len() && cpl == key.len() {
                    let new_sv = self.store_val(val)?;
                    self.free_stored_val(old_val);
                    if let Some(n) = self.slab.get_mut(id) {
                        n.kind = NodeKind::Leaf {
                            tail,
                            tail_len,
                            val: new_sv,
                        };
                        n.dirty = true;
                        n.clock_ref = true;
                        n.last_epoch = epoch;
                    }
                    return Ok(NodeRef::live(id));
                }

                let mut children = [NodeRef::EMPTY; 16];
                let mut branch_val = StoredVal::Empty;

                if cpl == old_tail.len() {
                    branch_val = old_val;
                } else {
                    let old_nib = old_tail[cpl] as usize;
                    let old_rem = &old_tail[cpl + 1..];
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_leaf(old_rem, old_val, epoch);
                    }
                    children[old_nib] = NodeRef::live(id);
                }

                let new_sv = self.store_val(val)?;
                if cpl == key.len() {
                    branch_val = new_sv;
                } else {
                    let new_nib = key[cpl] as usize;
                    let new_rem = &key[cpl + 1..];
                    let new_leaf_id =
                        self.alloc_node(TrieNode::new_leaf(new_rem, new_sv, epoch))?;
                    children[new_nib] = NodeRef::live(new_leaf_id);
                }

                let b_idx = self.alloc_branch_children(children)?;

                if cpl == old_tail.len() {
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_branch(b_idx, branch_val, epoch);
                    }
                    let branch_ref = NodeRef::live(id);
                    if cpl > 0 {
                        let ext_id = self.alloc_node(TrieNode::new_extension(
                            &key[..cpl],
                            branch_ref,
                            epoch,
                        ))?;
                        return Ok(NodeRef::live(ext_id));
                    }
                    return Ok(branch_ref);
                }

                let branch_id = self.alloc_node(TrieNode::new_branch(b_idx, branch_val, epoch))?;
                let branch_ref = NodeRef::live(branch_id);
                if cpl > 0 {
                    let ext_id =
                        self.alloc_node(TrieNode::new_extension(&key[..cpl], branch_ref, epoch))?;
                    Ok(NodeRef::live(ext_id))
                } else {
                    Ok(branch_ref)
                }
            }

            NodeKind::Extension {
                prefix,
                prefix_len: plen,
                child,
            } => {
                let mut ext_buf = [0u8; 64];
                let elen = plen as usize;
                unpack_nibbles(&prefix, elen, &mut ext_buf);
                let ext = &ext_buf[..elen];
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
                    return Ok(NodeRef::live(id));
                }

                let mut children = [NodeRef::EMPTY; 16];
                let mut branch_val = StoredVal::Empty;

                let old_nib = ext[cpl] as usize;
                let old_rem = &ext[cpl + 1..];
                if old_rem.is_empty() {
                    children[old_nib] = child;
                } else {
                    let rem_ext_id =
                        self.alloc_node(TrieNode::new_extension(old_rem, child, epoch))?;
                    children[old_nib] = NodeRef::live(rem_ext_id);
                }

                let new_sv = self.store_val(val)?;
                if cpl == key.len() {
                    branch_val = new_sv;
                } else {
                    let new_nib = key[cpl] as usize;
                    let new_leaf_id =
                        self.alloc_node(TrieNode::new_leaf(&key[cpl + 1..], new_sv, epoch))?;
                    children[new_nib] = NodeRef::live(new_leaf_id);
                }

                let b_idx = self.alloc_branch_children(children)?;

                if cpl == 0 {
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_branch(b_idx, branch_val, epoch);
                    }
                    Ok(NodeRef::live(id))
                } else {
                    let branch_id =
                        self.alloc_node(TrieNode::new_branch(b_idx, branch_val, epoch))?;
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_extension(&ext[..cpl], NodeRef::live(branch_id), epoch);
                    }
                    Ok(NodeRef::live(id))
                }
            }

            NodeKind::Branch {
                children_idx,
                val: old_bval,
            } => {
                if key.is_empty() {
                    let new_sv = self.store_val(val)?;
                    self.free_stored_val(old_bval);
                    if let Some(n) = self.slab.get_mut(id) {
                        n.kind = NodeKind::Branch {
                            children_idx,
                            val: new_sv,
                        };
                        n.dirty = true;
                        n.clock_ref = true;
                        n.last_epoch = epoch;
                    }
                    return Ok(NodeRef::live(id));
                }
                let nib = key[0] as usize;
                prefix_buf[prefix_len] = key[0];
                let old_child = self
                    .branch_slab
                    .get(children_idx)
                    .ok_or(Error::Corrupt("missing branch children on insert"))?[nib];
                let new_child = self.insert_at(
                    old_child,
                    &key[1..],
                    val,
                    prefix_buf,
                    prefix_len + 1,
                    epoch,
                    reveal,
                )?;
                if let Some(arr) = self.branch_slab.get_mut(children_idx) {
                    arr[nib] = new_child;
                }
                if let Some(n) = self.slab.get_mut(id) {
                    n.dirty = true;
                    n.clock_ref = true;
                    n.last_epoch = epoch;
                }
                Ok(NodeRef::live(id))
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
        let cur = if node_ref.is_empty() {
            return Ok(NodeRef::EMPTY);
        } else if node_ref.as_blinded().is_some() {
            self.materialize_blinded(node_ref, &prefix_buf[..prefix_len], epoch, reveal)?
        } else {
            node_ref
        };
        let Some(id) = cur.as_live() else {
            return Ok(NodeRef::EMPTY);
        };
        let existing = *self
            .slab
            .get(id)
            .ok_or(Error::Corrupt("dangling trie node ref on delete"))?;

        match existing.kind {
            NodeKind::Leaf {
                tail,
                tail_len,
                val,
            } => {
                let mut tbuf = [0u8; 64];
                let tlen = tail_len as usize;
                unpack_nibbles(&tail, tlen, &mut tbuf);
                if &tbuf[..tlen] == key {
                    self.free_stored_val(val);
                    let _ = self.slab.free(id);
                    Ok(NodeRef::EMPTY)
                } else {
                    Ok(NodeRef::live(id))
                }
            }
            NodeKind::Extension {
                prefix,
                prefix_len: plen,
                child,
            } => {
                let mut ext_buf = [0u8; 64];
                let elen = plen as usize;
                unpack_nibbles(&prefix, elen, &mut ext_buf);
                let ext = &ext_buf[..elen];
                if key.len() < ext.len() || &key[..ext.len()] != ext {
                    return Ok(NodeRef::live(id));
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
                if new_child.is_empty() {
                    let _ = self.slab.free(id);
                    return Ok(NodeRef::EMPTY);
                }
                if let Some(cid) = new_child.as_live() {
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
                            let mut cbuf = [0u8; 64];
                            let clen = tail_len as usize;
                            unpack_nibbles(&tail, clen, &mut cbuf);
                            combined[ext.len()..ext.len() + clen].copy_from_slice(&cbuf[..clen]);
                            let _ = self.slab.free(cid);
                            if let Some(n) = self.slab.get_mut(id) {
                                *n = TrieNode::new_leaf(&combined[..ext.len() + clen], val, epoch);
                            }
                            Ok(NodeRef::live(id))
                        }
                        NodeKind::Extension {
                            prefix: cp,
                            prefix_len: cplen,
                            child: grand,
                        } => {
                            let mut combined = [0u8; 64];
                            combined[..ext.len()].copy_from_slice(ext);
                            let mut cbuf = [0u8; 64];
                            let clen = cplen as usize;
                            unpack_nibbles(&cp, clen, &mut cbuf);
                            combined[ext.len()..ext.len() + clen].copy_from_slice(&cbuf[..clen]);
                            let _ = self.slab.free(cid);
                            if let Some(n) = self.slab.get_mut(id) {
                                *n = TrieNode::new_extension(
                                    &combined[..ext.len() + clen],
                                    grand,
                                    epoch,
                                );
                            }
                            Ok(NodeRef::live(id))
                        }
                        NodeKind::Branch { .. } => {
                            if let Some(n) = self.slab.get_mut(id) {
                                n.kind = NodeKind::Extension {
                                    prefix,
                                    prefix_len: plen,
                                    child: NodeRef::live(cid),
                                };
                                n.dirty = true;
                                n.clock_ref = true;
                                n.last_epoch = epoch;
                            }
                            Ok(NodeRef::live(id))
                        }
                    }
                } else {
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
                    Ok(NodeRef::live(id))
                }
            }
            NodeKind::Branch {
                children_idx,
                mut val,
            } => {
                if key.is_empty() {
                    self.free_stored_val(val);
                    val = StoredVal::Empty;
                } else {
                    let nib = key[0] as usize;
                    prefix_buf[prefix_len] = key[0];
                    let old_child = self
                        .branch_slab
                        .get(children_idx)
                        .ok_or(Error::Corrupt("missing branch children on delete"))?[nib];
                    let updated_child = self.delete_at(
                        old_child,
                        &key[1..],
                        prefix_buf,
                        prefix_len + 1,
                        epoch,
                        reveal,
                    )?;
                    if let Some(arr) = self.branch_slab.get_mut(children_idx) {
                        arr[nib] = updated_child;
                    }
                }

                let mut live_children = 0usize;
                let mut only_nib = 0usize;
                let mut only_child = NodeRef::EMPTY;
                {
                    let arr = self
                        .branch_slab
                        .get(children_idx)
                        .ok_or(Error::Corrupt("missing branch children after delete"))?;
                    for (i, &c) in arr.iter().enumerate() {
                        if !c.is_empty() {
                            live_children += 1;
                            only_nib = i;
                            only_child = c;
                        }
                    }
                }

                if live_children == 0 && val.is_empty() {
                    let _ = self.branch_slab.free(children_idx);
                    let _ = self.slab.free(id);
                    return Ok(NodeRef::EMPTY);
                }
                if live_children == 0 && !val.is_empty() {
                    let _ = self.branch_slab.free(children_idx);
                    if let Some(n) = self.slab.get_mut(id) {
                        *n = TrieNode::new_leaf(&[], val, epoch);
                    }
                    return Ok(NodeRef::live(id));
                }
                if live_children == 1 && val.is_empty() {
                    prefix_buf[prefix_len] = only_nib as u8;
                    let sole = if only_child.as_blinded().is_some() {
                        self.materialize_blinded(
                            only_child,
                            &prefix_buf[..prefix_len + 1],
                            epoch,
                            reveal,
                        )?
                    } else {
                        only_child
                    };
                    if let Some(cid) = sole.as_live() {
                        let _ = self.branch_slab.free(children_idx);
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
                                let mut cbuf = [0u8; 64];
                                let clen = tail_len as usize;
                                unpack_nibbles(&tail, clen, &mut cbuf);
                                combined[1..1 + clen].copy_from_slice(&cbuf[..clen]);
                                let _ = self.slab.free(cid);
                                if let Some(n) = self.slab.get_mut(id) {
                                    *n = TrieNode::new_leaf(&combined[..1 + clen], lv, epoch);
                                }
                                return Ok(NodeRef::live(id));
                            }
                            NodeKind::Extension {
                                prefix: cp,
                                prefix_len: cplen,
                                child: grand,
                            } => {
                                let mut combined = [0u8; 64];
                                combined[0] = only_nib as u8;
                                let mut cbuf = [0u8; 64];
                                let clen = cplen as usize;
                                unpack_nibbles(&cp, clen, &mut cbuf);
                                combined[1..1 + clen].copy_from_slice(&cbuf[..clen]);
                                let _ = self.slab.free(cid);
                                if let Some(n) = self.slab.get_mut(id) {
                                    *n = TrieNode::new_extension(
                                        &combined[..1 + clen],
                                        grand,
                                        epoch,
                                    );
                                }
                                return Ok(NodeRef::live(id));
                            }
                            NodeKind::Branch { .. } => {
                                if let Some(n) = self.slab.get_mut(id) {
                                    *n = TrieNode::new_extension(
                                        &[only_nib as u8],
                                        NodeRef::live(cid),
                                        epoch,
                                    );
                                }
                                return Ok(NodeRef::live(id));
                            }
                        }
                    } else if let Some(arr) = self.branch_slab.get_mut(children_idx) {
                        arr[only_nib] = sole;
                    }
                }

                if let Some(n) = self.slab.get_mut(id) {
                    n.kind = NodeKind::Branch { children_idx, val };
                    n.dirty = true;
                    n.clock_ref = true;
                    n.last_epoch = epoch;
                }
                Ok(NodeRef::live(id))
            }
        }
    }

    fn encode_node_rlp(&self, id: u32, out: &mut RlpBuf<660>) -> Result<()> {
        out.clear();
        let node = self
            .slab
            .get(id)
            .ok_or(Error::Corrupt("encode_node_rlp missing node"))?;

        match &node.kind {
            NodeKind::Leaf {
                tail,
                tail_len,
                val,
            } => {
                let mut tbuf = [0u8; 64];
                let tlen = *tail_len as usize;
                unpack_nibbles(tail, tlen, &mut tbuf);
                let mut hp_buf = [0u8; 33];
                let hp = encode_hp(
                    &tbuf[..tlen],
                    true,
                    self.canaries.wrong_hp_prefix,
                    &mut hp_buf,
                );
                let val_slice = self.read_stored_val(val)?;
                let mut payload = RlpBuf::<256>::new();
                payload.encode_bytes(hp);
                payload.encode_bytes(val_slice);
                out.encode_list_header(payload.len());
                out.push_raw_slice(payload.as_slice());
            }
            NodeKind::Extension {
                prefix,
                prefix_len,
                child,
            } => {
                let mut pbuf = [0u8; 64];
                let plen = *prefix_len as usize;
                unpack_nibbles(prefix, plen, &mut pbuf);
                let mut hp_buf = [0u8; 33];
                let hp = encode_hp(
                    &pbuf[..plen],
                    false,
                    self.canaries.wrong_hp_prefix,
                    &mut hp_buf,
                );
                let mut payload = RlpBuf::<640>::new();
                payload.encode_bytes(hp);
                self.push_child_ref(*child, &mut payload)?;
                out.encode_list_header(payload.len());
                out.push_raw_slice(payload.as_slice());
            }
            NodeKind::Branch { children_idx, val } => {
                let children = self
                    .branch_slab
                    .get(*children_idx)
                    .ok_or(Error::Corrupt("encode_node_rlp missing branch children"))?;
                let mut payload = RlpBuf::<640>::new();
                for &c in children {
                    self.push_child_ref(c, &mut payload)?;
                }
                if val.is_empty() {
                    payload.push_raw_byte(0x80);
                } else {
                    payload.encode_bytes(self.read_stored_val(val)?);
                }
                out.encode_list_header(payload.len());
                out.push_raw_slice(payload.as_slice());
            }
        }
        Ok(())
    }

    fn push_child_ref(&self, child: NodeRef, out: &mut RlpBuf<640>) -> Result<()> {
        if child.is_empty() {
            out.push_raw_byte(0x80);
        } else if let Some(bid) = child.as_blinded() {
            let stub = self
                .blinded_slab
                .get(bid)
                .ok_or(Error::Corrupt("blinded child missing during encode"))?;
            if stub.inline_len > 0 {
                out.push_raw_slice(&stub.data[..stub.inline_len as usize]);
            } else {
                out.encode_bytes(&stub.data);
            }
        } else if let Some(cid) = child.as_live() {
            let cn = self
                .slab
                .get(cid)
                .ok_or(Error::Corrupt("child missing during encode"))?;
            assert!(!cn.dirty, "child must be hashed before parent");
            if cn.inline_len > 0 {
                out.push_raw_slice(&cn.hash_or_inline[..cn.inline_len as usize]);
            } else {
                out.encode_bytes(&cn.hash_or_inline);
            }
        }
        Ok(())
    }

    /// Strict O(N) post-order DFS grouping dirty nodes by dirty-subtree height so every
    /// level `h` has zero intra-level dependencies and can be hashed directly in 8-wide
    /// AVX-512F `keccak256_x8` chunks without any O(N^2) readiness rescans.
    fn collect_dirty_by_height(&mut self, node_ref: NodeRef) -> Result<Option<usize>> {
        let Some(id) = node_ref.as_live() else {
            return Ok(None);
        };
        let (dirty, kind) = {
            let node = self
                .slab
                .get(id)
                .ok_or(Error::Corrupt("missing node in collect_dirty"))?;
            (node.dirty, node.kind)
        };
        if !dirty {
            return Ok(None);
        }
        let height = match kind {
            NodeKind::Leaf { .. } => 0,
            NodeKind::Extension { child, .. } => match self.collect_dirty_by_height(child)? {
                Some(ch) => ch + 1,
                None => 0,
            },
            NodeKind::Branch { children_idx, .. } => {
                let children = *self
                    .branch_slab
                    .get(children_idx)
                    .ok_or(Error::Corrupt("missing branch children in collect_dirty"))?;
                let mut max_ch: Option<usize> = None;
                for c in children {
                    if let Some(ch) = self.collect_dirty_by_height(c)? {
                        max_ch = Some(match max_ch {
                            Some(cur) => cur.max(ch),
                            None => ch,
                        });
                    }
                }
                match max_ch {
                    Some(h) => h + 1,
                    None => 0,
                }
            }
        };
        if self.height_levels.len() <= height {
            self.height_levels.resize_with(height + 1, Vec::new);
        }
        self.height_levels[height].push(id);
        Ok(Some(height))
    }

    pub fn hash_subtree_node(&mut self, root_id: u32) -> Result<()> {
        self.state = R3State::HashingBatch;
        for lvl in &mut self.height_levels {
            lvl.clear();
        }
        let Some(max_h) = self.collect_dirty_by_height(NodeRef::live(root_id))? else {
            self.state = R3State::RootReady;
            return Ok(());
        };

        let inline_thresh = if self.canaries.inline_threshold_bug {
            33usize
        } else {
            32usize
        };

        let mut rlp_bufs: [RlpBuf<660>; 8] = core::array::from_fn(|_| RlpBuf::new());
        let mut batch_ids = [0u32; 8];

        for h in 0..=max_h {
            let level_len = self.height_levels[h].len();
            let mut pos = 0usize;
            while pos < level_len {
                let batch_len = (level_len - pos).min(8);
                batch_ids[..batch_len]
                    .copy_from_slice(&self.height_levels[h][pos..pos + batch_len]);
                pos += batch_len;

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
                            if rlp.len() < inline_thresh {
                                n.inline_len = rlp.len() as u8;
                                n.hash_or_inline[..rlp.len()].copy_from_slice(rlp);
                            } else {
                                n.inline_len = 0;
                                n.hash_or_inline = hashes[i].0;
                            }
                            n.dirty = false;
                        }
                    }
                } else {
                    for i in 0..batch_len {
                        let rlp = rlp_bufs[i].as_slice();
                        if let Some(n) = self.slab.get_mut(batch_ids[i]) {
                            if rlp.len() < inline_thresh {
                                n.inline_len = rlp.len() as u8;
                                n.hash_or_inline[..rlp.len()].copy_from_slice(rlp);
                            } else {
                                let h_val = keccak256(rlp);
                                self.stats.hashes_computed += 1;
                                n.inline_len = 0;
                                n.hash_or_inline = h_val.0;
                            }
                            n.dirty = false;
                        }
                    }
                }
            }
        }
        self.state = R3State::RootReady;
        Ok(())
    }

    pub fn compute_root(&mut self) -> Result<H256> {
        if self.root.is_empty() {
            self.state = R3State::RootReady;
            Ok(EMPTY_ROOT_HASH)
        } else if let Some(bid) = self.root.as_blinded() {
            self.state = R3State::RootReady;
            let stub = self
                .blinded_slab
                .get(bid)
                .ok_or(Error::Corrupt("missing blinded root"))?;
            Ok(stub.hash())
        } else if let Some(id) = self.root.as_live() {
            self.hash_subtree_node(id)?;
            let n = self
                .slab
                .get(id)
                .ok_or(Error::Corrupt("missing root after hash"))?;
            Ok(n.node_hash())
        } else {
            Ok(EMPTY_ROOT_HASH)
        }
    }

    pub fn compute_root_with_leading_nibble(&mut self, nib: u8) -> Result<H256> {
        let _ = self.compute_root()?;
        let r = self.root;
        if r.is_empty() {
            return Ok(EMPTY_ROOT_HASH);
        }
        if let Some(id) = r.as_live() {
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
                    let mut tbuf = [0u8; 64];
                    let tlen = tail_len as usize;
                    unpack_nibbles(&tail, tlen, &mut tbuf);
                    combined[1..1 + tlen].copy_from_slice(&tbuf[..tlen]);
                    let mut hp_buf = [0u8; 33];
                    let hp = encode_hp(
                        &combined[..1 + tlen],
                        true,
                        self.canaries.wrong_hp_prefix,
                        &mut hp_buf,
                    );
                    let val_slice = self.read_stored_val(&val)?;
                    let mut payload = RlpBuf::<256>::new();
                    payload.encode_bytes(hp);
                    payload.encode_bytes(val_slice);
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
                    let mut pbuf = [0u8; 64];
                    let plen = prefix_len as usize;
                    unpack_nibbles(&prefix, plen, &mut pbuf);
                    combined[1..1 + plen].copy_from_slice(&pbuf[..plen]);
                    let mut hp_buf = [0u8; 33];
                    let hp = encode_hp(
                        &combined[..1 + plen],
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
                    let hp = encode_hp(&[nib], false, self.canaries.wrong_hp_prefix, &mut hp_buf);
                    let mut payload = RlpBuf::<640>::new();
                    payload.encode_bytes(hp);
                    self.push_child_ref(NodeRef::live(id), &mut payload)?;
                    out.encode_list_header(payload.len());
                    out.push_raw_slice(payload.as_slice());
                }
            }
            return Ok(keccak256(out.as_slice()));
        }
        if let Some(bid) = r.as_blinded() {
            let stub = self
                .blinded_slab
                .get(bid)
                .ok_or(Error::Corrupt("missing blinded single-shard root"))?;
            let mut hp_buf = [0u8; 33];
            let hp = encode_hp(&[nib], false, self.canaries.wrong_hp_prefix, &mut hp_buf);
            let mut payload = RlpBuf::<640>::new();
            payload.encode_bytes(hp);
            if stub.inline_len > 0 {
                payload.push_raw_slice(&stub.data[..stub.inline_len as usize]);
            } else {
                payload.encode_bytes(&stub.data);
            }
            let mut out = RlpBuf::<660>::new();
            out.encode_list_header(payload.len());
            out.push_raw_slice(payload.as_slice());
            return Ok(keccak256(out.as_slice()));
        }
        Ok(EMPTY_ROOT_HASH)
    }

    fn free_subtree(&mut self, r: NodeRef) -> u64 {
        if let Some(bid) = r.as_blinded() {
            let _ = self.blinded_slab.free(bid);
            return 0;
        }
        let Some(id) = r.as_live() else {
            return 0;
        };
        let Some(n) = self.slab.free(id) else {
            return 0;
        };
        let mut freed = 1u64;
        match n.kind {
            NodeKind::Leaf { val, .. } => {
                self.free_stored_val(val);
            }
            NodeKind::Extension { child, .. } => {
                freed += self.free_subtree(child);
            }
            NodeKind::Branch { children_idx, val } => {
                self.free_stored_val(val);
                if let Some(children) = self.branch_slab.free(children_idx) {
                    for c in children {
                        freed += self.free_subtree(c);
                    }
                }
            }
        }
        freed
    }

    fn can_evict_subtree(&self, r: NodeRef, min_reader_epoch: Epoch) -> bool {
        let Some(id) = r.as_live() else {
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
            NodeKind::Extension { child, .. } => {
                if child.as_live().is_some() {
                    self.can_evict_subtree(child, min_reader_epoch)
                } else {
                    true
                }
            }
            NodeKind::Branch { children_idx, .. } => {
                let Some(children) = self.branch_slab.get(children_idx) else {
                    return false;
                };
                children.iter().all(|&c| {
                    if c.as_live().is_some() {
                        self.can_evict_subtree(c, min_reader_epoch)
                    } else {
                        true
                    }
                })
            }
        }
    }

    pub fn evict_to_watermark(&mut self, min_reader_epoch: Epoch) -> u64 {
        if self.slab.live_count() <= self.high_watermark {
            self.state = R3State::Clean;
            return 0;
        }
        self.state = R3State::EvictingClock;
        let cap = self.slab.capacity() as u32;
        if cap == 0 {
            self.state = R3State::Clean;
            return 0;
        }
        if self.clock_hand >= cap {
            self.clock_hand = 0;
        }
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
                NodeKind::Branch { children_idx, .. } => {
                    let Some(mut children) = self.branch_slab.get(children_idx).copied() else {
                        continue;
                    };
                    let mut changed = false;
                    for c in &mut children {
                        if let Some(cid) = c.as_live() {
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
                                && let Ok(blinded_ref) =
                                    self.alloc_blinded_stub(cn.as_blinded_stub())
                            {
                                let freed = self.free_subtree(*c);
                                *c = blinded_ref;
                                total_freed += freed;
                                self.stats.nodes_reblinded += freed;
                                changed = true;
                            }
                        }
                    }
                    if changed && let Some(arr) = self.branch_slab.get_mut(children_idx) {
                        *arr = children;
                    }
                }
                NodeKind::Extension {
                    prefix,
                    prefix_len,
                    child,
                } => {
                    if let Some(cid) = child.as_live() {
                        if let Some(cn) = self.slab.get_mut(cid)
                            && cn.clock_ref
                        {
                            cn.clock_ref = false;
                            continue;
                        }
                        if self.can_evict_subtree(child, min_reader_epoch)
                            && let Some(cn) = self.slab.get(cid).copied()
                            && let Ok(blinded_ref) =
                                self.alloc_blinded_stub(cn.as_blinded_stub())
                        {
                            let freed = self.free_subtree(child);
                            total_freed += freed;
                            self.stats.nodes_reblinded += freed;
                            if let Some(p) = self.slab.get_mut(pid) {
                                p.kind = NodeKind::Extension {
                                    prefix,
                                    prefix_len,
                                    child: blinded_ref,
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
        assert!((self.branch_slab.live_count() as usize) <= self.branch_slab.capacity());
        assert!(self.branch_slab.live_count() <= self.slab.live_count());
        assert!(self.val_slab.live_count() <= self.slab.live_count());
        if (self.state == R3State::Clean || self.state == R3State::RootReady)
            && let Some(id) = self.root.as_live()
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

    pub fn new_auto_grow(initial_nodes_per_shard: usize) -> Self {
        let cap = initial_nodes_per_shard.max(16);
        let mut shards = Vec::with_capacity(16);
        for nib in 0u8..16 {
            shards.push(R3Shard::new_auto_grow(nib, cap));
        }
        Self {
            shards: shards.into_boxed_slice(),
            canaries: R3Canaries::default(),
        }
    }

    #[inline]
    pub fn shards(&self) -> &[R3Shard] {
        &self.shards
    }

    #[inline]
    pub fn shards_mut(&mut self) -> &mut [R3Shard] {
        &mut self.shards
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

    pub fn live_ram_bytes(&self) -> usize {
        self.shards.iter().map(R3Shard::live_ram_bytes).sum()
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

    /// Combine already-computed shard roots into the final 16-way MPT root hash.
    /// Handles 0, 1, and >= 2 non-empty shards identically to `compute_root_with_pool`.
    pub fn finalize_root_after_shards(&mut self) -> Result<H256> {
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
        self.combine_shard_roots()
    }

    fn combine_shard_roots(&self) -> Result<H256> {
        let mut payload = RlpBuf::<640>::new();
        for s in &self.shards {
            let r = s.root_ref();
            if r.is_empty() {
                payload.push_raw_byte(0x80);
            } else if let Some(bid) = r.as_blinded() {
                let stub = s
                    .blinded_slab
                    .get(bid)
                    .ok_or(Error::Corrupt("blinded shard root missing during top branch"))?;
                if stub.inline_len > 0 {
                    payload.push_raw_slice(&stub.data[..stub.inline_len as usize]);
                } else {
                    payload.encode_bytes(&stub.data);
                }
            } else if let Some(id) = r.as_live() {
                let n = s
                    .slab
                    .get(id)
                    .ok_or(Error::Corrupt("shard root missing during top branch"))?;
                if n.inline_len > 0 {
                    payload.push_raw_slice(&n.hash_or_inline[..n.inline_len as usize]);
                } else {
                    payload.encode_bytes(&n.hash_or_inline);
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
