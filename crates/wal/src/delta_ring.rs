use tempodb_primitives::{
    Account, BlockNum, H256, Refusal, Result, SliceId, StaticVec, U256, fast_hash64,
};

use crate::record::BlockDelta;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaEntryKind {
    Account,
    Slot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaValue {
    AccountPut(Account),
    AccountDel,
    SlotPut(U256),
    SlotDel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaEntry {
    pub block_num: BlockNum,
    pub slice_id: SliceId,
    pub kind: DeltaEntryKind,
    pub owner: H256,
    pub key: H256,
    pub value: DeltaValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DestroyMark {
    pub block_num: BlockNum,
    pub hashed_addr: H256,
}

const EMPTY_SLOT: u32 = u32::MAX;
const TOMB_SLOT: u32 = u32::MAX - 1;

#[derive(Debug, Clone, Copy)]
struct DeltaNode {
    entry: DeltaEntry,
    live: bool,
    /// Intrusive singly-linked list of nodes belonging to the same slice.
    next_in_slice: u32,
}

/// O(1) static open-addressed uncompacted delta layer with intrusive per-slice dirty lists.
///
/// Guarantees:
/// - `lookup` is O(1) (no linear scan over uncompacted blocks).
/// - `collect_slice_entries` is O(dirty_in_slice).
/// - Updating the same key multiple times within a bar overwrites its slot in-place (deduplicating
///   hot-key churn before compaction ever touches NVMe!).
/// - Strictly bounded static allocation returning `Refusal::Full` if compaction falls behind.
#[derive(Debug)]
pub struct DeltaLayer {
    num_slices: u16,
    nodes: Box<[DeltaNode]>,
    free_head: u32,
    live_count: usize,
    /// Power-of-two open-addressed index mapping (kind, owner, key) -> node_idx.
    ht: Box<[u32]>,
    ht_mask: usize,
    ht_used: usize,
    /// Per-slice intrusive singly-linked list heads.
    slice_heads: Box<[u32]>,
    slice_counts: Box<[u32]>,
    slice_merged_block: Box<[BlockNum]>,
    destroys: StaticVec<DestroyMark>,
    /// Cumulative core loop iterations for scale-cost verification (--scale 1,8,64).
    pub work_iters: u64,
    /// Planted canary: force O(N) full scan on lookup so --scale catches quadratic regressions.
    pub canary_quadratic_scan: bool,
    /// Planted canary: prune destroy marks prematurely before all slices absorb them.
    pub canary_prune_destroy_early: bool,
}

impl DeltaLayer {
    pub fn new(num_slices: u16, max_entries: usize, max_destroys: usize) -> Self {
        assert!(num_slices > 0 && num_slices.is_power_of_two());
        assert!(max_entries > 0 && max_entries < (TOMB_SLOT as usize));

        let dummy = DeltaEntry {
            block_num: 0,
            slice_id: 0,
            kind: DeltaEntryKind::Account,
            owner: H256::ZERO,
            key: H256::ZERO,
            value: DeltaValue::AccountDel,
        };
        let mut nodes = Vec::with_capacity(max_entries);
        for i in 0..max_entries {
            let next = if i + 1 < max_entries {
                (i + 1) as u32
            } else {
                EMPTY_SLOT
            };
            nodes.push(DeltaNode {
                entry: dummy,
                live: false,
                next_in_slice: next,
            });
        }
        let ht_cap = (max_entries * 2).next_power_of_two().max(16);
        Self {
            num_slices,
            nodes: nodes.into_boxed_slice(),
            free_head: 0,
            live_count: 0,
            ht: vec![EMPTY_SLOT; ht_cap].into_boxed_slice(),
            ht_mask: ht_cap - 1,
            ht_used: 0,
            slice_heads: vec![EMPTY_SLOT; num_slices as usize].into_boxed_slice(),
            slice_counts: vec![0u32; num_slices as usize].into_boxed_slice(),
            slice_merged_block: vec![0u64; num_slices as usize].into_boxed_slice(),
            destroys: StaticVec::with_capacity(max_destroys, "delta_layer_destroys"),
            work_iters: 0,
            canary_quadratic_scan: false,
            canary_prune_destroy_early: false,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0 && self.destroys.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn slice_dirty_count(&self, slice_id: SliceId) -> u32 {
        self.slice_counts[slice_id as usize]
    }

    #[inline]
    pub fn slice_merged_block(&self, slice_id: SliceId) -> BlockNum {
        self.slice_merged_block[slice_id as usize]
    }

    pub fn set_slice_merged_block(&mut self, slice_id: SliceId, block_num: BlockNum) {
        self.slice_merged_block[slice_id as usize] = block_num;
    }

    pub fn clear(&mut self) {
        let cap = self.nodes.len();
        for (i, n) in self.nodes.iter_mut().enumerate() {
            n.live = false;
            n.next_in_slice = if i + 1 < cap {
                (i + 1) as u32
            } else {
                EMPTY_SLOT
            };
        }
        self.free_head = if cap > 0 { 0 } else { EMPTY_SLOT };
        self.live_count = 0;
        self.ht.fill(EMPTY_SLOT);
        self.ht_used = 0;
        self.slice_heads.fill(EMPTY_SLOT);
        self.slice_counts.fill(0);
        self.slice_merged_block.fill(0);
        self.destroys.clear();
    }

    #[inline]
    fn hash_key(kind: DeltaEntryKind, owner: &H256, key: &H256) -> usize {
        let mut buf = [0u8; 65];
        buf[0] = kind as u8;
        buf[1..33].copy_from_slice(owner.as_bytes());
        buf[33..65].copy_from_slice(key.as_bytes());
        fast_hash64(0x517c_c1b7_2722_0a95, &buf) as usize
    }

    fn rebuild_ht_if_needed(&mut self) {
        // Rehash in-place (zero allocation!) when tombstones push ht_used above 75%.
        if self.ht_used * 4 < self.ht.len() * 3 {
            return;
        }
        self.ht.fill(EMPTY_SLOT);
        self.ht_used = 0;
        let cap = self.nodes.len();
        for i in 0..cap {
            if !self.nodes[i].live {
                continue;
            }
            let e = &self.nodes[i].entry;
            let mut slot = Self::hash_key(e.kind, &e.owner, &e.key) & self.ht_mask;
            loop {
                if self.ht[slot] == EMPTY_SLOT {
                    self.ht[slot] = i as u32;
                    self.ht_used += 1;
                    break;
                }
                slot = (slot + 1) & self.ht_mask;
            }
        }
    }

    fn upsert(&mut self, entry: DeltaEntry) -> Result<()> {
        self.rebuild_ht_if_needed();
        let mut slot = Self::hash_key(entry.kind, &entry.owner, &entry.key) & self.ht_mask;
        let mut first_tomb: Option<usize> = None;

        for _ in 0..self.ht.len() {
            self.work_iters += 1;
            let v = self.ht[slot];
            if v == EMPTY_SLOT {
                let target = first_tomb.unwrap_or(slot);
                let idx = self.free_head;
                if idx == EMPTY_SLOT {
                    return Err(Refusal::Full {
                        resource: "delta_layer_entries",
                        capacity: self.nodes.len(),
                    }
                    .into());
                }
                let next_free = self.nodes[idx as usize].next_in_slice;
                self.free_head = next_free;

                let sid = entry.slice_id as usize;
                let prev_head = self.slice_heads[sid];
                self.nodes[idx as usize] = DeltaNode {
                    entry,
                    live: true,
                    next_in_slice: prev_head,
                };
                self.slice_heads[sid] = idx;
                self.slice_counts[sid] += 1;
                self.live_count += 1;

                if self.ht[target] == EMPTY_SLOT {
                    self.ht_used += 1;
                }
                self.ht[target] = idx;
                return Ok(());
            } else if v == TOMB_SLOT {
                if first_tomb.is_none() {
                    first_tomb = Some(slot);
                }
            } else {
                let n = &mut self.nodes[v as usize];
                if n.live
                    && n.entry.kind == entry.kind
                    && n.entry.owner == entry.owner
                    && n.entry.key == entry.key
                {
                    if entry.block_num >= n.entry.block_num {
                        n.entry.block_num = entry.block_num;
                        n.entry.value = entry.value;
                    }
                    return Ok(());
                }
            }
            slot = (slot + 1) & self.ht_mask;
        }
        Err(Refusal::Full {
            resource: "delta_layer_ht",
            capacity: self.ht.len(),
        }
        .into())
    }

    pub fn ingest_block(&mut self, delta: &BlockDelta) -> Result<()> {
        let bn = delta.block_num;
        if self.destroys.len() + delta.destroys.len() > self.destroys.capacity() {
            return Err(Refusal::Full {
                resource: "delta_layer_destroys",
                capacity: self.destroys.capacity(),
            }
            .into());
        }

        for d in delta.destroys.as_slice() {
            // Update existing destroy mark for same account if present to keep destroys compact.
            let mut updated = false;
            for existing in self.destroys.as_mut_slice() {
                if existing.hashed_addr == d.hashed_addr {
                    if bn > existing.block_num {
                        existing.block_num = bn;
                    }
                    updated = true;
                    break;
                }
            }
            if !updated {
                self.destroys.push(DestroyMark {
                    block_num: bn,
                    hashed_addr: d.hashed_addr,
                })?;
            }
        }

        for a in delta.accounts.as_slice() {
            let sid = H256::slice_for(&H256::ZERO, &a.hashed_addr, self.num_slices);
            if bn <= self.slice_merged_block[sid as usize] {
                continue;
            }
            let val = match a.account {
                Some(acc) => DeltaValue::AccountPut(acc),
                None => DeltaValue::AccountDel,
            };
            self.upsert(DeltaEntry {
                block_num: bn,
                slice_id: sid,
                kind: DeltaEntryKind::Account,
                owner: H256::ZERO,
                key: a.hashed_addr,
                value: val,
            })?;
        }

        for s in delta.slots.as_slice() {
            let sid = H256::slice_for(&s.hashed_addr, &s.hashed_slot, self.num_slices);
            if bn <= self.slice_merged_block[sid as usize] {
                continue;
            }
            let val = if s.value.is_zero() {
                DeltaValue::SlotDel
            } else {
                DeltaValue::SlotPut(s.value)
            };
            self.upsert(DeltaEntry {
                block_num: bn,
                slice_id: sid,
                kind: DeltaEntryKind::Slot,
                owner: s.hashed_addr,
                key: s.hashed_slot,
                value: val,
            })?;
        }
        Ok(())
    }

    #[inline]
    pub fn latest_destroy_block(&self, hashed_addr: &H256) -> Option<BlockNum> {
        for d in self.destroys.as_slice() {
            if d.hashed_addr == *hashed_addr {
                return Some(d.block_num);
            }
        }
        None
    }

    /// O(1) lookup of uncompacted value for (kind, owner, key), respecting EIP-6780 destroy marks.
    pub fn lookup(&mut self, kind: DeltaEntryKind, owner: &H256, key: &H256) -> Option<DeltaValue> {
        let slice_id = H256::slice_for(owner, key, self.num_slices);
        let destroy_bn = if kind == DeltaEntryKind::Slot {
            self.latest_destroy_block(owner)
        } else {
            None
        };

        if self.canary_quadratic_scan {
            // Planted canary: O(N) full scan over all nodes to prove --scale catches it!
            let mut found: Option<DeltaEntry> = None;
            for n in self.nodes.iter() {
                self.work_iters += 1;
                if n.live && n.entry.kind == kind && n.entry.owner == *owner && n.entry.key == *key
                {
                    found = Some(n.entry);
                }
            }
            if let Some(e) = found {
                if let Some(dbn) = destroy_bn
                    && e.block_num < dbn
                {
                    return Some(DeltaValue::SlotDel);
                }
                return Some(e.value);
            }
        } else if self.slice_counts[slice_id as usize] > 0 {
            let mut slot = Self::hash_key(kind, owner, key) & self.ht_mask;
            for _ in 0..self.ht.len() {
                self.work_iters += 1;
                let v = self.ht[slot];
                if v == EMPTY_SLOT {
                    break;
                }
                if v != TOMB_SLOT {
                    let n = &self.nodes[v as usize];
                    if n.live
                        && n.entry.kind == kind
                        && n.entry.owner == *owner
                        && n.entry.key == *key
                    {
                        if let Some(dbn) = destroy_bn
                            && n.entry.block_num < dbn
                        {
                            return Some(DeltaValue::SlotDel);
                        }
                        return Some(n.entry.value);
                    }
                }
                slot = (slot + 1) & self.ht_mask;
            }
        }

        if let Some(dbn) = destroy_bn
            && dbn > self.slice_merged_block[slice_id as usize]
        {
            return Some(DeltaValue::SlotDel);
        }
        None
    }

    /// O(dirty_in_slice) collection of all uncompacted entries for `slice_id` up to `up_to_block`.
    pub fn collect_slice_entries(
        &mut self,
        slice_id: SliceId,
        up_to_block: BlockNum,
        out: &mut StaticVec<DeltaEntry>,
    ) -> Result<()> {
        out.clear();
        let mut cur = self.slice_heads[slice_id as usize];
        let limit = self.nodes.len();
        let mut steps = 0usize;
        while cur != EMPTY_SLOT {
            assert!(steps < limit, "cycle in DeltaLayer slice list");
            steps += 1;
            self.work_iters += 1;
            let n = &self.nodes[cur as usize];
            if n.live && n.entry.block_num <= up_to_block {
                out.push(n.entry)?;
            }
            cur = n.next_in_slice;
        }
        Ok(())
    }

    pub fn slice_has_destroy_for(
        &self,
        slice_id: SliceId,
        owner: &H256,
        up_to_block: BlockNum,
    ) -> Option<BlockNum> {
        let merged = self.slice_merged_block[slice_id as usize];
        for d in self.destroys.as_slice() {
            if d.hashed_addr == *owner && d.block_num > merged && d.block_num <= up_to_block {
                return Some(d.block_num);
            }
        }
        None
    }

    fn ht_remove(&mut self, kind: DeltaEntryKind, owner: &H256, key: &H256, node_idx: u32) {
        let mut slot = Self::hash_key(kind, owner, key) & self.ht_mask;
        for _ in 0..self.ht.len() {
            let v = self.ht[slot];
            if v == EMPTY_SLOT {
                return;
            }
            if v == node_idx {
                self.ht[slot] = TOMB_SLOT;
                return;
            }
            slot = (slot + 1) & self.ht_mask;
        }
    }

    /// Evict compacted entries for `slice_id` with `block_num <= merged_block` in O(dirty_in_slice).
    pub fn mark_slice_compacted(&mut self, slice_id: SliceId, merged_block: BlockNum) {
        self.slice_merged_block[slice_id as usize] = merged_block;

        let sid = slice_id as usize;
        let mut new_head = EMPTY_SLOT;
        let mut cur = self.slice_heads[sid];
        while cur != EMPTY_SLOT {
            let next = self.nodes[cur as usize].next_in_slice;
            let e = self.nodes[cur as usize].entry;
            if e.block_num <= merged_block {
                self.ht_remove(e.kind, &e.owner, &e.key, cur);
                self.nodes[cur as usize].live = false;
                self.nodes[cur as usize].next_in_slice = self.free_head;
                self.free_head = cur;
                self.slice_counts[sid] -= 1;
                self.live_count -= 1;
            } else {
                self.nodes[cur as usize].next_in_slice = new_head;
                new_head = cur;
            }
            cur = next;
        }
        self.slice_heads[sid] = new_head;

        let prune_cutoff = if self.canary_prune_destroy_early {
            // Planted canary: prune destroy marks as soon as ONE slice merges!
            merged_block
        } else {
            self.min_merged_block()
        };

        let mut dwrite = 0usize;
        let dlen = self.destroys.len();
        {
            let ds = self.destroys.as_mut_slice();
            for read in 0..dlen {
                if ds[read].block_num > prune_cutoff {
                    ds[dwrite] = ds[read];
                    dwrite += 1;
                }
            }
        }
        while self.destroys.len() > dwrite {
            let _ = self.destroys.pop();
        }
    }

    pub fn min_merged_block(&self) -> BlockNum {
        let mut min_b = u64::MAX;
        for &mb in &self.slice_merged_block {
            if mb < min_b {
                min_b = mb;
            }
        }
        min_b
    }

    pub fn pick_next_slice(&self) -> Option<SliceId> {
        let mut best: Option<(SliceId, u32, BlockNum)> = None;
        for s in 0..self.num_slices {
            let cnt = self.slice_counts[s as usize];
            let mb = self.slice_merged_block[s as usize];
            if cnt == 0 && self.destroys.is_empty() {
                continue;
            }
            best = match best {
                None => Some((s, cnt, mb)),
                Some((bs, bc, bmb)) => {
                    if cnt > bc || (cnt == bc && mb < bmb) {
                        Some((s, cnt, mb))
                    } else {
                        Some((bs, bc, bmb))
                    }
                }
            };
        }
        best.map(|(s, _, _)| s)
    }

    pub fn check_invariants(&self) {
        let mut total = 0usize;
        for s in 0..(self.num_slices as usize) {
            let mut cnt = 0u32;
            let mut cur = self.slice_heads[s];
            while cur != EMPTY_SLOT {
                let n = &self.nodes[cur as usize];
                assert!(n.live);
                assert_eq!(n.entry.slice_id as usize, s);
                cnt += 1;
                cur = n.next_in_slice;
            }
            assert_eq!(cnt, self.slice_counts[s]);
            total += cnt as usize;
        }
        assert_eq!(total, self.live_count);
    }
}
