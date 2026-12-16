//! TIP-3b Flat-Bucketed Binary BLAKE3 State Commitment.
//!
//! Partitions the 256-bit keyspace into `2^bucket_bits` contiguous buckets
//! (16 shards, each owning `2^(bucket_bits - 4)` buckets), hashes sorted
//! `(key, value)` leaves per bucket with `blake3_hash_leaf`, and reduces
//! dirty buckets bottom-up through a complete binary Merkle tree using
//! scalar and SIMD x8/x16 `blake3_hash_64`.

use std::collections::BTreeMap;

use tempodb_primitives::{
    Error, H256, Result, StaticBitSet, StaticSlab, StaticVec, WorkerPool, blake3_hash_64,
    blake3_hash_64_x8, blake3_hash_64_x16, blake3_hash_leaf,
};

use crate::trie::LeafVal;

pub const DEFAULT_BUCKET_BITS: u32 = 12;
pub const MIN_BUCKET_BITS: u32 = 4;
pub const MAX_BUCKET_BITS: u32 = 20;

const NUM_SHARDS: usize = 16;
const NONE_IDX: u32 = u32::MAX;

/// Deterministic bucket index in `0..(1 << bucket_bits)` from the top bits of `key`.
#[inline]
pub fn bucket_index(key: &H256, bucket_bits: u32) -> usize {
    assert!(
        (1..=MAX_BUCKET_BITS).contains(&bucket_bits),
        "bucket_bits out of supported range"
    );
    (key.prefix_u64() >> (64 - bucket_bits)) as usize
}

/// Canonical root hash of an empty flat-bucketed binary BLAKE3 tree of depth `bucket_bits`.
pub fn empty_blake3_root(bucket_bits: u32) -> H256 {
    assert!(
        bucket_bits <= MAX_BUCKET_BITS,
        "bucket_bits exceeds MAX_BUCKET_BITS"
    );
    let mut h = H256::ZERO;
    for _ in 0..bucket_bits {
        h = blake3_hash_64(&h, &h);
    }
    h
}

#[inline(always)]
fn pack_pair(left: &H256, right: &H256) -> [u8; 64] {
    let mut block = [0u8; 64];
    block[..32].copy_from_slice(&left.0);
    block[32..64].copy_from_slice(&right.0);
    block
}

/// In-place binary Merkle reduction over a non-empty slice of leaf hashes.
///
/// Pairs adjacent hashes with `blake3_hash_64` (batched via x16/x8 SIMD) and
/// promotes an unpaired trailing hash unchanged at each level.
fn reduce_hashes_in_place(hashes: &mut [H256], stats: &mut Blake3Stats) -> H256 {
    if hashes.is_empty() {
        return H256::ZERO;
    }
    let mut len = hashes.len();
    while len > 1 {
        let pairs = len >> 1;
        let mut p = 0usize;

        while pairs - p >= 16 {
            let b = p * 2;
            let blocks16 = [
                pack_pair(&hashes[b], &hashes[b + 1]),
                pack_pair(&hashes[b + 2], &hashes[b + 3]),
                pack_pair(&hashes[b + 4], &hashes[b + 5]),
                pack_pair(&hashes[b + 6], &hashes[b + 7]),
                pack_pair(&hashes[b + 8], &hashes[b + 9]),
                pack_pair(&hashes[b + 10], &hashes[b + 11]),
                pack_pair(&hashes[b + 12], &hashes[b + 13]),
                pack_pair(&hashes[b + 14], &hashes[b + 15]),
                pack_pair(&hashes[b + 16], &hashes[b + 17]),
                pack_pair(&hashes[b + 18], &hashes[b + 19]),
                pack_pair(&hashes[b + 20], &hashes[b + 21]),
                pack_pair(&hashes[b + 22], &hashes[b + 23]),
                pack_pair(&hashes[b + 24], &hashes[b + 25]),
                pack_pair(&hashes[b + 26], &hashes[b + 27]),
                pack_pair(&hashes[b + 28], &hashes[b + 29]),
                pack_pair(&hashes[b + 30], &hashes[b + 31]),
            ];
            let out = blake3_hash_64_x16(&blocks16);
            hashes[p..p + 16].copy_from_slice(&out);
            stats.simd_x16_batches += 1;
            stats.hashes_computed += 16;
            p += 16;
        }

        while pairs - p >= 8 {
            let b = p * 2;
            let blocks8 = [
                pack_pair(&hashes[b], &hashes[b + 1]),
                pack_pair(&hashes[b + 2], &hashes[b + 3]),
                pack_pair(&hashes[b + 4], &hashes[b + 5]),
                pack_pair(&hashes[b + 6], &hashes[b + 7]),
                pack_pair(&hashes[b + 8], &hashes[b + 9]),
                pack_pair(&hashes[b + 10], &hashes[b + 11]),
                pack_pair(&hashes[b + 12], &hashes[b + 13]),
                pack_pair(&hashes[b + 14], &hashes[b + 15]),
            ];
            let out = blake3_hash_64_x8(&blocks8);
            hashes[p..p + 8].copy_from_slice(&out);
            stats.simd_x8_batches += 1;
            stats.hashes_computed += 8;
            p += 8;
        }

        while p < pairs {
            hashes[p] = blake3_hash_64(&hashes[p * 2], &hashes[p * 2 + 1]);
            stats.hashes_computed += 1;
            p += 1;
        }

        if (len & 1) == 1 {
            hashes[pairs] = hashes[len - 1];
            len = pairs + 1;
        } else {
            len = pairs;
        }
    }
    hashes[0]
}

/// Fault-injection canaries for verifying test detection of BLAKE3 tree bugs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Blake3Canaries {
    pub wrong_leaf_order: bool,
    pub skip_parent_rehash: bool,
}

/// Cumulative hashing statistics for `FlatBinaryBlake3Committer`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Blake3Stats {
    pub hashes_computed: u64,
    pub simd_x8_batches: u64,
    pub simd_x16_batches: u64,
    pub dirty_buckets_hashed: u64,
}

/// Exact reference oracle for TIP-3b flat-bucketed binary BLAKE3 state commitment.
#[derive(Debug, Clone)]
pub struct RefBinaryBlake3Tree {
    bucket_bits: u32,
    entries: BTreeMap<H256, LeafVal>,
}

impl Default for RefBinaryBlake3Tree {
    fn default() -> Self {
        Self::with_default_buckets()
    }
}

impl RefBinaryBlake3Tree {
    pub fn new(bucket_bits: u32) -> Self {
        assert!(
            (MIN_BUCKET_BITS..=MAX_BUCKET_BITS).contains(&bucket_bits),
            "bucket_bits must be in MIN_BUCKET_BITS..=MAX_BUCKET_BITS"
        );
        Self {
            bucket_bits,
            entries: BTreeMap::new(),
        }
    }

    pub fn with_default_buckets() -> Self {
        Self::new(DEFAULT_BUCKET_BITS)
    }

    #[inline]
    pub fn bucket_bits(&self) -> u32 {
        self.bucket_bits
    }

    pub fn upsert(&mut self, key: H256, val: LeafVal) {
        if val.is_empty() {
            self.entries.remove(&key);
        } else {
            self.entries.insert(key, val);
        }
    }

    pub fn insert(&mut self, key: H256, val: LeafVal) {
        self.upsert(key, val);
    }

    pub fn remove(&mut self, key: &H256) {
        self.entries.remove(key);
    }

    pub fn get(&self, key: &H256) -> Option<&LeafVal> {
        self.entries.get(key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Recomputes the exact canonical flat-bucketed binary BLAKE3 Merkle root from scratch.
    pub fn root(&self) -> H256 {
        let num_buckets = 1usize << self.bucket_bits;
        let mut level = vec![H256::ZERO; num_buckets];
        let mut scratch = Vec::new();
        let mut dummy_stats = Blake3Stats::default();

        // BTreeMap yields keys in strictly ascending H256 order, which is also
        // monotonically non-decreasing in bucket_index(key, bucket_bits).
        let mut cur_bucket: Option<usize> = None;
        for (k, v) in &self.entries {
            let b = bucket_index(k, self.bucket_bits);
            if let Some(prev_b) = cur_bucket
                && prev_b != b
            {
                level[prev_b] = reduce_hashes_in_place(&mut scratch, &mut dummy_stats);
                scratch.clear();
            }
            cur_bucket = Some(b);
            scratch.push(blake3_hash_leaf(k, v.as_slice()));
        }
        if let Some(last_b) = cur_bucket {
            level[last_b] = reduce_hashes_in_place(&mut scratch, &mut dummy_stats);
        }

        let mut width = num_buckets;
        while width > 1 {
            let half = width >> 1;
            for i in 0..half {
                level[i] = blake3_hash_64(&level[i * 2], &level[i * 2 + 1]);
            }
            width = half;
        }
        level[0]
    }
}

#[derive(Debug, Clone, Copy)]
struct BucketEntry {
    key: H256,
    val: LeafVal,
    leaf_hash: H256,
    next: u32,
}

#[derive(Debug)]
struct Blake3Shard {
    bucket_bits: u32,
    shard_depth: u32,
    local_buckets: usize,
    entries: StaticSlab<BucketEntry>,
    bucket_heads: Box<[u32]>,
    /// 1-indexed complete binary tree over `local_buckets` leaves:
    /// leaves live at `nodes[local_buckets .. 2 * local_buckets]`, shard root at `nodes[1]`.
    nodes: Box<[H256]>,
    dirty_bits: StaticBitSet,
    dirty_a: StaticVec<u32>,
    dirty_b: StaticVec<u32>,
    scratch_hashes: StaticVec<H256>,
    stats: Blake3Stats,
    canaries: Blake3Canaries,
}

impl Blake3Shard {
    fn new(bucket_bits: u32, max_entries: usize) -> Self {
        assert!((MIN_BUCKET_BITS..=MAX_BUCKET_BITS).contains(&bucket_bits));
        assert!(max_entries > 0, "max_entries per shard must be > 0");
        let shard_depth = bucket_bits - 4;
        let local_buckets = 1usize << shard_depth;
        let mut nodes = vec![H256::ZERO; local_buckets * 2].into_boxed_slice();
        init_empty_shard_tree(&mut nodes, shard_depth);

        Self {
            bucket_bits,
            shard_depth,
            local_buckets,
            entries: StaticSlab::with_capacity(max_entries, "blake3_shard_entries"),
            bucket_heads: vec![NONE_IDX; local_buckets].into_boxed_slice(),
            nodes,
            dirty_bits: StaticBitSet::new(local_buckets),
            dirty_a: StaticVec::with_capacity(local_buckets, "blake3_dirty_a"),
            dirty_b: StaticVec::with_capacity(local_buckets, "blake3_dirty_b"),
            scratch_hashes: StaticVec::with_capacity(max_entries, "blake3_scratch_hashes"),
            stats: Blake3Stats::default(),
            canaries: Blake3Canaries::default(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bucket_heads.fill(NONE_IDX);
        init_empty_shard_tree(&mut self.nodes, self.shard_depth);
        self.dirty_bits.clear_all();
        self.dirty_a.clear();
        self.dirty_b.clear();
        self.scratch_hashes.clear();
    }

    #[inline]
    fn live_entries(&self) -> usize {
        self.entries.live_count() as usize
    }

    #[inline]
    fn root(&self) -> H256 {
        self.nodes[1]
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        !self.dirty_a.is_empty()
    }

    #[inline]
    fn mark_bucket_dirty(&mut self, local_b: usize) {
        if !self.dirty_bits.get(local_b) {
            self.dirty_bits.set(local_b);
            // Capacity of dirty_a equals local_buckets and each bucket is pushed at most once.
            let _ = self.dirty_a.push(local_b as u32);
        }
    }

    fn upsert_with_hash(&mut self, key: &H256, val: LeafVal, leaf_hash: H256) -> Result<()> {
        let local_b = bucket_index(key, self.bucket_bits) & (self.local_buckets - 1);
        let mut prev = NONE_IDX;
        let mut cur = self.bucket_heads[local_b];

        while cur != NONE_IDX {
            let Some(entry) = self.entries.get(cur) else {
                return Err(Error::Corrupt("blake3 bucket chain points to vacant slot"));
            };
            let cur_key = entry.key;
            let cur_next = entry.next;

            if cur_key == *key {
                if val.is_empty() {
                    if prev == NONE_IDX {
                        self.bucket_heads[local_b] = cur_next;
                    } else if let Some(p) = self.entries.get_mut(prev) {
                        p.next = cur_next;
                    } else {
                        return Err(Error::Corrupt("blake3 prev slot missing on delete"));
                    }
                    let _ = self.entries.free(cur);
                    self.mark_bucket_dirty(local_b);
                    return Ok(());
                }
                if let Some(e) = self.entries.get_mut(cur) {
                    e.val = val;
                    e.leaf_hash = leaf_hash;
                }
                self.mark_bucket_dirty(local_b);
                return Ok(());
            }

            if cur_key > *key {
                break;
            }
            prev = cur;
            cur = cur_next;
        }

        if val.is_empty() {
            return Ok(());
        }

        let new_idx = self.entries.alloc(BucketEntry {
            key: *key,
            val,
            leaf_hash,
            next: cur,
        })?;
        if prev == NONE_IDX {
            self.bucket_heads[local_b] = new_idx;
        } else if let Some(p) = self.entries.get_mut(prev) {
            p.next = new_idx;
        } else {
            return Err(Error::Corrupt("blake3 prev slot missing on insert"));
        }
        self.mark_bucket_dirty(local_b);
        Ok(())
    }

    fn compute_root(&mut self) -> Result<H256> {
        if self.dirty_a.is_empty() {
            return Ok(self.nodes[1]);
        }

        let n = self.local_buckets;
        let dirty_count = self.dirty_a.len();

        // Phase 1: rehash every dirty bucket into leaf level nodes[n + local_b].
        for i in 0..dirty_count {
            let local_b = self.dirty_a.as_slice()[i] as usize;
            self.dirty_bits.clear(local_b);

            self.scratch_hashes.clear();
            let mut cur = self.bucket_heads[local_b];
            while cur != NONE_IDX {
                let Some(e) = self.entries.get(cur) else {
                    return Err(Error::Corrupt("blake3 bucket entry missing during hash"));
                };
                self.scratch_hashes.push(e.leaf_hash)?;
                cur = e.next;
            }

            if self.canaries.wrong_leaf_order && self.scratch_hashes.len() >= 2 {
                self.scratch_hashes.as_mut_slice().reverse();
            }

            let bucket_hash =
                reduce_hashes_in_place(self.scratch_hashes.as_mut_slice(), &mut self.stats);
            self.nodes[n + local_b] = bucket_hash;
            self.stats.dirty_buckets_hashed += 1;
            // Convert dirty_a entry in-place to 1-indexed tree node id for bottom-up pass.
            self.dirty_a.as_mut_slice()[i] = (n + local_b) as u32;
        }

        if self.canaries.skip_parent_rehash {
            self.dirty_a.clear();
            self.dirty_b.clear();
            return Ok(self.nodes[1]);
        }

        // Phase 2: bottom-up level-by-level SIMD reduction from shard_depth down to 1.
        let mut level = self.shard_depth;
        while level > 0 {
            let parent_level_start = 1usize << (level - 1);
            self.dirty_b.clear();

            for &child_id in self.dirty_a.as_slice() {
                let parent_id = (child_id as usize) >> 1;
                let offset = parent_id - parent_level_start;
                if !self.dirty_bits.get(offset) {
                    self.dirty_bits.set(offset);
                    let _ = self.dirty_b.push(parent_id as u32);
                }
            }

            for &parent_id in self.dirty_b.as_slice() {
                let offset = (parent_id as usize) - parent_level_start;
                self.dirty_bits.clear(offset);
            }

            let parents = self.dirty_b.as_slice();
            let total = parents.len();
            let mut idx = 0usize;

            while total - idx >= 16 {
                let p0 = parents[idx] as usize;
                let p1 = parents[idx + 1] as usize;
                let p2 = parents[idx + 2] as usize;
                let p3 = parents[idx + 3] as usize;
                let p4 = parents[idx + 4] as usize;
                let p5 = parents[idx + 5] as usize;
                let p6 = parents[idx + 6] as usize;
                let p7 = parents[idx + 7] as usize;
                let p8 = parents[idx + 8] as usize;
                let p9 = parents[idx + 9] as usize;
                let p10 = parents[idx + 10] as usize;
                let p11 = parents[idx + 11] as usize;
                let p12 = parents[idx + 12] as usize;
                let p13 = parents[idx + 13] as usize;
                let p14 = parents[idx + 14] as usize;
                let p15 = parents[idx + 15] as usize;

                let blocks16 = [
                    pack_pair(&self.nodes[p0 * 2], &self.nodes[p0 * 2 + 1]),
                    pack_pair(&self.nodes[p1 * 2], &self.nodes[p1 * 2 + 1]),
                    pack_pair(&self.nodes[p2 * 2], &self.nodes[p2 * 2 + 1]),
                    pack_pair(&self.nodes[p3 * 2], &self.nodes[p3 * 2 + 1]),
                    pack_pair(&self.nodes[p4 * 2], &self.nodes[p4 * 2 + 1]),
                    pack_pair(&self.nodes[p5 * 2], &self.nodes[p5 * 2 + 1]),
                    pack_pair(&self.nodes[p6 * 2], &self.nodes[p6 * 2 + 1]),
                    pack_pair(&self.nodes[p7 * 2], &self.nodes[p7 * 2 + 1]),
                    pack_pair(&self.nodes[p8 * 2], &self.nodes[p8 * 2 + 1]),
                    pack_pair(&self.nodes[p9 * 2], &self.nodes[p9 * 2 + 1]),
                    pack_pair(&self.nodes[p10 * 2], &self.nodes[p10 * 2 + 1]),
                    pack_pair(&self.nodes[p11 * 2], &self.nodes[p11 * 2 + 1]),
                    pack_pair(&self.nodes[p12 * 2], &self.nodes[p12 * 2 + 1]),
                    pack_pair(&self.nodes[p13 * 2], &self.nodes[p13 * 2 + 1]),
                    pack_pair(&self.nodes[p14 * 2], &self.nodes[p14 * 2 + 1]),
                    pack_pair(&self.nodes[p15 * 2], &self.nodes[p15 * 2 + 1]),
                ];
                let out = blake3_hash_64_x16(&blocks16);
                self.nodes[p0] = out[0];
                self.nodes[p1] = out[1];
                self.nodes[p2] = out[2];
                self.nodes[p3] = out[3];
                self.nodes[p4] = out[4];
                self.nodes[p5] = out[5];
                self.nodes[p6] = out[6];
                self.nodes[p7] = out[7];
                self.nodes[p8] = out[8];
                self.nodes[p9] = out[9];
                self.nodes[p10] = out[10];
                self.nodes[p11] = out[11];
                self.nodes[p12] = out[12];
                self.nodes[p13] = out[13];
                self.nodes[p14] = out[14];
                self.nodes[p15] = out[15];
                self.stats.simd_x16_batches += 1;
                self.stats.hashes_computed += 16;
                idx += 16;
            }

            while total - idx >= 8 {
                let p0 = parents[idx] as usize;
                let p1 = parents[idx + 1] as usize;
                let p2 = parents[idx + 2] as usize;
                let p3 = parents[idx + 3] as usize;
                let p4 = parents[idx + 4] as usize;
                let p5 = parents[idx + 5] as usize;
                let p6 = parents[idx + 6] as usize;
                let p7 = parents[idx + 7] as usize;

                let blocks8 = [
                    pack_pair(&self.nodes[p0 * 2], &self.nodes[p0 * 2 + 1]),
                    pack_pair(&self.nodes[p1 * 2], &self.nodes[p1 * 2 + 1]),
                    pack_pair(&self.nodes[p2 * 2], &self.nodes[p2 * 2 + 1]),
                    pack_pair(&self.nodes[p3 * 2], &self.nodes[p3 * 2 + 1]),
                    pack_pair(&self.nodes[p4 * 2], &self.nodes[p4 * 2 + 1]),
                    pack_pair(&self.nodes[p5 * 2], &self.nodes[p5 * 2 + 1]),
                    pack_pair(&self.nodes[p6 * 2], &self.nodes[p6 * 2 + 1]),
                    pack_pair(&self.nodes[p7 * 2], &self.nodes[p7 * 2 + 1]),
                ];
                let out = blake3_hash_64_x8(&blocks8);
                self.nodes[p0] = out[0];
                self.nodes[p1] = out[1];
                self.nodes[p2] = out[2];
                self.nodes[p3] = out[3];
                self.nodes[p4] = out[4];
                self.nodes[p5] = out[5];
                self.nodes[p6] = out[6];
                self.nodes[p7] = out[7];
                self.stats.simd_x8_batches += 1;
                self.stats.hashes_computed += 8;
                idx += 8;
            }

            while idx < total {
                let p = parents[idx] as usize;
                self.nodes[p] = blake3_hash_64(&self.nodes[p * 2], &self.nodes[p * 2 + 1]);
                self.stats.hashes_computed += 1;
                idx += 1;
            }

            core::mem::swap(&mut self.dirty_a, &mut self.dirty_b);
            level -= 1;
        }

        self.dirty_a.clear();
        self.dirty_b.clear();
        Ok(self.nodes[1])
    }

    fn check_invariants(&self) {
        assert!((self.entries.live_count() as usize) <= self.entries.capacity());
        assert_eq!(self.dirty_bits.count_ones(), self.dirty_a.len());
        let mut counted = 0usize;
        for &head in &self.bucket_heads {
            let mut prev_key: Option<H256> = None;
            let mut cur = head;
            while cur != NONE_IDX {
                let entry = self.entries.get(cur);
                assert!(entry.is_some(), "dangling bucket entry index");
                if let Some(e) = entry {
                    if let Some(pk) = prev_key {
                        assert!(pk < e.key, "bucket chain must be strictly sorted");
                    }
                    prev_key = Some(e.key);
                    counted += 1;
                    cur = e.next;
                }
            }
        }
        assert_eq!(counted, self.entries.live_count() as usize);
    }
}

fn init_empty_shard_tree(nodes: &mut [H256], shard_depth: u32) {
    let mut h = H256::ZERO;
    for level in (0..=shard_depth).rev() {
        let start = 1usize << level;
        let end = start << 1;
        nodes[start..end].fill(h);
        if level > 0 {
            h = blake3_hash_64(&h, &h);
        }
    }
}

/// Fixed-capacity preallocated 16-shard parallel flat-bucketed binary BLAKE3 committer.
///
/// Zero hot-path heap allocations: all entry slabs, dirty bitsets, dirty queues,
/// binary tree arrays, and scratch hash buffers are preallocated at construction.
#[derive(Debug)]
pub struct FlatBinaryBlake3Committer {
    bucket_bits: u32,
    shards: Box<[Blake3Shard]>,
    top_stats: Blake3Stats,
    cached_root: H256,
    pub canaries: Blake3Canaries,
}

impl FlatBinaryBlake3Committer {
    pub fn new(bucket_bits: u32, max_entries_per_shard: usize) -> Self {
        assert!(
            (MIN_BUCKET_BITS..=MAX_BUCKET_BITS).contains(&bucket_bits),
            "bucket_bits must be in MIN_BUCKET_BITS..=MAX_BUCKET_BITS"
        );
        assert!(max_entries_per_shard > 0);
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(Blake3Shard::new(bucket_bits, max_entries_per_shard));
        }
        Self {
            bucket_bits,
            shards: shards.into_boxed_slice(),
            top_stats: Blake3Stats::default(),
            cached_root: empty_blake3_root(bucket_bits),
            canaries: Blake3Canaries::default(),
        }
    }

    pub fn with_default_buckets(max_entries_per_shard: usize) -> Self {
        Self::new(DEFAULT_BUCKET_BITS, max_entries_per_shard)
    }

    #[inline]
    pub fn bucket_bits(&self) -> u32 {
        self.bucket_bits
    }

    pub fn set_canaries(&mut self, c: Blake3Canaries) {
        self.canaries = c;
        for s in &mut self.shards {
            s.canaries = c;
        }
    }

    pub fn clear(&mut self) {
        for s in &mut self.shards {
            s.clear();
        }
        self.cached_root = empty_blake3_root(self.bucket_bits);
    }

    pub fn live_entries(&self) -> usize {
        self.shards.iter().map(|s| s.live_entries()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.live_entries() == 0
    }

    pub fn total_stats(&self) -> Blake3Stats {
        let mut out = self.top_stats;
        for s in &self.shards {
            out.hashes_computed += s.stats.hashes_computed;
            out.simd_x8_batches += s.stats.simd_x8_batches;
            out.simd_x16_batches += s.stats.simd_x16_batches;
            out.dirty_buckets_hashed += s.stats.dirty_buckets_hashed;
        }
        out
    }

    #[inline]
    pub fn upsert(&mut self, key: &H256, val: LeafVal) -> Result<()> {
        let leaf_hash = if val.is_empty() {
            H256::ZERO
        } else {
            blake3_hash_leaf(key, val.as_slice())
        };
        self.upsert_with_hash(key, val, leaf_hash)
    }

    #[inline]
    pub fn upsert_with_hash(&mut self, key: &H256, val: LeafVal, leaf_hash: H256) -> Result<()> {
        let shard_idx = key.nibble(0) as usize;
        self.shards[shard_idx].upsert_with_hash(key, val, leaf_hash)
    }

    #[inline]
    pub fn remove(&mut self, key: &H256) -> Result<()> {
        self.upsert_with_hash(key, LeafVal::EMPTY, H256::ZERO)
    }

    /// Upsert pre-sharded batches across all 16 shards in parallel with zero locking.
    ///
    /// Each `shard_batches[s]` must contain only keys whose top nibble
    /// (`bucket_index(key, bucket_bits) >> (bucket_bits - 4) == key.nibble(0)`) equals `s`.
    pub fn upsert_sharded_parallel(
        &mut self,
        shard_batches: &[Vec<(H256, LeafVal)>; NUM_SHARDS],
    ) -> Result<()> {
        let non_empty = shard_batches.iter().filter(|b| !b.is_empty()).count();
        if non_empty == 0 {
            return Ok(());
        }
        if non_empty == 1 {
            for (s, batch) in shard_batches.iter().enumerate() {
                if batch.is_empty() {
                    continue;
                }
                let shard = &mut self.shards[s];
                for &(key, val) in batch {
                    if (key.0[0] >> 4) as usize != s {
                        return Err(Error::InvalidInput(
                            "blake3 upsert_sharded_parallel key routed to wrong shard",
                        ));
                    }
                    let leaf_hash = if val.is_empty() {
                        H256::ZERO
                    } else {
                        blake3_hash_leaf(&key, val.as_slice())
                    };
                    shard.upsert_with_hash(&key, val, leaf_hash)?;
                }
            }
            return Ok(());
        }

        let mut results = [Ok(()); NUM_SHARDS];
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
                    for &(key, val) in batch {
                        if (key.0[0] >> 4) as usize != s {
                            *res = Err(Error::InvalidInput(
                                "blake3 upsert_sharded_parallel key routed to wrong shard",
                            ));
                            return;
                        }
                        let leaf_hash = if val.is_empty() {
                            H256::ZERO
                        } else {
                            blake3_hash_leaf(&key, val.as_slice())
                        };
                        if let Err(e) = shard.upsert_with_hash(&key, val, leaf_hash) {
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
        shard_batches: &[Vec<(H256, LeafVal)>; NUM_SHARDS],
        pool: &WorkerPool,
    ) -> Result<()> {
        let non_empty = shard_batches.iter().filter(|b| !b.is_empty()).count();
        if non_empty == 0 {
            return Ok(());
        }
        if non_empty == 1 || pool.num_threads() <= 1 {
            for (s, batch) in shard_batches.iter().enumerate() {
                if batch.is_empty() {
                    continue;
                }
                let shard = &mut self.shards[s];
                for &(key, val) in batch {
                    if (key.0[0] >> 4) as usize != s {
                        return Err(Error::InvalidInput(
                            "blake3 upsert_sharded_with_pool key routed to wrong shard",
                        ));
                    }
                    let leaf_hash = if val.is_empty() {
                        H256::ZERO
                    } else {
                        blake3_hash_leaf(&key, val.as_slice())
                    };
                    shard.upsert_with_hash(&key, val, leaf_hash)?;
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

        let mut results: [Result<()>; NUM_SHARDS] = core::array::from_fn(|_| Ok(()));
        let shards_ptr = SyncPtr(self.shards.as_mut_ptr());
        let res_ptr = SyncPtr(results.as_mut_ptr());

        pool.execute_n(NUM_SHARDS, |w, nw| {
            let chunk = NUM_SHARDS.div_ceil(nw);
            let base = w * chunk;
            let end = (base + chunk).min(NUM_SHARDS);
            for (s, batch) in shard_batches.iter().enumerate().take(end).skip(base) {
                if batch.is_empty() {
                    continue;
                }
                // SAFETY: `s` is unique to this worker `w` and within `0..NUM_SHARDS`.
                let shard = unsafe { &mut *shards_ptr.ptr().add(s) };
                // SAFETY: `s` is unique to this worker `w` and within `0..NUM_SHARDS`.
                let res = unsafe { &mut *res_ptr.ptr().add(s) };
                for &(key, val) in batch {
                    if (key.0[0] >> 4) as usize != s {
                        *res = Err(Error::InvalidInput(
                            "blake3 upsert_sharded_with_pool key routed to wrong shard",
                        ));
                        break;
                    }
                    let leaf_hash = if val.is_empty() {
                        H256::ZERO
                    } else {
                        blake3_hash_leaf(&key, val.as_slice())
                    };
                    if let Err(e) = shard.upsert_with_hash(&key, val, leaf_hash) {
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

    /// Rehashes only dirty buckets and their ancestor paths using a persistent [WorkerPool]
    /// (zero OS thread spawns and zero hot-path heap allocations).
    pub fn compute_root_with_pool(&mut self, pool: &WorkerPool) -> Result<H256> {
        let any_dirty = self.shards.iter().any(|s| s.is_dirty());
        if !any_dirty {
            return Ok(self.cached_root);
        }

        let worker_count = pool.num_threads().clamp(1, NUM_SHARDS);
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

            let mut results: [Result<()>; NUM_SHARDS] = core::array::from_fn(|_| Ok(()));
            let shards_ptr = SyncPtr(self.shards.as_mut_ptr());
            let res_ptr = SyncPtr(results.as_mut_ptr());

            pool.execute_n(worker_count, |w, nw| {
                let chunk = NUM_SHARDS.div_ceil(nw);
                let base = w * chunk;
                let end = (base + chunk).min(NUM_SHARDS);
                for s in base..end {
                    // SAFETY: `s` is unique to this worker `w` and within `0..NUM_SHARDS`.
                    let shard = unsafe { &mut *shards_ptr.ptr().add(s) };
                    // SAFETY: `s` is unique to this worker `w` and within `0..NUM_SHARDS`.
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

        if self.canaries.skip_parent_rehash {
            return Ok(self.cached_root);
        }

        let blocks8 = [
            pack_pair(&self.shards[0].root(), &self.shards[1].root()),
            pack_pair(&self.shards[2].root(), &self.shards[3].root()),
            pack_pair(&self.shards[4].root(), &self.shards[5].root()),
            pack_pair(&self.shards[6].root(), &self.shards[7].root()),
            pack_pair(&self.shards[8].root(), &self.shards[9].root()),
            pack_pair(&self.shards[10].root(), &self.shards[11].root()),
            pack_pair(&self.shards[12].root(), &self.shards[13].root()),
            pack_pair(&self.shards[14].root(), &self.shards[15].root()),
        ];
        let l3 = blake3_hash_64_x8(&blocks8);
        self.top_stats.simd_x8_batches += 1;
        self.top_stats.hashes_computed += 8;

        let l2_0 = blake3_hash_64(&l3[0], &l3[1]);
        let l2_1 = blake3_hash_64(&l3[2], &l3[3]);
        let l2_2 = blake3_hash_64(&l3[4], &l3[5]);
        let l2_3 = blake3_hash_64(&l3[6], &l3[7]);
        let l1_0 = blake3_hash_64(&l2_0, &l2_1);
        let l1_1 = blake3_hash_64(&l2_2, &l2_3);
        let root = blake3_hash_64(&l1_0, &l1_1);
        self.top_stats.hashes_computed += 7;

        self.cached_root = root;
        Ok(root)
    }

    /// Rehashes only dirty buckets and their ancestor paths across `1..=16` threads.
    pub fn compute_root(&mut self, threads: usize) -> Result<H256> {
        let any_dirty = self.shards.iter().any(|s| s.is_dirty());
        if !any_dirty {
            return Ok(self.cached_root);
        }

        let worker_count = threads.clamp(1, NUM_SHARDS);
        if worker_count > 1 {
            let chunk = NUM_SHARDS.div_ceil(worker_count);
            let mut results = [Ok(()); NUM_SHARDS];
            std::thread::scope(|scope| {
                for (group, res_group) in
                    self.shards.chunks_mut(chunk).zip(results.chunks_mut(chunk))
                {
                    scope.spawn(move || {
                        for (s, r) in group.iter_mut().zip(res_group.iter_mut()) {
                            *r = s.compute_root().map(|_| ());
                        }
                    });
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

        if self.canaries.skip_parent_rehash {
            return Ok(self.cached_root);
        }

        // Reduce the 16 shard roots in a 4-level binary tree (16 -> 8 -> 4 -> 2 -> 1).
        let blocks8 = [
            pack_pair(&self.shards[0].root(), &self.shards[1].root()),
            pack_pair(&self.shards[2].root(), &self.shards[3].root()),
            pack_pair(&self.shards[4].root(), &self.shards[5].root()),
            pack_pair(&self.shards[6].root(), &self.shards[7].root()),
            pack_pair(&self.shards[8].root(), &self.shards[9].root()),
            pack_pair(&self.shards[10].root(), &self.shards[11].root()),
            pack_pair(&self.shards[12].root(), &self.shards[13].root()),
            pack_pair(&self.shards[14].root(), &self.shards[15].root()),
        ];
        let l3 = blake3_hash_64_x8(&blocks8);
        self.top_stats.simd_x8_batches += 1;
        self.top_stats.hashes_computed += 8;

        let l2_0 = blake3_hash_64(&l3[0], &l3[1]);
        let l2_1 = blake3_hash_64(&l3[2], &l3[3]);
        let l2_2 = blake3_hash_64(&l3[4], &l3[5]);
        let l2_3 = blake3_hash_64(&l3[6], &l3[7]);
        let l1_0 = blake3_hash_64(&l2_0, &l2_1);
        let l1_1 = blake3_hash_64(&l2_2, &l2_3);
        let root = blake3_hash_64(&l1_0, &l1_1);
        self.top_stats.hashes_computed += 7;

        self.cached_root = root;
        Ok(root)
    }

    pub fn check_invariants(&self) {
        for s in &self.shards {
            s.check_invariants();
        }
    }
}
