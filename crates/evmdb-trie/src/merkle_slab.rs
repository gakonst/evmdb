//! Flat on-disk Merkle summary slabs with 512 B / 4 KiB sector alignment,
//! hardware CRC32C verification, compact DRAM prefix directory, and batched
//! O_DIRECT cold reveals via UringIo / PreadIo.
//!
//! Zero B-tree tables: internal MPT subtree/branch summaries are written as
//! immutable sorted flat slab files ordered by (scope_key: [u8; 32], nibble_path).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use tempodb_io::{Completion, FileId, IoEngine, IoOp, PreadIo};
#[cfg(target_os = "linux")]
use tempodb_io::{UringConfig, UringIo};
use tempodb_primitives::{
    BlockNum, EMPTY_ROOT_HASH, Error, H256, PAGE_SIZE, Result, SECTOR_SIZE, crc32c, crc32c_update,
};
use tempodb_r3::{LeafVal, MAX_LEAF_VAL_LEN};

/// Scope key reserved for the canonical Ethereum account trie.
pub const ACCOUNT_SCOPE_KEY: [u8; 32] = [0u8; 32];

const SLAB_MAGIC: [u8; 8] = *b"EVMSLAB1";
const SLAB_VERSION: u32 = 1;
const RECORD_MAGIC: u32 = 0x4D53_554D; // "MSUM"
const FOOTER_MAGIC: u32 = 0x4D46_5452; // "MFTR"
const META_MAGIC: [u8; 8] = *b"EVMMETA1";
const META_VERSION: u32 = 1;

const HEADER_SECTORS: u32 = (PAGE_SIZE / SECTOR_SIZE) as u32; // 8 sectors = 4096 bytes
const RECORD_HEADER_LEN: usize = 16;
const RECORD_PAYLOAD_FIXED_LEN: usize = 136;
const FOOTER_HEADER_LEN: usize = 16;
const FOOTER_ENTRY_LEN: usize = 144;
const FLAG_TOMBSTONE: u16 = 1 << 0;

/// Fixed DMA buffer size per I/O slot (64 KiB, multiple of 4 KiB).
const SLAB_IO_BUF_SIZE: usize = 16 * PAGE_SIZE;
/// Number of registered fixed DMA buffer slots (64 * 64 KiB = 4 MiB).
const SLAB_IO_BUF_COUNT: usize = 64;
/// Maximum simultaneously registered FileId slots in UringIo / PreadIo.
const MAX_OPEN_SLAB_FDS: usize = 16;

/// Compact packed nibble path (up to 64 nibbles in 33 bytes) with exact
/// nibble-lexicographic ordering.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PrefixNibbles {
    packed: [u8; 32],
    len: u8,
}

impl PrefixNibbles {
    pub const EMPTY: Self = Self {
        packed: [0u8; 32],
        len: 0,
    };

    #[inline]
    pub fn from_slice(nibbles: &[u8]) -> Result<Self> {
        if nibbles.len() > 64 {
            return Err(Error::InvalidInput("nibble prefix exceeds 64 nibbles"));
        }
        let mut packed = [0u8; 32];
        for (i, &n) in nibbles.iter().enumerate() {
            if n > 0x0f {
                return Err(Error::InvalidInput("nibble value exceeds 0x0f"));
            }
            if (i & 1) == 0 {
                packed[i >> 1] |= n << 4;
            } else {
                packed[i >> 1] |= n & 0x0f;
            }
        }
        Ok(Self {
            packed,
            len: nibbles.len() as u8,
        })
    }

    #[inline]
    pub fn from_h256_prefix(h: &H256, prefix_len: usize) -> Self {
        let len = prefix_len.min(64);
        let mut packed = [0u8; 32];
        let full_bytes = len >> 1;
        packed[..full_bytes].copy_from_slice(&h.0[..full_bytes]);
        if (len & 1) == 1 {
            packed[full_bytes] = h.0[full_bytes] & 0xf0;
        }
        Self {
            packed,
            len: len as u8,
        }
    }

    #[inline]
    pub fn from_two_nibbles(n0: u8, n1: u8) -> Self {
        let mut packed = [0u8; 32];
        packed[0] = ((n0 & 0x0f) << 4) | (n1 & 0x0f);
        Self { packed, len: 2 }
    }

    #[inline]
    pub fn from_one_nibble(n0: u8) -> Self {
        let mut packed = [0u8; 32];
        packed[0] = (n0 & 0x0f) << 4;
        Self { packed, len: 1 }
    }

    #[inline]
    pub fn from_packed(len: u8, mut packed: [u8; 32]) -> Result<Self> {
        if len > 64 {
            return Err(Error::Corrupt("corrupt nibble prefix len > 64"));
        }
        let full = (len as usize) >> 1;
        if (len & 1) == 1 {
            packed[full] &= 0xf0;
            for b in &mut packed[full + 1..] {
                *b = 0;
            }
        } else {
            for b in &mut packed[full..] {
                *b = 0;
            }
        }
        Ok(Self { packed, len })
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn packed_bytes(&self) -> &[u8; 32] {
        &self.packed
    }

    #[inline]
    pub fn nibble(&self, idx: usize) -> u8 {
        debug_assert!(idx < self.len as usize);
        let b = self.packed[idx >> 1];
        if (idx & 1) == 0 { b >> 4 } else { b & 0x0f }
    }

    #[inline]
    pub fn starts_with(&self, prefix: &Self) -> bool {
        if self.len < prefix.len {
            return false;
        }
        let full = (prefix.len as usize) >> 1;
        if self.packed[..full] != prefix.packed[..full] {
            return false;
        }
        if (prefix.len & 1) == 1 {
            (self.packed[full] & 0xf0) == (prefix.packed[full] & 0xf0)
        } else {
            true
        }
    }

    #[inline]
    pub fn matches_h256(&self, h: &H256) -> bool {
        let full = (self.len as usize) >> 1;
        if h.0[..full] != self.packed[..full] {
            return false;
        }
        if (self.len & 1) == 1 {
            (h.0[full] & 0xf0) == (self.packed[full] & 0xf0)
        } else {
            true
        }
    }

    #[inline]
    pub fn truncate(&self, new_len: usize) -> Self {
        let l = new_len.min(self.len as usize);
        let mut packed = [0u8; 32];
        let full = l >> 1;
        packed[..full].copy_from_slice(&self.packed[..full]);
        if (l & 1) == 1 {
            packed[full] = self.packed[full] & 0xf0;
        }
        Self {
            packed,
            len: l as u8,
        }
    }
}

impl Ord for PrefixNibbles {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        let min_len = self.len.min(other.len) as usize;
        let full = min_len >> 1;
        let c = self.packed[..full].cmp(&other.packed[..full]);
        if c != core::cmp::Ordering::Equal {
            return c;
        }
        if (min_len & 1) == 1 {
            let a = self.packed[full] & 0xf0;
            let b = other.packed[full] & 0xf0;
            if a != b {
                return a.cmp(&b);
            }
        }
        self.len.cmp(&other.len)
    }
}

impl PartialOrd for PrefixNibbles {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl core::fmt::Debug for PrefixNibbles {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "0x[")?;
        for i in 0..self.len() {
            write!(f, "{:x}", self.nibble(i))?;
        }
        write!(f, "]")
    }
}

/// Compact DRAM directory key: (scope_key, prefix_nibbles).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlabDirKey {
    pub scope_key: [u8; 32],
    pub prefix: PrefixNibbles,
}

/// Compact DRAM directory value mapping a subtree prefix to its physical
/// slab file and 512 B sector offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlabLoc {
    pub slab_id: u32,
    pub sector_offset_512b: u32,
    pub sector_count: u32,
    pub root_hash: H256,
    pub inline_len: u8,
    pub inline_bytes: [u8; 32],
    pub leaf_count: u32,
}

/// One MPT subtree / branch summary persisted inside a flat slab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtreeSummary {
    pub scope_key: [u8; 32],
    pub prefix: PrefixNibbles,
    pub root_hash: H256,
    pub inline_len: u8,
    pub inline_bytes: [u8; 32],
    /// 16-bit bitmap of populated child nibbles directly beneath prefix.
    pub child_mask: u16,
    /// Sorted by H256. Empty leaves + EMPTY_ROOT_HASH encodes a durable tombstone.
    pub leaves: Vec<(H256, LeafVal)>,
}

impl SubtreeSummary {
    #[inline]
    pub fn is_tombstone(&self) -> bool {
        self.leaves.is_empty() && self.root_hash == EMPTY_ROOT_HASH
    }

    pub fn tombstone(scope_key: [u8; 32], prefix: PrefixNibbles) -> Self {
        Self {
            scope_key,
            prefix,
            root_hash: EMPTY_ROOT_HASH,
            inline_len: 0,
            inline_bytes: [0u8; 32],
            child_mask: 0,
            leaves: Vec::new(),
        }
    }
}

/// Cold subtree reveal query for batched O_DIRECT reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RevealQuery {
    pub scope_key: [u8; 32],
    pub prefix: PrefixNibbles,
}

/// Checkpoint metadata persisted alongside slab files for instant cold restart
/// without scanning full state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlabCheckpointMeta {
    pub block_num: BlockNum,
    pub block_hash: H256,
    pub state_root: H256,
    /// 16-bit mask of non-empty top-level account trie shards (nibble 0..16).
    pub shard_present_mask: u16,
    /// Exact 32-byte root hash of each top-level account trie shard (ZERO if empty).
    pub shard_roots: [H256; 16],
    /// Ordered list of active immutable slab IDs.
    pub active_slab_ids: Vec<u32>,
}

impl SlabCheckpointMeta {
    pub fn encode(&self) -> Vec<u8> {
        let raw_len = 8 + 4 + 8 + 32 + 32 + 2 + 16 * 32 + 4 + self.active_slab_ids.len() * 4 + 4;
        let aligned_len = raw_len.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let mut buf = vec![0u8; aligned_len];
        let mut pos = 0usize;

        buf[pos..pos + 8].copy_from_slice(&META_MAGIC);
        pos += 8;
        buf[pos..pos + 4].copy_from_slice(&META_VERSION.to_le_bytes());
        pos += 4;
        buf[pos..pos + 8].copy_from_slice(&self.block_num.to_le_bytes());
        pos += 8;
        buf[pos..pos + 32].copy_from_slice(&self.block_hash.0);
        pos += 32;
        buf[pos..pos + 32].copy_from_slice(&self.state_root.0);
        pos += 32;
        buf[pos..pos + 2].copy_from_slice(&self.shard_present_mask.to_le_bytes());
        pos += 2;
        for r in &self.shard_roots {
            buf[pos..pos + 32].copy_from_slice(&r.0);
            pos += 32;
        }
        buf[pos..pos + 4].copy_from_slice(&(self.active_slab_ids.len() as u32).to_le_bytes());
        pos += 4;
        for &id in &self.active_slab_ids {
            buf[pos..pos + 4].copy_from_slice(&id.to_le_bytes());
            pos += 4;
        }
        let crc = crc32c(&buf[..pos]);
        buf[pos..pos + 4].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        let min_len = 8 + 4 + 8 + 32 + 32 + 2 + 16 * 32 + 4 + 4;
        if buf.len() < min_len {
            return Err(Error::Corrupt("merkle checkpoint meta truncated"));
        }
        if buf[0..8] != META_MAGIC {
            return Err(Error::Corrupt("merkle checkpoint meta bad magic"));
        }
        let ver = read_u32_le(buf, 8)?;
        if ver != META_VERSION {
            return Err(Error::Corrupt("merkle checkpoint meta unsupported version"));
        }
        let block_num = read_u64_le(buf, 12)?;
        let mut block_hash = [0u8; 32];
        block_hash.copy_from_slice(&buf[20..52]);
        let mut state_root = [0u8; 32];
        state_root.copy_from_slice(&buf[52..84]);
        let shard_present_mask = read_u16_le(buf, 84)?;
        let mut pos = 86usize;
        let mut shard_roots = [H256::ZERO; 16];
        for r in &mut shard_roots {
            r.0.copy_from_slice(&buf[pos..pos + 32]);
            pos += 32;
        }
        let count = read_u32_le(buf, pos)? as usize;
        pos += 4;
        let need = pos
            .checked_add(
                count
                    .checked_mul(4)
                    .ok_or(Error::Corrupt("meta count overflow"))?,
            )
            .and_then(|v| v.checked_add(4))
            .ok_or(Error::Corrupt("meta len overflow"))?;
        if buf.len() < need {
            return Err(Error::Corrupt("merkle checkpoint meta slab list truncated"));
        }
        let mut active_slab_ids = Vec::with_capacity(count);
        for _ in 0..count {
            active_slab_ids.push(read_u32_le(buf, pos)?);
            pos += 4;
        }
        let expected_crc = read_u32_le(buf, pos)?;
        let actual_crc = crc32c(&buf[..pos]);
        if actual_crc != expected_crc {
            return Err(Error::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        Ok(Self {
            block_num,
            block_hash: H256(block_hash),
            state_root: H256(state_root),
            shard_present_mask,
            shard_roots,
            active_slab_ids,
        })
    }
}

/// Cumulative I/O statistics for a MerkleSlabBackend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MerkleSlabStats {
    pub slabs_written: u64,
    pub summaries_written: u64,
    pub bytes_written: u64,
    pub reveal_batches: u64,
    pub reveal_queries: u64,
    pub summaries_read: u64,
    pub io_ops_submitted: u64,
    pub bytes_read: u64,
}

/// Storage backend for immutable flat Merkle summary slabs and their compact
/// DRAM prefix directory.
pub trait MerkleSlabBackend: core::fmt::Debug {
    /// Sort summaries by (scope_key, prefix), write a new immutable 512 B / 4 KiB
    /// sector-aligned CRC32C slab, and update the compact DRAM directory.
    fn write_slab(&mut self, block_num: BlockNum, summaries: &mut [SubtreeSummary]) -> Result<u32>;

    /// Exact directory lookup for (scope_key, prefix).
    fn lookup_dir(&self, scope_key: &[u8; 32], prefix: PrefixNibbles) -> Option<SlabLoc>;

    /// Total entries currently tracked in the compact DRAM directory.
    fn dir_len(&self) -> usize;

    /// Ordered list of all active immutable slab IDs.
    fn active_slab_ids(&self) -> Vec<u32>;

    /// List all directory entries under scope_key.
    fn list_scope_entries(&self, scope_key: &[u8; 32]) -> Vec<(PrefixNibbles, SlabLoc)>;

    /// Iterate over all directory entries (used during fast cold reopen from footers).
    fn all_dir_entries(&self) -> Vec<(SlabDirKey, SlabLoc)>;

    /// Batched cold reveal: resolves every RevealQuery via the DRAM directory,
    /// coalesces contiguous physical sectors, executes ONE batched read, verifies
    /// CRC32C, and returns matching sorted (H256, LeafVal) leaves per query.
    fn read_batch(&mut self, queries: &[RevealQuery]) -> Result<Vec<Vec<(H256, LeafVal)>>>;

    /// Persist atomic checkpoint metadata.
    fn write_checkpoint_meta(&mut self, meta: &SlabCheckpointMeta) -> Result<()>;

    /// Load checkpoint metadata if present.
    fn read_checkpoint_meta(&self) -> Result<Option<SlabCheckpointMeta>>;

    /// Cumulative slab statistics.
    fn stats(&self) -> MerkleSlabStats;
}

// ============================================================================
// Binary Slab Encoding / Decoding (shared by DiskMerkleSlabs & InMemoryMerkleSlabs)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct FooterEntry {
    scope_key: [u8; 32],
    prefix: PrefixNibbles,
    sector_offset_512b: u32,
    sector_count: u32,
    root_hash: H256,
    inline_len: u8,
    inline_bytes: [u8; 32],
    leaf_count: u32,
    flags: u16,
}

#[derive(Debug, Clone, Copy)]
struct SlabHeader {
    slab_id: u32,
    #[allow(dead_code)]
    block_num: BlockNum,
    record_count: u32,
    index_sector_offset: u32,
    index_sector_count: u32,
    #[allow(dead_code)]
    total_sectors_512b: u32,
}

fn encode_summary_record(summary: &SubtreeSummary, out: &mut Vec<u8>) -> Result<u32> {
    let start = out.len();
    debug_assert!(start.is_multiple_of(SECTOR_SIZE));

    let mut payload_len = RECORD_PAYLOAD_FIXED_LEN;
    for (_, lv) in &summary.leaves {
        payload_len = payload_len
            .checked_add(32 + 1 + lv.len as usize)
            .ok_or(Error::InvalidInput("summary payload size overflow"))?;
    }
    let total_raw = RECORD_HEADER_LEN
        .checked_add(payload_len)
        .ok_or(Error::InvalidInput("summary record size overflow"))?;
    let sector_count = total_raw.div_ceil(SECTOR_SIZE);
    let aligned_bytes = sector_count * SECTOR_SIZE;
    let sector_count_u32 =
        u32::try_from(sector_count).map_err(|_| Error::InvalidInput("sector count exceeds u32"))?;

    out.resize(start + aligned_bytes, 0u8);
    let rec = &mut out[start..start + aligned_bytes];

    rec[0..4].copy_from_slice(&RECORD_MAGIC.to_le_bytes());
    rec[4..8].copy_from_slice(&(payload_len as u32).to_le_bytes());
    rec[8..12].copy_from_slice(&sector_count_u32.to_le_bytes());

    let mut pos = RECORD_HEADER_LEN;
    rec[pos..pos + 32].copy_from_slice(&summary.scope_key);
    pos += 32;
    rec[pos] = summary.prefix.len;
    pos += 1;
    rec[pos..pos + 32].copy_from_slice(summary.prefix.packed_bytes());
    pos += 32;
    rec[pos..pos + 32].copy_from_slice(&summary.root_hash.0);
    pos += 32;
    rec[pos] = summary.inline_len;
    pos += 1;
    rec[pos..pos + 32].copy_from_slice(&summary.inline_bytes);
    pos += 32;
    rec[pos..pos + 2].copy_from_slice(&summary.child_mask.to_le_bytes());
    pos += 2;
    rec[pos..pos + 4].copy_from_slice(&(summary.leaves.len() as u32).to_le_bytes());
    pos += 4;

    for (k, lv) in &summary.leaves {
        rec[pos..pos + 32].copy_from_slice(&k.0);
        pos += 32;
        rec[pos] = lv.len;
        pos += 1;
        let vslice = lv.as_slice();
        rec[pos..pos + vslice.len()].copy_from_slice(vslice);
        pos += vslice.len();
    }
    debug_assert_eq!(pos, RECORD_HEADER_LEN + payload_len);

    let mut crc = crc32c(&rec[0..12]);
    crc = crc32c_update(crc, &rec[RECORD_HEADER_LEN..pos]);
    rec[12..16].copy_from_slice(&crc.to_le_bytes());

    Ok(sector_count_u32)
}

fn decode_summary_record(raw: &[u8]) -> Result<SubtreeSummary> {
    if raw.len() < RECORD_HEADER_LEN + RECORD_PAYLOAD_FIXED_LEN {
        return Err(Error::Corrupt("merkle slab record too short"));
    }
    let magic = read_u32_le(raw, 0)?;
    if magic != RECORD_MAGIC {
        return Err(Error::Corrupt("merkle slab record bad magic"));
    }
    let payload_len = read_u32_le(raw, 4)? as usize;
    let sector_count = read_u32_le(raw, 8)? as usize;
    let expected_crc = read_u32_le(raw, 12)?;

    if payload_len < RECORD_PAYLOAD_FIXED_LEN
        || RECORD_HEADER_LEN + payload_len > raw.len()
        || sector_count * SECTOR_SIZE > raw.len()
    {
        return Err(Error::Corrupt("merkle slab record length out of bounds"));
    }

    let mut actual_crc = crc32c(&raw[0..12]);
    actual_crc = crc32c_update(
        actual_crc,
        &raw[RECORD_HEADER_LEN..RECORD_HEADER_LEN + payload_len],
    );
    if actual_crc != expected_crc {
        return Err(Error::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mut pos = RECORD_HEADER_LEN;
    let mut scope_key = [0u8; 32];
    scope_key.copy_from_slice(&raw[pos..pos + 32]);
    pos += 32;
    let prefix_len = raw[pos];
    pos += 1;
    let mut prefix_packed = [0u8; 32];
    prefix_packed.copy_from_slice(&raw[pos..pos + 32]);
    pos += 32;
    let prefix = PrefixNibbles::from_packed(prefix_len, prefix_packed)?;

    let mut root_hash = [0u8; 32];
    root_hash.copy_from_slice(&raw[pos..pos + 32]);
    pos += 32;
    let inline_len = raw[pos];
    pos += 1;
    if inline_len > 32 {
        return Err(Error::Corrupt("merkle slab inline_len > 32"));
    }
    let mut inline_bytes = [0u8; 32];
    inline_bytes.copy_from_slice(&raw[pos..pos + 32]);
    pos += 32;
    let child_mask = read_u16_le(raw, pos)?;
    pos += 2;
    let leaf_count = read_u32_le(raw, pos)? as usize;
    pos += 4;

    let end = RECORD_HEADER_LEN + payload_len;
    let mut leaves = Vec::with_capacity(leaf_count.min(4096));
    for _ in 0..leaf_count {
        if pos + 33 > end {
            return Err(Error::Corrupt("merkle slab leaf entry truncated"));
        }
        let mut key = [0u8; 32];
        key.copy_from_slice(&raw[pos..pos + 32]);
        pos += 32;
        let vlen = raw[pos] as usize;
        pos += 1;
        if vlen > MAX_LEAF_VAL_LEN || pos + vlen > end {
            return Err(Error::Corrupt("merkle slab leaf value invalid length"));
        }
        let lv = LeafVal::from_slice(&raw[pos..pos + vlen])?;
        pos += vlen;
        leaves.push((H256(key), lv));
    }

    Ok(SubtreeSummary {
        scope_key,
        prefix,
        root_hash: H256(root_hash),
        inline_len,
        inline_bytes,
        child_mask,
        leaves,
    })
}

fn build_slab_bytes(
    slab_id: u32,
    block_num: BlockNum,
    summaries: &mut [SubtreeSummary],
) -> Result<(Vec<u8>, Vec<FooterEntry>)> {
    // Sort summaries canonically by (scope_key, prefix_nibbles).
    summaries.sort_by(|a, b| a.scope_key.cmp(&b.scope_key).then(a.prefix.cmp(&b.prefix)));

    // Pre-reserve 4 KiB header (8 * 512 B sectors).
    let mut buf = vec![0u8; PAGE_SIZE];
    let mut footer_entries = Vec::with_capacity(summaries.len());

    for s in summaries.iter_mut() {
        s.leaves.sort_by_key(|(k, _)| *k);

        let sector_offset = (buf.len() / SECTOR_SIZE) as u32;
        let is_tomb = s.is_tombstone();
        let sector_count = if is_tomb {
            0u32
        } else {
            encode_summary_record(s, &mut buf)?
        };
        footer_entries.push(FooterEntry {
            scope_key: s.scope_key,
            prefix: s.prefix,
            sector_offset_512b: sector_offset,
            sector_count,
            root_hash: s.root_hash,
            inline_len: s.inline_len,
            inline_bytes: s.inline_bytes,
            leaf_count: s.leaves.len() as u32,
            flags: if is_tomb { FLAG_TOMBSTONE } else { 0 },
        });
    }

    // Write sorted footer directory starting at next 512 B sector.
    let index_sector_offset = (buf.len() / SECTOR_SIZE) as u32;
    let footer_raw_len = FOOTER_HEADER_LEN + footer_entries.len() * FOOTER_ENTRY_LEN;
    let index_sector_count = footer_raw_len.div_ceil(SECTOR_SIZE) as u32;
    let footer_start = buf.len();
    buf.resize(
        footer_start + (index_sector_count as usize) * SECTOR_SIZE,
        0u8,
    );

    {
        let fbuf = &mut buf[footer_start..footer_start + footer_raw_len];
        fbuf[0..4].copy_from_slice(&FOOTER_MAGIC.to_le_bytes());
        fbuf[4..8].copy_from_slice(&(footer_entries.len() as u32).to_le_bytes());
        fbuf[8..12].copy_from_slice(&0u32.to_le_bytes());
        let mut pos = FOOTER_HEADER_LEN;
        for e in &footer_entries {
            fbuf[pos..pos + 32].copy_from_slice(&e.scope_key);
            pos += 32;
            fbuf[pos] = e.prefix.len;
            pos += 1;
            fbuf[pos..pos + 32].copy_from_slice(e.prefix.packed_bytes());
            pos += 32;
            fbuf[pos..pos + 4].copy_from_slice(&e.sector_offset_512b.to_le_bytes());
            pos += 4;
            fbuf[pos..pos + 4].copy_from_slice(&e.sector_count.to_le_bytes());
            pos += 4;
            fbuf[pos..pos + 32].copy_from_slice(&e.root_hash.0);
            pos += 32;
            fbuf[pos] = e.inline_len;
            pos += 1;
            fbuf[pos..pos + 32].copy_from_slice(&e.inline_bytes);
            pos += 32;
            fbuf[pos..pos + 4].copy_from_slice(&e.leaf_count.to_le_bytes());
            pos += 4;
            fbuf[pos..pos + 2].copy_from_slice(&e.flags.to_le_bytes());
            pos += 2;
        }
        debug_assert_eq!(pos, footer_raw_len);
        let mut fcrc = crc32c(&fbuf[0..12]);
        fcrc = crc32c_update(fcrc, &fbuf[FOOTER_HEADER_LEN..footer_raw_len]);
        fbuf[12..16].copy_from_slice(&fcrc.to_le_bytes());
    }

    // Pad entire slab file to a 4 KiB page boundary for O_DIRECT compatibility.
    let final_len = buf.len().div_ceil(PAGE_SIZE) * PAGE_SIZE;
    buf.resize(final_len, 0u8);
    let total_sectors_512b = (final_len / SECTOR_SIZE) as u32;

    // Encode 4 KiB slab header with CRC32C.
    buf[0..8].copy_from_slice(&SLAB_MAGIC);
    buf[8..12].copy_from_slice(&SLAB_VERSION.to_le_bytes());
    buf[12..16].copy_from_slice(&slab_id.to_le_bytes());
    buf[16..24].copy_from_slice(&block_num.to_le_bytes());
    buf[24..28].copy_from_slice(&(footer_entries.len() as u32).to_le_bytes());
    buf[28..32].copy_from_slice(&index_sector_offset.to_le_bytes());
    buf[32..36].copy_from_slice(&index_sector_count.to_le_bytes());
    buf[36..40].copy_from_slice(&total_sectors_512b.to_le_bytes());
    let hcrc = crc32c(&buf[0..40]);
    buf[40..44].copy_from_slice(&hcrc.to_le_bytes());

    Ok((buf, footer_entries))
}

fn decode_slab_header(raw: &[u8]) -> Result<SlabHeader> {
    if raw.len() < 44 {
        return Err(Error::Corrupt("merkle slab header truncated"));
    }
    if raw[0..8] != SLAB_MAGIC {
        return Err(Error::Corrupt("merkle slab header bad magic"));
    }
    let version = read_u32_le(raw, 8)?;
    if version != SLAB_VERSION {
        return Err(Error::Corrupt("merkle slab unsupported version"));
    }
    let expected_crc = read_u32_le(raw, 40)?;
    let actual_crc = crc32c(&raw[0..40]);
    if actual_crc != expected_crc {
        return Err(Error::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }
    let slab_id = read_u32_le(raw, 12)?;
    let block_num = read_u64_le(raw, 16)?;
    let record_count = read_u32_le(raw, 24)?;
    let index_sector_offset = read_u32_le(raw, 28)?;
    let index_sector_count = read_u32_le(raw, 32)?;
    let total_sectors_512b = read_u32_le(raw, 36)?;
    if index_sector_offset < HEADER_SECTORS
        || index_sector_offset.saturating_add(index_sector_count) > total_sectors_512b
    {
        return Err(Error::Corrupt("merkle slab header index bounds invalid"));
    }
    Ok(SlabHeader {
        slab_id,
        block_num,
        record_count,
        index_sector_offset,
        index_sector_count,
        total_sectors_512b,
    })
}

fn decode_footer_entries(raw: &[u8], expected_count: u32) -> Result<Vec<FooterEntry>> {
    if raw.len() < FOOTER_HEADER_LEN {
        return Err(Error::Corrupt("merkle slab footer truncated"));
    }
    let magic = read_u32_le(raw, 0)?;
    if magic != FOOTER_MAGIC {
        return Err(Error::Corrupt("merkle slab footer bad magic"));
    }
    let count = read_u32_le(raw, 4)?;
    if count != expected_count {
        return Err(Error::Corrupt("merkle slab footer count mismatch"));
    }
    let expected_crc = read_u32_le(raw, 12)?;
    let footer_raw_len = FOOTER_HEADER_LEN
        .checked_add(
            (count as usize)
                .checked_mul(FOOTER_ENTRY_LEN)
                .ok_or(Error::Corrupt("footer overflow"))?,
        )
        .ok_or(Error::Corrupt("footer len overflow"))?;
    if raw.len() < footer_raw_len {
        return Err(Error::Corrupt("merkle slab footer entries truncated"));
    }
    let mut actual_crc = crc32c(&raw[0..12]);
    actual_crc = crc32c_update(actual_crc, &raw[FOOTER_HEADER_LEN..footer_raw_len]);
    if actual_crc != expected_crc {
        return Err(Error::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mut out = Vec::with_capacity(count as usize);
    let mut pos = FOOTER_HEADER_LEN;
    for _ in 0..count {
        let mut scope_key = [0u8; 32];
        scope_key.copy_from_slice(&raw[pos..pos + 32]);
        pos += 32;
        let prefix_len = raw[pos];
        pos += 1;
        let mut prefix_packed = [0u8; 32];
        prefix_packed.copy_from_slice(&raw[pos..pos + 32]);
        pos += 32;
        let prefix = PrefixNibbles::from_packed(prefix_len, prefix_packed)?;
        let sector_offset_512b = read_u32_le(raw, pos)?;
        pos += 4;
        let sector_count = read_u32_le(raw, pos)?;
        pos += 4;
        let mut root_hash = [0u8; 32];
        root_hash.copy_from_slice(&raw[pos..pos + 32]);
        pos += 32;
        let inline_len = raw[pos];
        pos += 1;
        let mut inline_bytes = [0u8; 32];
        inline_bytes.copy_from_slice(&raw[pos..pos + 32]);
        pos += 32;
        let leaf_count = read_u32_le(raw, pos)?;
        pos += 4;
        let flags = read_u16_le(raw, pos)?;
        pos += 2;
        out.push(FooterEntry {
            scope_key,
            prefix,
            sector_offset_512b,
            sector_count,
            root_hash: H256(root_hash),
            inline_len,
            inline_bytes,
            leaf_count,
            flags,
        });
    }
    Ok(out)
}

/// Apply footer entries from slab_id into the compact DRAM directory.
fn apply_footer_to_dir(
    dir: &mut BTreeMap<SlabDirKey, SlabLoc>,
    slab_id: u32,
    entries: &[FooterEntry],
) {
    for e in entries {
        let key = SlabDirKey {
            scope_key: e.scope_key,
            prefix: e.prefix,
        };
        if (e.flags & FLAG_TOMBSTONE) != 0 {
            let to_remove: Vec<SlabDirKey> = dir
                .range(key..)
                .take_while(|(k, _)| k.scope_key == e.scope_key && k.prefix.starts_with(&e.prefix))
                .map(|(k, _)| *k)
                .collect();
            for rk in to_remove {
                dir.remove(&rk);
            }
        } else {
            if e.prefix.is_empty() {
                let to_remove: Vec<SlabDirKey> = dir
                    .range(key..)
                    .take_while(|(k, _)| k.scope_key == e.scope_key)
                    .map(|(k, _)| *k)
                    .collect();
                for rk in to_remove {
                    dir.remove(&rk);
                }
            } else {
                let root_key = SlabDirKey {
                    scope_key: e.scope_key,
                    prefix: PrefixNibbles::EMPTY,
                };
                dir.remove(&root_key);
            }
            dir.insert(
                key,
                SlabLoc {
                    slab_id,
                    sector_offset_512b: e.sector_offset_512b,
                    sector_count: e.sector_count,
                    root_hash: e.root_hash,
                    inline_len: e.inline_len,
                    inline_bytes: e.inline_bytes,
                    leaf_count: e.leaf_count,
                },
            );
        }
    }
}

/// Resolve a RevealQuery against the compact DRAM directory.
/// Finds an exact match, a covering ancestor prefix, or all covered descendant prefixes.
fn resolve_query_locs(
    dir: &BTreeMap<SlabDirKey, SlabLoc>,
    q: &RevealQuery,
) -> Vec<(SlabDirKey, SlabLoc)> {
    let exact_key = SlabDirKey {
        scope_key: q.scope_key,
        prefix: q.prefix,
    };
    if let Some(&loc) = dir.get(&exact_key) {
        return vec![(exact_key, loc)];
    }

    let mut plen = q.prefix.len();
    while plen > 0 {
        plen -= 1;
        let anc = SlabDirKey {
            scope_key: q.scope_key,
            prefix: q.prefix.truncate(plen),
        };
        if let Some(&loc) = dir.get(&anc) {
            return vec![(anc, loc)];
        }
    }

    dir.range(exact_key..)
        .take_while(|(k, _)| k.scope_key == q.scope_key && k.prefix.starts_with(&q.prefix))
        .map(|(k, v)| (*k, *v))
        .collect()
}

// ============================================================================
// InMemoryMerkleSlabs (for Deterministic Simulation Testing / unit tests)
// ============================================================================

/// Deterministic in-memory implementation of MerkleSlabBackend using the exact
/// same 512 B / 4 KiB binary slab encoding and CRC32C checks as DiskMerkleSlabs.
#[derive(Debug, Default)]
pub struct InMemoryMerkleSlabs {
    slabs: BTreeMap<u32, Vec<u8>>,
    directory: BTreeMap<SlabDirKey, SlabLoc>,
    next_slab_id: u32,
    checkpoint_meta: Option<Vec<u8>>,
    stats: MerkleSlabStats,
}

impl InMemoryMerkleSlabs {
    pub fn new() -> Self {
        Self {
            slabs: BTreeMap::new(),
            directory: BTreeMap::new(),
            next_slab_id: 1,
            checkpoint_meta: None,
            stats: MerkleSlabStats::default(),
        }
    }

    /// Reconstruct directory solely from immutable slab footers (mirrors cold disk reopen).
    pub fn reopen_from_existing(&self) -> Result<Self> {
        let mut directory = BTreeMap::new();
        for (&slab_id, bytes) in &self.slabs {
            let hdr = decode_slab_header(bytes)?;
            let f_off = (hdr.index_sector_offset as usize) * SECTOR_SIZE;
            let f_len = (hdr.index_sector_count as usize) * SECTOR_SIZE;
            if f_off + f_len > bytes.len() {
                return Err(Error::Corrupt("in-memory slab footer out of bounds"));
            }
            let entries = decode_footer_entries(&bytes[f_off..f_off + f_len], hdr.record_count)?;
            apply_footer_to_dir(&mut directory, slab_id, &entries);
        }
        Ok(Self {
            slabs: self.slabs.clone(),
            directory,
            next_slab_id: self.next_slab_id,
            checkpoint_meta: self.checkpoint_meta.clone(),
            stats: MerkleSlabStats::default(),
        })
    }

    /// Expose raw slab bytes for corruption / fault-injection DST tests.
    pub fn slab_bytes_mut(&mut self, slab_id: u32) -> Option<&mut Vec<u8>> {
        self.slabs.get_mut(&slab_id)
    }
}

impl MerkleSlabBackend for InMemoryMerkleSlabs {
    fn write_slab(&mut self, block_num: BlockNum, summaries: &mut [SubtreeSummary]) -> Result<u32> {
        if summaries.is_empty() {
            return Ok(self.next_slab_id.saturating_sub(1));
        }
        let slab_id = self.next_slab_id;
        let (bytes, footer_entries) = build_slab_bytes(slab_id, block_num, summaries)?;
        let byte_len = bytes.len() as u64;
        apply_footer_to_dir(&mut self.directory, slab_id, &footer_entries);
        self.slabs.insert(slab_id, bytes);
        self.next_slab_id += 1;

        self.stats.slabs_written += 1;
        self.stats.summaries_written += summaries.len() as u64;
        self.stats.bytes_written += byte_len;
        Ok(slab_id)
    }

    fn lookup_dir(&self, scope_key: &[u8; 32], prefix: PrefixNibbles) -> Option<SlabLoc> {
        self.directory
            .get(&SlabDirKey {
                scope_key: *scope_key,
                prefix,
            })
            .copied()
    }

    fn dir_len(&self) -> usize {
        self.directory.len()
    }

    fn active_slab_ids(&self) -> Vec<u32> {
        self.slabs.keys().copied().collect()
    }

    fn list_scope_entries(&self, scope_key: &[u8; 32]) -> Vec<(PrefixNibbles, SlabLoc)> {
        let start = SlabDirKey {
            scope_key: *scope_key,
            prefix: PrefixNibbles::EMPTY,
        };
        self.directory
            .range(start..)
            .take_while(|(k, _)| k.scope_key == *scope_key)
            .map(|(k, v)| (k.prefix, *v))
            .collect()
    }

    fn all_dir_entries(&self) -> Vec<(SlabDirKey, SlabLoc)> {
        self.directory.iter().map(|(k, v)| (*k, *v)).collect()
    }

    fn read_batch(&mut self, queries: &[RevealQuery]) -> Result<Vec<Vec<(H256, LeafVal)>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        self.stats.reveal_batches += 1;
        self.stats.reveal_queries += queries.len() as u64;

        let mut per_query_locs: Vec<Vec<(SlabDirKey, SlabLoc)>> = Vec::with_capacity(queries.len());
        let mut unique_locs: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for q in queries {
            let locs = resolve_query_locs(&self.directory, q);
            for &(_, loc) in &locs {
                if loc.sector_count > 0 {
                    unique_locs.insert((loc.slab_id, loc.sector_offset_512b), loc.sector_count);
                }
            }
            per_query_locs.push(locs);
        }

        let mut decoded: BTreeMap<(u32, u32), SubtreeSummary> = BTreeMap::new();
        for (&(slab_id, sector_off), &sector_cnt) in &unique_locs {
            let slab = self.slabs.get(&slab_id).ok_or(Error::NotFound)?;
            let off = (sector_off as usize) * SECTOR_SIZE;
            let len = (sector_cnt as usize) * SECTOR_SIZE;
            if off + len > slab.len() {
                return Err(Error::OutOfBounds {
                    offset: off as u64,
                    len,
                });
            }
            let summary = decode_summary_record(&slab[off..off + len])?;
            self.stats.summaries_read += 1;
            self.stats.io_ops_submitted += 1;
            self.stats.bytes_read += len as u64;
            decoded.insert((slab_id, sector_off), summary);
        }

        let mut results = Vec::with_capacity(queries.len());
        for (q, locs) in queries.iter().zip(per_query_locs.iter()) {
            let mut leaves = Vec::new();
            for &(_, loc) in locs {
                if let Some(summary) = decoded.get(&(loc.slab_id, loc.sector_offset_512b)) {
                    for &(k, v) in &summary.leaves {
                        if q.prefix.matches_h256(&k) {
                            leaves.push((k, v));
                        }
                    }
                }
            }
            leaves.sort_by_key(|(k, _)| *k);
            results.push(leaves);
        }
        Ok(results)
    }

    fn write_checkpoint_meta(&mut self, meta: &SlabCheckpointMeta) -> Result<()> {
        self.checkpoint_meta = Some(meta.encode());
        Ok(())
    }

    fn read_checkpoint_meta(&self) -> Result<Option<SlabCheckpointMeta>> {
        match &self.checkpoint_meta {
            Some(b) => Ok(Some(SlabCheckpointMeta::decode(b)?)),
            None => Ok(None),
        }
    }

    fn stats(&self) -> MerkleSlabStats {
        self.stats
    }
}

// ============================================================================
// DiskMerkleSlabs (Production O_DIRECT UringIo / PreadIo backend)
// ============================================================================

#[derive(Debug)]
enum SlabIo {
    #[cfg(target_os = "linux")]
    Uring(Box<UringIo>),
    Pread(PreadIo),
}

impl SlabIo {
    fn open_best() -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let cfg = UringConfig {
                sq_entries: 128,
                buf_count: SLAB_IO_BUF_COUNT,
                buf_size: SLAB_IO_BUF_SIZE,
                o_direct: true,
                register_buffers: true,
                register_files: true,
            };
            if let Ok(u) = UringIo::new(cfg) {
                return Ok(Self::Uring(Box::new(u)));
            }
        }
        Self::open_pread()
    }

    fn open_pread() -> Result<Self> {
        Ok(Self::Pread(PreadIo::new(
            SLAB_IO_BUF_COUNT,
            SLAB_IO_BUF_SIZE,
        )?))
    }

    #[cfg(target_os = "linux")]
    fn open_uring() -> Result<Self> {
        let cfg = UringConfig {
            sq_entries: 128,
            buf_count: SLAB_IO_BUF_COUNT,
            buf_size: SLAB_IO_BUF_SIZE,
            o_direct: true,
            register_buffers: true,
            register_files: true,
        };
        Ok(Self::Uring(Box::new(UringIo::new(cfg)?)))
    }

    fn open_file(&mut self, slot: FileId, path: &Path) -> Result<()> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Uring(u) => u.open_file(slot, path, 0, false, false),
            Self::Pread(p) => p.open_file(slot, path, 0),
        }
    }

    #[inline]
    fn buf_count(&self) -> usize {
        match self {
            #[cfg(target_os = "linux")]
            Self::Uring(u) => u.buf_count(),
            Self::Pread(p) => p.buf_count(),
        }
    }

    #[inline]
    fn buf_size(&self) -> usize {
        match self {
            #[cfg(target_os = "linux")]
            Self::Uring(u) => u.buf_size(),
            Self::Pread(p) => p.buf_size(),
        }
    }

    #[inline]
    fn buf(&self, idx: u16) -> &[u8] {
        match self {
            #[cfg(target_os = "linux")]
            Self::Uring(u) => u.buf(idx),
            Self::Pread(p) => p.buf(idx),
        }
    }

    fn submit_and_wait(&mut self, ops: &[IoOp], out: &mut [Completion]) -> Result<usize> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Uring(u) => u.submit_and_wait(ops, out),
            Self::Pread(p) => p.submit_and_wait(ops, out),
        }
    }
}

/// Coalesced physical sector read span within a single slab file.
#[derive(Debug, Clone, Copy)]
struct CoalescedSpan {
    slab_id: u32,
    start_sector: u32,
    sector_count: u32,
}

/// Production immutable flat Merkle summary slab store using UringIo (O_DIRECT)
/// with automatic PreadIo fallback.
#[derive(Debug)]
pub struct DiskMerkleSlabs {
    dir: PathBuf,
    io: SlabIo,
    open_slots: [Option<(u32, u64)>; MAX_OPEN_SLAB_FDS],
    lru_clock: u64,
    slab_ids: Vec<u32>,
    next_slab_id: u32,
    directory: BTreeMap<SlabDirKey, SlabLoc>,
    stats: MerkleSlabStats,
}

impl DiskMerkleSlabs {
    /// Open or create a flat Merkle slab directory using the best available I/O engine
    /// (UringIo with O_DIRECT on Linux, falling back to PreadIo).
    pub fn open(dir: &Path) -> Result<Self> {
        let io = SlabIo::open_best()?;
        Self::open_with_io(dir, io)
    }

    /// Open using explicit PreadIo engine.
    pub fn open_with_pread(dir: &Path) -> Result<Self> {
        let io = SlabIo::open_pread()?;
        Self::open_with_io(dir, io)
    }

    /// Open using explicit Linux UringIo (O_DIRECT) engine.
    #[cfg(target_os = "linux")]
    pub fn open_with_uring(dir: &Path) -> Result<Self> {
        let io = SlabIo::open_uring()?;
        Self::open_with_io(dir, io)
    }

    fn open_with_io(dir: &Path, io: SlabIo) -> Result<Self> {
        fs::create_dir_all(dir).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "DiskMerkleSlabs::create_dir_all",
        })?;

        let mut store = Self {
            dir: dir.to_path_buf(),
            io,
            open_slots: [None; MAX_OPEN_SLAB_FDS],
            lru_clock: 0,
            slab_ids: Vec::new(),
            next_slab_id: 1,
            directory: BTreeMap::new(),
            stats: MerkleSlabStats::default(),
        };

        let discovered = discover_slab_ids(dir)?;
        for slab_id in discovered {
            store.load_slab_footer_into_dir(slab_id)?;
            store.slab_ids.push(slab_id);
            if slab_id >= store.next_slab_id {
                store.next_slab_id = slab_id + 1;
            }
        }
        Ok(store)
    }

    /// Reopen strictly the slab IDs named in meta.active_slab_ids (fast cold restart).
    pub fn reopen_from_meta(dir: &Path, meta: &SlabCheckpointMeta) -> Result<Self> {
        let io = SlabIo::open_best()?;
        Self::reopen_from_meta_with_io(dir, meta, io)
    }

    pub fn reopen_from_meta_with_pread(dir: &Path, meta: &SlabCheckpointMeta) -> Result<Self> {
        let io = SlabIo::open_pread()?;
        Self::reopen_from_meta_with_io(dir, meta, io)
    }

    fn reopen_from_meta_with_io(dir: &Path, meta: &SlabCheckpointMeta, io: SlabIo) -> Result<Self> {
        let mut store = Self {
            dir: dir.to_path_buf(),
            io,
            open_slots: [None; MAX_OPEN_SLAB_FDS],
            lru_clock: 0,
            slab_ids: Vec::with_capacity(meta.active_slab_ids.len()),
            next_slab_id: 1,
            directory: BTreeMap::new(),
            stats: MerkleSlabStats::default(),
        };
        for &slab_id in &meta.active_slab_ids {
            store.load_slab_footer_into_dir(slab_id)?;
            store.slab_ids.push(slab_id);
            if slab_id >= store.next_slab_id {
                store.next_slab_id = slab_id + 1;
            }
        }
        Ok(store)
    }

    /// Load checkpoint metadata directly from `dir/merkle_meta.bin` without opening slab files.
    pub fn load_checkpoint_meta(dir: &Path) -> Result<Option<SlabCheckpointMeta>> {
        let path = dir.join("merkle_meta.bin");
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(&path).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "DiskMerkleSlabs::load_checkpoint_meta",
        })?;
        Ok(Some(SlabCheckpointMeta::decode(&bytes)?))
    }

    pub fn dir_path(&self) -> &Path {
        &self.dir
    }

    /// Returns true when backed by Linux UringIo.
    pub fn is_uring(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            matches!(self.io, SlabIo::Uring(_))
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    fn slab_path(&self, slab_id: u32) -> PathBuf {
        self.dir.join(format!("merkle_slab_{slab_id:08}.slab"))
    }

    fn meta_path(&self) -> PathBuf {
        self.dir.join("merkle_meta.bin")
    }

    fn load_slab_footer_into_dir(&mut self, slab_id: u32) -> Result<()> {
        let path = self.slab_path(slab_id);
        let mut f = File::open(&path).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(2),
            context: "DiskMerkleSlabs::open_footer",
        })?;
        let mut hdr_buf = [0u8; PAGE_SIZE];
        f.read_exact(&mut hdr_buf).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "DiskMerkleSlabs::read_header",
        })?;
        let hdr = decode_slab_header(&hdr_buf)?;
        if hdr.slab_id != slab_id {
            return Err(Error::Corrupt("merkle slab_id header mismatch"));
        }

        let footer_off = (hdr.index_sector_offset as u64) * (SECTOR_SIZE as u64);
        let footer_len = (hdr.index_sector_count as usize) * SECTOR_SIZE;
        let mut footer_buf = vec![0u8; footer_len];
        f.read_exact_at(&mut footer_buf, footer_off)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "DiskMerkleSlabs::read_footer",
            })?;
        let entries = decode_footer_entries(&footer_buf, hdr.record_count)?;
        apply_footer_to_dir(&mut self.directory, slab_id, &entries);
        Ok(())
    }

    /// Ensure slab_id is open in one of the 16 IoEngine fixed file slots.
    fn ensure_slab_open(&mut self, slab_id: u32, pinned: &[u32]) -> Result<FileId> {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        let now = self.lru_clock;
        for (i, slot) in self.open_slots.iter_mut().enumerate() {
            if let Some((sid, ts)) = slot
                && *sid == slab_id
            {
                *ts = now;
                return Ok(FileId(i as u16));
            }
        }
        let mut victim = None;
        let mut oldest_ts = u64::MAX;
        for (i, slot) in self.open_slots.iter().enumerate() {
            match slot {
                None => {
                    victim = Some(i);
                    break;
                }
                Some((sid, ts)) => {
                    if !pinned.contains(sid) && *ts < oldest_ts {
                        oldest_ts = *ts;
                        victim = Some(i);
                    }
                }
            }
        }
        let slot_idx = victim.ok_or(Error::InvalidConfig("no free slab FileId slot"))?;
        let path = self.slab_path(slab_id);
        let fid = FileId(slot_idx as u16);
        self.io.open_file(fid, &path)?;
        self.open_slots[slot_idx] = Some((slab_id, now));
        Ok(fid)
    }

    /// Execute coalesced physical spans in ONE IoEngine::submit_and_wait call per wave.
    fn execute_spans(&mut self, spans: &[CoalescedSpan]) -> Result<BTreeMap<(u32, u32), Vec<u8>>> {
        let mut span_bytes: BTreeMap<(u32, u32), Vec<u8>> = BTreeMap::new();
        if spans.is_empty() {
            return Ok(span_bytes);
        }

        let max_bufs = self.io.buf_count();
        let buf_size = self.io.buf_size();
        let sectors_per_buf = (buf_size / SECTOR_SIZE) as u32;

        let mut idx = 0usize;
        while idx < spans.len() {
            let mut wave_slabs: Vec<u32> = Vec::new();
            let mut ops: Vec<IoOp> = Vec::new();
            let mut op_meta: Vec<(usize, usize, usize, u16)> = Vec::new();
            let wave_start = idx;

            while idx < spans.len() {
                let sp = spans[idx];
                let need_bufs = sp.sector_count.div_ceil(sectors_per_buf) as usize;
                let slab_new = !wave_slabs.contains(&sp.slab_id);
                if (!ops.is_empty() && ops.len() + need_bufs > max_bufs)
                    || (slab_new && wave_slabs.len() >= MAX_OPEN_SLAB_FDS)
                {
                    break;
                }
                if slab_new {
                    wave_slabs.push(sp.slab_id);
                }
                let fid = self.ensure_slab_open(sp.slab_id, &wave_slabs)?;

                let mut rem_sectors = sp.sector_count;
                let mut cur_sector = sp.start_sector;
                let mut dst_off = 0usize;
                while rem_sectors > 0 {
                    if ops.len() >= max_bufs {
                        let mut cqes = vec![Completion { id: 0, res: 0 }; ops.len()];
                        let n = self.io.submit_and_wait(&ops, &mut cqes)?;
                        self.stats.io_ops_submitted += n as u64;
                        check_and_copy_cqes(
                            &self.io,
                            &ops,
                            &cqes[..n],
                            &op_meta,
                            spans,
                            &mut span_bytes,
                            &mut self.stats,
                        )?;
                        ops.clear();
                        op_meta.clear();
                    }
                    let take_sectors = rem_sectors.min(sectors_per_buf);
                    let byte_len = (take_sectors as usize) * SECTOR_SIZE;
                    let file_off = (cur_sector as u64) * (SECTOR_SIZE as u64);
                    let buf_idx = ops.len() as u16;
                    let op_id = ops.len() as u64;
                    ops.push(IoOp::read(op_id, fid, file_off, byte_len as u32, buf_idx));
                    op_meta.push((idx, dst_off, byte_len, buf_idx));
                    cur_sector += take_sectors;
                    rem_sectors -= take_sectors;
                    dst_off += byte_len;
                }
                idx += 1;
            }

            if !ops.is_empty() {
                let mut cqes = vec![Completion { id: 0, res: 0 }; ops.len()];
                let n = self.io.submit_and_wait(&ops, &mut cqes)?;
                self.stats.io_ops_submitted += n as u64;
                check_and_copy_cqes(
                    &self.io,
                    &ops,
                    &cqes[..n],
                    &op_meta,
                    spans,
                    &mut span_bytes,
                    &mut self.stats,
                )?;
            }
            debug_assert!(idx > wave_start);
        }

        Ok(span_bytes)
    }
}

fn check_and_copy_cqes(
    io: &SlabIo,
    ops: &[IoOp],
    cqes: &[Completion],
    op_meta: &[(usize, usize, usize, u16)],
    spans: &[CoalescedSpan],
    span_bytes: &mut BTreeMap<(u32, u32), Vec<u8>>,
    stats: &mut MerkleSlabStats,
) -> Result<()> {
    if cqes.len() != ops.len() {
        return Err(Error::Io {
            errno: 5,
            context: "DiskMerkleSlabs::submit_and_wait incomplete batch",
        });
    }
    for cqe in cqes {
        let op_idx = cqe.id as usize;
        if op_idx >= ops.len() {
            return Err(Error::Corrupt("invalid completion op_id"));
        }
        if cqe.res < 0 {
            return Err(Error::Io {
                errno: -cqe.res,
                context: "DiskMerkleSlabs::read_batch",
            });
        }
        let expected_len = ops[op_idx].len as i32;
        if cqe.res != expected_len {
            return Err(Error::Io {
                errno: 5,
                context: "DiskMerkleSlabs::read_batch short read",
            });
        }
        let (span_idx, dst_off, len, buf_idx) = op_meta[op_idx];
        let sp = spans[span_idx];
        let total_len = (sp.sector_count as usize) * SECTOR_SIZE;
        let entry = span_bytes
            .entry((sp.slab_id, sp.start_sector))
            .or_insert_with(|| vec![0u8; total_len]);
        entry[dst_off..dst_off + len].copy_from_slice(&io.buf(buf_idx)[..len]);
        stats.bytes_read += len as u64;
    }
    Ok(())
}

impl MerkleSlabBackend for DiskMerkleSlabs {
    fn write_slab(&mut self, block_num: BlockNum, summaries: &mut [SubtreeSummary]) -> Result<u32> {
        if summaries.is_empty() {
            return Ok(self.next_slab_id.saturating_sub(1));
        }
        let slab_id = self.next_slab_id;
        let (bytes, footer_entries) = build_slab_bytes(slab_id, block_num, summaries)?;
        let final_path = self.slab_path(slab_id);
        let tmp_path = self.dir.join(format!("merkle_slab_{slab_id:08}.slab.tmp"));

        atomic_write_synced(&tmp_path, &final_path, &bytes)?;

        apply_footer_to_dir(&mut self.directory, slab_id, &footer_entries);
        self.slab_ids.push(slab_id);
        self.next_slab_id += 1;

        self.stats.slabs_written += 1;
        self.stats.summaries_written += summaries.len() as u64;
        self.stats.bytes_written += bytes.len() as u64;
        Ok(slab_id)
    }

    fn lookup_dir(&self, scope_key: &[u8; 32], prefix: PrefixNibbles) -> Option<SlabLoc> {
        self.directory
            .get(&SlabDirKey {
                scope_key: *scope_key,
                prefix,
            })
            .copied()
    }

    fn dir_len(&self) -> usize {
        self.directory.len()
    }

    fn active_slab_ids(&self) -> Vec<u32> {
        self.slab_ids.clone()
    }

    fn list_scope_entries(&self, scope_key: &[u8; 32]) -> Vec<(PrefixNibbles, SlabLoc)> {
        let start = SlabDirKey {
            scope_key: *scope_key,
            prefix: PrefixNibbles::EMPTY,
        };
        self.directory
            .range(start..)
            .take_while(|(k, _)| k.scope_key == *scope_key)
            .map(|(k, v)| (k.prefix, *v))
            .collect()
    }

    fn all_dir_entries(&self) -> Vec<(SlabDirKey, SlabLoc)> {
        self.directory.iter().map(|(k, v)| (*k, *v)).collect()
    }

    fn read_batch(&mut self, queries: &[RevealQuery]) -> Result<Vec<Vec<(H256, LeafVal)>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        self.stats.reveal_batches += 1;
        self.stats.reveal_queries += queries.len() as u64;

        let mut per_query_locs: Vec<Vec<(SlabDirKey, SlabLoc)>> = Vec::with_capacity(queries.len());
        let mut unique_locs: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for q in queries {
            let locs = resolve_query_locs(&self.directory, q);
            for &(_, loc) in &locs {
                if loc.sector_count > 0 {
                    unique_locs.insert((loc.slab_id, loc.sector_offset_512b), loc.sector_count);
                }
            }
            per_query_locs.push(locs);
        }

        let max_coalesce_sectors = (self.io.buf_size() / SECTOR_SIZE) as u32;
        let mut spans: Vec<CoalescedSpan> = Vec::new();
        let mut loc_to_span: BTreeMap<(u32, u32), (u32, usize, usize)> = BTreeMap::new();

        for (&(slab_id, sec_off), &sec_cnt) in &unique_locs {
            let merged = if let Some(last) = spans.last_mut() {
                let last_end = last.start_sector + last.sector_count;
                let new_end = (sec_off + sec_cnt).max(last_end);
                if last.slab_id == slab_id
                    && sec_off <= last_end
                    && (new_end - last.start_sector) <= max_coalesce_sectors
                {
                    let rel_byte_off = ((sec_off - last.start_sector) as usize) * SECTOR_SIZE;
                    let byte_len = (sec_cnt as usize) * SECTOR_SIZE;
                    last.sector_count = new_end - last.start_sector;
                    loc_to_span.insert(
                        (slab_id, sec_off),
                        (last.start_sector, rel_byte_off, byte_len),
                    );
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !merged {
                spans.push(CoalescedSpan {
                    slab_id,
                    start_sector: sec_off,
                    sector_count: sec_cnt,
                });
                loc_to_span.insert(
                    (slab_id, sec_off),
                    (sec_off, 0, (sec_cnt as usize) * SECTOR_SIZE),
                );
            }
        }

        let span_data = self.execute_spans(&spans)?;

        let mut decoded: BTreeMap<(u32, u32), SubtreeSummary> = BTreeMap::new();
        for (&(slab_id, sec_off), &(span_start, rel_off, byte_len)) in &loc_to_span {
            let raw_span = span_data
                .get(&(slab_id, span_start))
                .ok_or(Error::Corrupt("missing span data after batched read"))?;
            if rel_off + byte_len > raw_span.len() {
                return Err(Error::Corrupt("record slice exceeds coalesced span"));
            }
            let summary = decode_summary_record(&raw_span[rel_off..rel_off + byte_len])?;
            self.stats.summaries_read += 1;
            decoded.insert((slab_id, sec_off), summary);
        }

        let mut results = Vec::with_capacity(queries.len());
        for (q, locs) in queries.iter().zip(per_query_locs.iter()) {
            let mut leaves = Vec::new();
            for &(_, loc) in locs {
                if let Some(summary) = decoded.get(&(loc.slab_id, loc.sector_offset_512b)) {
                    for &(k, v) in &summary.leaves {
                        if q.prefix.matches_h256(&k) {
                            leaves.push((k, v));
                        }
                    }
                }
            }
            leaves.sort_by_key(|(k, _)| *k);
            results.push(leaves);
        }
        Ok(results)
    }

    fn write_checkpoint_meta(&mut self, meta: &SlabCheckpointMeta) -> Result<()> {
        let bytes = meta.encode();
        let final_path = self.meta_path();
        let tmp_path = self.dir.join("merkle_meta.bin.tmp");
        atomic_write_synced(&tmp_path, &final_path, &bytes)
    }

    fn read_checkpoint_meta(&self) -> Result<Option<SlabCheckpointMeta>> {
        let path = self.meta_path();
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(&path).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "DiskMerkleSlabs::read_checkpoint_meta",
        })?;
        Ok(Some(SlabCheckpointMeta::decode(&bytes)?))
    }

    fn stats(&self) -> MerkleSlabStats {
        self.stats
    }
}

fn atomic_write_synced(tmp_path: &Path, final_path: &Path, bytes: &[u8]) -> Result<()> {
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(tmp_path)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "merkle_slab::open_tmp",
            })?;
        f.write_all(bytes).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "merkle_slab::write_tmp",
        })?;
        f.sync_data().map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "merkle_slab::sync_tmp",
        })?;
    }
    fs::rename(tmp_path, final_path).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "merkle_slab::rename",
    })?;
    Ok(())
}

fn discover_slab_ids(dir: &Path) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    let entries = fs::read_dir(dir).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "DiskMerkleSlabs::read_dir",
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "DiskMerkleSlabs::read_dir_entry",
        })?;
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if let Some(rest) = s.strip_prefix("merkle_slab_")
            && let Some(num_str) = rest.strip_suffix(".slab")
            && let Ok(id) = num_str.parse::<u32>()
        {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    Ok(ids)
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16> {
    let s = buf
        .get(off..off + 2)
        .ok_or(Error::Corrupt("u16 read out of bounds"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let s = buf
        .get(off..off + 4)
        .ok_or(Error::Corrupt("u32 read out of bounds"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    let s = buf
        .get(off..off + 8)
        .ok_or(Error::Corrupt("u64 read out of bounds"))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}
