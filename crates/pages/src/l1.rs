use core::sync::atomic::{AtomicU64, Ordering};
use tempodb_primitives::{
    EXPIRY_IMMORTAL, Error, H256, PAGE_SIZE, Refusal, Result, SUBPAGE_SIZE, crc32c_update,
    fast_hash64,
};

pub const L1_BLOCK_MAGIC: [u8; 4] = *b"TL1B";
pub const L1_BLOCK_HEADER_LEN: usize = 32;
pub const L1_RECORD_FIXED_LEN: usize = 70;
pub const L1_RECORD_MAX_LEN: usize = L1_RECORD_FIXED_LEN + 32;

pub const SUBPAGE_MAGIC: [u8; 4] = *b"TSP1";
pub const SUBPAGE_HEADER_LEN: usize = 16;

const BLOOM_SEED_1: u64 = 0x9e37_79b9_7f4a_7c15;
const BLOOM_SEED_2: u64 = 0xbf58_476d_1ce4_e5b9;
const BLOOM_BITS_PER_KEY: usize = 10;

/// Compact delta record for L1 sorted runs and 512 B sub-page mini-buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L1Record {
    pub owner: H256,
    pub key: H256,
    pub value: [u8; 32],
    pub value_len: u8,
    pub is_delete: bool,
    pub expiry_epoch: u32,
}

impl L1Record {
    #[inline]
    pub const fn new_put(
        owner: H256,
        key: H256,
        value: [u8; 32],
        value_len: u8,
        expiry_epoch: u32,
    ) -> Self {
        Self {
            owner,
            key,
            value,
            value_len,
            is_delete: false,
            expiry_epoch,
        }
    }

    #[inline]
    pub const fn new_delete(owner: H256, key: H256, expiry_epoch: u32) -> Self {
        Self {
            owner,
            key,
            value: [0u8; 32],
            value_len: 0,
            is_delete: true,
            expiry_epoch,
        }
    }

    #[inline]
    pub const fn sort_key(&self) -> (H256, H256) {
        (self.owner, self.key)
    }

    #[inline]
    pub fn value_slice(&self) -> &[u8] {
        let len = (self.value_len as usize).min(32);
        &self.value[..len]
    }

    #[inline]
    pub const fn is_expired(&self, current_epoch: u32) -> bool {
        self.expiry_epoch != EXPIRY_IMMORTAL && self.expiry_epoch <= current_epoch
    }

    #[inline]
    pub const fn encoded_len(&self) -> usize {
        L1_RECORD_FIXED_LEN + (self.value_len as usize)
    }

    #[inline]
    pub fn encode(&self, dst: &mut [u8]) -> Result<usize> {
        let vlen = self.value_len as usize;
        if vlen > 32 {
            return Err(Error::InvalidInput("l1 record value_len exceeds 32"));
        }
        let total = L1_RECORD_FIXED_LEN + vlen;
        if dst.len() < total {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: total,
            });
        }
        dst[0..32].copy_from_slice(self.owner.as_bytes());
        dst[32..64].copy_from_slice(self.key.as_bytes());
        dst[64] = self.value_len;
        dst[65] = u8::from(self.is_delete);
        dst[66..70].copy_from_slice(&self.expiry_epoch.to_le_bytes());
        if vlen > 0 {
            dst[70..70 + vlen].copy_from_slice(&self.value[..vlen]);
        }
        Ok(total)
    }

    #[inline]
    pub fn decode(src: &[u8]) -> Result<(Self, usize)> {
        if src.len() < L1_RECORD_FIXED_LEN {
            return Err(Error::Corrupt("l1 record truncated"));
        }
        let value_len = src[64];
        let vlen = value_len as usize;
        if vlen > 32 {
            return Err(Error::Corrupt("l1 record value_len > 32"));
        }
        let total = L1_RECORD_FIXED_LEN + vlen;
        if src.len() < total {
            return Err(Error::Corrupt("l1 record value truncated"));
        }
        let mut owner = [0u8; 32];
        owner.copy_from_slice(&src[0..32]);
        let mut key = [0u8; 32];
        key.copy_from_slice(&src[32..64]);
        let flags = src[65];
        if flags > 1 {
            return Err(Error::Corrupt("l1 record invalid flags"));
        }
        let expiry_epoch = u32::from_le_bytes([src[66], src[67], src[68], src[69]]);
        let mut value = [0u8; 32];
        if vlen > 0 {
            value[..vlen].copy_from_slice(&src[70..70 + vlen]);
        }
        Ok((
            Self {
                owner: H256::new(owner),
                key: H256::new(key),
                value,
                value_len,
                is_delete: flags != 0,
                expiry_epoch,
            },
            total,
        ))
    }
}

#[inline]
fn hash_owner_key(owner: &H256, key: &H256) -> (u64, u64) {
    let mut pair = [0u8; 64];
    pair[0..32].copy_from_slice(owner.as_bytes());
    pair[32..64].copy_from_slice(key.as_bytes());
    let h1 = fast_hash64(BLOOM_SEED_1, &pair);
    let h2 = fast_hash64(BLOOM_SEED_2, &pair) | 1;
    (h1, h2)
}

/// Compact 10-bit-per-key bloom filter with k=7 Kirsch-Mitzenmacher hashes (~0.82% FP rate).
/// Preallocated backing `Vec<u64>` with zero hot-path allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L1Bloom {
    words: Vec<u64>,
}

impl L1Bloom {
    pub fn with_key_capacity(cap: usize) -> Self {
        let min_bits = cap.max(1).saturating_mul(BLOOM_BITS_PER_KEY);
        let word_count = (min_bits.saturating_add(63) >> 6).max(1);
        Self {
            words: vec![0u64; word_count],
        }
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        self.words.len() * 64
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.words.len() * 8
    }

    #[inline]
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    pub fn insert(&mut self, owner: &H256, key: &H256) {
        let num_bits = (self.words.len() * 64) as u64;
        let (h1, h2) = hash_owner_key(owner, key);
        // Explicitly unrolled k=7 probes.
        let b0 = (h1 % num_bits) as usize;
        let b1 = (h1.wrapping_add(h2) % num_bits) as usize;
        let b2 = (h1.wrapping_add(h2.wrapping_mul(2)) % num_bits) as usize;
        let b3 = (h1.wrapping_add(h2.wrapping_mul(3)) % num_bits) as usize;
        let b4 = (h1.wrapping_add(h2.wrapping_mul(4)) % num_bits) as usize;
        let b5 = (h1.wrapping_add(h2.wrapping_mul(5)) % num_bits) as usize;
        let b6 = (h1.wrapping_add(h2.wrapping_mul(6)) % num_bits) as usize;

        self.words[b0 >> 6] |= 1u64 << (b0 & 63);
        self.words[b1 >> 6] |= 1u64 << (b1 & 63);
        self.words[b2 >> 6] |= 1u64 << (b2 & 63);
        self.words[b3 >> 6] |= 1u64 << (b3 & 63);
        self.words[b4 >> 6] |= 1u64 << (b4 & 63);
        self.words[b5 >> 6] |= 1u64 << (b5 & 63);
        self.words[b6 >> 6] |= 1u64 << (b6 & 63);
    }

    #[inline]
    pub fn may_contain(&self, owner: &H256, key: &H256) -> bool {
        let num_bits = (self.words.len() * 64) as u64;
        let (h1, h2) = hash_owner_key(owner, key);
        // Explicitly unrolled k=7 probes.
        let b0 = (h1 % num_bits) as usize;
        let b1 = (h1.wrapping_add(h2) % num_bits) as usize;
        let b2 = (h1.wrapping_add(h2.wrapping_mul(2)) % num_bits) as usize;
        let b3 = (h1.wrapping_add(h2.wrapping_mul(3)) % num_bits) as usize;
        let b4 = (h1.wrapping_add(h2.wrapping_mul(4)) % num_bits) as usize;
        let b5 = (h1.wrapping_add(h2.wrapping_mul(5)) % num_bits) as usize;
        let b6 = (h1.wrapping_add(h2.wrapping_mul(6)) % num_bits) as usize;

        (self.words[b0 >> 6] & (1u64 << (b0 & 63))) != 0
            && (self.words[b1 >> 6] & (1u64 << (b1 & 63))) != 0
            && (self.words[b2 >> 6] & (1u64 << (b2 & 63))) != 0
            && (self.words[b3 >> 6] & (1u64 << (b3 & 63))) != 0
            && (self.words[b4 >> 6] & (1u64 << (b4 & 63))) != 0
            && (self.words[b5 >> 6] & (1u64 << (b5 & 63))) != 0
            && (self.words[b6 >> 6] & (1u64 << (b6 & 63))) != 0
    }
}

/// Statistics produced when building an `L1SortedRun` from unsorted L0 deltas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L1BuildStats {
    pub input_records: usize,
    pub output_records: usize,
    pub expired_dropped: usize,
    pub serialized_bytes: usize,
    pub write_amp_bytes_per_update: f64,
}

/// Lookup counters for an `L1SortedRun`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct L1LookupStats {
    pub bloom_pruned: u64,
    pub bloom_fp: u64,
    pub hits: u64,
}

/// Preallocated sorted compact delta run with 10-bit/key bloom filter, key fences, and lookup stats.
#[derive(Debug)]
pub struct L1SortedRun {
    max_records: usize,
    records: Vec<L1Record>,
    scratch_order: Vec<usize>,
    bloom: L1Bloom,
    fence_low: (H256, H256),
    fence_high: (H256, H256),
    bloom_pruned: AtomicU64,
    bloom_fp: AtomicU64,
    hits: AtomicU64,
}

impl L1SortedRun {
    pub fn with_capacity(max_records: usize) -> Self {
        let cap = max_records.max(1);
        Self {
            max_records: cap,
            records: Vec::with_capacity(cap),
            scratch_order: Vec::with_capacity(cap),
            bloom: L1Bloom::with_key_capacity(cap),
            fence_low: (H256::ZERO, H256::ZERO),
            fence_high: (H256::ZERO, H256::ZERO),
            bloom_pruned: AtomicU64::new(0),
            bloom_fp: AtomicU64::new(0),
            hits: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.max_records
    }

    #[inline]
    pub fn records(&self) -> &[L1Record] {
        &self.records
    }

    #[inline]
    pub fn bloom(&self) -> &L1Bloom {
        &self.bloom
    }

    #[inline]
    pub fn fences(&self) -> Option<((H256, H256), (H256, H256))> {
        if self.records.is_empty() {
            None
        } else {
            Some((self.fence_low, self.fence_high))
        }
    }

    #[inline]
    pub fn bloom_pruned(&self) -> u64 {
        self.bloom_pruned.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn bloom_fp(&self) -> u64 {
        self.bloom_fp.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn lookup_stats(&self) -> L1LookupStats {
        L1LookupStats {
            bloom_pruned: self.bloom_pruned(),
            bloom_fp: self.bloom_fp(),
            hits: self.hits(),
        }
    }

    pub fn reset_stats(&self) {
        self.bloom_pruned.store(0, Ordering::Relaxed);
        self.bloom_fp.store(0, Ordering::Relaxed);
        self.hits.store(0, Ordering::Relaxed);
    }

    pub fn clear(&mut self) {
        self.records.clear();
        self.bloom.clear();
        self.fence_low = (H256::ZERO, H256::ZERO);
        self.fence_high = (H256::ZERO, H256::ZERO);
        self.reset_stats();
    }

    /// Build a deduplicated, sorted L1 delta run from unsorted L0 records.
    ///
    /// Keeps the latest occurrence (highest index) for each `(owner, key)` pair.
    /// When `enforce_expiry` is true, drops records whose `expiry_epoch != 0 && expiry_epoch <= current_epoch`.
    pub fn build_from_unsorted(
        &mut self,
        records: &mut [L1Record],
        current_epoch: u32,
        enforce_expiry: bool,
    ) -> Result<L1BuildStats> {
        let input_records = records.len();
        for rec in records.iter() {
            if rec.value_len > 32 {
                return Err(Error::InvalidInput("l1 record value_len exceeds 32"));
            }
        }
        if input_records > self.scratch_order.capacity() {
            return Err(Error::Refusal(Refusal::Full {
                resource: "l1_sorted_run",
                capacity: self.max_records,
            }));
        }

        self.clear();
        self.scratch_order.clear();
        for i in 0..input_records {
            self.scratch_order.push(i);
        }

        // Sort by (owner, key) ascending, then original index descending so the latest update comes first.
        self.scratch_order.sort_unstable_by(|&a, &b| {
            let ra = &records[a];
            let rb = &records[b];
            ra.owner
                .cmp(&rb.owner)
                .then_with(|| ra.key.cmp(&rb.key))
                .then_with(|| b.cmp(&a))
        });

        let mut expired_dropped = 0usize;
        let mut last_key: Option<(H256, H256)> = None;
        for idx_pos in 0..self.scratch_order.len() {
            let rec = records[self.scratch_order[idx_pos]];
            let sk = rec.sort_key();
            if last_key == Some(sk) {
                continue;
            }
            last_key = Some(sk);

            if enforce_expiry && rec.is_expired(current_epoch) {
                expired_dropped += 1;
                continue;
            }
            if self.records.len() >= self.max_records {
                return Err(Error::Refusal(Refusal::Full {
                    resource: "l1_sorted_run",
                    capacity: self.max_records,
                }));
            }
            self.bloom.insert(&rec.owner, &rec.key);
            self.records.push(rec);
        }

        if let (Some(first), Some(last)) = (self.records.first(), self.records.last()) {
            self.fence_low = first.sort_key();
            self.fence_high = last.sort_key();
        }

        let output_records = self.records.len();
        let serialized_bytes = self.encoded_len();
        let write_amp_bytes_per_update = if input_records == 0 {
            0.0
        } else {
            (serialized_bytes as f64) / (input_records as f64)
        };

        Ok(L1BuildStats {
            input_records,
            output_records,
            expired_dropped,
            serialized_bytes,
            write_amp_bytes_per_update,
        })
    }

    /// Bloom-guarded binary search lookup.
    #[inline]
    pub fn get(&self, owner: &H256, key: &H256) -> Option<&L1Record> {
        if self.records.is_empty() {
            return None;
        }
        if !self.bloom.may_contain(owner, key) {
            self.bloom_pruned.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let target = (*owner, *key);
        if target < self.fence_low || target > self.fence_high {
            self.bloom_fp.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        match self.records.binary_search_by(|r| r.sort_key().cmp(&target)) {
            Ok(idx) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(&self.records[idx])
            }
            Err(_) => {
                self.bloom_fp.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Number of 4 KiB blocks required to serialize this run.
    pub fn encoded_block_count(&self) -> usize {
        if self.records.is_empty() {
            return 1;
        }
        let max_payload = PAGE_SIZE - L1_BLOCK_HEADER_LEN;
        let mut blocks = 1usize;
        let mut used = 0usize;
        for rec in &self.records {
            let need = rec.encoded_len();
            if used + need > max_payload {
                blocks += 1;
                used = need;
            } else {
                used += need;
            }
        }
        blocks
    }

    /// Total 4 KiB-aligned byte length required by `encode_blocks`.
    pub fn encoded_len(&self) -> usize {
        self.encoded_block_count() * PAGE_SIZE
    }

    /// Encode this sorted run into CRC32C-verified 4 KiB-aligned sequential blocks.
    pub fn encode_blocks(&self, out: &mut [u8]) -> Result<usize> {
        let total_blocks = self.encoded_block_count();
        let total_bytes = total_blocks * PAGE_SIZE;
        if out.len() < total_bytes {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: total_bytes,
            });
        }
        let total_records = self.records.len() as u32;
        let bloom_cap_keys = self.max_records.max(self.records.len()) as u32;

        if self.records.is_empty() {
            let blk = &mut out[0..PAGE_SIZE];
            blk.fill(0);
            write_l1_block_header(blk, 0, 1, 0, 0, 0, bloom_cap_keys);
            let crc = compute_l1_block_crc(blk);
            blk[4..8].copy_from_slice(&crc.to_le_bytes());
            return Ok(PAGE_SIZE);
        }

        let max_payload = PAGE_SIZE - L1_BLOCK_HEADER_LEN;
        let mut rec_idx = 0usize;
        for blk_idx in 0..total_blocks {
            let start = blk_idx * PAGE_SIZE;
            let blk = &mut out[start..start + PAGE_SIZE];
            blk.fill(0);

            let mut off = L1_BLOCK_HEADER_LEN;
            let mut blk_count = 0u32;
            while rec_idx < self.records.len() {
                let need = self.records[rec_idx].encoded_len();
                if (off - L1_BLOCK_HEADER_LEN) + need > max_payload {
                    break;
                }
                let wrote = self.records[rec_idx].encode(&mut blk[off..])?;
                off += wrote;
                blk_count += 1;
                rec_idx += 1;
            }
            let payload_len = (off - L1_BLOCK_HEADER_LEN) as u32;
            write_l1_block_header(
                blk,
                blk_idx as u32,
                total_blocks as u32,
                blk_count,
                payload_len,
                total_records,
                bloom_cap_keys,
            );
            let crc = compute_l1_block_crc(blk);
            blk[4..8].copy_from_slice(&crc.to_le_bytes());
        }
        debug_assert_eq!(rec_idx, self.records.len());
        Ok(total_bytes)
    }

    /// Decode a sorted run from CRC32C-verified 4 KiB-aligned sequential blocks.
    pub fn decode_blocks(buf: &[u8]) -> Result<Self> {
        if buf.len() < PAGE_SIZE || !buf.len().is_multiple_of(PAGE_SIZE) {
            return Err(Error::Corrupt("l1 block buffer not 4 KiB aligned"));
        }
        let first_hdr = read_l1_block_header(&buf[0..PAGE_SIZE])?;
        if first_hdr.block_idx != 0 || first_hdr.total_blocks == 0 {
            return Err(Error::Corrupt("l1 block 0 invalid header"));
        }
        let total_blocks = first_hdr.total_blocks as usize;
        let needed_bytes = total_blocks
            .checked_mul(PAGE_SIZE)
            .ok_or(Error::Corrupt("l1 total_blocks overflow"))?;
        if buf.len() < needed_bytes {
            return Err(Error::Corrupt("l1 block buffer truncated"));
        }

        let total_records = first_hdr.total_records as usize;
        let cap = (first_hdr.bloom_cap_keys as usize)
            .max(total_records)
            .max(1);
        let mut run = Self::with_capacity(cap);

        let max_payload = PAGE_SIZE - L1_BLOCK_HEADER_LEN;
        let mut prev_key: Option<(H256, H256)> = None;

        for blk_idx in 0..total_blocks {
            let start = blk_idx * PAGE_SIZE;
            let blk = &buf[start..start + PAGE_SIZE];
            let hdr = read_l1_block_header(blk)?;
            let actual_crc = compute_l1_block_crc(blk);
            if actual_crc != hdr.crc32c {
                return Err(Error::ChecksumMismatch {
                    expected: hdr.crc32c,
                    actual: actual_crc,
                });
            }
            if hdr.block_idx as usize != blk_idx
                || hdr.total_blocks as usize != total_blocks
                || hdr.total_records as usize != total_records
            {
                return Err(Error::Corrupt("l1 block header sequence mismatch"));
            }
            let payload_len = hdr.payload_len as usize;
            if payload_len > max_payload {
                return Err(Error::Corrupt("l1 block payload_len out of bounds"));
            }
            let payload = &blk[L1_BLOCK_HEADER_LEN..L1_BLOCK_HEADER_LEN + payload_len];
            let mut pos = 0usize;
            for _ in 0..hdr.record_count {
                let (rec, consumed) = L1Record::decode(&payload[pos..])?;
                pos += consumed;
                let sk = rec.sort_key();
                if let Some(prev) = prev_key
                    && sk <= prev
                {
                    return Err(Error::Corrupt("l1 decoded records not strictly sorted"));
                }
                prev_key = Some(sk);
                run.bloom.insert(&rec.owner, &rec.key);
                run.records.push(rec);
            }
            if pos != payload_len {
                return Err(Error::Corrupt("l1 block trailing payload bytes"));
            }
        }

        if run.records.len() != total_records {
            return Err(Error::Corrupt("l1 decoded record count mismatch"));
        }
        if let (Some(first), Some(last)) = (run.records.first(), run.records.last()) {
            run.fence_low = first.sort_key();
            run.fence_high = last.sort_key();
        }
        Ok(run)
    }
}

#[derive(Debug, Clone, Copy)]
struct L1BlockHeader {
    crc32c: u32,
    block_idx: u32,
    total_blocks: u32,
    record_count: u32,
    payload_len: u32,
    total_records: u32,
    bloom_cap_keys: u32,
}

#[inline]
fn write_l1_block_header(
    blk: &mut [u8],
    block_idx: u32,
    total_blocks: u32,
    record_count: u32,
    payload_len: u32,
    total_records: u32,
    bloom_cap_keys: u32,
) {
    blk[0..4].copy_from_slice(&L1_BLOCK_MAGIC);
    blk[4..8].copy_from_slice(&[0u8; 4]);
    blk[8..12].copy_from_slice(&block_idx.to_le_bytes());
    blk[12..16].copy_from_slice(&total_blocks.to_le_bytes());
    blk[16..20].copy_from_slice(&record_count.to_le_bytes());
    blk[20..24].copy_from_slice(&payload_len.to_le_bytes());
    blk[24..28].copy_from_slice(&total_records.to_le_bytes());
    blk[28..32].copy_from_slice(&bloom_cap_keys.to_le_bytes());
}

#[inline]
fn read_l1_block_header(blk: &[u8]) -> Result<L1BlockHeader> {
    if blk.len() < PAGE_SIZE {
        return Err(Error::Corrupt("l1 block shorter than 4 KiB"));
    }
    if blk[0..4] != L1_BLOCK_MAGIC {
        return Err(Error::Corrupt("invalid l1 block magic"));
    }
    Ok(L1BlockHeader {
        crc32c: u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]),
        block_idx: u32::from_le_bytes([blk[8], blk[9], blk[10], blk[11]]),
        total_blocks: u32::from_le_bytes([blk[12], blk[13], blk[14], blk[15]]),
        record_count: u32::from_le_bytes([blk[16], blk[17], blk[18], blk[19]]),
        payload_len: u32::from_le_bytes([blk[20], blk[21], blk[22], blk[23]]),
        total_records: u32::from_le_bytes([blk[24], blk[25], blk[26], blk[27]]),
        bloom_cap_keys: u32::from_le_bytes([blk[28], blk[29], blk[30], blk[31]]),
    })
}

#[inline]
fn compute_l1_block_crc(blk: &[u8]) -> u32 {
    let mut crc = crc32c_update(0, &blk[0..4]);
    crc = crc32c_update(crc, &[0u8; 4]);
    crc32c_update(crc, &blk[8..PAGE_SIZE])
}

#[inline]
fn compute_subpage_crc(buf: &[u8; SUBPAGE_SIZE]) -> u32 {
    let mut crc = crc32c_update(0, &buf[0..4]);
    crc = crc32c_update(crc, &[0u8; 4]);
    crc32c_update(crc, &buf[8..SUBPAGE_SIZE])
}

/// Encode strictly sorted `L1Record` entries into a single 512 B CRC32C-verified sub-page sector.
///
/// Packs as many leading records from `records` as fit inside 512 B and returns the number packed.
pub fn build_subpage(buf: &mut [u8; SUBPAGE_SIZE], records: &[L1Record]) -> Result<usize> {
    buf.fill(0);
    let mut payload_end = SUBPAGE_HEADER_LEN;
    let mut count = 0usize;
    let mut prev_key: Option<(H256, H256)> = None;

    for rec in records {
        if rec.value_len > 32 {
            return Err(Error::InvalidInput("subpage record value_len exceeds 32"));
        }
        let sk = rec.sort_key();
        if let Some(prev) = prev_key
            && sk <= prev
        {
            return Err(Error::InvalidInput(
                "subpage requires strictly ascending (owner, key) records",
            ));
        }
        let entry_len = rec.encoded_len();
        let dir_start = SUBPAGE_SIZE - ((count + 1) * 2);
        if payload_end + entry_len > dir_start {
            break;
        }
        let wrote = rec.encode(&mut buf[payload_end..dir_start])?;
        buf[dir_start..dir_start + 2].copy_from_slice(&(payload_end as u16).to_le_bytes());
        payload_end += wrote;
        prev_key = Some(sk);
        count += 1;
    }

    buf[0..4].copy_from_slice(&SUBPAGE_MAGIC);
    buf[4..8].copy_from_slice(&[0u8; 4]);
    buf[8..10].copy_from_slice(&(count as u16).to_le_bytes());
    buf[10..12].copy_from_slice(&(payload_end as u16).to_le_bytes());
    buf[12..16].copy_from_slice(&[0u8; 4]);
    let crc = compute_subpage_crc(buf);
    buf[4..8].copy_from_slice(&crc.to_le_bytes());
    Ok(count)
}

/// Reader for a 512 B CRC32C-verified sub-page mini-bucket.
#[derive(Debug)]
pub struct SubPageReader<'a> {
    buf: &'a [u8; SUBPAGE_SIZE],
    count: u16,
    payload_end: u16,
    crc32c: u32,
}

impl<'a> SubPageReader<'a> {
    pub fn open(buf: &'a [u8; SUBPAGE_SIZE], verify_crc: bool) -> Result<Self> {
        if buf[0..4] != SUBPAGE_MAGIC {
            return Err(Error::Corrupt("invalid subpage magic"));
        }
        let crc32c = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        if verify_crc {
            let actual = compute_subpage_crc(buf);
            if actual != crc32c {
                return Err(Error::ChecksumMismatch {
                    expected: crc32c,
                    actual,
                });
            }
        }
        let count = u16::from_le_bytes([buf[8], buf[9]]);
        let payload_end = u16::from_le_bytes([buf[10], buf[11]]);
        let dir_bytes = (count as usize) * 2;
        if (payload_end as usize) < SUBPAGE_HEADER_LEN
            || (payload_end as usize) + dir_bytes > SUBPAGE_SIZE
        {
            return Err(Error::Corrupt("subpage payload_end/count out of bounds"));
        }
        Ok(Self {
            buf,
            count,
            payload_end,
            crc32c,
        })
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.count as usize
    }

    #[inline]
    pub fn crc32c(&self) -> u32 {
        self.crc32c
    }

    #[inline]
    fn entry_offset(&self, idx: usize) -> usize {
        let dir_pos = SUBPAGE_SIZE - ((idx + 1) * 2);
        u16::from_le_bytes([self.buf[dir_pos], self.buf[dir_pos + 1]]) as usize
    }

    #[inline]
    pub fn record_at(&self, idx: usize) -> Result<L1Record> {
        if idx >= self.count() {
            return Err(Error::Corrupt("subpage record index out of bounds"));
        }
        let off = self.entry_offset(idx);
        let end = self.payload_end as usize;
        if off < SUBPAGE_HEADER_LEN || off >= end {
            return Err(Error::Corrupt("subpage record offset out of bounds"));
        }
        let (rec, _) = L1Record::decode(&self.buf[off..end])?;
        Ok(rec)
    }

    pub fn get(&self, owner: &H256, key: &H256) -> Result<Option<L1Record>> {
        let target = (*owner, *key);
        let mut lo = 0usize;
        let mut hi = self.count();
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let rec = self.record_at(mid)?;
            match rec.sort_key().cmp(&target) {
                core::cmp::Ordering::Equal => return Ok(Some(rec)),
                core::cmp::Ordering::Less => lo = mid + 1,
                core::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }
}
