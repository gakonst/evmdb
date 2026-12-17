//! Co-located 4 KiB State + Merkle Summary Radix Pages (1 NVMe I/O instead of 2).
//!
//! Layout of each 4096-byte `O_DIRECT`-aligned page:
//! - `[0..64]`: 64-byte header (magic, version, page_kind, sibling_count, entry_count,
//!   partition_id, radix_nibble_depth, CRC32C, subtree_hash, sibling_mask, page_idx)
//! - `[64..64 + sibling_count * 32]`: inline Merkle summary child hashes (up to 16 x 32 B)
//! - `[records_off..records_off + entry_count * REC_SIZE]`: tightly packed sorted fixed-size records
//! - remaining bytes: zero-padded to 4096 bytes.

use crate::record::{
    DISK_ACCOUNT_RECORD_SIZE, DISK_STORAGE_RECORD_SIZE, DiskAccountRecord, DiskStorageRecord,
    cmp_raw_account_record, cmp_raw_storage_record,
};
use core::cmp::Ordering;
use tempodb_primitives::{
    Error, H256, KeccakHasher, PAGE_SIZE, Result, RlpBuf, StaticVec, U256, crc32c, crc32c_update,
};
use tempodb_r3::{LeafVal, NibblePath};

pub const PAGE_MAGIC: [u8; 4] = *b"RDXP";
pub const PAGE_VERSION: u16 = 1;
pub const PAGE_HEADER_LEN: usize = 64;
pub const MAX_MERKLE_SIBLINGS: usize = 16;

/// Kind of records stored in a 4 KiB radix page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PageKind {
    AccountL2 = 1,
    StorageL2 = 2,
}

impl PageKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::AccountL2),
            2 => Some(Self::StorageL2),
            _ => None,
        }
    }

    #[inline]
    pub const fn record_size(self) -> usize {
        match self {
            Self::AccountL2 => DISK_ACCOUNT_RECORD_SIZE,
            Self::StorageL2 => DISK_STORAGE_RECORD_SIZE,
        }
    }
}

/// Decoded 64-byte header of a co-located 4 KiB radix page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageHeader {
    pub kind: PageKind,
    pub sibling_count: u8,
    pub entry_count: u16,
    pub partition_id: u8,
    pub radix_nibble_depth: u8,
    pub crc32c: u32,
    pub subtree_hash: H256,
    pub sibling_mask: u16,
    pub page_idx: u32,
}

impl PageHeader {
    #[inline]
    pub const fn records_offset(&self) -> usize {
        PAGE_HEADER_LEN + (self.sibling_count as usize) * 32
    }
}

/// Inline Merkle summary returned directly from the SAME 4 KiB page read as the state record,
/// feeding `ParallelR3` reveal/proof paths without a second NVMe read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageRevealHint {
    pub partition_id: u8,
    pub page_idx: u32,
    pub subtree_hash: H256,
    pub radix_nibble_depth: u8,
    pub sibling_mask: u16,
    pub sibling_count: u8,
    /// Compact array of child subtree hashes for the set bits in `sibling_mask` (in ascending nibble order).
    pub sibling_hashes: [H256; MAX_MERKLE_SIBLINGS],
}

impl PageRevealHint {
    /// Look up the inline summary hash for a specific nibble `0..16` at `radix_nibble_depth`.
    #[inline]
    pub fn sibling_hash_for_nibble(&self, nibble: u8) -> Option<H256> {
        if nibble >= 16 {
            return None;
        }
        let bit = 1u16 << nibble;
        if (self.sibling_mask & bit) == 0 {
            return None;
        }
        let idx = (self.sibling_mask & (bit - 1)).count_ones() as usize;
        if idx < self.sibling_count as usize {
            Some(self.sibling_hashes[idx])
        } else {
            None
        }
    }
}

#[inline]
fn key_nibble(key: &[u8; 32], idx: usize) -> u8 {
    let b = key[idx >> 1];
    if (idx & 1) == 0 { b >> 4 } else { b & 0x0f }
}

/// Find the first differing nibble in `[2..64)` between two sorted keys in the same partition.
#[inline]
fn first_diff_nibble(first: &[u8; 32], last: &[u8; 32]) -> u8 {
    let mut d = 2usize;
    while d < 64 {
        if key_nibble(first, d) != key_nibble(last, d) {
            return d as u8;
        }
        d += 1;
    }
    63
}

/// Count distinct nibbles at `depth` across sorted account keys.
#[inline]
fn count_account_siblings(records: &[DiskAccountRecord], depth: u8) -> (u16, u8) {
    let mut mask = 0u16;
    let d = depth as usize;
    for r in records {
        mask |= 1u16 << key_nibble(&r.hashed_addr, d);
    }
    (mask, mask.count_ones() as u8)
}

/// Count distinct nibbles at `depth` across sorted storage keys (using `hashed_slot`).
#[inline]
fn count_storage_siblings(records: &[DiskStorageRecord], depth: u8) -> (u16, u8) {
    let mut mask = 0u16;
    let d = depth as usize;
    for r in records {
        mask |= 1u16 << key_nibble(&r.hashed_slot, d);
    }
    (mask, mask.count_ones() as u8)
}

#[inline]
fn compute_page_crc(buf: &[u8; PAGE_SIZE]) -> u32 {
    let c = crc32c(&buf[0..12]);
    crc32c_update(c, &buf[16..PAGE_SIZE])
}

/// Pack as many sorted `DiskAccountRecord`s as fit into one 4 KiB co-located state+Merkle page.
///
/// Returns `(records_consumed, PageRevealHint)`.
pub fn pack_account_page(
    records: &[DiskAccountRecord],
    partition_id: u8,
    page_idx: u32,
    out: &mut [u8; PAGE_SIZE],
) -> Result<(usize, PageRevealHint)> {
    if records.is_empty() {
        return Err(Error::InvalidInput("cannot pack empty account page"));
    }
    out.fill(0);

    let max_n = ((PAGE_SIZE - PAGE_HEADER_LEN) / DISK_ACCOUNT_RECORD_SIZE).min(records.len());
    let mut n = max_n;
    let (depth, sibling_mask, sibling_count) = loop {
        let slice = &records[..n];
        let depth = if n == 1 {
            2
        } else {
            first_diff_nibble(&slice[0].hashed_addr, &slice[n - 1].hashed_addr)
        };
        let (mask, cnt) = count_account_siblings(slice, depth);
        let needed = PAGE_HEADER_LEN + (cnt as usize) * 32 + n * DISK_ACCOUNT_RECORD_SIZE;
        if needed <= PAGE_SIZE {
            break (depth, mask, cnt);
        }
        if n <= 1 {
            return Err(Error::InvalidInput("account record exceeds page capacity"));
        }
        n -= 1;
    };

    let slice = &records[..n];
    // Compute deterministic Merkle summary per non-empty child nibble bucket.
    let mut sibling_hashes = [H256::ZERO; MAX_MERKLE_SIBLINGS];
    let mut sib_idx = 0usize;
    let d = depth as usize;
    let mut rec_pos = 0usize;
    for nib in 0u8..16 {
        if (sibling_mask & (1u16 << nib)) == 0 {
            continue;
        }
        let mut h = KeccakHasher::new();
        h.update(&[PageKind::AccountL2 as u8, partition_id, depth, nib]);
        let mut rec_bytes = [0u8; DISK_ACCOUNT_RECORD_SIZE];
        while rec_pos < n && key_nibble(&slice[rec_pos].hashed_addr, d) == nib {
            slice[rec_pos].write_to(&mut rec_bytes);
            h.update(&rec_bytes);
            rec_pos += 1;
        }
        sibling_hashes[sib_idx] = h.finalize();
        sib_idx += 1;
    }

    // Compute overall page subtree_hash from (kind, partition_id, depth, sibling_mask, child hashes).
    let mut root_h = KeccakHasher::new();
    root_h.update(&[PageKind::AccountL2 as u8, partition_id, depth, sibling_count]);
    root_h.update(&sibling_mask.to_le_bytes());
    for sh in sibling_hashes.iter().take(sibling_count as usize) {
        root_h.update(sh.as_bytes());
    }
    let subtree_hash = root_h.finalize();

    // Write 64-byte header.
    out[0..4].copy_from_slice(&PAGE_MAGIC);
    out[4..6].copy_from_slice(&PAGE_VERSION.to_le_bytes());
    out[6] = PageKind::AccountL2 as u8;
    out[7] = sibling_count;
    out[8..10].copy_from_slice(&(n as u16).to_le_bytes());
    out[10] = partition_id;
    out[11] = depth;
    // [12..16] = CRC32C filled at end.
    out[16..48].copy_from_slice(subtree_hash.as_bytes());
    out[48..50].copy_from_slice(&sibling_mask.to_le_bytes());
    out[50..54].copy_from_slice(&page_idx.to_le_bytes());

    // Write inline Merkle summary hashes.
    let mut off = PAGE_HEADER_LEN;
    for sh in sibling_hashes.iter().take(sibling_count as usize) {
        out[off..off + 32].copy_from_slice(sh.as_bytes());
        off += 32;
    }

    // Write tightly packed sorted fixed-size records.
    for rec in slice {
        rec.write_to(&mut out[off..off + DISK_ACCOUNT_RECORD_SIZE]);
        off += DISK_ACCOUNT_RECORD_SIZE;
    }

    let crc = compute_page_crc(out);
    out[12..16].copy_from_slice(&crc.to_le_bytes());

    Ok((
        n,
        PageRevealHint {
            partition_id,
            page_idx,
            subtree_hash,
            radix_nibble_depth: depth,
            sibling_mask,
            sibling_count,
            sibling_hashes,
        },
    ))
}

/// Pack as many sorted `DiskStorageRecord`s as fit into one 4 KiB co-located state+Merkle page.
///
/// Returns `(records_consumed, PageRevealHint)`.
pub fn pack_storage_page(
    records: &[DiskStorageRecord],
    partition_id: u8,
    page_idx: u32,
    out: &mut [u8; PAGE_SIZE],
) -> Result<(usize, PageRevealHint)> {
    if records.is_empty() {
        return Err(Error::InvalidInput("cannot pack empty storage page"));
    }
    out.fill(0);

    let max_n = ((PAGE_SIZE - PAGE_HEADER_LEN) / DISK_STORAGE_RECORD_SIZE).min(records.len());
    let mut n = max_n;
    let (depth, sibling_mask, sibling_count) = loop {
        let slice = &records[..n];
        let depth = if n == 1 {
            2
        } else {
            first_diff_nibble(&slice[0].hashed_slot, &slice[n - 1].hashed_slot)
        };
        let (mask, cnt) = count_storage_siblings(slice, depth);
        let needed = PAGE_HEADER_LEN + (cnt as usize) * 32 + n * DISK_STORAGE_RECORD_SIZE;
        if needed <= PAGE_SIZE {
            break (depth, mask, cnt);
        }
        if n <= 1 {
            return Err(Error::InvalidInput("storage record exceeds page capacity"));
        }
        n -= 1;
    };

    let slice = &records[..n];
    let mut sibling_hashes = [H256::ZERO; MAX_MERKLE_SIBLINGS];
    let mut sib_idx = 0usize;
    let d = depth as usize;
    let mut rec_pos = 0usize;
    for nib in 0u8..16 {
        if (sibling_mask & (1u16 << nib)) == 0 {
            continue;
        }
        let mut h = KeccakHasher::new();
        h.update(&[PageKind::StorageL2 as u8, partition_id, depth, nib]);
        let mut rec_bytes = [0u8; DISK_STORAGE_RECORD_SIZE];
        while rec_pos < n && key_nibble(&slice[rec_pos].hashed_slot, d) == nib {
            slice[rec_pos].write_to(&mut rec_bytes);
            h.update(&rec_bytes);
            rec_pos += 1;
        }
        sibling_hashes[sib_idx] = h.finalize();
        sib_idx += 1;
    }

    let mut root_h = KeccakHasher::new();
    root_h.update(&[PageKind::StorageL2 as u8, partition_id, depth, sibling_count]);
    root_h.update(&sibling_mask.to_le_bytes());
    for sh in sibling_hashes.iter().take(sibling_count as usize) {
        root_h.update(sh.as_bytes());
    }
    let subtree_hash = root_h.finalize();

    out[0..4].copy_from_slice(&PAGE_MAGIC);
    out[4..6].copy_from_slice(&PAGE_VERSION.to_le_bytes());
    out[6] = PageKind::StorageL2 as u8;
    out[7] = sibling_count;
    out[8..10].copy_from_slice(&(n as u16).to_le_bytes());
    out[10] = partition_id;
    out[11] = depth;
    out[16..48].copy_from_slice(subtree_hash.as_bytes());
    out[48..50].copy_from_slice(&sibling_mask.to_le_bytes());
    out[50..54].copy_from_slice(&page_idx.to_le_bytes());

    let mut off = PAGE_HEADER_LEN;
    for sh in sibling_hashes.iter().take(sibling_count as usize) {
        out[off..off + 32].copy_from_slice(sh.as_bytes());
        off += 32;
    }

    for rec in slice {
        rec.write_to(&mut out[off..off + DISK_STORAGE_RECORD_SIZE]);
        off += DISK_STORAGE_RECORD_SIZE;
    }

    let crc = compute_page_crc(out);
    out[12..16].copy_from_slice(&crc.to_le_bytes());

    Ok((
        n,
        PageRevealHint {
            partition_id,
            page_idx,
            subtree_hash,
            radix_nibble_depth: depth,
            sibling_mask,
            sibling_count,
            sibling_hashes,
        },
    ))
}

/// Verify magic, version, CRC32C, kind, partition, page_idx, and bounds of a 4 KiB page.
pub fn verify_page(
    buf: &[u8; PAGE_SIZE],
    expected_kind: PageKind,
    expected_part: u8,
    expected_page_idx: u32,
) -> Result<PageHeader> {
    if buf[0..4] != PAGE_MAGIC {
        return Err(Error::Corrupt("radix page bad magic"));
    }
    let version = u16::from_le_bytes([buf[4], buf[5]]);
    if version != PAGE_VERSION {
        return Err(Error::Corrupt("radix page unsupported version"));
    }
    let stored_crc = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    let actual_crc = compute_page_crc(buf);
    if actual_crc != stored_crc {
        return Err(Error::ChecksumMismatch {
            expected: stored_crc,
            actual: actual_crc,
        });
    }
    let kind = PageKind::from_u8(buf[6]).ok_or(Error::Corrupt("radix page bad kind"))?;
    if kind != expected_kind {
        return Err(Error::Corrupt("radix page kind mismatch"));
    }
    let sibling_count = buf[7];
    if (sibling_count as usize) > MAX_MERKLE_SIBLINGS {
        return Err(Error::Corrupt("radix page sibling_count > 16"));
    }
    let entry_count = u16::from_le_bytes([buf[8], buf[9]]);
    let partition_id = buf[10];
    if partition_id != expected_part {
        return Err(Error::Corrupt("radix page partition_id mismatch"));
    }
    let radix_nibble_depth = buf[11];
    let mut subtree_bytes = [0u8; 32];
    subtree_bytes.copy_from_slice(&buf[16..48]);
    let sibling_mask = u16::from_le_bytes([buf[48], buf[49]]);
    if sibling_mask.count_ones() as u8 != sibling_count {
        return Err(Error::Corrupt("radix page sibling_mask/count mismatch"));
    }
    let page_idx = u32::from_le_bytes([buf[50], buf[51], buf[52], buf[53]]);
    if page_idx != expected_page_idx {
        return Err(Error::Corrupt("radix page misdirected read (page_idx mismatch)"));
    }
    let rec_off = PAGE_HEADER_LEN + (sibling_count as usize) * 32;
    let end_off = rec_off + (entry_count as usize) * kind.record_size();
    if end_off > PAGE_SIZE {
        return Err(Error::Corrupt("radix page entries exceed 4 KiB"));
    }
    Ok(PageHeader {
        kind,
        sibling_count,
        entry_count,
        partition_id,
        radix_nibble_depth,
        crc32c: stored_crc,
        subtree_hash: H256(subtree_bytes),
        sibling_mask,
        page_idx,
    })
}

/// Extract the inline `PageRevealHint` from a verified 4 KiB page (zero heap allocation).
#[inline]
pub fn extract_reveal_hint(buf: &[u8; PAGE_SIZE], hdr: &PageHeader) -> PageRevealHint {
    let mut sibling_hashes = [H256::ZERO; MAX_MERKLE_SIBLINGS];
    let mut off = PAGE_HEADER_LEN;
    for sh in sibling_hashes.iter_mut().take(hdr.sibling_count as usize) {
        sh.0.copy_from_slice(&buf[off..off + 32]);
        off += 32;
    }
    PageRevealHint {
        partition_id: hdr.partition_id,
        page_idx: hdr.page_idx,
        subtree_hash: hdr.subtree_hash,
        radix_nibble_depth: hdr.radix_nibble_depth,
        sibling_mask: hdr.sibling_mask,
        sibling_count: hdr.sibling_count,
        sibling_hashes,
    }
}

/// Zero-allocation in-page binary search for a hashed account key + inline Merkle hint.
pub fn search_account_page(
    buf: &[u8; PAGE_SIZE],
    expected_part: u8,
    expected_page_idx: u32,
    hashed_addr: &H256,
) -> Result<(Option<DiskAccountRecord>, PageRevealHint)> {
    let hdr = verify_page(buf, PageKind::AccountL2, expected_part, expected_page_idx)?;
    let hint = extract_reveal_hint(buf, &hdr);
    let rec = search_account_page_verified(buf, &hdr, hashed_addr);
    Ok((rec, hint))
}

/// Binary search an already-verified account page (used when multiple keys hit the same page).
#[inline]
pub fn search_account_page_verified(
    buf: &[u8; PAGE_SIZE],
    hdr: &PageHeader,
    hashed_addr: &H256,
) -> Option<DiskAccountRecord> {
    let base = hdr.records_offset();
    let mut lo = 0usize;
    let mut hi = hdr.entry_count as usize;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let off = base + mid * DISK_ACCOUNT_RECORD_SIZE;
        let raw = &buf[off..off + DISK_ACCOUNT_RECORD_SIZE];
        match cmp_raw_account_record(raw, hashed_addr) {
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
            Ordering::Equal => return Some(DiskAccountRecord::read_from(raw)),
        }
    }
    None
}

/// Zero-allocation in-page binary search for a hashed storage key + inline Merkle hint.
pub fn search_storage_page(
    buf: &[u8; PAGE_SIZE],
    expected_part: u8,
    expected_page_idx: u32,
    hashed_addr: &H256,
    hashed_slot: &H256,
) -> Result<(Option<DiskStorageRecord>, PageRevealHint)> {
    let hdr = verify_page(buf, PageKind::StorageL2, expected_part, expected_page_idx)?;
    let hint = extract_reveal_hint(buf, &hdr);
    let rec = search_storage_page_verified(buf, &hdr, hashed_addr, hashed_slot);
    Ok((rec, hint))
}

/// Binary search an already-verified storage page.
#[inline]
pub fn search_storage_page_verified(
    buf: &[u8; PAGE_SIZE],
    hdr: &PageHeader,
    hashed_addr: &H256,
    hashed_slot: &H256,
) -> Option<DiskStorageRecord> {
    let base = hdr.records_offset();
    let mut lo = 0usize;
    let mut hi = hdr.entry_count as usize;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let off = base + mid * DISK_STORAGE_RECORD_SIZE;
        let raw = &buf[off..off + DISK_STORAGE_RECORD_SIZE];
        match cmp_raw_storage_record(raw, hashed_addr, hashed_slot) {
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
            Ordering::Equal => return Some(DiskStorageRecord::read_from(raw)),
        }
    }
    None
}

/// Read all account records out of a verified 4 KiB page (for streaming compaction).
pub fn decode_account_page_records(
    buf: &[u8; PAGE_SIZE],
    expected_part: u8,
    expected_page_idx: u32,
    out: &mut Vec<DiskAccountRecord>,
) -> Result<()> {
    let hdr = verify_page(buf, PageKind::AccountL2, expected_part, expected_page_idx)?;
    let base = hdr.records_offset();
    for i in 0..hdr.entry_count as usize {
        let off = base + i * DISK_ACCOUNT_RECORD_SIZE;
        out.push(DiskAccountRecord::read_from(
            &buf[off..off + DISK_ACCOUNT_RECORD_SIZE],
        ));
    }
    Ok(())
}

/// Read all storage records out of a verified 4 KiB page (for streaming compaction).
pub fn decode_storage_page_records(
    buf: &[u8; PAGE_SIZE],
    expected_part: u8,
    expected_page_idx: u32,
    out: &mut Vec<DiskStorageRecord>,
) -> Result<()> {
    let hdr = verify_page(buf, PageKind::StorageL2, expected_part, expected_page_idx)?;
    let base = hdr.records_offset();
    for i in 0..hdr.entry_count as usize {
        let off = base + i * DISK_STORAGE_RECORD_SIZE;
        out.push(DiskStorageRecord::read_from(
            &buf[off..off + DISK_STORAGE_RECORD_SIZE],
        ));
    }
    Ok(())
}

/// Extract RLP-encoded storage leaves matching nibble `prefix` from a verified storage page
/// directly into a `ParallelR3` `StaticVec<(H256, LeafVal)>` reveal buffer.
pub fn reveal_storage_leaves_for_r3(
    buf: &[u8; PAGE_SIZE],
    hdr: &PageHeader,
    prefix: &[u8],
    out: &mut StaticVec<(H256, LeafVal)>,
) -> Result<()> {
    let base = hdr.records_offset();
    for i in 0..hdr.entry_count as usize {
        let off = base + i * DISK_STORAGE_RECORD_SIZE;
        let rec = DiskStorageRecord::read_from(&buf[off..off + DISK_STORAGE_RECORD_SIZE]);
        if rec.is_tombstone() {
            continue;
        }
        let key = H256(rec.hashed_slot);
        let path = NibblePath::from_h256(&key);
        if path.as_slice().starts_with(prefix) {
            let mut rlp = RlpBuf::<40>::new();
            rlp.encode_u256(&U256(rec.value));
            let lv = LeafVal::from_slice(rlp.as_slice())?;
            out.push((key, lv))?;
        }
    }
    Ok(())
}
