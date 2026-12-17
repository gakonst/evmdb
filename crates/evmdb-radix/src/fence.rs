//! Per-partition 2-Level Sparse Fence Directory (~24 bytes per 4 KiB page = <0.6% of disk).

use tempodb_primitives::{Error, Result, crc32c};

const FENCE_MAGIC: [u8; 4] = *b"RFNC";
const FENCE_HEADER_LEN: usize = 12;

/// Number of L1 fence entries grouped under one L0 coarse prefix entry.
pub const L0_STRIDE: usize = 64;

/// Flag indicating this page's 16-byte min key prefix equals the previous page's max key prefix.
pub const FENCE_FLAG_PREFIX_COLLISION: u16 = 1 << 0;

/// Exact on-disk and in-RAM size of one L1 fence entry (24 bytes per 4 KiB page).
pub const FENCE_ENTRY_SIZE: usize = 24;

/// Compact 24-byte fence entry describing one 4 KiB L2 radix page.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceEntry {
    /// First 16 bytes (128 bits) of the minimum key stored on this page.
    pub min_key_prefix: [u8; 16],
    /// 0-based page index inside the partition's L2 file.
    pub page_idx: u32,
    /// Number of fixed-size records on this page.
    pub entry_count: u16,
    /// Collision / metadata flags.
    pub flags: u16,
}

const _: () = assert!(core::mem::size_of::<FenceEntry>() == FENCE_ENTRY_SIZE);

impl FenceEntry {
    #[inline]
    pub fn prefix_u64(&self) -> u64 {
        u64::from_be_bytes([
            self.min_key_prefix[0],
            self.min_key_prefix[1],
            self.min_key_prefix[2],
            self.min_key_prefix[3],
            self.min_key_prefix[4],
            self.min_key_prefix[5],
            self.min_key_prefix[6],
            self.min_key_prefix[7],
        ])
    }

    #[inline]
    pub fn write_to(&self, dst: &mut [u8]) {
        debug_assert!(dst.len() >= FENCE_ENTRY_SIZE);
        dst[0..16].copy_from_slice(&self.min_key_prefix);
        dst[16..20].copy_from_slice(&self.page_idx.to_le_bytes());
        dst[20..22].copy_from_slice(&self.entry_count.to_le_bytes());
        dst[22..24].copy_from_slice(&self.flags.to_le_bytes());
    }

    #[inline]
    pub fn read_from(src: &[u8]) -> Self {
        debug_assert!(src.len() >= FENCE_ENTRY_SIZE);
        let mut min_key_prefix = [0u8; 16];
        min_key_prefix.copy_from_slice(&src[0..16]);
        let page_idx = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
        let entry_count = u16::from_le_bytes([src[20], src[21]]);
        let flags = u16::from_le_bytes([src[22], src[23]]);
        Self {
            min_key_prefix,
            page_idx,
            entry_count,
            flags,
        }
    }
}

/// 2-Level Sparse Fence Directory for one partition (accounts or storage).
///
/// - Level 0: 1 `u64` big-endian prefix per 64 pages (fits in L1 CPU cache).
/// - Level 1: 1 `FenceEntry` (24 B) per 4 KiB page.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SparseFenceDir {
    l0_coarse: Box<[u64]>,
    l1_fences: Box<[FenceEntry]>,
}

impl SparseFenceDir {
    pub fn empty() -> Self {
        Self {
            l0_coarse: Box::new([]),
            l1_fences: Box::new([]),
        }
    }

    /// Build a 2-level sparse fence directory from sorted L1 fence entries.
    pub fn from_entries(entries: Vec<FenceEntry>) -> Self {
        if entries.is_empty() {
            return Self::empty();
        }
        let l0_len = entries.len().div_ceil(L0_STRIDE);
        let mut l0 = Vec::with_capacity(l0_len);
        for chunk in entries.chunks(L0_STRIDE) {
            l0.push(chunk[0].prefix_u64());
        }
        Self {
            l0_coarse: l0.into_boxed_slice(),
            l1_fences: entries.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.l1_fences.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.l1_fences.is_empty()
    }

    #[inline]
    pub fn entries(&self) -> &[FenceEntry] {
        &self.l1_fences
    }

    /// Exact RAM footprint in bytes of both L0 and L1 levels.
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.l0_coarse.len() * core::mem::size_of::<u64>()
            + self.l1_fences.len() * FENCE_ENTRY_SIZE
    }

    /// Locate the candidate page index range `(first_idx, last_idx)` (inclusive, as indices into
    /// `l1_fences`, returning their `page_idx` values) that can contain a key with `prefix16`.
    ///
    /// For normal uniformly distributed keys this returns `Some((p, p))` (1 exact NVMe I/O).
    /// When adjacent pages share the same 16-byte prefix (e.g., many contracts sharing one slot),
    /// returns the exact inclusive span of pages sharing that prefix so zero keys are missed.
    #[inline]
    pub fn lookup_page_range(&self, prefix16: &[u8; 16]) -> Option<(u32, u32)> {
        if self.l1_fences.is_empty() {
            return None;
        }
        if prefix16 < &self.l1_fences[0].min_key_prefix {
            return None;
        }

        // Level-0 coarse search narrows the search to a 64-entry window (or slightly wider on ties).
        let key_u64 = u64::from_be_bytes([
            prefix16[0],
            prefix16[1],
            prefix16[2],
            prefix16[3],
            prefix16[4],
            prefix16[5],
            prefix16[6],
            prefix16[7],
        ]);
        let l0_pos = self.l0_coarse.partition_point(|&p| p <= key_u64);
        let l0_bucket = l0_pos.saturating_sub(1);
        let win_lo = l0_bucket * L0_STRIDE;
        let win_hi = ((l0_bucket + 1) * L0_STRIDE).min(self.l1_fences.len());

        // Level-1 exact search: first index with min_key_prefix > prefix16.
        // If key_u64 equals l0_coarse[l0_bucket], the true predecessor could sit in the previous
        // L0 bucket only when an entire 64-page block shares the exact same u64 prefix.
        let search_lo = if l0_bucket > 0 && self.l0_coarse[l0_bucket] == key_u64 {
            0
        } else {
            win_lo
        };
        let slice = &self.l1_fences[search_lo..win_hi];
        let pos_in_slice = slice.partition_point(|e| &e.min_key_prefix <= prefix16);
        if pos_in_slice == 0 {
            return None;
        }
        let mut hi_idx = search_lo + pos_in_slice - 1;
        let mut lo_idx = hi_idx;

        // Walk backward across any pages that share the same 16-byte prefix (prefix collision).
        while lo_idx > 0
            && (self.l1_fences[lo_idx].min_key_prefix == *prefix16
                && (self.l1_fences[lo_idx].flags & FENCE_FLAG_PREFIX_COLLISION) != 0)
        {
            lo_idx -= 1;
        }
        // Walk forward if subsequent pages also start with the exact same 16-byte prefix.
        while hi_idx + 1 < self.l1_fences.len()
            && self.l1_fences[hi_idx + 1].min_key_prefix == *prefix16
        {
            hi_idx += 1;
        }

        Some((self.l1_fences[lo_idx].page_idx, self.l1_fences[hi_idx].page_idx))
    }

    /// Encode L1 fence entries with CRC32C checksum (L0 is rebuilt deterministically on load).
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let start = out.len();
        let payload_len = self.l1_fences.len() * FENCE_ENTRY_SIZE;
        out.reserve(FENCE_HEADER_LEN + payload_len);
        out.extend_from_slice(&FENCE_MAGIC);
        out.extend_from_slice(&(self.l1_fences.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        let mut entry_buf = [0u8; FENCE_ENTRY_SIZE];
        for entry in &self.l1_fences {
            entry.write_to(&mut entry_buf);
            out.extend_from_slice(&entry_buf);
        }
        let mut crc = crc32c(&out[start..start + 8]);
        crc = tempodb_primitives::crc32c_update(crc, &out[start + 12..]);
        out[start + 8..start + 12].copy_from_slice(&crc.to_le_bytes());
    }

    /// Decode and verify CRC32C, rebuilding L0 coarse directory.
    pub fn decode(data: &[u8]) -> Result<Self> {
        if data.len() < FENCE_HEADER_LEN {
            return Err(Error::Corrupt("fence dir truncated header"));
        }
        if data[0..4] != FENCE_MAGIC {
            return Err(Error::Corrupt("fence dir bad magic"));
        }
        let count = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let stored_crc = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        let expected_len = FENCE_HEADER_LEN
            .checked_add(
                count
                    .checked_mul(FENCE_ENTRY_SIZE)
                    .ok_or(Error::Corrupt("fence dir size overflow"))?,
            )
            .ok_or(Error::Corrupt("fence dir len overflow"))?;
        if data.len() != expected_len {
            return Err(Error::Corrupt("fence dir length mismatch"));
        }
        let mut actual_crc = crc32c(&data[0..8]);
        actual_crc = tempodb_primitives::crc32c_update(actual_crc, &data[12..]);
        if actual_crc != stored_crc {
            return Err(Error::ChecksumMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }
        let mut entries = Vec::with_capacity(count);
        let (chunks, _) = data[12..].as_chunks::<FENCE_ENTRY_SIZE>();
        for chunk in chunks {
            entries.push(FenceEntry::read_from(chunk));
        }
        Ok(Self::from_entries(entries))
    }
}
