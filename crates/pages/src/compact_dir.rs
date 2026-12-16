use tempodb_primitives::{Error, H256, PAGE_SIZE, PageId, Refusal, Result};

pub const COMPACT_ENTRY_BYTES: usize = 16;
pub const PAGES_PER_SUPERBLOCK: usize = 16;
pub const SUPERBLOCK_BYTES: usize = PAGES_PER_SUPERBLOCK * PAGE_SIZE;

/// 16-byte compact directory entry for 1 TiB state within a <= 6 GB RAM envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct CompactDirEntry {
    pub fence_prefix: u64,
    pub page_id: PageId,
    pub superblock_id: u16,
    pub key_count: u16,
}

const _: () = assert!(core::mem::size_of::<CompactDirEntry>() == COMPACT_ENTRY_BYTES);

/// Compute the 64-bit ordered fence prefix for an `(owner, key)` pair.
///
/// For `owner == H256::ZERO` (account pages), this equals `key.prefix_u64()` (strictly key-ordered).
#[inline]
pub fn compact_fence_prefix(owner: &H256, key: &H256) -> u64 {
    key.prefix_u64() ^ owner.prefix_u64()
}

/// Two-level compact RAM directory grouping 16 x 4 KiB pages into 64 KiB super-blocks.
///
/// Level 1 holds one 8-byte `fence_prefix` per 64 KiB super-block (0.5 B/page).
/// Level 2 holds a flat array of 16-byte `CompactDirEntry` values (16 B/page).
/// Total RAM for 1 TiB (268,435,456 4 KiB pages) = 4.125 GiB (4.43 GB <= 6 GB).
#[derive(Debug)]
pub struct CompactDir {
    capacity: usize,
    entries: Vec<CompactDirEntry>,
    sb_fences: Vec<u64>,
}

impl CompactDir {
    pub fn with_capacity(max_pages: usize) -> Self {
        let cap = max_pages.max(1);
        let sb_cap = cap.div_ceil(PAGES_PER_SUPERBLOCK);
        Self {
            capacity: cap,
            entries: Vec::with_capacity(cap),
            sb_fences: Vec::with_capacity(sb_cap),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn superblock_count(&self) -> usize {
        self.sb_fences.len()
    }

    #[inline]
    pub fn entries(&self) -> &[CompactDirEntry] {
        &self.entries
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.sb_fences.clear();
    }

    /// Insert a directory entry in non-decreasing `fence_prefix` order.
    pub fn insert_sorted(&mut self, entry: CompactDirEntry) -> Result<()> {
        if self.entries.len() >= self.capacity {
            return Err(Error::Refusal(Refusal::Full {
                resource: "compact_dir",
                capacity: self.capacity,
            }));
        }
        if let Some(last) = self.entries.last()
            && entry.fence_prefix < last.fence_prefix
        {
            return Err(Error::InvalidInput(
                "compact_dir requires non-decreasing fence_prefix order",
            ));
        }
        let idx = self.entries.len();
        if (idx & (PAGES_PER_SUPERBLOCK - 1)) == 0 {
            self.sb_fences.push(entry.fence_prefix);
        }
        self.entries.push(entry);
        Ok(())
    }

    /// Two-level lookup returning the candidate `PageId` whose fence range covers `(owner, key)`.
    #[inline]
    pub fn lookup_candidate(&self, owner: &H256, key: &H256) -> Option<PageId> {
        let target = compact_fence_prefix(owner, key);
        self.lookup_prefix(target)
    }

    /// Two-level lookup by raw 64-bit fence prefix.
    #[inline]
    pub fn lookup_prefix(&self, target_prefix: u64) -> Option<PageId> {
        if self.entries.is_empty() {
            return None;
        }
        // Level 1: upper-bound binary search over super-block fences.
        let mut lo = 0usize;
        let mut hi = self.sb_fences.len();
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.sb_fences[mid] <= target_prefix {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return None;
        }
        let sb_idx = lo - 1;
        let start = sb_idx * PAGES_PER_SUPERBLOCK;
        let end = (start + PAGES_PER_SUPERBLOCK).min(self.entries.len());

        // Level 2: upper-bound binary search inside the 16-page super-block slice.
        let mut l_lo = start;
        let mut l_hi = end;
        while l_lo < l_hi {
            let mid = l_lo + ((l_hi - l_lo) >> 1);
            if self.entries[mid].fence_prefix <= target_prefix {
                l_lo = mid + 1;
            } else {
                l_hi = mid;
            }
        }
        if l_lo == start {
            return None;
        }
        Some(self.entries[l_lo - 1].page_id)
    }

    /// Active directory memory footprint in bytes (Level-1 super-block fences + Level-2 entries).
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.entries.len() * COMPACT_ENTRY_BYTES
            + self.sb_fences.len() * core::mem::size_of::<u64>()
    }

    /// Preallocated backing buffer memory footprint in bytes.
    #[inline]
    pub fn allocated_ram_bytes(&self) -> usize {
        self.entries.capacity() * COMPACT_ENTRY_BYTES
            + self.sb_fences.capacity() * core::mem::size_of::<u64>()
    }

    /// Estimate RAM bytes required for `num_pages` 4 KiB pages (16 B/page + 0.5 B/page L1 fences).
    #[inline]
    pub const fn estimated_ram_bytes_for_pages(num_pages: u64) -> u64 {
        let entry_bytes = num_pages * (COMPACT_ENTRY_BYTES as u64);
        let sb_count = num_pages.saturating_add((PAGES_PER_SUPERBLOCK as u64) - 1)
            / (PAGES_PER_SUPERBLOCK as u64);
        let sb_bytes = sb_count * 8;
        entry_bytes + sb_bytes
    }
}
