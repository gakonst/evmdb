use core::sync::atomic::{AtomicU8, Ordering};
use tempodb_primitives::{Error, H256, PAGE_SIZE, PageId, Refusal, Result, SliceId, StaticVec};

use crate::page::{PAGE_HEADER_LEN, PageHeader, PageKind, bloom_may_contain, compute_page_crc};
use crate::superblock::MAX_SLICES;

pub const INDEX_ENTRY_BYTES: usize = 168;
pub const MANIFEST_ENTRIES_PER_PAGE: usize = (PAGE_SIZE - PAGE_HEADER_LEN) / INDEX_ENTRY_BYTES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexEntry {
    pub kind: PageKind,
    pub page_id: PageId,
    pub owner: H256,
    pub key_low: H256,
    pub key_high: H256,
    pub bloom: [u64; 8],
}

impl IndexEntry {
    pub fn encode(&self, dst: &mut [u8]) {
        assert!(dst.len() >= INDEX_ENTRY_BYTES);
        dst[0] = self.kind as u8;
        dst[1..4].copy_from_slice(&[0u8; 3]);
        dst[4..8].copy_from_slice(&self.page_id.to_le_bytes());
        dst[8..40].copy_from_slice(self.owner.as_bytes());
        dst[40..72].copy_from_slice(self.key_low.as_bytes());
        dst[72..104].copy_from_slice(self.key_high.as_bytes());
        dst[104..112].copy_from_slice(&self.bloom[0].to_le_bytes());
        dst[112..120].copy_from_slice(&self.bloom[1].to_le_bytes());
        dst[120..128].copy_from_slice(&self.bloom[2].to_le_bytes());
        dst[128..136].copy_from_slice(&self.bloom[3].to_le_bytes());
        dst[136..144].copy_from_slice(&self.bloom[4].to_le_bytes());
        dst[144..152].copy_from_slice(&self.bloom[5].to_le_bytes());
        dst[152..160].copy_from_slice(&self.bloom[6].to_le_bytes());
        dst[160..168].copy_from_slice(&self.bloom[7].to_le_bytes());
    }

    pub fn decode(src: &[u8]) -> Result<Self> {
        if src.len() < INDEX_ENTRY_BYTES {
            return Err(Error::Corrupt("manifest index entry truncated"));
        }
        let kind = PageKind::from_u8(src[0])?;
        let page_id = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
        let mut owner = [0u8; 32];
        owner.copy_from_slice(&src[8..40]);
        let mut key_low = [0u8; 32];
        key_low.copy_from_slice(&src[40..72]);
        let mut key_high = [0u8; 32];
        key_high.copy_from_slice(&src[72..104]);
        let r64 = |o: usize| -> u64 {
            u64::from_le_bytes([
                src[o],
                src[o + 1],
                src[o + 2],
                src[o + 3],
                src[o + 4],
                src[o + 5],
                src[o + 6],
                src[o + 7],
            ])
        };
        let bloom = [
            r64(104),
            r64(112),
            r64(120),
            r64(128),
            r64(136),
            r64(144),
            r64(152),
            r64(160),
        ];
        Ok(Self {
            kind,
            page_id,
            owner: H256::new(owner),
            key_low: H256::new(key_low),
            key_high: H256::new(key_high),
            bloom,
        })
    }

    #[inline]
    pub fn sort_key(&self) -> (u8, H256, H256) {
        (self.kind as u8, self.owner, self.key_low)
    }
}

pub fn encode_manifest_page(
    buf: &mut [u8; PAGE_SIZE],
    slice_id: SliceId,
    generation: u64,
    next_manifest_page: PageId,
    entries: &[IndexEntry],
) {
    assert!(entries.len() <= MANIFEST_ENTRIES_PER_PAGE);
    buf.fill(0);
    let mut off = PAGE_HEADER_LEN;
    for e in entries {
        e.encode(&mut buf[off..off + INDEX_ENTRY_BYTES]);
        off += INDEX_ENTRY_BYTES;
    }
    let hdr = PageHeader {
        kind: PageKind::Ix,
        flags: 0,
        count: entries.len() as u16,
        payload_end: off as u16,
        slice_id,
        generation,
        crc32c: 0,
        next_page: next_manifest_page,
        owner: H256::ZERO,
        fence_low: 0,
        fence_high: u64::MAX,
        bloom: [0; 8],
    };
    hdr.encode(&mut buf[..PAGE_HEADER_LEN]);
    let crc = compute_page_crc(buf);
    buf[20..24].copy_from_slice(&crc.to_le_bytes());
}

pub fn decode_manifest_page(
    buf: &[u8; PAGE_SIZE],
    verify_crc: bool,
    out: &mut StaticVec<IndexEntry>,
) -> Result<PageId> {
    let hdr = PageHeader::decode(buf)?;
    if hdr.kind != PageKind::Ix {
        return Err(Error::Corrupt("expected manifest page (PageKind::Ix)"));
    }
    if verify_crc {
        let actual = compute_page_crc(buf);
        if actual != hdr.crc32c {
            return Err(Error::ChecksumMismatch {
                expected: hdr.crc32c,
                actual,
            });
        }
    }
    let count = hdr.count as usize;
    if count > MANIFEST_ENTRIES_PER_PAGE {
        return Err(Error::Corrupt("manifest page entry count exceeds limit"));
    }
    let mut off = PAGE_HEADER_LEN;
    for _ in 0..count {
        let entry = IndexEntry::decode(&buf[off..off + INDEX_ENTRY_BYTES])?;
        out.push(entry)?;
        off += INDEX_ENTRY_BYTES;
    }
    Ok(hdr.next_page)
}

#[derive(Debug)]
struct SliceBuffers {
    gens: [StaticVec<IndexEntry>; 2],
    active: AtomicU8,
}

impl SliceBuffers {
    fn new(cap_per_slice: usize) -> Self {
        Self {
            gens: [
                StaticVec::with_capacity(cap_per_slice, "page_index_slice_gen0"),
                StaticVec::with_capacity(cap_per_slice, "page_index_slice_gen1"),
            ],
            active: AtomicU8::new(0),
        }
    }

    #[inline]
    fn active_idx(&self) -> usize {
        self.active.load(Ordering::Acquire) as usize
    }

    #[inline]
    fn active_slice(&self) -> &[IndexEntry] {
        self.gens[self.active_idx()].as_slice()
    }

    fn staging_mut(&mut self) -> &mut StaticVec<IndexEntry> {
        let inactive = 1 - self.active_idx();
        &mut self.gens[inactive]
    }

    fn publish(&self) {
        let inactive = (1 - self.active_idx()) as u8;
        self.active.store(inactive, Ordering::Release);
    }
}

/// Double-buffered per-slice RAM page index with exact 256-bit key fences and 128-bit bloom filters.
#[derive(Debug)]
pub struct PageIndex {
    num_slices: u16,
    slices: Box<[SliceBuffers]>,
    pub canary_broken_fence: bool,
}

impl PageIndex {
    pub fn new(num_slices: u16, max_entries_per_slice: usize) -> Self {
        assert!(
            num_slices > 0 && (num_slices as usize) <= MAX_SLICES && num_slices.is_power_of_two(),
            "num_slices must be power of two in 1..={MAX_SLICES}"
        );
        let mut v = Vec::with_capacity(num_slices as usize);
        for _ in 0..num_slices {
            v.push(SliceBuffers::new(max_entries_per_slice));
        }
        Self {
            num_slices,
            slices: v.into_boxed_slice(),
            canary_broken_fence: false,
        }
    }

    #[inline]
    pub fn num_slices(&self) -> u16 {
        self.num_slices
    }

    #[inline]
    pub fn slice_entries(&self, slice_id: SliceId) -> &[IndexEntry] {
        self.slices[slice_id as usize].active_slice()
    }

    pub fn stage_slice(&mut self, slice_id: SliceId, entries: &[IndexEntry]) -> Result<()> {
        let dst = self.slices[slice_id as usize].staging_mut();
        dst.clear();
        for (i, &e) in entries.iter().enumerate() {
            if i > 0 {
                assert!(
                    e.sort_key() > entries[i - 1].sort_key(),
                    "IndexEntry slice must be strictly sorted by (kind, owner, key_low)"
                );
            }
            dst.push(e)?;
        }
        Ok(())
    }

    pub fn begin_stage_slice(&mut self, slice_id: SliceId) -> &mut StaticVec<IndexEntry> {
        let dst = self.slices[slice_id as usize].staging_mut();
        dst.clear();
        dst
    }

    pub fn publish_slice(&self, slice_id: SliceId) {
        self.slices[slice_id as usize].publish();
    }

    pub fn total_pages(&self) -> usize {
        let mut total = 0usize;
        for s in &self.slices {
            total += s.active_slice().len();
        }
        total
    }

    pub fn clear_all(&mut self) {
        for s in &mut self.slices {
            s.gens[0].clear();
            s.gens[1].clear();
            s.active.store(0, Ordering::Release);
        }
    }

    #[inline]
    pub fn lookup(&self, kind: PageKind, owner: &H256, key: &H256) -> Option<PageId> {
        let slice_id = H256::slice_for(owner, key, self.num_slices);
        let entries = self.slices[slice_id as usize].active_slice();
        if entries.is_empty() {
            return None;
        }
        if self.canary_broken_fence {
            for e in entries {
                if e.kind == kind && e.owner == *owner {
                    return Some(e.page_id);
                }
            }
            return None;
        }
        let target = (kind as u8, *owner, *key);
        let idx = entries.partition_point(|e| e.sort_key() <= target);
        if idx == 0 {
            return None;
        }
        let cand = &entries[idx - 1];
        if cand.kind != kind || cand.owner != *owner {
            return None;
        }
        if *key < cand.key_low || *key > cand.key_high {
            return None;
        }
        if !bloom_may_contain(&cand.bloom, key) {
            return None;
        }
        Some(cand.page_id)
    }

    pub fn lookup_batch(
        &self,
        kind: PageKind,
        owners: &[H256],
        keys: &[H256],
        out: &mut [Option<PageId>],
    ) {
        assert_eq!(owners.len(), keys.len());
        assert_eq!(owners.len(), out.len());
        let n = keys.len();
        const PREFETCH_DIST: usize = 8;
        for i in 0..n {
            if i + PREFETCH_DIST < n {
                let s = H256::slice_for(
                    &owners[i + PREFETCH_DIST],
                    &keys[i + PREFETCH_DIST],
                    self.num_slices,
                );
                let slice = self.slices[s as usize].active_slice();
                if !slice.is_empty() {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        let mid = slice.len() >> 1;
                        let ptr = slice.as_ptr().add(mid).cast::<i8>();
                        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                            ptr,
                        );
                    }
                }
            }
            out[i] = self.lookup(kind, &owners[i], &keys[i]);
        }
    }

    pub fn check_slice_capacity(
        &self,
        slice_id: SliceId,
        needed: usize,
    ) -> core::result::Result<(), Refusal> {
        let cap = self.slices[slice_id as usize].gens[0].capacity();
        if needed > cap {
            return Err(Refusal::Full {
                resource: "page_index_slice",
                capacity: cap,
            });
        }
        Ok(())
    }
}
