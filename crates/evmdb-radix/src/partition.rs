//! Per-partition state, 512 KiB MDTS sequential writer/reader, trailer persistence, and sliced compaction.

use crate::bloom::BlockedBloomFilter;
use crate::fence::{FENCE_FLAG_PREFIX_COLLISION, FenceEntry, SparseFenceDir};
use crate::io_pool::{
    MDTS_BURST_BYTES, PartitionFdSlot, open_odirect_file, read_exact_aligned, write_all_aligned,
};
use crate::memtable::PartitionMemtable;
use crate::page::{
    decode_account_page_records, decode_storage_page_records, pack_account_page, pack_storage_page,
};
use crate::record::{DiskAccountRecord, DiskStorageRecord};
use core::cmp::Ordering;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempodb_primitives::{AlignedBuf, Error, PAGE_SIZE, Result, crc32c, crc32c_update};

const FOOTER_MAGIC: [u8; 8] = *b"RDXPART2";

/// Canonical filename for partition `part_id` at `generation`.
pub fn partition_file_path(dir: &Path, part_id: u8, generation: u64) -> PathBuf {
    dir.join(format!("part_{part_id:03}_g{generation:08}.rdx"))
}

/// Optional bounded per-partition 4 KiB page cache populated by `prefetch_batch`.
#[derive(Debug, Default)]
pub struct PartitionPageCache {
    capacity: usize,
    pages: HashMap<u32, Box<[u8; PAGE_SIZE]>>,
    order: Vec<u32>,
    cursor: usize,
}

impl PartitionPageCache {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity,
            pages: HashMap::new(),
            order: Vec::new(),
            cursor: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn get(&self, page_idx: u32) -> Option<&[u8; PAGE_SIZE]> {
        if self.capacity == 0 {
            return None;
        }
        self.pages.get(&page_idx).map(|b| b.as_ref())
    }

    pub fn insert(&mut self, page_idx: u32, data: &[u8; PAGE_SIZE]) {
        if self.capacity == 0 {
            return;
        }
        if let Some(existing) = self.pages.get_mut(&page_idx) {
            existing.copy_from_slice(data);
            return;
        }
        let boxed = Box::new(*data);
        if self.pages.len() < self.capacity {
            self.order.push(page_idx);
            self.pages.insert(page_idx, boxed);
        } else if !self.order.is_empty() {
            let evict_idx = self.cursor % self.order.len();
            let old_key = self.order[evict_idx];
            self.pages.remove(&old_key);
            self.order[evict_idx] = page_idx;
            self.pages.insert(page_idx, boxed);
            self.cursor = self.cursor.wrapping_add(1);
        }
    }

    pub fn clear(&mut self) {
        self.pages.clear();
        self.order.clear();
        self.cursor = 0;
    }

    pub fn ram_bytes(&self) -> usize {
        self.pages.len() * (PAGE_SIZE + 32)
    }
}

/// Decoded partition metadata + in-RAM index for one of the 256 shared-nothing partitions.
#[derive(Debug)]
pub struct PartitionState {
    pub part_id: u8,
    pub generation: u64,
    pub file: Option<Arc<File>>,
    pub acct_page_count: u32,
    pub stor_page_count: u32,
    pub acct_key_count: u64,
    pub stor_key_count: u64,
    pub acct_bloom: BlockedBloomFilter,
    pub stor_bloom: BlockedBloomFilter,
    pub acct_fences: SparseFenceDir,
    pub stor_fences: SparseFenceDir,
    pub l0: PartitionMemtable,
    pub page_cache: PartitionPageCache,
}

impl PartitionState {
    pub fn empty(part_id: u8, page_cache_cap: usize) -> Self {
        Self {
            part_id,
            generation: 0,
            file: None,
            acct_page_count: 0,
            stor_page_count: 0,
            acct_key_count: 0,
            stor_key_count: 0,
            acct_bloom: BlockedBloomFilter::empty(),
            stor_bloom: BlockedBloomFilter::empty(),
            acct_fences: SparseFenceDir::empty(),
            stor_fences: SparseFenceDir::empty(),
            l0: PartitionMemtable::new(),
            page_cache: PartitionPageCache::with_capacity(page_cache_cap),
        }
    }

    #[inline]
    pub fn fd_slot(&self) -> Option<PartitionFdSlot> {
        self.file.as_ref().map(|f| PartitionFdSlot {
            file: Arc::clone(f),
            generation: self.generation,
        })
    }

    /// RAM bytes used solely by the L2 persistent index (Blooms + 2-level sparse fence directories).
    #[inline]
    pub fn index_ram_bytes(&self) -> usize {
        self.acct_bloom.ram_bytes()
            + self.stor_bloom.ram_bytes()
            + self.acct_fences.ram_bytes()
            + self.stor_fences.ram_bytes()
    }
}

/// Newly built on-disk L2 image for one partition (returned by streaming bulk-ingest or compaction).
#[derive(Debug)]
pub struct BuiltPartitionImage {
    pub part_id: u8,
    pub generation: u64,
    pub file: Arc<File>,
    pub acct_page_count: u32,
    pub stor_page_count: u32,
    pub acct_key_count: u64,
    pub stor_key_count: u64,
    pub acct_bloom: BlockedBloomFilter,
    pub stor_bloom: BlockedBloomFilter,
    pub acct_fences: SparseFenceDir,
    pub stor_fences: SparseFenceDir,
    pub bytes_written: u64,
}

/// Decoded 4 KiB partition footer page.
#[derive(Debug, Clone, Copy)]
struct PartitionFooter {
    part_id: u8,
    generation: u64,
    acct_page_count: u32,
    stor_page_count: u32,
    acct_key_count: u64,
    stor_key_count: u64,
    trailer_offset: u64,
    trailer_len: u32,
    trailer_crc32c: u32,
    acct_bloom_len: u32,
    stor_bloom_len: u32,
    acct_fence_len: u32,
    stor_fence_len: u32,
}

impl PartitionFooter {
    fn encode(&self) -> [u8; PAGE_SIZE] {
        let mut buf = [0u8; PAGE_SIZE];
        buf[0..8].copy_from_slice(&FOOTER_MAGIC);
        buf[8..12].copy_from_slice(&(self.part_id as u32).to_le_bytes());
        buf[12..20].copy_from_slice(&self.generation.to_le_bytes());
        buf[20..24].copy_from_slice(&self.acct_page_count.to_le_bytes());
        buf[24..28].copy_from_slice(&self.stor_page_count.to_le_bytes());
        buf[28..36].copy_from_slice(&self.acct_key_count.to_le_bytes());
        buf[36..44].copy_from_slice(&self.stor_key_count.to_le_bytes());
        buf[44..52].copy_from_slice(&self.trailer_offset.to_le_bytes());
        buf[52..56].copy_from_slice(&self.trailer_len.to_le_bytes());
        buf[56..60].copy_from_slice(&self.trailer_crc32c.to_le_bytes());
        buf[60..64].copy_from_slice(&self.acct_bloom_len.to_le_bytes());
        buf[64..68].copy_from_slice(&self.stor_bloom_len.to_le_bytes());
        buf[68..72].copy_from_slice(&self.acct_fence_len.to_le_bytes());
        buf[72..76].copy_from_slice(&self.stor_fence_len.to_le_bytes());
        let mut crc = crc32c(&buf[0..76]);
        crc = crc32c_update(crc, &buf[80..PAGE_SIZE]);
        buf[76..80].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8; PAGE_SIZE], expected_part: u8, expected_gen: u64) -> Result<Self> {
        if buf[0..8] != FOOTER_MAGIC {
            return Err(Error::Corrupt("partition footer bad magic"));
        }
        let stored_crc = u32::from_le_bytes([buf[76], buf[77], buf[78], buf[79]]);
        let mut actual_crc = crc32c(&buf[0..76]);
        actual_crc = crc32c_update(actual_crc, &buf[80..PAGE_SIZE]);
        if actual_crc != stored_crc {
            return Err(Error::ChecksumMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }
        let part_id_u32 = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        if part_id_u32 != expected_part as u32 {
            return Err(Error::Corrupt("partition footer part_id mismatch"));
        }
        let read_u32 = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let read_u64 = |o: usize| {
            u64::from_le_bytes([
                buf[o],
                buf[o + 1],
                buf[o + 2],
                buf[o + 3],
                buf[o + 4],
                buf[o + 5],
                buf[o + 6],
                buf[o + 7],
            ])
        };
        let generation = read_u64(12);
        if generation != expected_gen {
            return Err(Error::Corrupt("partition footer generation mismatch"));
        }
        Ok(Self {
            part_id: expected_part,
            generation,
            acct_page_count: read_u32(20),
            stor_page_count: read_u32(24),
            acct_key_count: read_u64(28),
            stor_key_count: read_u64(36),
            trailer_offset: read_u64(44),
            trailer_len: read_u32(52),
            trailer_crc32c: read_u32(56),
            acct_bloom_len: read_u32(60),
            stor_bloom_len: read_u32(64),
            acct_fence_len: read_u32(68),
            stor_fence_len: read_u32(72),
        })
    }
}

/// Streaming 512 KiB MDTS-burst aligned writer for one partition file.
struct BurstWriter {
    file: File,
    buf: AlignedBuf,
    buf_pos: usize,
    file_off: u64,
}

impl BurstWriter {
    fn new(file: File) -> Result<Self> {
        let buf = AlignedBuf::new_zeroed(MDTS_BURST_BYTES, PAGE_SIZE)?;
        Ok(Self {
            file,
            buf,
            buf_pos: 0,
            file_off: 0,
        })
    }

    fn write_page(&mut self, page: &[u8; PAGE_SIZE]) -> Result<()> {
        if self.buf_pos + PAGE_SIZE > self.buf.len() {
            self.flush_burst()?;
        }
        let dst = &mut self.buf.as_mut_slice()[self.buf_pos..self.buf_pos + PAGE_SIZE];
        dst.copy_from_slice(page);
        self.buf_pos += PAGE_SIZE;
        Ok(())
    }

    fn write_aligned_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let mut off = 0usize;
        while off < bytes.len() {
            let mut page = [0u8; PAGE_SIZE];
            let take = (bytes.len() - off).min(PAGE_SIZE);
            page[..take].copy_from_slice(&bytes[off..off + take]);
            self.write_page(&page)?;
            off += take;
        }
        Ok(())
    }

    fn flush_burst(&mut self) -> Result<()> {
        if self.buf_pos == 0 {
            return Ok(());
        }
        write_all_aligned(&self.file, &self.buf, self.buf_pos, self.file_off)?;
        self.file_off += self.buf_pos as u64;
        self.buf_pos = 0;
        Ok(())
    }

    fn finish_and_sync(mut self) -> Result<(File, u64)> {
        self.flush_burst()?;
        self.file.sync_data().map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "BurstWriter::sync_data",
        })?;
        Ok((self.file, self.file_off))
    }
}

/// Write a sorted slice of live account records and live storage records for `part_id` directly
/// into a brand-new `O_DIRECT` partition file in 512 KiB MDTS bursts (zero WAL, zero spill).
///
/// Precondition: `accounts` are sorted by `hashed_addr` and contain only live records;
/// `storage` are sorted by `(hashed_slot, hashed_addr)` and contain only non-zero records.
pub fn write_partition_image(
    dir: &Path,
    part_id: u8,
    generation: u64,
    accounts: &[DiskAccountRecord],
    storage: &[DiskStorageRecord],
) -> Result<BuiltPartitionImage> {
    let path = partition_file_path(dir, part_id, generation);
    let write_file = open_odirect_file(&path, true, true, true)?;
    let mut writer = BurstWriter::new(write_file)?;

    let mut acct_bloom = BlockedBloomFilter::with_expected_keys(accounts.len());
    let mut stor_bloom = BlockedBloomFilter::with_expected_keys(storage.len());
    let mut acct_fence_entries = Vec::with_capacity(accounts.len().div_ceil(24));
    let mut stor_fence_entries = Vec::with_capacity(storage.len().div_ceil(36));

    let mut page_buf = [0u8; PAGE_SIZE];
    let mut next_page_idx = 0u32;

    // 1. Stream Account L2 pages (co-located state + inline Merkle summary).
    let mut pos = 0usize;
    let mut prev_max_prefix: Option<[u8; 16]> = None;
    while pos < accounts.len() {
        let (consumed, _hint) =
            pack_account_page(&accounts[pos..], part_id, next_page_idx, &mut page_buf)?;
        let slice = &accounts[pos..pos + consumed];
        for r in slice {
            acct_bloom.insert_account(&tempodb_primitives::H256(r.hashed_addr));
        }
        let mut min_prefix = [0u8; 16];
        min_prefix.copy_from_slice(&slice[0].hashed_addr[0..16]);
        let mut max_prefix = [0u8; 16];
        max_prefix.copy_from_slice(&slice[consumed - 1].hashed_addr[0..16]);
        let flags = if prev_max_prefix == Some(min_prefix) {
            FENCE_FLAG_PREFIX_COLLISION
        } else {
            0
        };
        acct_fence_entries.push(FenceEntry {
            min_key_prefix: min_prefix,
            page_idx: next_page_idx,
            entry_count: consumed as u16,
            flags,
        });
        prev_max_prefix = Some(max_prefix);
        writer.write_page(&page_buf)?;
        next_page_idx += 1;
        pos += consumed;
    }
    let acct_page_count = next_page_idx;

    // 2. Stream Storage L2 pages (co-located state + inline Merkle summary).
    let mut spos = 0usize;
    let mut prev_stor_max: Option<[u8; 16]> = None;
    while spos < storage.len() {
        let (consumed, _hint) =
            pack_storage_page(&storage[spos..], part_id, next_page_idx, &mut page_buf)?;
        let slice = &storage[spos..spos + consumed];
        for r in slice {
            stor_bloom.insert_storage(
                &tempodb_primitives::H256(r.hashed_addr),
                &tempodb_primitives::H256(r.hashed_slot),
            );
        }
        let mut min_prefix = [0u8; 16];
        min_prefix.copy_from_slice(&slice[0].hashed_slot[0..16]);
        let mut max_prefix = [0u8; 16];
        max_prefix.copy_from_slice(&slice[consumed - 1].hashed_slot[0..16]);
        let flags = if prev_stor_max == Some(min_prefix) {
            FENCE_FLAG_PREFIX_COLLISION
        } else {
            0
        };
        stor_fence_entries.push(FenceEntry {
            min_key_prefix: min_prefix,
            page_idx: next_page_idx,
            entry_count: consumed as u16,
            flags,
        });
        prev_stor_max = Some(max_prefix);
        writer.write_page(&page_buf)?;
        next_page_idx += 1;
        spos += consumed;
    }
    let stor_page_count = next_page_idx - acct_page_count;

    // 3. Serialize Bloom filters + 2-level sparse fence directories into 4 KiB-aligned trailer.
    let acct_fences = SparseFenceDir::from_entries(acct_fence_entries);
    let stor_fences = SparseFenceDir::from_entries(stor_fence_entries);
    let trailer_offset = (next_page_idx as u64) * (PAGE_SIZE as u64);

    let mut trailer = Vec::new();
    let p0 = trailer.len();
    acct_bloom.encode_into(&mut trailer);
    let acct_bloom_len = (trailer.len() - p0) as u32;

    let p1 = trailer.len();
    stor_bloom.encode_into(&mut trailer);
    let stor_bloom_len = (trailer.len() - p1) as u32;

    let p2 = trailer.len();
    acct_fences.encode_into(&mut trailer);
    let acct_fence_len = (trailer.len() - p2) as u32;

    let p3 = trailer.len();
    stor_fences.encode_into(&mut trailer);
    let stor_fence_len = (trailer.len() - p3) as u32;

    let trailer_len = trailer.len() as u32;
    let trailer_crc32c = crc32c(&trailer);
    writer.write_aligned_bytes(&trailer)?;

    // 4. Write 4 KiB CRC32C footer page and fdatasync.
    let footer = PartitionFooter {
        part_id,
        generation,
        acct_page_count,
        stor_page_count,
        acct_key_count: accounts.len() as u64,
        stor_key_count: storage.len() as u64,
        trailer_offset,
        trailer_len,
        trailer_crc32c,
        acct_bloom_len,
        stor_bloom_len,
        acct_fence_len,
        stor_fence_len,
    };
    writer.write_page(&footer.encode())?;
    let (_write_file, bytes_written) = writer.finish_and_sync()?;

    // Open clean read-only O_DIRECT handle for shared multi-worker io_uring reads.
    let ro_file = Arc::new(open_odirect_file(&path, false, false, false)?);

    Ok(BuiltPartitionImage {
        part_id,
        generation,
        file: ro_file,
        acct_page_count,
        stor_page_count,
        acct_key_count: accounts.len() as u64,
        stor_key_count: storage.len() as u64,
        acct_bloom,
        stor_bloom,
        acct_fences,
        stor_fences,
        bytes_written,
    })
}

/// Fast reopen of one partition from its on-disk footer + trailer (reads only a few KiB!).
pub fn load_partition_state(
    dir: &Path,
    part_id: u8,
    generation: u64,
    page_cache_cap: usize,
) -> Result<PartitionState> {
    if generation == 0 {
        return Ok(PartitionState::empty(part_id, page_cache_cap));
    }
    let path = partition_file_path(dir, part_id, generation);
    let file = open_odirect_file(&path, false, false, false)?;
    let file_len = file
        .metadata()
        .map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "load_partition_state::metadata",
        })?
        .len();
    if file_len < PAGE_SIZE as u64 || !file_len.is_multiple_of(PAGE_SIZE as u64) {
        return Err(Error::Corrupt("partition file size unaligned or truncated"));
    }

    let mut footer_buf = AlignedBuf::new_zeroed(PAGE_SIZE, PAGE_SIZE)?;
    read_exact_aligned(&file, &mut footer_buf, PAGE_SIZE, file_len - PAGE_SIZE as u64)?;
    let footer_arr = <&[u8; PAGE_SIZE]>::try_from(footer_buf.as_slice())
        .map_err(|_| Error::Corrupt("footer buf len"))?;
    let footer = PartitionFooter::decode(footer_arr, part_id, generation)?;

    let aligned_trailer_len = (footer.trailer_len as usize).div_ceil(PAGE_SIZE) * PAGE_SIZE;
    let mut trailer_buf = AlignedBuf::new_zeroed(aligned_trailer_len.max(PAGE_SIZE), PAGE_SIZE)?;
    if aligned_trailer_len > 0 {
        read_exact_aligned(
            &file,
            &mut trailer_buf,
            aligned_trailer_len,
            footer.trailer_offset,
        )?;
    }
    let trailer = &trailer_buf.as_slice()[..footer.trailer_len as usize];
    let actual_crc = crc32c(trailer);
    if actual_crc != footer.trailer_crc32c {
        return Err(Error::ChecksumMismatch {
            expected: footer.trailer_crc32c,
            actual: actual_crc,
        });
    }

    let mut off = 0usize;
    let ab_end = off + footer.acct_bloom_len as usize;
    let sb_end = ab_end + footer.stor_bloom_len as usize;
    let af_end = sb_end + footer.acct_fence_len as usize;
    let sf_end = af_end + footer.stor_fence_len as usize;
    if sf_end != trailer.len() {
        return Err(Error::Corrupt("partition trailer section sizes mismatch"));
    }

    let acct_bloom = BlockedBloomFilter::decode(&trailer[off..ab_end])?;
    off = ab_end;
    let stor_bloom = BlockedBloomFilter::decode(&trailer[off..sb_end])?;
    off = sb_end;
    let acct_fences = SparseFenceDir::decode(&trailer[off..af_end])?;
    off = af_end;
    let stor_fences = SparseFenceDir::decode(&trailer[off..sf_end])?;

    Ok(PartitionState {
        part_id,
        generation,
        file: Some(Arc::new(file)),
        acct_page_count: footer.acct_page_count,
        stor_page_count: footer.stor_page_count,
        acct_key_count: footer.acct_key_count,
        stor_key_count: footer.stor_key_count,
        acct_bloom,
        stor_bloom,
        acct_fences,
        stor_fences,
        l0: PartitionMemtable::new(),
        page_cache: PartitionPageCache::with_capacity(page_cache_cap),
    })
}

/// Sequentially read all existing L2 account and storage records from a partition file in 512 KiB
/// `O_DIRECT` bursts for sliced compaction.
pub fn scan_partition_l2(
    file: &File,
    part_id: u8,
    acct_page_count: u32,
    stor_page_count: u32,
    acct_hint: usize,
    stor_hint: usize,
) -> Result<(Vec<DiskAccountRecord>, Vec<DiskStorageRecord>)> {
    let mut accounts = Vec::with_capacity(acct_hint);
    let mut storage = Vec::with_capacity(stor_hint);
    let total_pages = acct_page_count + stor_page_count;
    if total_pages == 0 {
        return Ok((accounts, storage));
    }

    let burst_pages = MDTS_BURST_BYTES / PAGE_SIZE;
    let mut buf = AlignedBuf::new_zeroed(MDTS_BURST_BYTES, PAGE_SIZE)?;
    let mut page_idx = 0u32;

    while page_idx < total_pages {
        let count = ((total_pages - page_idx) as usize).min(burst_pages);
        let bytes = count * PAGE_SIZE;
        read_exact_aligned(file, &mut buf, bytes, (page_idx as u64) * (PAGE_SIZE as u64))?;
        for i in 0..count {
            let cur_page = page_idx + i as u32;
            let raw = &buf.as_slice()[i * PAGE_SIZE..(i + 1) * PAGE_SIZE];
            let arr = <&[u8; PAGE_SIZE]>::try_from(raw)
                .map_err(|_| Error::Corrupt("burst slice page len"))?;
            if cur_page < acct_page_count {
                decode_account_page_records(arr, part_id, cur_page, &mut accounts)?;
            } else {
                decode_storage_page_records(arr, part_id, cur_page, &mut storage)?;
            }
        }
        page_idx += count as u32;
    }

    Ok((accounts, storage))
}

/// Merge sorted L2 accounts with sorted L0 accounts (L0 wins on equal key) and drop tombstones.
pub fn merge_accounts_drop_tombstones(
    l2: &[DiskAccountRecord],
    l0: &[DiskAccountRecord],
) -> Vec<DiskAccountRecord> {
    let mut out = Vec::with_capacity(l2.len() + l0.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < l2.len() && j < l0.len() {
        match l2[i].hashed_addr.cmp(&l0[j].hashed_addr) {
            Ordering::Less => {
                if l2[i].is_present() {
                    out.push(l2[i]);
                }
                i += 1;
            }
            Ordering::Greater => {
                if l0[j].is_present() {
                    out.push(l0[j]);
                }
                j += 1;
            }
            Ordering::Equal => {
                if l0[j].is_present() {
                    out.push(l0[j]);
                }
                i += 1;
                j += 1;
            }
        }
    }
    while i < l2.len() {
        if l2[i].is_present() {
            out.push(l2[i]);
        }
        i += 1;
    }
    while j < l0.len() {
        if l0[j].is_present() {
            out.push(l0[j]);
        }
        j += 1;
    }
    out
}

/// Merge sorted L2 storage records with sorted L0 storage records (L0 wins on equal key)
/// and drop zero-value tombstones.
pub fn merge_storage_drop_tombstones(
    l2: &[DiskStorageRecord],
    l0: &[DiskStorageRecord],
) -> Vec<DiskStorageRecord> {
    let mut out = Vec::with_capacity(l2.len() + l0.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < l2.len() && j < l0.len() {
        match l2[i].cmp_key(&l0[j]) {
            Ordering::Less => {
                if l2[i].is_present() {
                    out.push(l2[i]);
                }
                i += 1;
            }
            Ordering::Greater => {
                if l0[j].is_present() {
                    out.push(l0[j]);
                }
                j += 1;
            }
            Ordering::Equal => {
                if l0[j].is_present() {
                    out.push(l0[j]);
                }
                i += 1;
                j += 1;
            }
        }
    }
    while i < l2.len() {
        if l2[i].is_present() {
            out.push(l2[i]);
        }
        i += 1;
    }
    while j < l0.len() {
        if l0[j].is_present() {
            out.push(l0[j]);
        }
        j += 1;
    }
    out
}
