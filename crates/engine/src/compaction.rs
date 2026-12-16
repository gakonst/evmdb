use tempodb_io::{Completion, FileId, IoEngine, IoOp};
use tempodb_pages::{
    ACCOUNT_ENCODED_LEN, IndexEntry, MANIFEST_ENTRIES_PER_PAGE, PageBuilder, PageIndex, PageKind,
    PageReader, SliceMeta, SuperblockMachine, decode_account, decode_slot_value, encode_account,
    encode_manifest_page, encode_slot_value,
};
use tempodb_primitives::{
    BlockNum, Error, H256, PAGE_SIZE, PageId, Refusal, Result, SliceId, StaticVec,
};
use tempodb_wal::{DeltaEntry, DeltaEntryKind, DeltaLayer, DeltaValue};

use crate::config::Canary;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionState {
    Idle,
    BarActive,
    ReadingSlice,
    Merging,
    WritingBurst,
    WritingManifest,
    SyncingSlice,
    PublishingIndex,
    Reclaiming,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionStats {
    pub slices_compacted: u64,
    pub pages_written: u64,
    pub pages_reclaimed: u64,
    pub beats_executed: u64,
    pub write_bursts: u64,
}

#[derive(Debug, Clone, Copy)]
struct MergedKv {
    kind: PageKind,
    owner: H256,
    key: H256,
    /// Account (104B) or U256 minimal BE (1..=32B).
    val: [u8; ACCOUNT_ENCODED_LEN],
    val_len: u8,
}

impl MergedKv {
    #[inline]
    fn sort_key(&self) -> (u8, H256, H256) {
        (self.kind as u8, self.owner, self.key)
    }
}

/// TigerBeetle-style Paced Sliced Compaction State Machine.
///
/// Rewrites one or more keyspace slices per block beat sequentially using CoW pages and
/// coalesced fixed-buffer write bursts, then atomically flips the per-slice double-buffered
/// `PageIndex` AFTER the new alternating Superblock is durably synced.
#[derive(Debug)]
pub struct CompactionMachine {
    state: CompactionState,
    num_slices: u16,
    blocks_per_bar: BlockNum,
    max_uncompacted_bars: BlockNum,
    next_rr_slice: SliceId,
    /// Preallocated zero-heap merge scratch buffers.
    delta_scratch: StaticVec<DeltaEntry>,
    merged: StaticVec<MergedKv>,
    new_entries: StaticVec<IndexEntry>,
    old_manifest_pages: StaticVec<PageId>,
    ops: StaticVec<IoOp>,
    cqes: StaticVec<Completion>,
    pub stats: CompactionStats,
    pub canary: Canary,
}

impl CompactionMachine {
    pub fn new(
        num_slices: u16,
        blocks_per_bar: BlockNum,
        max_uncompacted_bars: BlockNum,
        max_merge_entries: usize,
        max_pages_per_slice: usize,
    ) -> Self {
        Self {
            state: CompactionState::Idle,
            num_slices,
            blocks_per_bar,
            max_uncompacted_bars,
            next_rr_slice: 0,
            delta_scratch: StaticVec::with_capacity(max_merge_entries, "compact_delta_scratch"),
            merged: StaticVec::with_capacity(max_merge_entries, "compact_merged_kv"),
            new_entries: StaticVec::with_capacity(max_pages_per_slice, "compact_new_entries"),
            old_manifest_pages: StaticVec::with_capacity(64, "compact_old_manifests"),
            ops: StaticVec::with_capacity(128, "compact_ops"),
            cqes: StaticVec::with_capacity(128, "compact_cqes"),
            stats: CompactionStats::default(),
            canary: Canary::None,
        }
    }

    #[inline]
    pub fn state(&self) -> CompactionState {
        self.state
    }

    /// Enforce the hard `<= max_uncompacted_bars` backpressure invariant before ingesting a block.
    pub fn check_bar_backpressure(
        &self,
        current_block: BlockNum,
        delta: &DeltaLayer,
    ) -> Result<()> {
        if self.canary == Canary::SkipBarBackpressure {
            return Ok(());
        }
        if delta.is_empty() {
            return Ok(());
        }
        let min_merged = delta.min_merged_block();
        let max_lag = self.blocks_per_bar * self.max_uncompacted_bars;
        if current_block > min_merged + max_lag {
            return Err(Refusal::Full {
                resource: "delta_bars",
                capacity: self.max_uncompacted_bars as usize,
            }
            .into());
        }
        Ok(())
    }

    /// Execute one deterministic compaction beat for `block_num`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_beat<E: IoEngine>(
        &mut self,
        io: &mut E,
        buf_base: u16,
        buf_count: usize,
        block_num: BlockNum,
        state_root: H256,
        wal_seq: u64,
        wal_offset: u64,
        ndb_gen: u64,
        ndb_block: BlockNum,
        ndb_root: H256,
        ndb_wal_seq: u64,
        ndb_wal_offset: u64,
        sb_machine: &mut SuperblockMachine,
        delta: &mut DeltaLayer,
        index: &mut PageIndex,
    ) -> Result<u32> {
        assert!(buf_count >= 2);
        self.state = CompactionState::BarActive;
        self.stats.beats_executed += 1;

        // Exact TigerBeetle bar pacing: each slice merges at most once per bar of K blocks,
        // yielding an exact uniform quota = remaining_in_bar / beats_left (zero end-of-bar spike!).
        let bar_idx = block_num.saturating_sub(1) / self.blocks_per_bar;
        let bar_start = bar_idx * self.blocks_per_bar;
        let beat_in_bar = block_num.saturating_sub(1) % self.blocks_per_bar;
        let beats_left = self.blocks_per_bar - beat_in_bar;
        let mut remaining_in_bar = 0u64;
        for s in 0..self.num_slices {
            if delta.slice_merged_block(s) <= bar_start
                && (delta.slice_dirty_count(s) > 0 || !delta.is_empty())
            {
                remaining_in_bar += 1;
            }
        }
        if remaining_in_bar == 0 {
            self.state = CompactionState::Idle;
            return Ok(0);
        }
        let quota = remaining_in_bar.div_ceil(beats_left).max(1) as u32;
        let mut done = 0u32;

        for _ in 0..quota {
            let sid = match self.pick_slice_for_beat(block_num, delta) {
                Some(s) => s,
                None => break,
            };
            self.compact_one_slice(
                io,
                buf_base,
                buf_count,
                sid,
                block_num,
                state_root,
                wal_seq,
                wal_offset,
                ndb_gen,
                ndb_block,
                ndb_root,
                ndb_wal_seq,
                ndb_wal_offset,
                sb_machine,
                delta,
                index,
            )?;
            done += 1;
        }

        self.state = CompactionState::Idle;
        Ok(done)
    }

    fn pick_slice_for_beat(&mut self, block_num: BlockNum, delta: &DeltaLayer) -> Option<SliceId> {
        let bar_start = (block_num.saturating_sub(1) / self.blocks_per_bar) * self.blocks_per_bar;
        for step in 0..self.num_slices {
            let s = (self.next_rr_slice + step) % self.num_slices;
            if delta.slice_merged_block(s) <= bar_start {
                self.next_rr_slice = (s + 1) % self.num_slices;
                return Some(s);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_one_slice<E: IoEngine>(
        &mut self,
        io: &mut E,
        buf_base: u16,
        buf_count: usize,
        slice_id: SliceId,
        up_to_block: BlockNum,
        state_root: H256,
        wal_seq: u64,
        wal_offset: u64,
        ndb_gen: u64,
        ndb_block: BlockNum,
        ndb_root: H256,
        ndb_wal_seq: u64,
        ndb_wal_offset: u64,
        sb_machine: &mut SuperblockMachine,
        delta: &mut DeltaLayer,
        index: &mut PageIndex,
    ) -> Result<()> {
        let verify_crc = self.canary != Canary::IgnorePageCrc;
        let skip_wipe = self.canary == Canary::SkipEip6780Wipe;

        // 1. Collect old slice pages and read them in batched fixed-buffer reads.
        self.state = CompactionState::ReadingSlice;
        self.merged.clear();
        self.old_manifest_pages.clear();

        let old_manifest_head = sb_machine.active().slices[slice_id as usize].manifest_page;
        // Walk manifest chain to know which manifest pages to defer-free after flip.
        let mut cur_mp = old_manifest_head;
        let mut mp_guard = 0usize;
        while cur_mp != 0 {
            assert!(mp_guard < 64, "manifest chain cycle");
            mp_guard += 1;
            self.old_manifest_pages.push(cur_mp)?;
            io.read_sync(
                FileId::DATA,
                (cur_mp as u64) * (PAGE_SIZE as u64),
                PAGE_SIZE as u32,
                buf_base,
            )?;
            let page_arr: &[u8; PAGE_SIZE] = io.buf(buf_base)[..PAGE_SIZE]
                .try_into()
                .map_err(|_| Error::Corrupt("buf smaller than PAGE_SIZE"))?;
            let hdr = tempodb_pages::PageHeader::decode(page_arr)?;
            cur_mp = hdr.next_page;
        }

        // Read all existing active data pages in this slice (from live PageIndex) in batched IOs.
        let old_pages_count = index.slice_entries(slice_id).len();
        let mut base = 0usize;
        while base < old_pages_count {
            let chunk = (old_pages_count - base).min(buf_count.min(self.ops.capacity()));
            self.ops.clear();
            self.cqes.clear();
            for j in 0..chunk {
                let pid = index.slice_entries(slice_id)[base + j].page_id;
                self.ops.push(IoOp::read(
                    (j + 1) as u64,
                    FileId::DATA,
                    (pid as u64) * (PAGE_SIZE as u64),
                    PAGE_SIZE as u32,
                    buf_base + (j as u16),
                ))?;
                self.cqes.push(Completion { id: 0, res: 0 })?;
            }
            let n = io.submit_and_wait(self.ops.as_slice(), self.cqes.as_mut_slice())?;
            assert_eq!(n, chunk);
            for c in self.cqes.as_slice() {
                if c.res < 0 || (c.res as usize) != PAGE_SIZE {
                    return Err(Error::Io {
                        errno: if c.res < 0 { -c.res } else { 5 },
                        context: "compact read old slice page",
                    });
                }
            }
            for j in 0..chunk {
                let bidx = buf_base + (j as u16);
                let page_arr: &[u8; PAGE_SIZE] = io.buf(bidx)[..PAGE_SIZE]
                    .try_into()
                    .map_err(|_| Error::Corrupt("buf smaller than PAGE_SIZE"))?;
                let reader = PageReader::open(page_arr, verify_crc)?;
                let kind = reader.header().kind;
                let owner = reader.header().owner;
                // Check EIP-6780 destroy mark on old storage pages!
                if !skip_wipe
                    && kind == PageKind::Fs
                    && delta
                        .slice_has_destroy_for(slice_id, &owner, up_to_block)
                        .is_some()
                {
                    continue;
                }
                for idx in 0..reader.count() {
                    let (k, v) = reader.entry_at(idx)?;
                    let mut val = [0u8; ACCOUNT_ENCODED_LEN];
                    val[..v.len()].copy_from_slice(v);
                    self.merged.push(MergedKv {
                        kind,
                        owner,
                        key: k,
                        val,
                        val_len: v.len() as u8,
                    })?;
                }
            }
            base += chunk;
        }

        // 2. Collect O(dirty_in_slice) uncompacted entries from DeltaLayer and merge!
        self.state = CompactionState::Merging;
        delta.collect_slice_entries(slice_id, up_to_block, &mut self.delta_scratch)?;

        // Apply delta entries into `self.merged` (overwrite existing or append, mark deletes with val_len=0).
        for &de in self.delta_scratch.as_slice() {
            let kind = match de.kind {
                DeltaEntryKind::Account => PageKind::Fa,
                DeltaEntryKind::Slot => PageKind::Fs,
            };
            // Drop pre-destroy slot writes if account was destroyed later in same bar!
            if !skip_wipe
                && kind == PageKind::Fs
                && let Some(dbn) = delta.slice_has_destroy_for(slice_id, &de.owner, up_to_block)
                && de.block_num < dbn
            {
                continue;
            }

            let mut val = [0u8; ACCOUNT_ENCODED_LEN];
            let val_len: u8 = match de.value {
                DeltaValue::AccountPut(acc) => {
                    encode_account(&acc, &mut val);
                    ACCOUNT_ENCODED_LEN as u8
                }
                DeltaValue::AccountDel | DeltaValue::SlotDel => 0,
                DeltaValue::SlotPut(u) => {
                    let mut tmp = [0u8; 32];
                    let enc = encode_slot_value(&u, &mut tmp);
                    val[..enc.len()].copy_from_slice(enc);
                    enc.len() as u8
                }
            };

            let target = (kind as u8, de.owner, de.key);
            let mut found = false;
            for item in self.merged.as_mut_slice() {
                if item.sort_key() == target {
                    item.val = val;
                    item.val_len = val_len;
                    found = true;
                    break;
                }
            }
            if !found && val_len > 0 {
                self.merged.push(MergedKv {
                    kind,
                    owner: de.owner,
                    key: de.key,
                    val,
                    val_len,
                })?;
            }
        }

        // Filter out tombstones (val_len == 0) in-place and sort strictly by (kind, owner, key).
        let mut w = 0usize;
        let mlen = self.merged.len();
        {
            let ms = self.merged.as_mut_slice();
            for r in 0..mlen {
                if ms[r].val_len > 0 {
                    ms[w] = ms[r];
                    w += 1;
                }
            }
        }
        while self.merged.len() > w {
            let _ = self.merged.pop();
        }
        self.merged
            .as_mut_slice()
            .sort_unstable_by_key(|m| m.sort_key());

        // 3. Build CoW 4 KiB pages grouped by (kind, owner) and flush in batched WRITE_FIXED bursts!
        self.state = CompactionState::WritingBurst;
        sb_machine.begin_data_write()?;
        let next_gen = sb_machine.active().generation + 1;
        self.new_entries.clear();

        let total_keys = self.merged.len() as u32;
        let max_burst = buf_count.min(self.ops.capacity());
        let mut i = 0usize;
        let mcount = self.merged.len();

        while i < mcount {
            self.ops.clear();
            self.cqes.clear();
            let mut burst_pages = 0usize;

            while i < mcount && burst_pages < max_burst {
                let pid = match sb_machine.alloc_cow_page() {
                    Ok(p) => p,
                    Err(e) => {
                        sb_machine.abort_pending();
                        return Err(e);
                    }
                };
                let bidx = buf_base + (burst_pages as u16);
                let first = self.merged.as_slice()[i];
                let group_kind = first.kind;
                let group_owner = first.owner;

                let meta = {
                    let raw = io.buf_mut(bidx);
                    let page_arr: &mut [u8; PAGE_SIZE] = (&mut raw[..PAGE_SIZE])
                        .try_into()
                        .map_err(|_| Error::Corrupt("buf smaller than PAGE_SIZE"))?;
                    let mut pb =
                        PageBuilder::new(page_arr, group_kind, slice_id, next_gen, group_owner);
                    while i < mcount {
                        let item = self.merged.as_slice()[i];
                        if item.kind != group_kind || item.owner != group_owner {
                            break;
                        }
                        if !pb.push(item.key, &item.val[..item.val_len as usize]) {
                            break;
                        }
                        i += 1;
                    }
                    pb.finish()
                };

                self.new_entries.push(IndexEntry {
                    kind: meta.kind,
                    page_id: pid,
                    owner: meta.owner,
                    key_low: meta.key_low,
                    key_high: meta.key_high,
                    bloom: meta.bloom,
                })?;

                self.ops.push(IoOp::write(
                    (burst_pages + 1) as u64,
                    FileId::DATA,
                    (pid as u64) * (PAGE_SIZE as u64),
                    PAGE_SIZE as u32,
                    bidx,
                ))?;
                self.cqes.push(Completion { id: 0, res: 0 })?;
                burst_pages += 1;
            }

            if burst_pages > 0 {
                let n = io.submit_and_wait(self.ops.as_slice(), self.cqes.as_mut_slice())?;
                assert_eq!(n, burst_pages);
                for c in self.cqes.as_slice() {
                    if c.res < 0 || (c.res as usize) != PAGE_SIZE {
                        sb_machine.abort_pending();
                        return Err(Error::Io {
                            errno: if c.res < 0 { -c.res } else { 5 },
                            context: "compact CoW write burst",
                        });
                    }
                }
                self.stats.pages_written += burst_pages as u64;
                self.stats.write_bursts += 1;
            }
        }

        // 4. Write chained PageKind::Ix manifest pages (tail-to-head so next_page links are immutable!).
        self.state = CompactionState::WritingManifest;
        let mut manifest_head: PageId = 0;
        let total_entries = self.new_entries.len();
        if total_entries > 0 {
            let num_mp = total_entries.div_ceil(MANIFEST_ENTRIES_PER_PAGE);
            for chunk_idx in (0..num_mp).rev() {
                let start = chunk_idx * MANIFEST_ENTRIES_PER_PAGE;
                let end = (start + MANIFEST_ENTRIES_PER_PAGE).min(total_entries);
                let mp_id = match sb_machine.alloc_cow_page() {
                    Ok(p) => p,
                    Err(e) => {
                        sb_machine.abort_pending();
                        return Err(e);
                    }
                };
                {
                    let raw = io.buf_mut(buf_base);
                    let page_arr: &mut [u8; PAGE_SIZE] = (&mut raw[..PAGE_SIZE])
                        .try_into()
                        .map_err(|_| Error::Corrupt("buf smaller than PAGE_SIZE"))?;
                    encode_manifest_page(
                        page_arr,
                        slice_id,
                        next_gen,
                        manifest_head,
                        &self.new_entries.as_slice()[start..end],
                    );
                }
                if let Err(e) = io.write_sync(
                    FileId::DATA,
                    (mp_id as u64) * (PAGE_SIZE as u64),
                    PAGE_SIZE as u32,
                    buf_base,
                ) {
                    sb_machine.abort_pending();
                    return Err(e);
                }
                manifest_head = mp_id;
                self.stats.pages_written += 1;
            }
        }

        // Schedule old data pages & old manifest pages for reclamation AFTER superblock sync!
        for e in index.slice_entries(slice_id) {
            sb_machine.allocator_mut().defer_free(e.page_id);
            self.stats.pages_reclaimed += 1;
        }
        for &old_mp in self.old_manifest_pages.as_slice() {
            sb_machine.allocator_mut().defer_free(old_mp);
            self.stats.pages_reclaimed += 1;
        }

        // Canary: publish index BEFORE superblock sync!
        if self.canary == Canary::PublishBeforeSync {
            index.stage_slice(slice_id, self.new_entries.as_slice())?;
            index.publish_slice(slice_id);
        }

        // 5. Sync data pages, flip alternating superblock, sync superblock!
        self.state = CompactionState::SyncingSlice;
        let need_data_sync = sb_machine.on_data_written()?;
        if need_data_sync {
            if let Err(e) = io.sync_file(FileId::DATA) {
                sb_machine.abort_pending();
                return Err(e);
            }
            sb_machine.on_data_synced()?;
        }

        let mut next_sb = *sb_machine.active();
        next_sb.block_num = next_sb.block_num.max(up_to_block);
        next_sb.state_root = state_root;
        next_sb.wal_seq = wal_seq;
        next_sb.wal_offset = wal_offset;
        next_sb.ndb_gen = ndb_gen;
        next_sb.ndb_block = ndb_block;
        next_sb.ndb_root = ndb_root;
        next_sb.ndb_wal_seq = ndb_wal_seq;
        next_sb.ndb_wal_offset = ndb_wal_offset;
        next_sb.slices[slice_id as usize] = SliceMeta {
            manifest_page: manifest_head,
            merged_block: up_to_block,
            page_count: self.new_entries.len() as u32,
            key_count: total_keys,
        };

        let target_sb_page = {
            let raw = io.buf_mut(buf_base);
            let page_arr: &mut [u8; PAGE_SIZE] = (&mut raw[..PAGE_SIZE])
                .try_into()
                .map_err(|_| Error::Corrupt("buf smaller than PAGE_SIZE"))?;
            sb_machine.encode_next_superblock(next_sb, page_arr)?
        };
        if let Err(e) = io.write_sync(
            FileId::DATA,
            (target_sb_page as u64) * (PAGE_SIZE as u64),
            PAGE_SIZE as u32,
            buf_base,
        ) {
            sb_machine.abort_pending();
            return Err(e);
        }
        if let Err(e) = io.sync_file(FileId::DATA) {
            sb_machine.abort_pending();
            return Err(e);
        }
        let _ = sb_machine.on_superblock_synced()?;

        // 6. Atomically flip double-buffered per-slice PageIndex in O(1)!
        self.state = CompactionState::PublishingIndex;
        if self.canary != Canary::PublishBeforeSync {
            index.stage_slice(slice_id, self.new_entries.as_slice())?;
            index.publish_slice(slice_id);
        }

        // 7. Reclaim compacted entries from DeltaLayer!
        self.state = CompactionState::Reclaiming;
        delta.mark_slice_compacted(slice_id, up_to_block);
        self.stats.slices_compacted += 1;

        let _ = (decode_account, decode_slot_value);
        Ok(())
    }
}
