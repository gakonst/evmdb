use tempodb_hot::{BlockOverlay, HotAccountTable, HotLookup, HotSlotTable};
use tempodb_io::{Completion, FileId, IoEngine, IoOp};
use tempodb_pages::{PageIndex, PageKind, PageReader, decode_account, decode_slot_value};
use tempodb_primitives::{
    Account, Address, Error, H256, PAGE_SIZE, PageId, Result, SlotKey, StaticVec, U256, keccak256,
};
use tempodb_wal::{DeltaEntryKind, DeltaLayer, DeltaValue};

use crate::config::Canary;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadPipelineState {
    Idle,
    HotProbe,
    IndexFilter,
    InFlight,
    PageVerify,
    Complete,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadStats {
    pub requests: u64,
    pub overlay_hits: u64,
    pub hot_hits: u64,
    pub delta_hits: u64,
    pub bloom_fence_pruned: u64,
    pub coalesced_reads: u64,
    pub nvme_page_reads: u64,
    pub absent_nvme_reads: u64,
}

#[derive(Debug, Clone, Copy)]
struct PendingPageKey {
    req_idx: u16,
    _page_id: PageId,
    hashed_key: H256,
    io_slot: u16,
}

/// Sans-IO batched whole-block read pipeline with 16-way MLP hot probes, fence+bloom pruning,
/// in-flight page coalescing, and fixed-buffer `READ_FIXED` batching.
#[derive(Debug)]
pub struct ReadPipeline {
    state: ReadPipelineState,
    hot_acc_out: StaticVec<HotLookup<Account>>,
    hot_slot_out: StaticVec<HotLookup<U256>>,
    pending_keys: StaticVec<PendingPageKey>,
    unique_pages: StaticVec<PageId>,
    ops: StaticVec<IoOp>,
    cqes: StaticVec<Completion>,
    pub stats: ReadStats,
    pub canary: Canary,
}

impl ReadPipeline {
    pub fn with_capacity(max_batch: usize) -> Self {
        assert!(max_batch > 0);
        Self {
            state: ReadPipelineState::Idle,
            hot_acc_out: StaticVec::with_capacity(max_batch, "read_pipe_hot_acc"),
            hot_slot_out: StaticVec::with_capacity(max_batch, "read_pipe_hot_slot"),
            pending_keys: StaticVec::with_capacity(max_batch, "read_pipe_pending"),
            unique_pages: StaticVec::with_capacity(max_batch, "read_pipe_pages"),
            ops: StaticVec::with_capacity(max_batch, "read_pipe_ops"),
            cqes: StaticVec::with_capacity(max_batch, "read_pipe_cqes"),
            stats: ReadStats::default(),
            canary: Canary::None,
        }
    }

    #[inline]
    pub fn state(&self) -> ReadPipelineState {
        self.state
    }

    /// Prefetch a batch of storage slots into `hot_slots`, returning their values in `out`.
    /// Issues at most ONE batched `IoEngine::submit_and_wait` per window of `io_buf_limit` unique pages!
    #[allow(clippy::too_many_arguments)]
    pub fn get_slots_batch<E: IoEngine>(
        &mut self,
        io: &mut E,
        first_buf_idx: u16,
        max_io_bufs: usize,
        keys: &[(Address, SlotKey)],
        overlay: &BlockOverlay,
        hot_slots: &mut HotSlotTable,
        delta: &mut DeltaLayer,
        index: &PageIndex,
        out: &mut [U256],
    ) -> Result<()> {
        assert_eq!(keys.len(), out.len());
        assert!(keys.len() <= self.hot_slot_out.capacity());
        assert!(max_io_bufs > 0);
        if keys.is_empty() {
            return Ok(());
        }

        self.stats.requests += keys.len() as u64;
        self.state = ReadPipelineState::HotProbe;

        // Step 1: 16-way software-prefetched MLP batch probe of HotSlotTable!
        self.hot_slot_out.clear();
        for _ in 0..keys.len() {
            self.hot_slot_out.push(HotLookup::Miss)?;
        }
        hot_slots.get_batch(keys, self.hot_slot_out.as_mut_slice());

        // Step 2: Check Overlay, Hot results, O(1) DeltaLayer, and PageIndex fence+bloom!
        self.state = ReadPipelineState::IndexFilter;
        self.pending_keys.clear();
        self.unique_pages.clear();

        let no_coalesce = self.canary == Canary::NoCoalesce;
        let bypass_bloom = self.canary == Canary::BypassBloom;

        for (i, &(addr, slot)) in keys.iter().enumerate() {
            if let Some(v) = overlay.get_slot(&addr, &slot) {
                out[i] = v;
                self.stats.overlay_hits += 1;
                continue;
            }
            match self.hot_slot_out.as_slice()[i] {
                HotLookup::Present(v) => {
                    out[i] = v;
                    self.stats.hot_hits += 1;
                    continue;
                }
                HotLookup::Absent => {
                    out[i] = U256::ZERO;
                    self.stats.hot_hits += 1;
                    continue;
                }
                HotLookup::Miss => {}
            }

            let h_addr = keccak256(addr.as_bytes());
            let h_slot = keccak256(slot.as_be_bytes());

            if let Some(dv) = delta.lookup(DeltaEntryKind::Slot, &h_addr, &h_slot) {
                let v = match dv {
                    DeltaValue::SlotPut(val) => val,
                    _ => U256::ZERO,
                };
                out[i] = v;
                let _ = hot_slots.insert(addr, slot, v, false);
                self.stats.delta_hits += 1;
                continue;
            }

            let page_opt = if bypass_bloom {
                // Planted canary: scan slice entries ignoring bloom!
                let sid = H256::slice_for(&h_addr, &h_slot, index.num_slices());
                let mut hit = None;
                for e in index.slice_entries(sid) {
                    if e.kind == PageKind::Fs
                        && e.owner == h_addr
                        && h_slot >= e.key_low
                        && h_slot <= e.key_high
                    {
                        hit = Some(e.page_id);
                        break;
                    }
                }
                hit
            } else {
                index.lookup(PageKind::Fs, &h_addr, &h_slot)
            };

            let Some(pid) = page_opt else {
                // Pruned by 256-bit key fence or 128-bit bloom -> 0 NVMe IOs!
                out[i] = U256::ZERO;
                let _ = hot_slots.insert(addr, slot, U256::ZERO, false);
                self.stats.bloom_fence_pruned += 1;
                continue;
            };

            // In-flight page coalescing!
            let mut slot_pos: Option<usize> = None;
            if !no_coalesce {
                for (u_idx, &up) in self.unique_pages.as_slice().iter().enumerate() {
                    if up == pid {
                        slot_pos = Some(u_idx);
                        self.stats.coalesced_reads += 1;
                        break;
                    }
                }
            }
            let io_slot = match slot_pos {
                Some(p) => p as u16,
                None => {
                    let p = self.unique_pages.len() as u16;
                    self.unique_pages.push(pid)?;
                    p
                }
            };
            self.pending_keys.push(PendingPageKey {
                req_idx: i as u16,
                _page_id: pid,
                hashed_key: h_slot,
                io_slot,
            })?;
        }

        if self.unique_pages.is_empty() {
            self.state = ReadPipelineState::Complete;
            self.state = ReadPipelineState::Idle;
            return Ok(());
        }

        // Step 3: Submit batched READ_FIXED in chunks of `max_io_bufs`!
        let verify_crc = self.canary != Canary::IgnorePageCrc;
        let total_pages = self.unique_pages.len();
        let mut base = 0usize;
        while base < total_pages {
            let chunk = (total_pages - base).min(max_io_bufs);
            self.state = ReadPipelineState::InFlight;
            self.ops.clear();
            self.cqes.clear();
            for j in 0..chunk {
                let pid = self.unique_pages.as_slice()[base + j];
                let bidx = first_buf_idx + (j as u16);
                self.ops.push(IoOp::read(
                    (j + 1) as u64,
                    FileId::DATA,
                    (pid as u64) * (PAGE_SIZE as u64),
                    PAGE_SIZE as u32,
                    bidx,
                ))?;
                self.cqes.push(Completion { id: 0, res: 0 })?;
            }
            let n = io.submit_and_wait(self.ops.as_slice(), self.cqes.as_mut_slice())?;
            assert_eq!(n, chunk);
            self.stats.nvme_page_reads += chunk as u64;

            for c in self.cqes.as_slice() {
                if c.res < 0 {
                    return Err(Error::Io {
                        errno: -c.res,
                        context: "ReadPipeline::get_slots_batch",
                    });
                }
                if (c.res as usize) != PAGE_SIZE {
                    return Err(Error::Io {
                        errno: 5,
                        context: "ReadPipeline short page read",
                    });
                }
            }

            // Step 4: Verify CRC32C and resolve every pending key pointing to this chunk.
            self.state = ReadPipelineState::PageVerify;
            for pk in self.pending_keys.as_slice() {
                let uslot = pk.io_slot as usize;
                if uslot < base || uslot >= base + chunk {
                    continue;
                }
                let bidx = first_buf_idx + ((uslot - base) as u16);
                let raw = io.buf(bidx);
                let page_arr: &[u8; PAGE_SIZE] = raw[..PAGE_SIZE]
                    .try_into()
                    .map_err(|_| Error::Corrupt("fixed buffer smaller than PAGE_SIZE"))?;
                let reader = PageReader::open(page_arr, verify_crc)?;
                let val = match reader.get(&pk.hashed_key)? {
                    Some(vbytes) => decode_slot_value(vbytes)?,
                    None => {
                        self.stats.absent_nvme_reads += 1;
                        U256::ZERO
                    }
                };
                let ri = pk.req_idx as usize;
                out[ri] = val;
                let (a, s) = keys[ri];
                let _ = hot_slots.insert(a, s, val, false);
            }

            base += chunk;
        }

        self.state = ReadPipelineState::Complete;
        self.state = ReadPipelineState::Idle;
        Ok(())
    }

    /// Batched account read with 16-way MLP hot probe, fence+bloom pruning, and page coalescing.
    #[allow(clippy::too_many_arguments)]
    pub fn get_accounts_batch<E: IoEngine>(
        &mut self,
        io: &mut E,
        first_buf_idx: u16,
        max_io_bufs: usize,
        addrs: &[Address],
        overlay: &BlockOverlay,
        hot_accs: &mut HotAccountTable,
        delta: &mut DeltaLayer,
        index: &PageIndex,
        out: &mut [Option<Account>],
    ) -> Result<()> {
        assert_eq!(addrs.len(), out.len());
        assert!(addrs.len() <= self.hot_acc_out.capacity());
        if addrs.is_empty() {
            return Ok(());
        }

        self.stats.requests += addrs.len() as u64;
        self.state = ReadPipelineState::HotProbe;
        self.hot_acc_out.clear();
        for _ in 0..addrs.len() {
            self.hot_acc_out.push(HotLookup::Miss)?;
        }
        hot_accs.get_batch(addrs, self.hot_acc_out.as_mut_slice());

        self.state = ReadPipelineState::IndexFilter;
        self.pending_keys.clear();
        self.unique_pages.clear();
        let no_coalesce = self.canary == Canary::NoCoalesce;

        for (i, &addr) in addrs.iter().enumerate() {
            if let Some(ov) = overlay.get_account(&addr) {
                out[i] = ov;
                self.stats.overlay_hits += 1;
                continue;
            }
            match self.hot_acc_out.as_slice()[i] {
                HotLookup::Present(acc) => {
                    out[i] = Some(acc);
                    self.stats.hot_hits += 1;
                    continue;
                }
                HotLookup::Absent => {
                    out[i] = None;
                    self.stats.hot_hits += 1;
                    continue;
                }
                HotLookup::Miss => {}
            }

            let h_addr = keccak256(addr.as_bytes());
            if let Some(dv) = delta.lookup(DeltaEntryKind::Account, &H256::ZERO, &h_addr) {
                let acc = match dv {
                    DeltaValue::AccountPut(a) => Some(a),
                    _ => None,
                };
                out[i] = acc;
                let _ = hot_accs.insert(addr, acc, false);
                self.stats.delta_hits += 1;
                continue;
            }

            let Some(pid) = index.lookup(PageKind::Fa, &H256::ZERO, &h_addr) else {
                out[i] = None;
                let _ = hot_accs.insert(addr, None, false);
                self.stats.bloom_fence_pruned += 1;
                continue;
            };

            let mut slot_pos: Option<usize> = None;
            if !no_coalesce {
                for (u_idx, &up) in self.unique_pages.as_slice().iter().enumerate() {
                    if up == pid {
                        slot_pos = Some(u_idx);
                        self.stats.coalesced_reads += 1;
                        break;
                    }
                }
            }
            let io_slot = match slot_pos {
                Some(p) => p as u16,
                None => {
                    let p = self.unique_pages.len() as u16;
                    self.unique_pages.push(pid)?;
                    p
                }
            };
            self.pending_keys.push(PendingPageKey {
                req_idx: i as u16,
                _page_id: pid,
                hashed_key: h_addr,
                io_slot,
            })?;
        }

        if self.unique_pages.is_empty() {
            self.state = ReadPipelineState::Idle;
            return Ok(());
        }

        let verify_crc = self.canary != Canary::IgnorePageCrc;
        let total_pages = self.unique_pages.len();
        let mut base = 0usize;
        while base < total_pages {
            let chunk = (total_pages - base).min(max_io_bufs);
            self.state = ReadPipelineState::InFlight;
            self.ops.clear();
            self.cqes.clear();
            for j in 0..chunk {
                let pid = self.unique_pages.as_slice()[base + j];
                let bidx = first_buf_idx + (j as u16);
                self.ops.push(IoOp::read(
                    (j + 1) as u64,
                    FileId::DATA,
                    (pid as u64) * (PAGE_SIZE as u64),
                    PAGE_SIZE as u32,
                    bidx,
                ))?;
                self.cqes.push(Completion { id: 0, res: 0 })?;
            }
            let n = io.submit_and_wait(self.ops.as_slice(), self.cqes.as_mut_slice())?;
            assert_eq!(n, chunk);
            self.stats.nvme_page_reads += chunk as u64;

            for c in self.cqes.as_slice() {
                if c.res < 0 {
                    return Err(Error::Io {
                        errno: -c.res,
                        context: "ReadPipeline::get_accounts_batch",
                    });
                }
                if (c.res as usize) != PAGE_SIZE {
                    return Err(Error::Io {
                        errno: 5,
                        context: "ReadPipeline short acc page read",
                    });
                }
            }

            self.state = ReadPipelineState::PageVerify;
            for pk in self.pending_keys.as_slice() {
                let uslot = pk.io_slot as usize;
                if uslot < base || uslot >= base + chunk {
                    continue;
                }
                let bidx = first_buf_idx + ((uslot - base) as u16);
                let raw = io.buf(bidx);
                let page_arr: &[u8; PAGE_SIZE] = raw[..PAGE_SIZE]
                    .try_into()
                    .map_err(|_| Error::Corrupt("fixed buffer smaller than PAGE_SIZE"))?;
                let reader = PageReader::open(page_arr, verify_crc)?;
                let acc = match reader.get(&pk.hashed_key)? {
                    Some(vbytes) => Some(decode_account(vbytes)?),
                    None => {
                        self.stats.absent_nvme_reads += 1;
                        None
                    }
                };
                let ri = pk.req_idx as usize;
                out[ri] = acc;
                let _ = hot_accs.insert(addrs[ri], acc, false);
            }

            base += chunk;
        }

        self.state = ReadPipelineState::Idle;
        Ok(())
    }
}
