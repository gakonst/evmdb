use tempodb_hot::{BlockOverlay, HotAccountTable, HotSlotTable};
use tempodb_io::{FileId, IoEngine};
use tempodb_ndb::NonceDb;
use tempodb_pages::{
    FIRST_DATA_PAGE, IndexEntry, PageIndex, PageKind, PageReader, SuperblockMachine,
    decode_account, decode_manifest_page, decode_slot_value,
};
use tempodb_primitives::{
    Account, Address, BlockNum, EMPTY_ROOT_HASH, Error, H256, PAGE_SIZE, Refusal, Result, RlpBuf,
    SlotKey, StaticVec, U256, keccak256,
};
use tempodb_r3::{LeafVal, NibblePath, NoopReveal, ParallelR3, R3Shard, RevealProvider};
use tempodb_wal::{
    AccountWrite, BlockDelta, DeltaEntryKind, DeltaLayer, DeltaValue, DestroyWrite, MirroredWal,
    NdbSlotWrite, RecoveryStats, SlotWrite,
};

use crate::compaction::CompactionMachine;
use crate::config::{Canary, Config};
use crate::read_pipeline::ReadPipeline;

#[derive(Debug)]
struct StorageTrieSlot {
    occupied: bool,
    hashed_addr: H256,
    root: H256,
    shard: R3Shard,
}

#[derive(Debug, Clone, Copy)]
struct WalBlockPos {
    block_num: BlockNum,
    seq: u64,
    offset: u64,
}

/// Complete single-instance `TempoDb` uniting all 6 Sans-IO state machines with 100% static
/// startup allocation and exact Ethereum MPT world-state roots.
#[derive(Debug)]
pub struct TempoDb<E: IoEngine> {
    pub config: Config,
    pub io: E,
    pub sb: SuperblockMachine,
    pub wal: MirroredWal,
    pub index: PageIndex,
    pub delta: DeltaLayer,
    pub hot_accounts: HotAccountTable,
    pub hot_slots: HotSlotTable,
    pub overlay: BlockOverlay,
    empty_overlay: BlockOverlay,
    pub read_pipe: ReadPipeline,
    pub compaction: CompactionMachine,
    pub account_trie: ParallelR3,
    storage_tries: Box<[StorageTrieSlot]>,
    pub ndb: NonceDb,
    /// Current committed tip state.
    block_num: BlockNum,
    state_root: H256,
    in_block: bool,
    /// Preallocated scratch buffers (zero steady-state heap allocations!).
    block_delta: BlockDelta,
    recovery_delta: BlockDelta,
    touched_storage_owners: StaticVec<(Address, H256)>,
    wal_history: StaticVec<WalBlockPos>,
    manifest_scratch: StaticVec<IndexEntry>,
    /// Dedicated fixed I/O buffer layout:
    /// - buf 0: WAL encode / Superblock / Manifest
    /// - buf 1: WAL mirror / NDB checkpoint / Reveal
    /// - bufs 2..buf_count: ReadPipeline & Compaction batched I/O pool
    io_pool_base: u16,
    io_pool_count: usize,
    pub last_recovery_stats: Option<RecoveryStats>,
}

impl<E: IoEngine> TempoDb<E> {
    pub fn create(config: Config, mut io: E) -> Result<Self> {
        config.validate()?;
        if io.buf_count() < 4 {
            return Err(Error::InvalidConfig(
                "IoEngine requires at least 4 fixed buffers",
            ));
        }
        let mut sb = SuperblockMachine::new(config.num_slices, config.max_data_pages);
        sb.canaries = config.canary.superblock_canaries();

        // Bootstrap alternating Superblocks on pages 0 and 1.
        let sb_bytes = sb.begin_bootstrap()?;
        {
            let b = io.buf_mut(0);
            b[..PAGE_SIZE].copy_from_slice(&sb_bytes);
        }
        io.write_sync(FileId::DATA, 0, PAGE_SIZE as u32, 0)?;
        io.write_sync(FileId::DATA, PAGE_SIZE as u64, PAGE_SIZE as u32, 0)?;
        io.sync_file(FileId::DATA)?;
        sb.finish_bootstrap()?;

        let mut db = Self::build_from_parts(config, io, sb);
        db.wal.set_cursor(1, 0);
        // Persist initial wal_seq=1 in SB? No, SB starts at wal_seq=1 via next update,
        // and on recovery starting from wal_seq=0 maps to seq=1 cleanly!
        Ok(db)
    }

    pub fn open_and_recover(config: Config, io: E) -> Result<Self> {
        config.validate()?;
        if io.buf_count() < 4 {
            return Err(Error::InvalidConfig(
                "IoEngine requires at least 4 fixed buffers",
            ));
        }
        let sb = SuperblockMachine::new(config.num_slices, config.max_data_pages);
        let mut db = Self::build_from_parts(config, io, sb);
        db.recover()?;
        Ok(db)
    }

    fn build_from_parts(config: Config, io: E, mut sb: SuperblockMachine) -> Self {
        let io_pool_base = 2u16;
        let io_pool_count = io.buf_count() - 2;
        sb.canaries = config.canary.superblock_canaries();

        let mut wal = MirroredWal::new(FileId::WAL, config.wal_total_bytes, 1, 0);
        wal.canary_skip_mirror_heal = config.canary == Canary::SkipMirrorHeal;
        wal.canary_skip_crc = config.canary == Canary::IgnoreWalCrc;

        let mut index = PageIndex::new(config.num_slices, config.max_pages_per_slice);
        index.canary_broken_fence = config.canary == Canary::BrokenKeyFence;

        let mut delta = DeltaLayer::new(
            config.num_slices,
            config.delta_entries_cap,
            config.delta_destroys_cap,
        );
        delta.canary_quadratic_scan = config.canary == Canary::QuadraticScan;
        delta.canary_prune_destroy_early = config.canary == Canary::PruneDestroyEarly;

        let mut read_pipe = ReadPipeline::with_capacity(config.max_prefetch_batch);
        read_pipe.canary = config.canary;

        let mut compaction = CompactionMachine::new(
            config.num_slices,
            config.blocks_per_bar,
            config.max_uncompacted_bars,
            config.max_slice_merge_entries,
            config.max_pages_per_slice,
        );
        compaction.canary = config.canary;

        let mut account_trie = ParallelR3::new(config.r3_nodes_per_shard);
        account_trie.set_watermarks(config.r3_low_watermark, config.r3_high_watermark);
        account_trie.set_canaries(config.canary.r3_canaries());

        let mut storage_tries = Vec::with_capacity(config.max_storage_tries);
        for _ in 0..config.max_storage_tries {
            let mut sh = R3Shard::new(0, config.storage_trie_nodes);
            sh.canaries = config.canary.r3_canaries();
            storage_tries.push(StorageTrieSlot {
                occupied: false,
                hashed_addr: H256::ZERO,
                root: EMPTY_ROOT_HASH,
                shard: sh,
            });
        }

        let mut ndb = NonceDb::new(
            config.ndb_table_cap,
            config.ndb_trie_nodes_per_shard,
            config.ndb_wal_total_bytes,
            config.ndb_retention_epochs,
            config.ndb_checkpoint_interval,
        );
        ndb.set_canaries(config.canary.ndb_canaries());

        let wal_hist_cap =
            ((config.blocks_per_bar * (config.max_uncompacted_bars + 4)) as usize).max(32);

        Self {
            config,
            io,
            sb,
            wal,
            index,
            delta,
            hot_accounts: HotAccountTable::with_capacity_pow2(config.hot_accounts_cap),
            hot_slots: HotSlotTable::with_capacity_pow2(config.hot_slots_cap),
            overlay: BlockOverlay::with_capacity(
                config.max_block_accounts,
                config.max_block_slots,
                config.max_block_destroys,
                config.max_block_ndb_slots,
            ),
            empty_overlay: BlockOverlay::with_capacity(1, 1, 1, 1),
            read_pipe,
            compaction,
            account_trie,
            storage_tries: storage_tries.into_boxed_slice(),
            ndb,
            block_num: 0,
            state_root: EMPTY_ROOT_HASH,
            in_block: false,
            block_delta: BlockDelta::with_capacity(
                config.max_block_accounts,
                config.max_block_slots,
                config.max_block_destroys,
                config.max_block_ndb_slots,
            ),
            recovery_delta: BlockDelta::with_capacity(
                config.max_block_accounts,
                config.max_block_slots,
                config.max_block_destroys,
                config.max_block_ndb_slots,
            ),
            touched_storage_owners: StaticVec::with_capacity(
                config.max_block_slots + config.max_block_accounts,
                "touched_storage_owners",
            ),
            wal_history: StaticVec::with_capacity(wal_hist_cap, "wal_history"),
            manifest_scratch: StaticVec::with_capacity(
                config.max_pages_per_slice,
                "manifest_scratch",
            ),
            io_pool_base,
            io_pool_count,
            last_recovery_stats: None,
        }
    }

    #[inline]
    pub fn block_num(&self) -> BlockNum {
        self.block_num
    }

    #[inline]
    pub fn state_root(&self) -> H256 {
        self.state_root
    }

    #[inline]
    pub fn ndb_root(&self) -> H256 {
        self.ndb.root()
    }

    pub fn begin_block(&mut self) -> Result<()> {
        if self.in_block {
            return Err(Error::InvalidInput(
                "begin_block called while block already active",
            ));
        }
        self.overlay.clear();
        self.in_block = true;
        Ok(())
    }

    pub fn rollback_block(&mut self) {
        self.overlay.clear();
        self.in_block = false;
    }

    pub fn put_account(&mut self, addr: Address, acc: Option<Account>) -> Result<()> {
        assert!(self.in_block, "put_account outside active block");
        self.overlay.put_account(addr, acc)?;
        Ok(())
    }

    pub fn put_slot(&mut self, addr: Address, slot: SlotKey, value: U256) -> Result<()> {
        assert!(self.in_block, "put_slot outside active block");
        self.overlay.put_slot(addr, slot, value)?;
        Ok(())
    }

    pub fn destroy_account(&mut self, addr: Address) -> Result<()> {
        assert!(self.in_block, "destroy_account outside active block");
        self.overlay.destroy_account(addr)?;
        Ok(())
    }

    pub fn put_ndb_slot(&mut self, slot: SlotKey, value: U256) -> Result<()> {
        assert!(self.in_block, "put_ndb_slot outside active block");
        self.overlay.put_ndb_slot(slot, value)?;
        Ok(())
    }

    /// Batched whole-block storage read (16-way MLP hot probe + fence/bloom + page coalescing + READ_FIXED).
    pub fn get_slots_batch(&mut self, keys: &[(Address, SlotKey)], out: &mut [U256]) -> Result<()> {
        self.read_pipe.get_slots_batch(
            &mut self.io,
            self.io_pool_base,
            self.io_pool_count,
            keys,
            &self.overlay,
            &mut self.hot_slots,
            &mut self.delta,
            &self.index,
            out,
        )
    }

    /// Batched whole-block account read.
    pub fn get_accounts_batch(
        &mut self,
        addrs: &[Address],
        out: &mut [Option<Account>],
    ) -> Result<()> {
        self.read_pipe.get_accounts_batch(
            &mut self.io,
            self.io_pool_base,
            self.io_pool_count,
            addrs,
            &self.overlay,
            &mut self.hot_accounts,
            &mut self.delta,
            &self.index,
            out,
        )
    }

    pub fn get_account(&mut self, addr: &Address) -> Result<Option<Account>> {
        let mut out = [None; 1];
        self.get_accounts_batch(&[*addr], &mut out)?;
        Ok(out[0])
    }

    pub fn get_slot(&mut self, addr: &Address, slot: &SlotKey) -> Result<U256> {
        let mut out = [U256::ZERO; 1];
        self.get_slots_batch(&[(*addr, *slot)], &mut out)?;
        Ok(out[0])
    }

    pub fn get_ndb_slot(&self, slot: &SlotKey) -> U256 {
        if let Some(v) = self.overlay.get_ndb_slot(slot) {
            return v;
        }
        self.ndb.get(slot)
    }

    fn find_or_alloc_storage_trie(&mut self, hashed_addr: H256) -> Result<usize> {
        let mut free_idx: Option<usize> = None;
        for (i, s) in self.storage_tries.iter().enumerate() {
            if s.occupied && s.hashed_addr == hashed_addr {
                return Ok(i);
            }
            if !s.occupied && free_idx.is_none() {
                free_idx = Some(i);
            }
        }
        let idx = free_idx.ok_or(Refusal::Full {
            resource: "storage_trie_pool",
            capacity: self.storage_tries.len(),
        })?;
        let slot = &mut self.storage_tries[idx];
        slot.occupied = true;
        slot.hashed_addr = hashed_addr;
        slot.root = EMPTY_ROOT_HASH;
        slot.shard.clear();
        Ok(idx)
    }

    fn storage_root_for(&self, hashed_addr: &H256) -> H256 {
        for s in self.storage_tries.iter() {
            if s.occupied && s.hashed_addr == *hashed_addr {
                return s.root;
            }
        }
        EMPTY_ROOT_HASH
    }

    fn clear_storage_trie(&mut self, hashed_addr: &H256) {
        for s in self.storage_tries.iter_mut() {
            if s.occupied && s.hashed_addr == *hashed_addr {
                s.shard.clear();
                s.root = EMPTY_ROOT_HASH;
                s.occupied = false;
                return;
            }
        }
    }

    /// Commit the active block:
    /// 1. Check hard `<= max_uncompacted_bars` backpressure.
    /// 2. Stream dirty writes to `r3` (storage tries + 16-shard account trie) & `ndb`.
    /// 3. Write & sync 4 KiB-aligned mirrored WAL record.
    /// 4. Ingest into O(1) `DeltaLayer` and update `HotTable`s.
    /// 5. Execute one deterministic paced slice compaction beat (CoW + double-SB + O(1) index flip).
    /// 6. Enforce bounded `r3` RAM via epoch-safe CLOCK re-blinding.
    pub fn commit_block(&mut self) -> Result<H256> {
        if !self.in_block {
            return Err(Error::InvalidInput(
                "commit_block called without begin_block",
            ));
        }

        // Planted canary: deliberate heap allocation on hot path to prove AllocGuard catches it!
        if self.config.canary == Canary::HotPathHeapAlloc {
            let leaked = Box::new(self.block_num);
            core::hint::black_box(&*leaked);
        }

        let next_bn = self.block_num + 1;
        // Enforce <= 2 bars uncompacted backpressure before accepting block!
        self.compaction
            .check_bar_backpressure(next_bn, &self.delta)?;

        let parent_root = self.state_root;
        self.block_delta.clear();
        self.block_delta.block_num = next_bn;
        self.block_delta.parent_root = parent_root;
        self.touched_storage_owners.clear();

        // Step A: Apply EIP-6780 account destroys first.
        let skip_wipe = self.config.canary == Canary::SkipEip6780Wipe;
        let destroy_len = self.overlay.destroys().len();
        for di in 0..destroy_len {
            let addr = self.overlay.destroys()[di];
            let h_addr = keccak256(addr.as_bytes());
            self.block_delta.destroys.push(DestroyWrite {
                address: addr,
                hashed_addr: h_addr,
            })?;
            if !skip_wipe {
                self.clear_storage_trie(&h_addr);
                self.hot_slots.wipe_account_slots(&addr);
            }
        }

        // Step B: Update per-account storage tries & build slot delta records.
        let mut noop = NoopReveal;
        let slot_len = self.overlay.slots().len();
        for si in 0..slot_len {
            let ps = self.overlay.slots()[si];
            let h_addr = keccak256(ps.address.as_bytes());
            let h_slot = keccak256(ps.slot.as_be_bytes());
            self.block_delta.slots.push(SlotWrite {
                address: ps.address,
                hashed_addr: h_addr,
                slot: ps.slot,
                hashed_slot: h_slot,
                value: ps.value,
            })?;

            let st_idx = self.find_or_alloc_storage_trie(h_addr)?;
            let lv = if ps.value.is_zero() {
                LeafVal::EMPTY
            } else {
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&ps.value);
                LeafVal::from_slice(rlp.as_slice())?
            };
            self.storage_tries[st_idx]
                .shard
                .upsert(&h_slot, lv, 0, next_bn, &mut noop)?;

            if !self
                .touched_storage_owners
                .as_slice()
                .iter()
                .any(|&(_, ha)| ha == h_addr)
            {
                self.touched_storage_owners.push((ps.address, h_addr))?;
            }
        }

        // Recompute storage roots for all accounts whose storage changed in this block.
        let tlen = self.touched_storage_owners.len();
        for ti in 0..tlen {
            let (_, h_addr) = self.touched_storage_owners.as_slice()[ti];
            let st_idx = self.find_or_alloc_storage_trie(h_addr)?;
            let new_sr = self.storage_tries[st_idx].shard.compute_root()?;
            self.storage_tries[st_idx].root = new_sr;
            if new_sr == EMPTY_ROOT_HASH && self.storage_tries[st_idx].shard.is_empty() {
                self.storage_tries[st_idx].occupied = false;
            }
        }

        // Step C: Build final AccountWrites (stamping authoritative storage_root onto accounts!).
        // First handle explicitly updated accounts.
        for &pa in self.overlay.accounts() {
            let h_addr = keccak256(pa.address.as_bytes());
            let acc_final = pa.account.map(|mut a| {
                a.storage_root = self.storage_root_for(&h_addr);
                a
            });
            self.block_delta.accounts.push(AccountWrite {
                address: pa.address,
                hashed_addr: h_addr,
                account: acc_final,
            })?;
        }

        // Also update accounts whose storage_root changed even if nonce/balance wasn't touched!
        let touched_len = self.touched_storage_owners.len();
        for ti in 0..touched_len {
            let (addr, h_addr) = self.touched_storage_owners.as_slice()[ti];
            let already = self
                .block_delta
                .accounts
                .as_slice()
                .iter()
                .any(|a| a.hashed_addr == h_addr);
            if already {
                continue;
            }
            // Fetch existing account (bypassing overlay, since not in overlay.accounts).
            let mut acc_out = [None; 1];
            self.read_pipe.get_accounts_batch(
                &mut self.io,
                self.io_pool_base,
                self.io_pool_count,
                &[addr],
                &self.empty_overlay,
                &mut self.hot_accounts,
                &mut self.delta,
                &self.index,
                &mut acc_out,
            )?;
            if let Some(mut acc) = acc_out[0] {
                acc.storage_root = self.storage_root_for(&h_addr);
                self.block_delta.accounts.push(AccountWrite {
                    address: addr,
                    hashed_addr: h_addr,
                    account: Some(acc),
                })?;
            }
        }

        // Step D: Stream AccountWrites into bounded 16-shard ParallelR3 (zero heap alloc!).
        self.apply_account_trie_writes(next_bn)?;

        let new_state_root = self.account_trie.compute_root(self.config.r3_threads)?;
        self.block_delta.state_root = new_state_root;

        // Step E: Apply isolated NDB writes (own mirrored WAL + backward-shift reaping + CK0/CK1).
        for &pn in self.overlay.ndb_slots() {
            let hs = keccak256(pn.slot.as_be_bytes());
            self.block_delta.ndb_slots.push(NdbSlotWrite {
                slot: pn.slot,
                hashed_slot: hs,
                value: pn.value,
            })?;
        }
        let new_ndb_root = if !self.block_delta.ndb_slots.is_empty()
            || (self.config.ndb_retention_epochs > 0 && self.ndb.live_count() > 0)
        {
            self.ndb.apply_block(
                &mut self.io,
                0,
                1,
                next_bn,
                self.block_delta.ndb_slots.as_slice(),
            )?
        } else {
            self.ndb.root()
        };
        self.block_delta.ndb_root = new_ndb_root;

        // Step F: Record pre-append WAL cursor for min_merged_block checkpointing & sync MirroredWal!
        let wal_seq_before = self.wal.next_seq();
        let wal_off_before = self.wal.write_offset();
        let _ = self.wal.append(&mut self.io, 0, &self.block_delta, true)?;

        // Track WAL start position for this block so Superblock always points to earliest needed WAL record!
        if self.wal_history.is_full() {
            // Shift left by 1 (tiny array of ~20 entries).
            let len = self.wal_history.len();
            let s = self.wal_history.as_mut_slice();
            for i in 1..len {
                s[i - 1] = s[i];
            }
            let _ = self.wal_history.pop();
        }
        let _ = self.wal_history.push(WalBlockPos {
            block_num: next_bn,
            seq: wal_seq_before,
            offset: wal_off_before,
        });

        // Step G: Ingest into O(1) DeltaLayer & update HotTables!
        self.delta.ingest_block(&self.block_delta)?;
        for a in self.block_delta.accounts.as_slice() {
            let _ = self.hot_accounts.insert(a.address, a.account, false);
        }
        for s in self.block_delta.slots.as_slice() {
            let _ = self.hot_slots.insert(s.address, s.slot, s.value, false);
        }

        self.block_num = next_bn;
        self.state_root = new_state_root;
        self.overlay.clear();
        self.in_block = false;

        // Step H: Execute deterministic paced slice compaction beat!
        let (ck_wal_seq, ck_wal_off) = self.wal_checkpoint_cursor();
        let _ = self.compaction.run_beat(
            &mut self.io,
            self.io_pool_base,
            self.io_pool_count,
            next_bn,
            new_state_root,
            ck_wal_seq,
            ck_wal_off,
            self.ndb.ck_gen(),
            self.ndb.last_block(),
            new_ndb_root,
            self.ndb.wal_seq(),
            self.ndb.wal_offset(),
            &mut self.sb,
            &mut self.delta,
            &mut self.index,
        )?;

        // Recompute wal_history pruning now that min_merged_block may have advanced!
        let min_mb = self.delta.min_merged_block();
        let mut w = 0usize;
        let hlen = self.wal_history.len();
        {
            let s = self.wal_history.as_mut_slice();
            for r in 0..hlen {
                if s[r].block_num > min_mb {
                    s[w] = s[r];
                    w += 1;
                }
            }
        }
        while self.wal_history.len() > w {
            let _ = self.wal_history.pop();
        }

        // Step I: Enforce bounded r3 RAM via in-place epoch-safe CLOCK subtrie re-blinding!
        // Reader epoch pinned at `next_bn` (so nodes from prior epochs <= next_bn - 1 are eligible).
        let _ = self.account_trie.evict_all(next_bn);

        Ok(new_state_root)
    }

    fn wal_checkpoint_cursor(&self) -> (u64, u64) {
        let min_mb = self.delta.min_merged_block();
        for pos in self.wal_history.as_slice() {
            if pos.block_num > min_mb {
                return (pos.seq, pos.offset);
            }
        }
        (self.wal.next_seq(), self.wal.write_offset())
    }

    fn apply_account_trie_writes(&mut self, epoch: BlockNum) -> Result<()> {
        let verify_crc = self.config.canary != Canary::IgnorePageCrc;
        // Pre-allocate zero-heap? Pass a lightweight stack/borrow reveal using a preallocated buffer?
        // Actually FlatAccountReveal needs no dynamic allocation if we reuse a fixed reveal vector,
        // or scan directly into `out`! Let's implement inline zero-alloc reveal!
        struct ZeroAllocAccountReveal<'a, E: IoEngine> {
            io: &'a mut E,
            buf_idx: u16,
            index: &'a PageIndex,
            delta: &'a mut DeltaLayer,
            verify_crc: bool,
        }
        impl<E: IoEngine> RevealProvider for ZeroAllocAccountReveal<'_, E> {
            fn reveal_leaves(
                &mut self,
                prefix: &[u8],
                out: &mut StaticVec<(H256, LeafVal)>,
            ) -> Result<()> {
                out.clear();
                let num_slices = self.index.num_slices();
                for sid in 0..num_slices {
                    for e in self.index.slice_entries(sid) {
                        if e.kind != PageKind::Fa {
                            continue;
                        }
                        self.io.read_sync(
                            FileId::DATA,
                            (e.page_id as u64) * (PAGE_SIZE as u64),
                            PAGE_SIZE as u32,
                            self.buf_idx,
                        )?;
                        let page_arr: &[u8; PAGE_SIZE] = self.io.buf(self.buf_idx)[..PAGE_SIZE]
                            .try_into()
                            .map_err(|_| Error::Corrupt("buf smaller than PAGE_SIZE"))?;
                        let reader = PageReader::open(page_arr, self.verify_crc)?;
                        for i in 0..reader.count() {
                            let (hk, vbytes) = reader.entry_at(i)?;
                            let p = NibblePath::from_h256(&hk);
                            if p.as_slice().starts_with(prefix) {
                                let acc = decode_account(vbytes)?;
                                // Check O(1) DeltaLayer for newer value of this key!
                                let final_acc = match self.delta.lookup(
                                    DeltaEntryKind::Account,
                                    &H256::ZERO,
                                    &hk,
                                ) {
                                    Some(DeltaValue::AccountPut(newer)) => Some(newer),
                                    Some(DeltaValue::AccountDel) => None,
                                    _ => Some(acc),
                                };
                                if let Some(a) = final_acc {
                                    let mut rlp = RlpBuf::<160>::new();
                                    rlp.encode_account(&a);
                                    out.push((hk, LeafVal::from_slice(rlp.as_slice())?))?;
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
        }

        let mut rev = ZeroAllocAccountReveal {
            io: &mut self.io,
            buf_idx: 1,
            index: &self.index,
            delta: &mut self.delta,
            verify_crc,
        };
        for a in self.block_delta.accounts.as_slice() {
            let lv = match a.account {
                Some(acc) => {
                    let mut rlp = RlpBuf::<160>::new();
                    rlp.encode_account(&acc);
                    LeafVal::from_slice(rlp.as_slice())?
                }
                None => LeafVal::EMPTY,
            };
            self.account_trie
                .upsert(&a.hashed_addr, lv, epoch, &mut rev)?;
        }
        Ok(())
    }

    /// Full crash recovery:
    /// 1. Read alternating Superblocks (pages 0 & 1), pick newest valid CRC32C generation.
    /// 2. Load every slice's `PageKind::Ix` manifest chain -> rebuild `PageIndex` & `PageAllocator`.
    /// 3. Rebuild `account_trie` & `storage_tries` from all compacted `DATA` pages.
    /// 4. Replay `MirroredWal` (with single-half twin healing!), applying only entries newer than
    ///    each slice's `merged_block`.
    /// 5. Recover `NonceDb` from alternating `CK0`/`CK1` + `NDB_WAL`.
    /// 6. Verify reconstructed `state_root` matches the last durably committed WAL/SB root!
    pub fn recover(&mut self) -> Result<()> {
        let verify_crc = self.config.canary != Canary::IgnorePageCrc;
        self.sb.begin_recover()?;
        self.index.clear_all();
        self.delta.clear();
        self.hot_accounts.clear();
        self.hot_slots.clear();
        self.overlay.clear();
        self.account_trie.clear();
        for st in self.storage_tries.iter_mut() {
            st.occupied = false;
            st.shard.clear();
            st.root = EMPTY_ROOT_HASH;
        }
        self.wal_history.clear();

        // 1. Read pages 0 and 1.
        self.io.read_sync(FileId::DATA, 0, PAGE_SIZE as u32, 0)?;
        self.io
            .read_sync(FileId::DATA, PAGE_SIZE as u64, PAGE_SIZE as u32, 1)?;
        let mut p0 = [0u8; PAGE_SIZE];
        let mut p1 = [0u8; PAGE_SIZE];
        p0.copy_from_slice(&self.io.buf(0)[..PAGE_SIZE]);
        p1.copy_from_slice(&self.io.buf(1)[..PAGE_SIZE]);

        let active_sb = *self.sb.finish_recover(&p0, &p1)?;
        self.block_num = active_sb.block_num;
        self.state_root = active_sb.state_root;

        // 2. Load slice manifests -> PageIndex + PageAllocator + slice_merged_block.
        for sid in 0..active_sb.num_slices {
            let sm = active_sb.slices[sid as usize];
            self.delta.set_slice_merged_block(sid, sm.merged_block);
            self.manifest_scratch.clear();
            let mut mp = sm.manifest_page;
            let mut guard = 0usize;
            while mp != 0 {
                assert!(guard < 64, "manifest chain cycle during recovery");
                guard += 1;
                if mp >= FIRST_DATA_PAGE {
                    self.sb.allocator_mut().mark_active(mp);
                }
                self.io.read_sync(
                    FileId::DATA,
                    (mp as u64) * (PAGE_SIZE as u64),
                    PAGE_SIZE as u32,
                    0,
                )?;
                let page_arr: &[u8; PAGE_SIZE] = self.io.buf(0)[..PAGE_SIZE]
                    .try_into()
                    .map_err(|_| Error::Corrupt("buf smaller than PAGE_SIZE"))?;
                mp = decode_manifest_page(page_arr, verify_crc, &mut self.manifest_scratch)?;
            }
            for e in self.manifest_scratch.as_slice() {
                self.sb.allocator_mut().mark_active(e.page_id);
            }
            self.index
                .stage_slice(sid, self.manifest_scratch.as_slice())?;
            self.index.publish_slice(sid);
        }

        // 3. Replay MirroredWal into DeltaLayer + rebuild exact wal_history FIRST!
        let start_seq = if active_sb.wal_seq == 0 {
            1
        } else {
            active_sb.wal_seq
        };
        let start_off = active_sb.wal_offset;

        let mut last_replayed_root: Option<H256> = None;
        let mut last_replayed_bn = self.block_num;

        let mut wal = MirroredWal::new(
            FileId::WAL,
            self.config.wal_total_bytes,
            start_seq,
            start_off,
        );
        wal.canary_skip_mirror_heal = self.config.canary == Canary::SkipMirrorHeal;
        wal.canary_skip_crc = self.config.canary == Canary::IgnoreWalCrc;

        let delta = &mut self.delta;
        let wal_history = &mut self.wal_history;
        let recovery_delta = &mut self.recovery_delta;

        let rstats = wal.recover(
            &mut self.io,
            0,
            1,
            start_seq,
            start_off,
            recovery_delta,
            |hdr, rec_off, d| {
                delta.ingest_block(d)?;
                if wal_history.is_full() {
                    let len = wal_history.len();
                    let s = wal_history.as_mut_slice();
                    for i in 1..len {
                        s[i - 1] = s[i];
                    }
                    let _ = wal_history.pop();
                }
                let _ = wal_history.push(WalBlockPos {
                    block_num: d.block_num,
                    seq: hdr.seq,
                    offset: rec_off,
                });
                if hdr.block_num >= last_replayed_bn {
                    last_replayed_bn = hdr.block_num;
                    last_replayed_root = Some(hdr.state_root);
                }
                Ok(())
            },
        )?;

        self.wal = wal;
        self.last_recovery_stats = Some(rstats);

        // 4. Rebuild account_trie & storage_tries from exact unified (DATA + DeltaLayer) state!
        let mut noop = NoopReveal;
        let skip_wipe = self.config.canary == Canary::SkipEip6780Wipe;
        let mut slice_deltas =
            StaticVec::with_capacity(self.config.delta_entries_cap, "recover_slice_deltas");

        for sid in 0..active_sb.num_slices {
            let sm = active_sb.slices[sid as usize];
            let entry_count = self.index.slice_entries(sid).len();
            for eidx in 0..entry_count {
                let entry = self.index.slice_entries(sid)[eidx];
                self.io.read_sync(
                    FileId::DATA,
                    (entry.page_id as u64) * (PAGE_SIZE as u64),
                    PAGE_SIZE as u32,
                    0,
                )?;
                let mut page_copy = [0u8; PAGE_SIZE];
                page_copy.copy_from_slice(&self.io.buf(0)[..PAGE_SIZE]);
                let reader = PageReader::open(&page_copy, verify_crc)?;
                match reader.header().kind {
                    PageKind::Fa => {
                        for i in 0..reader.count() {
                            let (hk, vbytes) = reader.entry_at(i)?;
                            // Skip if DeltaLayer holds a newer state for this account.
                            if self
                                .delta
                                .lookup(DeltaEntryKind::Account, &H256::ZERO, &hk)
                                .is_some()
                            {
                                continue;
                            }
                            let acc = decode_account(vbytes)?;
                            let mut rlp = RlpBuf::<160>::new();
                            rlp.encode_account(&acc);
                            let lv = LeafVal::from_slice(rlp.as_slice())?;
                            self.account_trie
                                .upsert(&hk, lv, sm.merged_block, &mut noop)?;
                        }
                    }
                    PageKind::Fs => {
                        let owner = reader.header().owner;
                        if !skip_wipe
                            && self
                                .delta
                                .slice_has_destroy_for(sid, &owner, u64::MAX)
                                .is_some()
                        {
                            continue;
                        }
                        let st_idx = self.find_or_alloc_storage_trie(owner)?;
                        for i in 0..reader.count() {
                            let (hk, vbytes) = reader.entry_at(i)?;
                            if self
                                .delta
                                .lookup(DeltaEntryKind::Slot, &owner, &hk)
                                .is_some()
                            {
                                continue;
                            }
                            let val = decode_slot_value(vbytes)?;
                            let mut rlp = RlpBuf::<40>::new();
                            rlp.encode_u256(&val);
                            let lv = LeafVal::from_slice(rlp.as_slice())?;
                            self.storage_tries[st_idx].shard.upsert(
                                &hk,
                                lv,
                                0,
                                sm.merged_block,
                                &mut noop,
                            )?;
                        }
                    }
                    _ => {}
                }
            }

            // Apply all live DeltaLayer entries for this slice!
            self.delta
                .collect_slice_entries(sid, u64::MAX, &mut slice_deltas)?;
            for di in 0..slice_deltas.len() {
                let de = slice_deltas.as_slice()[di];
                match de.kind {
                    DeltaEntryKind::Account => {
                        if let DeltaValue::AccountPut(acc) = de.value {
                            let mut rlp = RlpBuf::<160>::new();
                            rlp.encode_account(&acc);
                            let lv = LeafVal::from_slice(rlp.as_slice())?;
                            self.account_trie
                                .upsert(&de.key, lv, de.block_num, &mut noop)?;
                        }
                    }
                    DeltaEntryKind::Slot => {
                        if !skip_wipe
                            && let Some(dbn) =
                                self.delta.slice_has_destroy_for(sid, &de.owner, u64::MAX)
                            && de.block_num < dbn
                        {
                            continue;
                        }
                        if let DeltaValue::SlotPut(val) = de.value {
                            let st_idx = self.find_or_alloc_storage_trie(de.owner)?;
                            let mut rlp = RlpBuf::<40>::new();
                            rlp.encode_u256(&val);
                            let lv = LeafVal::from_slice(rlp.as_slice())?;
                            self.storage_tries[st_idx].shard.upsert(
                                &de.key,
                                lv,
                                0,
                                de.block_num,
                                &mut noop,
                            )?;
                        }
                    }
                }
            }
        }

        for st in self.storage_tries.iter_mut() {
            if st.occupied {
                st.root = st.shard.compute_root()?;
            }
        }
        let computed_root = self.account_trie.compute_root(self.config.r3_threads)?;
        let expected_root = last_replayed_root.unwrap_or(active_sb.state_root);
        if computed_root != expected_root {
            return Err(Error::RootMismatch {
                expected: expected_root.0,
                actual: computed_root.0,
            });
        }

        self.block_num = last_replayed_bn;
        self.state_root = computed_root;

        // 4. Recover isolated NDB from alternating CK0/CK1 + NDB_WAL.
        let ndb_start_seq = if active_sb.ndb_wal_seq == 0 {
            1
        } else {
            active_sb.ndb_wal_seq
        };
        let _ = self
            .ndb
            .recover(&mut self.io, 0, 1, ndb_start_seq, active_sb.ndb_wal_offset)?;

        self.check_invariants();
        Ok(())
    }

    /// Audit invariants across all 6 Sans-IO state machines!
    pub fn check_invariants(&self) {
        self.sb.check_invariants();
        self.delta.check_invariants();
        self.account_trie.check_invariants();
        for st in self.storage_tries.iter() {
            if st.occupied {
                st.shard.check_invariants();
            }
        }
        self.ndb.check_invariants();
    }
}
