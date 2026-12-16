use tempodb_io::{FileId, IoEngine};
use tempodb_primitives::{
    BlockNum, EMPTY_ROOT_HASH, Epoch, Error, H256, PAGE_SIZE, Result, RlpBuf, SlotKey, StaticRing,
    StaticVec, U256, crc32c, keccak256,
};
use tempodb_r3::{LeafVal, NibblePath, ParallelR3, RevealProvider};
use tempodb_wal::{BlockDelta, MirroredWal, NdbSlotWrite};

use crate::table::{NonceEntry, NonceTable};

pub const NDB_CK_MAGIC: [u8; 8] = *b"TMPO_NCK";
const NDB_CK_HDR_LEN: usize = 64;
const NDB_CK_ENTRY_LEN: usize = 104;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonceDbState {
    Recovering,
    Ready,
    ApplyingBlock,
    ReapingBackwardShift,
    Checkpointing,
    Syncing,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NonceDbCanaries {
    pub leave_tombstone: bool,
    pub break_shift_chain: bool,
    pub skip_ndb_reap_trie: bool,
    pub skip_ndb_ck_sync: bool,
}

#[derive(Debug, Clone, Copy)]
struct ExpiringKey {
    epoch: Epoch,
    hashed_slot: H256,
}

#[derive(Debug, Clone, Copy)]
struct CkHeader {
    gen_num: u64,
    block_num: u64,
    _ndb_root: H256,
    count: u32,
}

struct TableReveal<'a>(&'a NonceTable);

impl RevealProvider for TableReveal<'_> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        for e in self.0.iter_occupied() {
            let p = NibblePath::from_h256(&e.hashed_slot);
            if p.as_slice().starts_with(prefix) {
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&e.value);
                let lv = LeafVal::from_slice(rlp.as_slice())?;
                out.push((e.hashed_slot, lv))?;
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct NonceDb {
    state: NonceDbState,
    table: NonceTable,
    reap_fifo: StaticRing<ExpiringKey>,
    trie: ParallelR3,
    wal: MirroredWal,
    retention_epochs: Epoch,
    checkpoint_interval: u64,
    ck_gen: u64,
    ck_wal_seq: u64,
    ck_wal_offset: u64,
    last_block: BlockNum,
    ndb_root: H256,
    scratch_delta: BlockDelta,
    pub total_reaped: u64,
    pub total_checkpoints: u64,
    pub canaries: NonceDbCanaries,
}

impl NonceDb {
    pub fn new(
        table_cap_pow2: usize,
        trie_nodes_per_shard: usize,
        wal_total_bytes: u64,
        retention_epochs: Epoch,
        checkpoint_interval: u64,
    ) -> Self {
        assert!(checkpoint_interval > 0);
        Self {
            state: NonceDbState::Ready,
            table: NonceTable::with_capacity_pow2(table_cap_pow2),
            reap_fifo: StaticRing::with_capacity_pow2(
                (table_cap_pow2 * 2).next_power_of_two(),
                "ndb_reap_fifo",
            ),
            trie: ParallelR3::new(trie_nodes_per_shard),
            wal: MirroredWal::new(FileId::NDB_WAL, wal_total_bytes, 1, 0),
            retention_epochs,
            checkpoint_interval,
            ck_gen: 0,
            ck_wal_seq: 1,
            ck_wal_offset: 0,
            last_block: 0,
            ndb_root: EMPTY_ROOT_HASH,
            scratch_delta: BlockDelta::with_capacity(1, 1, 1, table_cap_pow2.min(4096)),
            total_reaped: 0,
            total_checkpoints: 0,
            canaries: NonceDbCanaries::default(),
        }
    }

    pub fn set_canaries(&mut self, c: NonceDbCanaries) {
        self.canaries = c;
        self.table.canary_leave_tombstone = c.leave_tombstone;
        self.table.canary_break_shift_chain = c.break_shift_chain;
    }

    #[inline]
    pub fn state(&self) -> NonceDbState {
        self.state
    }

    #[inline]
    pub fn root(&self) -> H256 {
        self.ndb_root
    }

    #[inline]
    pub fn ck_gen(&self) -> u64 {
        self.ck_gen
    }

    #[inline]
    pub fn last_block(&self) -> BlockNum {
        self.last_block
    }

    #[inline]
    pub fn wal_seq(&self) -> u64 {
        self.ck_wal_seq
    }

    #[inline]
    pub fn wal_offset(&self) -> u64 {
        self.ck_wal_offset
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.table.len()
    }

    #[inline]
    pub fn get(&self, slot: &SlotKey) -> U256 {
        let hs = keccak256(slot.as_be_bytes());
        self.table.get(&hs).map(|e| e.value).unwrap_or(U256::ZERO)
    }

    pub fn apply_block<E: IoEngine>(
        &mut self,
        io: &mut E,
        wal_buf_idx: u16,
        ck_buf_idx: u16,
        block_num: BlockNum,
        writes: &[NdbSlotWrite],
    ) -> Result<H256> {
        self.state = NonceDbState::ApplyingBlock;

        for w in writes {
            self.table
                .upsert(w.slot, w.hashed_slot, w.value, block_num)?;
            if !w.value.is_zero() {
                if self.reap_fifo.is_full() {
                    let _ = self.reap_fifo.pop();
                }
                let _ = self.reap_fifo.push(ExpiringKey {
                    epoch: block_num,
                    hashed_slot: w.hashed_slot,
                });
            }
            let lv = if w.value.is_zero() {
                LeafVal::EMPTY
            } else {
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&w.value);
                LeafVal::from_slice(rlp.as_slice())?
            };
            let mut rev = TableReveal(&self.table);
            self.trie.upsert(&w.hashed_slot, lv, block_num, &mut rev)?;
        }

        self.state = NonceDbState::ReapingBackwardShift;
        if self.retention_epochs > 0 && block_num > self.retention_epochs {
            let cutoff = block_num - self.retention_epochs;
            while let Some(&front) = self.reap_fifo.peek() {
                if front.epoch > cutoff {
                    break;
                }
                let _ = self.reap_fifo.pop();
                if let Some(cur) = self.table.get(&front.hashed_slot)
                    && cur.epoch <= cutoff
                {
                    let _ = self.table.delete_backward_shift(&front.hashed_slot);
                    self.total_reaped += 1;
                    if !self.canaries.skip_ndb_reap_trie {
                        let mut rev = TableReveal(&self.table);
                        self.trie.upsert(
                            &front.hashed_slot,
                            LeafVal::EMPTY,
                            block_num,
                            &mut rev,
                        )?;
                    }
                }
            }
        }

        let new_root = self.trie.compute_root(1)?;
        self.ndb_root = new_root;
        self.last_block = block_num;

        self.scratch_delta.clear();
        self.scratch_delta.block_num = block_num;
        self.scratch_delta.ndb_root = new_root;
        for &w in writes {
            self.scratch_delta.ndb_slots.push(w)?;
        }
        let _ = self
            .wal
            .append(io, wal_buf_idx, &self.scratch_delta, true)?;

        let _ = self.trie.evict_all(block_num);

        if block_num.is_multiple_of(self.checkpoint_interval) {
            self.write_checkpoint(io, ck_buf_idx)?;
        }

        self.state = NonceDbState::Ready;
        Ok(new_root)
    }

    pub fn write_checkpoint<E: IoEngine>(&mut self, io: &mut E, buf_idx: u16) -> Result<()> {
        self.state = NonceDbState::Checkpointing;
        let next_gen = self.ck_gen + 1;
        let target_file = if (next_gen & 1) == 0 {
            FileId::NDB_CK0
        } else {
            FileId::NDB_CK1
        };

        let entries_count = self.table.len();
        let raw_len = NDB_CK_HDR_LEN + entries_count * NDB_CK_ENTRY_LEN;
        let aligned_len = (raw_len + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        if aligned_len > io.buf_size() || (aligned_len as u64) > io.file_size(target_file) {
            return Err(Error::InvalidConfig(
                "NDB checkpoint exceeds buffer/file capacity",
            ));
        }

        {
            let buf = io.buf_mut(buf_idx);
            buf[..aligned_len].fill(0);
            let mut o = NDB_CK_HDR_LEN;
            for e in self.table.iter_occupied() {
                buf[o..o + 8].copy_from_slice(&e.epoch.to_le_bytes());
                buf[o + 8..o + 40].copy_from_slice(e.slot.as_be_bytes());
                buf[o + 40..o + 72].copy_from_slice(e.hashed_slot.as_bytes());
                buf[o + 72..o + 104].copy_from_slice(e.value.as_be_bytes());
                o += NDB_CK_ENTRY_LEN;
            }
            buf[0..8].copy_from_slice(&NDB_CK_MAGIC);
            buf[8..16].copy_from_slice(&next_gen.to_le_bytes());
            buf[16..24].copy_from_slice(&self.last_block.to_le_bytes());
            buf[24..56].copy_from_slice(self.ndb_root.as_bytes());
            buf[56..60].copy_from_slice(&(entries_count as u32).to_le_bytes());
            let crc = crc32c(&buf[..raw_len]);
            buf[60..64].copy_from_slice(&crc.to_le_bytes());
        }

        io.write_sync(target_file, 0, aligned_len as u32, buf_idx)?;
        self.state = NonceDbState::Syncing;
        if !self.canaries.skip_ndb_ck_sync {
            io.sync_file(target_file)?;
        }
        self.ck_gen = next_gen;
        self.ck_wal_seq = self.wal.next_seq();
        self.ck_wal_offset = self.wal.write_offset();
        self.total_checkpoints += 1;
        Ok(())
    }

    pub fn recover<E: IoEngine>(
        &mut self,
        io: &mut E,
        buf_a: u16,
        buf_b: u16,
        wal_start_seq: u64,
        wal_start_offset: u64,
    ) -> Result<H256> {
        self.state = NonceDbState::Recovering;
        self.table.clear();
        self.reap_fifo.clear();
        self.trie.clear();

        let ck0 = self.try_read_ck(io, FileId::NDB_CK0, buf_a);
        let ck1 = self.try_read_ck(io, FileId::NDB_CK1, buf_b);

        let chosen = match (ck0, ck1) {
            (Ok(h0), Ok(h1)) => {
                if h1.gen_num >= h0.gen_num {
                    Some((FileId::NDB_CK1, buf_b, h1))
                } else {
                    Some((FileId::NDB_CK0, buf_a, h0))
                }
            }
            (Ok(h0), Err(_)) => Some((FileId::NDB_CK0, buf_a, h0)),
            (Err(_), Ok(h1)) => Some((FileId::NDB_CK1, buf_b, h1)),
            (Err(_), Err(_)) => None,
        };

        if let Some((_file, bidx, hdr)) = chosen {
            let count = hdr.count as usize;
            let mut o = NDB_CK_HDR_LEN;
            for _ in 0..count {
                let entry = {
                    let b = io.buf(bidx);
                    let epoch = u64::from_le_bytes([
                        b[o],
                        b[o + 1],
                        b[o + 2],
                        b[o + 3],
                        b[o + 4],
                        b[o + 5],
                        b[o + 6],
                        b[o + 7],
                    ]);
                    let mut sk = [0u8; 32];
                    sk.copy_from_slice(&b[o + 8..o + 40]);
                    let mut hs = [0u8; 32];
                    hs.copy_from_slice(&b[o + 40..o + 72]);
                    let mut val = [0u8; 32];
                    val.copy_from_slice(&b[o + 72..o + 104]);
                    NonceEntry {
                        state: 1,
                        _pad: [0; 7],
                        epoch,
                        slot: U256::from_be_bytes(sk),
                        hashed_slot: H256::new(hs),
                        value: U256::from_be_bytes(val),
                    }
                };
                o += NDB_CK_ENTRY_LEN;
                self.table
                    .upsert(entry.slot, entry.hashed_slot, entry.value, entry.epoch)?;
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(&entry.value);
                let lv = LeafVal::from_slice(rlp.as_slice())?;
                let mut rev = TableReveal(&self.table);
                self.trie
                    .upsert(&entry.hashed_slot, lv, entry.epoch, &mut rev)?;
            }
            self.ck_gen = hdr.gen_num;
            self.last_block = hdr.block_num;
            self.ndb_root = self.trie.compute_root(1)?;
        } else {
            self.ck_gen = 0;
            self.last_block = 0;
            self.ndb_root = EMPTY_ROOT_HASH;
        }

        // Rebuild reap_fifo from recovered checkpoint entries sorted ascending by epoch!
        let mut recovered_keys: Vec<ExpiringKey> = self
            .table
            .iter_occupied()
            .map(|e| ExpiringKey {
                epoch: e.epoch,
                hashed_slot: e.hashed_slot,
            })
            .collect();
        recovered_keys.sort_unstable_by_key(|k| (k.epoch, k.hashed_slot));
        for ek in recovered_keys {
            if !self.reap_fifo.is_full() {
                let _ = self.reap_fifo.push(ek);
            }
        }

        let mut scratch = BlockDelta::with_capacity(1, 1, 1, self.table.capacity().min(4096));
        let table = &mut self.table;
        let trie = &mut self.trie;
        let reap_fifo = &mut self.reap_fifo;
        let retention = self.retention_epochs;
        let last_block = &mut self.last_block;
        let _stats = self.wal.recover(
            io,
            buf_a,
            buf_b,
            wal_start_seq,
            wal_start_offset,
            &mut scratch,
            |_hdr, _off, d| {
                if d.block_num <= *last_block {
                    return Ok(());
                }
                for w in d.ndb_slots.as_slice() {
                    table.upsert(w.slot, w.hashed_slot, w.value, d.block_num)?;
                    if !w.value.is_zero() {
                        if reap_fifo.is_full() {
                            let _ = reap_fifo.pop();
                        }
                        let _ = reap_fifo.push(ExpiringKey {
                            epoch: d.block_num,
                            hashed_slot: w.hashed_slot,
                        });
                    }
                    let lv = if w.value.is_zero() {
                        LeafVal::EMPTY
                    } else {
                        let mut rlp = RlpBuf::<40>::new();
                        rlp.encode_u256(&w.value);
                        LeafVal::from_slice(rlp.as_slice())?
                    };
                    let mut rev = TableReveal(table);
                    trie.upsert(&w.hashed_slot, lv, d.block_num, &mut rev)?;
                }
                if retention > 0 && d.block_num > retention {
                    let cutoff = d.block_num - retention;
                    while let Some(&front) = reap_fifo.peek() {
                        if front.epoch > cutoff {
                            break;
                        }
                        let _ = reap_fifo.pop();
                        if let Some(cur) = table.get(&front.hashed_slot)
                            && cur.epoch <= cutoff
                        {
                            let _ = table.delete_backward_shift(&front.hashed_slot);
                            let mut rev = TableReveal(table);
                            trie.upsert(&front.hashed_slot, LeafVal::EMPTY, d.block_num, &mut rev)?;
                        }
                    }
                }
                *last_block = d.block_num;
                Ok(())
            },
        )?;

        self.ck_wal_seq = wal_start_seq;
        self.ck_wal_offset = wal_start_offset;
        self.ndb_root = self.trie.compute_root(1)?;
        self.state = NonceDbState::Ready;
        Ok(self.ndb_root)
    }

    fn try_read_ck<E: IoEngine>(&self, io: &mut E, file: FileId, buf_idx: u16) -> Result<CkHeader> {
        io.read_sync(file, 0, PAGE_SIZE as u32, buf_idx)?;
        let (gen_num, block_num, ndb_root, count, stored_crc) = {
            let b = io.buf(buf_idx);
            if b[0..8] != NDB_CK_MAGIC {
                return Err(Error::Corrupt("invalid NDB checkpoint magic"));
            }
            let gen_num =
                u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
            let block_num =
                u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
            let mut r = [0u8; 32];
            r.copy_from_slice(&b[24..56]);
            let count = u32::from_le_bytes([b[56], b[57], b[58], b[59]]);
            let stored_crc = u32::from_le_bytes([b[60], b[61], b[62], b[63]]);
            (gen_num, block_num, H256::new(r), count, stored_crc)
        };
        let raw_len = NDB_CK_HDR_LEN + (count as usize) * NDB_CK_ENTRY_LEN;
        let aligned_len = (raw_len + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        if aligned_len > io.buf_size() || (aligned_len as u64) > io.file_size(file) {
            return Err(Error::Corrupt("NDB checkpoint size out of bounds"));
        }
        if aligned_len > PAGE_SIZE {
            io.read_sync(file, 0, aligned_len as u32, buf_idx)?;
        }
        let actual_crc = {
            let b = io.buf(buf_idx);
            let mut c = tempodb_primitives::crc32c_update(0, &b[0..60]);
            c = tempodb_primitives::crc32c_update(c, &[0u8; 4]);
            tempodb_primitives::crc32c_update(c, &b[64..raw_len])
        };
        if actual_crc != stored_crc {
            return Err(Error::ChecksumMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }
        Ok(CkHeader {
            gen_num,
            block_num,
            _ndb_root: ndb_root,
            count,
        })
    }

    pub fn check_invariants(&self) {
        self.table.check_invariants();
        self.trie.check_invariants();
    }
}
