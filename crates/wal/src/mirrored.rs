use tempodb_io::{Completion, FileId, IoEngine, IoOp};
use tempodb_primitives::{Error, Result, SECTOR_SIZE};

use crate::record::{
    BlockDelta, WAL_FLAG_WRAP, WAL_HEADER_LEN, WalHeader, align_up_sector, decode_wal_record,
    encode_wal_record, encode_wrap_record,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryStats {
    pub records_replayed: u64,
    pub healed_primary: u64,
    pub healed_mirror: u64,
    pub next_seq: u64,
    pub next_offset: u64,
}

/// Preallocated circular mirrored WAL (primary half + mirror half).
#[derive(Debug)]
pub struct MirroredWal {
    file: FileId,
    half_bytes: u64,
    next_seq: u64,
    write_offset: u64,
    pub canary_skip_mirror_heal: bool,
    pub canary_skip_crc: bool,
}

impl MirroredWal {
    pub fn new(file: FileId, total_file_bytes: u64, start_seq: u64, start_offset: u64) -> Self {
        let half = (total_file_bytes / 2) & !(SECTOR_SIZE as u64 - 1);
        assert!(
            half >= 8192,
            "MirroredWal requires at least 16 KiB total file size"
        );
        assert!(start_offset < half && (start_offset as usize).is_multiple_of(SECTOR_SIZE));
        Self {
            file,
            half_bytes: half,
            next_seq: start_seq,
            write_offset: start_offset,
            canary_skip_mirror_heal: false,
            canary_skip_crc: false,
        }
    }

    #[inline]
    pub fn half_bytes(&self) -> u64 {
        self.half_bytes
    }

    #[inline]
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    #[inline]
    pub fn write_offset(&self) -> u64 {
        self.write_offset
    }

    pub fn set_cursor(&mut self, next_seq: u64, write_offset: u64) {
        assert!(write_offset < self.half_bytes);
        assert!((write_offset as usize).is_multiple_of(SECTOR_SIZE));
        self.next_seq = next_seq;
        self.write_offset = write_offset;
    }

    pub fn append<E: IoEngine>(
        &mut self,
        io: &mut E,
        buf_idx: u16,
        delta: &BlockDelta,
        sync: bool,
    ) -> Result<(u64, u64)> {
        let aligned_len = {
            let buf = io.buf_mut(buf_idx);
            encode_wal_record(self.next_seq, delta, buf)?
        };
        assert!(aligned_len <= self.half_bytes as usize - SECTOR_SIZE);

        if self.write_offset + (aligned_len as u64) + 4096 > self.half_bytes {
            let wrap_seq = self.next_seq;
            let wrap_len = {
                let buf = io.buf_mut(buf_idx);
                encode_wrap_record(wrap_seq, buf)
            };
            self.write_dual(io, buf_idx, self.write_offset, wrap_len as u32, sync)?;
            self.next_seq += 1;
            self.write_offset = 0;

            let _ = {
                let buf = io.buf_mut(buf_idx);
                encode_wal_record(self.next_seq, delta, buf)?
            };
        }

        let seq = self.next_seq;
        self.write_dual(io, buf_idx, self.write_offset, aligned_len as u32, sync)?;
        self.next_seq += 1;
        self.write_offset += aligned_len as u64;
        if self.write_offset >= self.half_bytes {
            self.write_offset = 0;
        }
        Ok((seq, self.write_offset))
    }

    fn write_dual<E: IoEngine>(
        &self,
        io: &mut E,
        buf_idx: u16,
        offset: u64,
        len: u32,
        sync: bool,
    ) -> Result<()> {
        let ops = [
            IoOp::write(1, self.file, offset, len, buf_idx),
            IoOp::write(2, self.file, self.half_bytes + offset, len, buf_idx),
        ];
        let mut cqes = [Completion { id: 0, res: 0 }; 2];
        let n = io.submit_and_wait(&ops, &mut cqes)?;
        assert_eq!(n, 2);
        for c in cqes {
            if c.res < 0 {
                return Err(Error::Io {
                    errno: -c.res,
                    context: "wal dual write",
                });
            }
            if (c.res as u32) != len {
                return Err(Error::Io {
                    errno: 5,
                    context: "wal dual short write",
                });
            }
        }
        if sync {
            io.sync_file(self.file)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn recover<E, F>(
        &mut self,
        io: &mut E,
        buf_pri: u16,
        buf_mir: u16,
        start_seq: u64,
        start_offset: u64,
        scratch: &mut BlockDelta,
        mut on_record: F,
    ) -> Result<RecoveryStats>
    where
        E: IoEngine,
        F: FnMut(&WalHeader, u64, &BlockDelta) -> Result<()>,
    {
        assert_ne!(buf_pri, buf_mir);
        let max_rec = io.buf_size();
        let verify_crc = !self.canary_skip_crc;

        let mut seq = start_seq;
        let mut off = start_offset;
        let mut stats = RecoveryStats {
            records_replayed: 0,
            healed_primary: 0,
            healed_mirror: 0,
            next_seq: start_seq,
            next_offset: start_offset,
        };

        let max_steps = (self.half_bytes / (SECTOR_SIZE as u64)) as usize + 2;
        for _ in 0..max_steps {
            let ops = [
                IoOp::read(1, self.file, off, SECTOR_SIZE as u32, buf_pri),
                IoOp::read(
                    2,
                    self.file,
                    self.half_bytes + off,
                    SECTOR_SIZE as u32,
                    buf_mir,
                ),
            ];
            let mut cqes = [Completion { id: 0, res: 0 }; 2];
            let n = io.submit_and_wait(&ops, &mut cqes)?;
            assert_eq!(n, 2);

            let pri_io_ok = cqes
                .iter()
                .any(|c| c.id == 1 && c.res == SECTOR_SIZE as i32);
            let mir_io_ok = cqes
                .iter()
                .any(|c| c.id == 2 && c.res == SECTOR_SIZE as i32);

            let pri_hdr = if pri_io_ok {
                WalHeader::decode(&io.buf(buf_pri)[..SECTOR_SIZE]).ok()
            } else {
                None
            };
            let mir_hdr = if mir_io_ok {
                WalHeader::decode(&io.buf(buf_mir)[..SECTOR_SIZE]).ok()
            } else {
                None
            };

            let cand_len = match (pri_hdr, mir_hdr) {
                (Some(h), _) if h.seq == seq => {
                    align_up_sector(WAL_HEADER_LEN + h.payload_len as usize)
                }
                (_, Some(h)) if h.seq == seq && !self.canary_skip_mirror_heal => {
                    align_up_sector(WAL_HEADER_LEN + h.payload_len as usize)
                }
                _ => break,
            };

            if cand_len > max_rec || off + (cand_len as u64) > self.half_bytes {
                break;
            }

            let (full_pri_ok, full_mir_ok) = if cand_len > SECTOR_SIZE {
                let fops = [
                    IoOp::read(1, self.file, off, cand_len as u32, buf_pri),
                    IoOp::read(
                        2,
                        self.file,
                        self.half_bytes + off,
                        cand_len as u32,
                        buf_mir,
                    ),
                ];
                let mut fcqes = [Completion { id: 0, res: 0 }; 2];
                let fn_ = io.submit_and_wait(&fops, &mut fcqes)?;
                assert_eq!(fn_, 2);
                (
                    fcqes.iter().any(|c| c.id == 1 && c.res == cand_len as i32),
                    fcqes.iter().any(|c| c.id == 2 && c.res == cand_len as i32),
                )
            } else {
                (pri_io_ok, mir_io_ok)
            };

            let pri_valid = if full_pri_ok {
                match decode_wal_record(&io.buf(buf_pri)[..cand_len], verify_crc, scratch) {
                    Ok(h) if h.seq == seq => Some(h),
                    _ => None,
                }
            } else {
                None
            };

            let mir_valid = if full_mir_ok && !self.canary_skip_mirror_heal {
                match decode_wal_record(&io.buf(buf_mir)[..cand_len], verify_crc, scratch) {
                    Ok(h) if h.seq == seq => Some(h),
                    _ => None,
                }
            } else {
                None
            };

            let chosen_hdr = match (pri_valid, mir_valid) {
                (Some(h), Some(_)) => {
                    decode_wal_record(&io.buf(buf_pri)[..cand_len], verify_crc, scratch)?;
                    h
                }
                (Some(h), None) => {
                    if !self.canary_skip_mirror_heal {
                        io.write_sync(self.file, self.half_bytes + off, cand_len as u32, buf_pri)?;
                        io.sync_file(self.file)?;
                        stats.healed_mirror += 1;
                    }
                    decode_wal_record(&io.buf(buf_pri)[..cand_len], verify_crc, scratch)?;
                    h
                }
                (None, Some(h)) => {
                    io.write_sync(self.file, off, cand_len as u32, buf_mir)?;
                    io.sync_file(self.file)?;
                    stats.healed_primary += 1;
                    decode_wal_record(&io.buf(buf_mir)[..cand_len], verify_crc, scratch)?;
                    h
                }
                (None, None) => break,
            };

            seq += 1;
            if (chosen_hdr.flags & WAL_FLAG_WRAP) != 0 {
                off = 0;
            } else {
                let rec_off = off;
                off += cand_len as u64;
                if off >= self.half_bytes {
                    off = 0;
                }
                on_record(&chosen_hdr, rec_off, scratch)?;
                stats.records_replayed += 1;
            }
        }

        self.next_seq = seq;
        self.write_offset = off;
        stats.next_seq = seq;
        stats.next_offset = off;
        Ok(stats)
    }
}
