use crate::engine::{Completion, FileId, IoEngine, IoOp, IoOpKind, IoStats};
use crate::pool::AlignedPagePool;
use tempodb_primitives::{Error, Prng, Result, SECTOR_SIZE, StaticBitSet};

#[derive(Debug, Clone, Copy, Default)]
pub struct FaultConfig {
    pub reorder_bps: u16,
    pub torn_sector_bps: u16,
    pub drop_unsynced_bps: u16,
    pub read_bitflip_bps: u16,
    pub eio_bps: u16,
}

#[derive(Debug)]
struct SimFile {
    durable: Box<[u8]>,
    live: Box<[u8]>,
    dirty_sectors: StaticBitSet,
    any_dirty: bool,
}

impl SimFile {
    fn new(size: usize) -> Self {
        let num_sectors = size / SECTOR_SIZE;
        Self {
            durable: vec![0u8; size].into_boxed_slice(),
            live: vec![0u8; size].into_boxed_slice(),
            dirty_sectors: StaticBitSet::new(num_sectors),
            any_dirty: false,
        }
    }
}

/// Zero-alloc deterministic NVMe simulator with power-loss, torn 512B sector, reorder, and bitflip injection.
#[derive(Debug)]
pub struct SimIo {
    pool: AlignedPagePool,
    files: Vec<Option<SimFile>>,
    rng: Prng,
    faults: FaultConfig,
    stats: IoStats,
    clock_ns: u64,
    crash_after_ops: Option<u64>,
    crashed: bool,
    order_scratch: Box<[usize]>,
}

impl SimIo {
    pub fn new(seed: u64, buf_count: usize, buf_size: usize, faults: FaultConfig) -> Result<Self> {
        let max_batch = buf_count.max(256);
        let order_scratch = (0..max_batch).collect::<Vec<_>>().into_boxed_slice();
        Ok(Self {
            pool: AlignedPagePool::new(buf_count, buf_size)?,
            files: (0..16).map(|_| None).collect(),
            rng: Prng::from_seed(seed),
            faults,
            stats: IoStats::default(),
            clock_ns: 0,
            crash_after_ops: None,
            crashed: false,
            order_scratch,
        })
    }

    pub fn create_file(&mut self, id: FileId, size_bytes: usize) -> Result<()> {
        let idx = id.0 as usize;
        if idx >= self.files.len() {
            return Err(Error::InvalidConfig("FileId exceeds SimIo slots"));
        }
        if !size_bytes.is_multiple_of(SECTOR_SIZE) {
            return Err(Error::InvalidConfig("SimIo file size must be 512B aligned"));
        }
        self.files[idx] = Some(SimFile::new(size_bytes));
        Ok(())
    }

    pub fn set_faults(&mut self, faults: FaultConfig) {
        self.faults = faults;
    }

    pub fn arm_crash_after(&mut self, ops: Option<u64>) {
        self.crash_after_ops = ops;
        self.crashed = false;
    }

    pub fn clock_ns(&self) -> u64 {
        self.clock_ns
    }

    pub fn corrupt_bit(&mut self, file: FileId, byte_offset: usize, bit: u8) -> Result<()> {
        let f = self
            .files
            .get_mut(file.0 as usize)
            .and_then(|o| o.as_mut())
            .ok_or(Error::InvalidInput("SimIo::corrupt_bit unopened file"))?;
        if byte_offset >= f.durable.len() {
            return Err(Error::OutOfBounds {
                offset: byte_offset as u64,
                len: 1,
            });
        }
        let mask = 1u8 << (bit & 7);
        f.durable[byte_offset] ^= mask;
        f.live[byte_offset] ^= mask;
        Ok(())
    }

    pub fn power_loss_reboot(&mut self) {
        self.crashed = false;
        self.crash_after_ops = None;
        for f_opt in &mut self.files {
            let Some(f) = f_opt.as_mut() else { continue };
            if f.any_dirty {
                let nsec = f.dirty_sectors.len_bits();
                for sec in 0..nsec {
                    if !f.dirty_sectors.get(sec) {
                        continue;
                    }
                    let off = sec * SECTOR_SIZE;
                    if self
                        .rng
                        .chance(self.faults.drop_unsynced_bps as u64, 10_000)
                    {
                        // Sector dropped before reaching NAND.
                    } else if self.rng.chance(self.faults.torn_sector_bps as u64, 10_000) {
                        let split = self.rng.range_usize(SECTOR_SIZE - 1) + 1;
                        f.durable[off..off + split].copy_from_slice(&f.live[off..off + split]);
                    } else {
                        f.durable[off..off + SECTOR_SIZE]
                            .copy_from_slice(&f.live[off..off + SECTOR_SIZE]);
                    }
                }
                f.dirty_sectors.clear_all();
                f.any_dirty = false;
            }
            f.live.copy_from_slice(&f.durable);
        }
    }

    pub fn durable_digest(&self) -> tempodb_primitives::H256 {
        let mut h = tempodb_primitives::KeccakHasher::new();
        for f in self.files.iter().flatten() {
            h.update(&f.durable);
        }
        h.finalize()
    }
}

impl IoEngine for SimIo {
    #[inline]
    fn buf_count(&self) -> usize {
        self.pool.slot_count()
    }

    #[inline]
    fn buf_size(&self) -> usize {
        self.pool.slot_size()
    }

    #[inline]
    fn buf(&self, idx: u16) -> &[u8] {
        self.pool.slot(idx)
    }

    #[inline]
    fn buf_mut(&mut self, idx: u16) -> &mut [u8] {
        self.pool.slot_mut(idx)
    }

    fn submit_and_wait(&mut self, ops: &[IoOp], out: &mut [Completion]) -> Result<usize> {
        assert!(out.len() >= ops.len());
        assert!(ops.len() <= self.order_scratch.len());
        self.stats.batches += 1;

        for i in 0..ops.len() {
            self.order_scratch[i] = i;
        }
        if ops.len() > 1 && self.rng.chance(self.faults.reorder_bps as u64, 10_000) {
            self.rng.shuffle(&mut self.order_scratch[..ops.len()]);
        }

        self.clock_ns += 60_000 + (ops.len() as u64) * 2_000;

        for (out_i, out_slot) in out.iter_mut().enumerate().take(ops.len()) {
            let op_idx = self.order_scratch[out_i];
            let op = ops[op_idx];
            assert!(
                op.is_sector_aligned(),
                "SimIo requires 512B O_DIRECT alignment"
            );

            if let Some(rem) = self.crash_after_ops.as_mut() {
                if *rem == 0 {
                    self.crashed = true;
                } else {
                    *rem -= 1;
                }
            }
            if self.crashed || self.rng.chance(self.faults.eio_bps as u64, 10_000) {
                *out_slot = Completion { id: op.id, res: -5 };
                continue;
            }

            let Some(f) = self
                .files
                .get_mut(op.file.0 as usize)
                .and_then(|o| o.as_mut())
            else {
                *out_slot = Completion { id: op.id, res: -9 };
                continue;
            };

            let res = match op.kind {
                IoOpKind::Read => {
                    let off = op.offset as usize;
                    let len = op.len as usize;
                    if off.saturating_add(len) > f.live.len() || len > self.pool.slot_size() {
                        -22
                    } else {
                        let dst = &mut self.pool.slot_mut(op.buf_idx)[..len];
                        dst.copy_from_slice(&f.live[off..off + len]);
                        if self.rng.chance(self.faults.read_bitflip_bps as u64, 10_000) && len > 0 {
                            let bi = self.rng.range_usize(len);
                            let bit = self.rng.range_usize(8) as u8;
                            dst[bi] ^= 1u8 << bit;
                        }
                        self.stats.reads += 1;
                        self.stats.read_bytes += len as u64;
                        len as i32
                    }
                }
                IoOpKind::Write => {
                    let off = op.offset as usize;
                    let len = op.len as usize;
                    if off.saturating_add(len) > f.live.len() || len > self.pool.slot_size() {
                        -22
                    } else {
                        let src = &self.pool.slot(op.buf_idx)[..len];
                        f.live[off..off + len].copy_from_slice(src);
                        let first_sec = off / SECTOR_SIZE;
                        let sec_count = len / SECTOR_SIZE;
                        for s in first_sec..(first_sec + sec_count) {
                            f.dirty_sectors.set(s);
                        }
                        f.any_dirty = true;
                        self.stats.writes += 1;
                        self.stats.write_bytes += len as u64;
                        len as i32
                    }
                }
                IoOpKind::Fdatasync => {
                    if f.any_dirty {
                        let nsec = f.dirty_sectors.len_bits();
                        for sec in 0..nsec {
                            if f.dirty_sectors.get(sec) {
                                let off = sec * SECTOR_SIZE;
                                f.durable[off..off + SECTOR_SIZE]
                                    .copy_from_slice(&f.live[off..off + SECTOR_SIZE]);
                            }
                        }
                        f.dirty_sectors.clear_all();
                        f.any_dirty = false;
                    }
                    self.stats.syncs += 1;
                    0
                }
            };
            *out_slot = Completion { id: op.id, res };
        }
        Ok(ops.len())
    }

    #[inline]
    fn file_size(&self, file: FileId) -> u64 {
        self.files
            .get(file.0 as usize)
            .and_then(|o| o.as_ref())
            .map(|f| f.durable.len() as u64)
            .unwrap_or(0)
    }

    #[inline]
    fn stats(&self) -> IoStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_primitives::{PAGE_SIZE, SUBPAGE_SIZE};

    #[test]
    fn sim_io_subpage_512b_and_page_reads() {
        let mut io = SimIo::new(42, 16, PAGE_SIZE, FaultConfig::default()).expect("SimIo::new");
        io.create_file(FileId::DATA, 16 * PAGE_SIZE)
            .expect("create_file");

        {
            let page = io.buf_mut(0);
            for sector in 0..8usize {
                let start = sector * SUBPAGE_SIZE;
                page[start..start + SUBPAGE_SIZE].fill(0x10 + sector as u8);
            }
        }
        io.write_sync(FileId::DATA, 8192, PAGE_SIZE as u32, 0)
            .expect("write_sync");
        io.sync_file(FileId::DATA).expect("sync_file");

        let ops = [
            IoOp::read_subpage(1, FileId::DATA, 8192, 1),
            IoOp::read_subpage(2, FileId::DATA, 8192 + 3 * 512, 2),
            IoOp::read_subpage(3, FileId::DATA, 8192 + 7 * 512, 3),
            IoOp::read(4, FileId::DATA, 8192, PAGE_SIZE as u32, 4),
        ];
        let mut cqes = [Completion { id: 0, res: 0 }; 4];
        let n = io
            .submit_and_wait(&ops, &mut cqes)
            .expect("submit_and_wait");
        assert_eq!(n, 4);
        assert_eq!(cqes[0].res, SUBPAGE_SIZE as i32);
        assert_eq!(cqes[1].res, SUBPAGE_SIZE as i32);
        assert_eq!(cqes[2].res, SUBPAGE_SIZE as i32);
        assert_eq!(cqes[3].res, PAGE_SIZE as i32);

        assert!(io.buf(1)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x10));
        assert!(io.buf(2)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x13));
        assert!(io.buf(3)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x17));
        assert!(
            io.buf(4)[2 * SUBPAGE_SIZE..3 * SUBPAGE_SIZE]
                .iter()
                .all(|&b| b == 0x12)
        );
    }
}
