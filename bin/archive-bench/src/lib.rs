//! Shared Linux benchmark I/O policy. Probe an actual 512-byte transfer, not
//! just open(2): some filesystems accept O_DIRECT but require 4 KiB requests.
use archive_engine::{B256, TxHashIndex};
use archive_io::{IoEngine, IoStats, PreadIo, ReadReq, UringConfig, UringIo, UringReadPool};
use archive_primitives::{Error, Result};
use std::path::Path;

pub const QD: usize = 128;
// 8 MiB at QD128. UringIo keeps aligned direct I/O if pinning fails.
const BUFFER: usize = 64 << 10;
pub const RING_QD: usize = 64;

pub fn sector_pool(root: &Path, rings: usize) -> Result<UringReadPool> {
    UringReadPool::new(root, rings, RING_QD, archive_primitives::PAGE_SIZE, true)
}

/// Add only completed reads, including the actual number of worker submissions.
pub fn add_reads(total: &mut IoStats, delta: IoStats) {
    total.reads += delta.reads;
    total.read_bytes += delta.read_bytes;
    total.batches += delta.batches;
}

/// Reuse workers and sector storage across batches on one sealed index snapshot.
#[derive(Debug)]
pub struct TxReader {
    pool: UringReadPool,
    requests: Vec<ReadReq>,
    sectors: Vec<u8>,
    stats: IoStats,
}

impl TxReader {
    pub fn new(pool: UringReadPool, index: &TxHashIndex) -> Result<Self> {
        pool.register_read_files(&index.epoch_files())?;
        let capacity = pool.num_rings() * RING_QD;
        Ok(Self {
            pool,
            requests: Vec::with_capacity(capacity),
            sectors: vec![0; capacity * 512],
            stats: IoStats::default(),
        })
    }

    pub fn stats(&self) -> IoStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = IoStats::default();
    }

    pub fn lookup(&mut self, index: &TxHashIndex, hashes: &[B256]) -> Result<Vec<Option<u64>>> {
        let (mut answers, plans) = index.plan_cold_lookups(hashes);
        self.requests.clear();
        for plan in &plans {
            self.requests.push(ReadReq {
                file_idx: u16::try_from(plan.epoch_idx)
                    .map_err(|_| Error::InvalidInput("epoch file index overflow"))?,
                offset: plan.sector_offset,
                len: 512,
            });
        }
        // Multiple epochs can produce candidates for one key. Do not size
        // the result buffer or infer physical I/O counts from the query count.
        let bytes = plans.len() * 512;
        if self.sectors.len() < bytes {
            self.sectors.resize(bytes, 0);
        }
        let delta = self
            .pool
            .read_sectors_parallel(&self.requests, &mut self.sectors, 512)?;
        add_reads(&mut self.stats, delta);
        for (plan, sector) in plans.iter().zip(self.sectors.as_chunks::<512>().0) {
            // Plans are newest first. Later misses and stale values must
            // never overwrite an exact match, regardless of CQE order.
            let answer = &mut answers[plan.query_idx];
            if answer.is_none() {
                *answer = index.decode_planned_sector(plan, sector)?;
            }
        }
        Ok(answers)
    }
}

pub trait BenchIo: IoEngine + Sized {
    const URING: bool;
    fn at(path: &Path, direct: bool) -> Result<Self>;
}

impl BenchIo for UringIo {
    const URING: bool = true;
    fn at(path: &Path, direct: bool) -> Result<Self> {
        Self::new(
            path,
            UringConfig {
                sq_entries: QD as u32,
                buf_count: QD,
                buf_size: BUFFER,
                direct_io: direct,
            },
        )
    }
}

impl BenchIo for PreadIo {
    const URING: bool = false;
    fn at(path: &Path, direct: bool) -> Result<Self> {
        Self::new(path, QD, BUFFER, direct)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Mode {
    pub uring: bool,
    pub direct: bool,
}

fn transfer(io: &mut impl IoEngine) -> Result<()> {
    let file = io.open_file("probe", 0)?;
    io.buf_mut(0)[..512].fill(73);
    io.write_sync(file, 0, 512, 0)?;
    io.fdatasync_sync(file)?;
    io.read_sync(file, 0, 512, 1)?;
    if io.buf(1)[..512] != [73; 512] {
        return Err(Error::Corrupt("I/O probe readback"));
    }
    io.close_file(file)
}

/// Only unavailable kernel APIs/policy can select pread. Resource failures
/// other than buffer pinning, real disk errors and failed benchmark I/O are fatal.
pub fn probe(parent: &Path) -> std::result::Result<Mode, Box<dyn std::error::Error + Send + Sync>> {
    std::fs::create_dir_all(parent)?;
    let dir = parent.join(format!(".archive-io-probe-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let result = (|| -> Result<Mode> {
        let mut uring = true;
        match UringIo::at(&dir, true) {
            Ok(mut io) => match transfer(&mut io) {
                Ok(()) => {
                    return Ok(Mode {
                        uring,
                        direct: true,
                    });
                }
                Err(e @ Error::Io { errno: 22 | 95, .. }) => {
                    eprintln!("512-byte direct I/O unavailable: {e}");
                    transfer(&mut UringIo::at(&dir, false)?)?;
                    return Ok(Mode {
                        uring,
                        direct: false,
                    });
                }
                Err(e) => return Err(e),
            },
            Err(e @ Error::Unsupported(_)) => eprintln!("io_uring unavailable: {e}"),
            Err(
                e @ Error::Io {
                    errno: 1 | 13 | 22 | 38 | 95,
                    context,
                },
            ) if context.starts_with("io_uring") => eprintln!("io_uring unavailable: {e}"),
            Err(e) => return Err(e),
        }
        uring = false;
        match transfer(&mut PreadIo::at(&dir, true)?) {
            Ok(()) => Ok(Mode {
                uring,
                direct: true,
            }),
            Err(e @ Error::Io { errno: 22 | 95, .. }) => {
                eprintln!("512-byte direct I/O unavailable: {e}");
                transfer(&mut PreadIo::at(&dir, false)?)?;
                Ok(Mode {
                    uring,
                    direct: false,
                })
            }
            Err(e) => Err(e),
        }
    })();
    std::fs::remove_dir_all(dir)?;
    Ok(result?)
}
