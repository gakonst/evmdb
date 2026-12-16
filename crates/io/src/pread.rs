use crate::engine::{Completion, FileId, IoEngine, IoOp, IoOpKind, IoStats};
use crate::pool::AlignedPagePool;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;
use tempodb_primitives::{Error, Result};

/// Portable POSIX `pread`/`pwrite`/`fdatasync` fallback engine implementing `IoEngine`.
#[derive(Debug)]
pub struct PreadIo {
    pool: AlignedPagePool,
    files: Vec<Option<(File, u64)>>,
    stats: IoStats,
}

impl PreadIo {
    pub fn new(buf_count: usize, buf_size: usize) -> Result<Self> {
        Ok(Self {
            pool: AlignedPagePool::new(buf_count, buf_size)?,
            files: (0..16).map(|_| None).collect(),
            stats: IoStats::default(),
        })
    }

    pub fn open_file(&mut self, id: FileId, path: &Path, prealloc_bytes: u64) -> Result<()> {
        let idx = id.0 as usize;
        if idx >= self.files.len() {
            return Err(Error::InvalidConfig("FileId exceeds PreadIo slots"));
        }
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "PreadIo::open_file",
            })?;
        let cur_len = f
            .metadata()
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "PreadIo::metadata",
            })?
            .len();
        let target_len = cur_len.max(prealloc_bytes);
        if cur_len < target_len {
            f.set_len(target_len).map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "PreadIo::set_len",
            })?;
        }
        self.files[idx] = Some((f, target_len));
        Ok(())
    }
}

impl IoEngine for PreadIo {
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
        self.stats.batches += 1;
        for (i, op) in ops.iter().enumerate() {
            let slot = self
                .files
                .get(op.file.0 as usize)
                .and_then(|o| o.as_ref())
                .ok_or(Error::InvalidInput("unopened FileId"))?;
            let file = &slot.0;
            let res = match op.kind {
                IoOpKind::Read => {
                    let len = op.len as usize;
                    assert!(len <= self.pool.slot_size());
                    let dst = &mut self.pool.slot_mut(op.buf_idx)[..len];
                    match file.read_exact_at(dst, op.offset) {
                        Ok(()) => {
                            self.stats.reads += 1;
                            self.stats.read_bytes += len as u64;
                            len as i32
                        }
                        Err(e) => -e.raw_os_error().unwrap_or(5),
                    }
                }
                IoOpKind::Write => {
                    let len = op.len as usize;
                    assert!(len <= self.pool.slot_size());
                    let src = &self.pool.slot(op.buf_idx)[..len];
                    match file.write_all_at(src, op.offset) {
                        Ok(()) => {
                            self.stats.writes += 1;
                            self.stats.write_bytes += len as u64;
                            len as i32
                        }
                        Err(e) => -e.raw_os_error().unwrap_or(5),
                    }
                }
                IoOpKind::Fdatasync => match file.sync_data() {
                    Ok(()) => {
                        self.stats.syncs += 1;
                        0
                    }
                    Err(e) => -e.raw_os_error().unwrap_or(5),
                },
            };
            out[i] = Completion { id: op.id, res };
        }
        Ok(ops.len())
    }

    fn file_size(&self, file: FileId) -> u64 {
        self.files
            .get(file.0 as usize)
            .and_then(|o| o.as_ref())
            .map(|(_, len)| *len)
            .unwrap_or(0)
    }

    fn stats(&self) -> IoStats {
        self.stats
    }
}
