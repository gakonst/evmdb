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

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_primitives::{PAGE_SIZE, SUBPAGE_SIZE};

    #[test]
    fn pread_io_subpage_512b_and_page_reads() {
        let path = std::env::temp_dir().join(format!(
            "tempodb_pread_subpage_test_{}.dat",
            std::process::id()
        ));
        let mut io = PreadIo::new(16, PAGE_SIZE).expect("PreadIo::new");
        io.open_file(FileId::DATA, &path, 16 * PAGE_SIZE as u64)
            .expect("open_file");

        {
            let page = io.buf_mut(0);
            for sector in 0..8usize {
                let start = sector * SUBPAGE_SIZE;
                page[start..start + SUBPAGE_SIZE].fill(0x50 + sector as u8);
            }
        }
        io.write_sync(FileId::DATA, 4096, PAGE_SIZE as u32, 0)
            .expect("write_sync");
        io.sync_file(FileId::DATA).expect("sync_file");

        let ops = [
            IoOp::read_subpage(1, FileId::DATA, 4096 + 512, 1),
            IoOp::read_subpage(2, FileId::DATA, 4096 + 6 * 512, 2),
            IoOp::read(3, FileId::DATA, 4096, PAGE_SIZE as u32, 3),
        ];
        let mut cqes = [Completion { id: 0, res: 0 }; 3];
        let n = io
            .submit_and_wait(&ops, &mut cqes)
            .expect("submit_and_wait");
        assert_eq!(n, 3);
        assert_eq!(cqes[0].res, SUBPAGE_SIZE as i32);
        assert_eq!(cqes[1].res, SUBPAGE_SIZE as i32);
        assert_eq!(cqes[2].res, PAGE_SIZE as i32);

        assert!(io.buf(1)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x51));
        assert!(io.buf(2)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x56));
        assert!(
            io.buf(3)[4 * SUBPAGE_SIZE..5 * SUBPAGE_SIZE]
                .iter()
                .all(|&b| b == 0x54)
        );

        let _ = std::fs::remove_file(&path);
    }
}
