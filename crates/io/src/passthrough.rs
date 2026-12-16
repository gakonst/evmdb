//! High-performance I/O passthrough & raw block backend abstraction.
//!
//! Provides `RawBlockIo` wrapping Linux `io_uring` (`O_DIRECT` + registered fixed buffers &
//! files) with automatic detection of `/dev/ng*` NVMe generic devices and raw block devices,
//! cleanly falling back to `IoBackendKind::UringOdirect` on regular ext4 files or when running
//! unprivileged.

use crate::engine::{Completion, FileId, IoEngine, IoOp, IoStats};
#[cfg(not(target_os = "linux"))]
use crate::pread::PreadIo;
#[cfg(target_os = "linux")]
use crate::uring::{UringConfig, UringIo};
use std::path::Path;
use tempodb_primitives::{PAGE_SIZE, Result};

/// Active or requested low-level storage I/O backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoBackendKind {
    UringOdirect,
    RawBlock,
    NvmePassthrough,
    UserspacePoll,
}

/// Configuration for `RawBlockIo` and passthrough backends.
#[derive(Debug, Clone)]
pub struct PassthroughConfig {
    pub kind: IoBackendKind,
    pub sq_entries: u32,
    pub buf_count: usize,
    pub buf_size: usize,
    pub sqpoll: bool,
    pub nvme_nsid: u32,
}

impl Default for PassthroughConfig {
    fn default() -> Self {
        Self {
            kind: IoBackendKind::UringOdirect,
            sq_entries: 256,
            buf_count: 256,
            buf_size: PAGE_SIZE,
            sqpoll: false,
            nvme_nsid: 1,
        }
    }
}

/// Probe the best available backend for `path`.
///
/// - Returns `IoBackendKind::NvmePassthrough` for accessible `/dev/ng*` NVMe generic char devices.
/// - Returns `IoBackendKind::RawBlock` for accessible raw block devices (e.g., `/dev/nvme0n1`).
/// - Falls back to `IoBackendKind::UringOdirect` for regular files, non-existent paths, or
///   unprivileged access.
pub fn probe_best_backend(path: &Path) -> IoBackendKind {
    #[cfg(target_os = "linux")]
    {
        use std::fs::OpenOptions;
        use std::os::unix::fs::FileTypeExt;

        let Ok(meta) = std::fs::metadata(path) else {
            return IoBackendKind::UringOdirect;
        };
        let ft = meta.file_type();

        if ft.is_char_device() {
            let is_ng = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.starts_with("ng"));
            if is_ng && OpenOptions::new().read(true).write(true).open(path).is_ok() {
                return IoBackendKind::NvmePassthrough;
            }
            return IoBackendKind::UringOdirect;
        }

        if ft.is_block_device() {
            if OpenOptions::new().read(true).write(true).open(path).is_ok() {
                return IoBackendKind::RawBlock;
            }
            return IoBackendKind::UringOdirect;
        }

        IoBackendKind::UringOdirect
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        IoBackendKind::UringOdirect
    }
}

/// Raw block / NVMe passthrough capable I/O engine with automatic fallback to `UringOdirect`.
#[derive(Debug)]
pub struct RawBlockIo {
    #[cfg(target_os = "linux")]
    inner: UringIo,
    #[cfg(not(target_os = "linux"))]
    inner: PreadIo,
    config: PassthroughConfig,
    active: IoBackendKind,
}

impl RawBlockIo {
    /// Construct a new `RawBlockIo` engine with preallocated fixed buffers.
    pub fn new(config: PassthroughConfig) -> Result<Self> {
        #[cfg(target_os = "linux")]
        let inner = UringIo::new(UringConfig {
            sq_entries: config.sq_entries,
            buf_count: config.buf_count,
            buf_size: config.buf_size,
            o_direct: true,
            register_buffers: true,
            register_files: true,
        })?;

        #[cfg(not(target_os = "linux"))]
        let inner = PreadIo::new(config.buf_count, config.buf_size)?;

        Ok(Self {
            inner,
            config,
            active: IoBackendKind::UringOdirect,
        })
    }

    /// Open a regular file or raw block device and register it in slot `id`.
    ///
    /// Automatically probes `path`: when privileged access to a raw block device or `/dev/ng*`
    /// is available and requested, activates that backend; otherwise cleanly falls back to
    /// `IoBackendKind::UringOdirect` on regular filesystem files.
    pub fn open_file(
        &mut self,
        id: FileId,
        path: &Path,
        prealloc_bytes: u64,
        prezero: bool,
        o_dsync: bool,
    ) -> Result<()> {
        let probed = probe_best_backend(path);
        let resolved = match (self.config.kind, probed) {
            (IoBackendKind::NvmePassthrough, IoBackendKind::NvmePassthrough) => {
                IoBackendKind::NvmePassthrough
            }
            (IoBackendKind::RawBlock | IoBackendKind::NvmePassthrough, IoBackendKind::RawBlock) => {
                IoBackendKind::RawBlock
            }
            // Regular files, unprivileged devices, or UserspacePoll without exclusive VFIO ownership
            // cleanly fall back to io_uring O_DIRECT.
            _ => IoBackendKind::UringOdirect,
        };

        // Raw block / char devices do not need fallocate/prezero.
        let effective_prealloc = match resolved {
            IoBackendKind::RawBlock | IoBackendKind::NvmePassthrough => 0,
            IoBackendKind::UringOdirect | IoBackendKind::UserspacePoll => prealloc_bytes,
        };
        let effective_prezero = match resolved {
            IoBackendKind::RawBlock | IoBackendKind::NvmePassthrough => false,
            IoBackendKind::UringOdirect | IoBackendKind::UserspacePoll => prezero,
        };

        #[cfg(target_os = "linux")]
        {
            self.inner
                .open_file(id, path, effective_prealloc, effective_prezero, o_dsync)?;
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (effective_prezero, o_dsync);
            self.inner.open_file(id, path, effective_prealloc)?;
        }

        self.active = resolved;
        Ok(())
    }

    /// Return the currently active I/O backend after device probing / fallback.
    #[inline]
    pub fn active_backend(&self) -> IoBackendKind {
        self.active
    }

    /// Return the requested configuration.
    #[inline]
    pub fn config(&self) -> &PassthroughConfig {
        &self.config
    }

    /// Whether fixed buffers are registered with `io_uring`.
    #[inline]
    pub fn buffers_registered(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.inner.buffers_registered()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Whether fixed file descriptors are registered with `io_uring`.
    #[inline]
    pub fn files_registered(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.inner.files_registered()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

impl IoEngine for RawBlockIo {
    #[inline]
    fn buf_count(&self) -> usize {
        self.inner.buf_count()
    }

    #[inline]
    fn buf_size(&self) -> usize {
        self.inner.buf_size()
    }

    #[inline]
    fn buf(&self, idx: u16) -> &[u8] {
        self.inner.buf(idx)
    }

    #[inline]
    fn buf_mut(&mut self, idx: u16) -> &mut [u8] {
        self.inner.buf_mut(idx)
    }

    #[inline]
    fn submit_and_wait(&mut self, ops: &[IoOp], out: &mut [Completion]) -> Result<usize> {
        self.inner.submit_and_wait(ops, out)
    }

    #[inline]
    fn file_size(&self, file: FileId) -> u64 {
        self.inner.file_size(file)
    }

    #[inline]
    fn stats(&self) -> IoStats {
        self.inner.stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_primitives::SUBPAGE_SIZE;

    #[test]
    fn probe_regular_file_falls_back_to_uring_odirect() {
        let path =
            std::env::temp_dir().join(format!("tempodb_probe_regular_{}.dat", std::process::id()));
        assert_eq!(probe_best_backend(&path), IoBackendKind::UringOdirect);
        std::fs::write(&path, [0u8; 4096]).expect("write temp file");
        assert_eq!(probe_best_backend(&path), IoBackendKind::UringOdirect);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn raw_block_io_falls_back_on_regular_file_and_supports_subpage_reads() {
        let path = std::env::temp_dir().join(format!(
            "tempodb_raw_block_fallback_{}.dat",
            std::process::id()
        ));
        let cfg = PassthroughConfig {
            kind: IoBackendKind::NvmePassthrough,
            sq_entries: 64,
            buf_count: 16,
            buf_size: PAGE_SIZE,
            sqpoll: false,
            nvme_nsid: 1,
        };
        let mut io = RawBlockIo::new(cfg).expect("RawBlockIo::new failed");
        io.open_file(FileId::DATA, &path, 32 * 1024, true, false)
            .expect("open_file failed");

        // Regular filesystem file cleanly falls back to UringOdirect.
        assert_eq!(io.active_backend(), IoBackendKind::UringOdirect);
        #[cfg(target_os = "linux")]
        {
            assert!(io.buffers_registered());
            assert!(io.files_registered());
        }

        // Write a full 4096B page where each 512B sector has a distinct pattern.
        {
            let page = io.buf_mut(0);
            for sector in 0..8usize {
                let start = sector * SUBPAGE_SIZE;
                page[start..start + SUBPAGE_SIZE].fill(0x30 + sector as u8);
            }
        }
        io.write_sync(FileId::DATA, 4096, PAGE_SIZE as u32, 0)
            .expect("write_sync page failed");
        io.sync_file(FileId::DATA).expect("sync_file failed");

        // Read back two 512B subpages and one 4096B page in a single batch.
        let ops = [
            IoOp::read_subpage(1, FileId::DATA, 4096 + 512, 1),
            IoOp::read_subpage(2, FileId::DATA, 4096 + 5 * 512, 2),
            IoOp::read(3, FileId::DATA, 4096, PAGE_SIZE as u32, 3),
        ];
        let mut cqes = [Completion { id: 0, res: 0 }; 3];
        let n = io
            .submit_and_wait(&ops, &mut cqes)
            .expect("mixed batch read failed");
        assert_eq!(n, 3);
        for c in &cqes {
            match c.id {
                1 | 2 => assert_eq!(c.res, SUBPAGE_SIZE as i32),
                3 => assert_eq!(c.res, PAGE_SIZE as i32),
                _ => unreachable!("unexpected op id"),
            }
        }
        assert!(io.buf(1)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x31));
        assert!(io.buf(2)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x35));
        assert!(io.buf(3)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x30));
        assert!(
            io.buf(3)[7 * SUBPAGE_SIZE..8 * SUBPAGE_SIZE]
                .iter()
                .all(|&b| b == 0x37)
        );

        let _ = std::fs::remove_file(&path);
    }
}
