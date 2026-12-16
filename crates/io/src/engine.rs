use tempodb_primitives::{Result, SECTOR_SIZE, SUBPAGE_SIZE};

/// Logical file slot registered with an `IoEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FileId(pub u16);

impl FileId {
    pub const DATA: Self = Self(0);
    pub const WAL: Self = Self(1);
    pub const NDB_WAL: Self = Self(2);
    pub const NDB_CK0: Self = Self(3);
    pub const NDB_CK1: Self = Self(4);
}

/// Caller-assigned identifier returned in `Completion`.
pub type OpId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoOpKind {
    Read,
    Write,
    Fdatasync,
}

/// A single I/O operation referencing a preallocated fixed buffer slot `buf_idx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoOp {
    pub id: OpId,
    pub file: FileId,
    pub kind: IoOpKind,
    pub offset: u64,
    pub len: u32,
    pub buf_idx: u16,
}

impl IoOp {
    #[inline]
    pub const fn read(id: OpId, file: FileId, offset: u64, len: u32, buf_idx: u16) -> Self {
        Self {
            id,
            file,
            kind: IoOpKind::Read,
            offset,
            len,
            buf_idx,
        }
    }

    /// Construct a 512-byte sector-aligned sub-page read into fixed buffer slot `buf_idx`.
    #[inline]
    pub const fn read_subpage(id: OpId, file: FileId, offset: u64, buf_idx: u16) -> Self {
        assert!(
            offset.is_multiple_of(SUBPAGE_SIZE as u64),
            "IoOp::read_subpage requires 512B aligned offset"
        );
        Self {
            id,
            file,
            kind: IoOpKind::Read,
            offset,
            len: SUBPAGE_SIZE as u32,
            buf_idx,
        }
    }

    #[inline]
    pub const fn write(id: OpId, file: FileId, offset: u64, len: u32, buf_idx: u16) -> Self {
        Self {
            id,
            file,
            kind: IoOpKind::Write,
            offset,
            len,
            buf_idx,
        }
    }

    #[inline]
    pub const fn fdatasync(id: OpId, file: FileId) -> Self {
        Self {
            id,
            file,
            kind: IoOpKind::Fdatasync,
            offset: 0,
            len: 0,
            buf_idx: 0,
        }
    }

    /// TigerStyle alignment precondition check for O_DIRECT sector alignment.
    #[inline]
    pub const fn is_sector_aligned(&self) -> bool {
        match self.kind {
            IoOpKind::Fdatasync => true,
            IoOpKind::Read | IoOpKind::Write => {
                (self.offset as usize).is_multiple_of(SECTOR_SIZE)
                    && (self.len as usize).is_multiple_of(SECTOR_SIZE)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Completion {
    pub id: OpId,
    pub res: i32,
}

impl Completion {
    #[inline]
    pub const fn is_ok(&self) -> bool {
        self.res >= 0
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoStats {
    pub reads: u64,
    pub writes: u64,
    pub syncs: u64,
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub batches: u64,
}

/// Fixed-capacity submission batch to eliminate heap allocation on hot paths.
#[derive(Debug)]
pub struct SubmitBatch {
    ops: Box<[IoOp]>,
    len: usize,
}

impl SubmitBatch {
    pub fn with_capacity(cap: usize) -> Self {
        assert!(cap > 0);
        let dummy = IoOp::fdatasync(0, FileId::DATA);
        Self {
            ops: vec![dummy; cap].into_boxed_slice(),
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.ops.len()
    }

    #[inline]
    pub fn push(&mut self, op: IoOp) -> bool {
        if self.len >= self.ops.len() {
            return false;
        }
        self.ops[self.len] = op;
        self.len += 1;
        true
    }

    #[inline]
    pub fn as_slice(&self) -> &[IoOp] {
        &self.ops[..self.len]
    }
}

/// Sans-IO storage engine abstraction shared by Linux `io_uring`, `PreadIo`, and `SimIo`.
///
/// Buffers are owned by the engine (preallocated & registered for `io_uring` fixed-buffer I/O)
/// so callers never allocate per I/O and zero-copy DMA runs straight into aligned fixed buffers.
pub trait IoEngine {
    /// Number of preallocated fixed buffer slots.
    fn buf_count(&self) -> usize;

    /// Byte size of each fixed buffer slot (always a multiple of 4096).
    fn buf_size(&self) -> usize;

    /// Borrow fixed buffer slot `idx` immutably.
    fn buf(&self, idx: u16) -> &[u8];

    /// Borrow fixed buffer slot `idx` mutably.
    fn buf_mut(&mut self, idx: u16) -> &mut [u8];

    /// Submit a batch of I/O operations and wait for all completions to land in `out`.
    /// Returns the number of completions written into `out`.
    fn submit_and_wait(&mut self, ops: &[IoOp], out: &mut [Completion]) -> Result<usize>;

    /// Convenience helper for synchronous single-buffer read into fixed slot `buf_idx`.
    fn read_sync(&mut self, file: FileId, offset: u64, len: u32, buf_idx: u16) -> Result<()> {
        let op = IoOp::read(1, file, offset, len, buf_idx);
        let mut cqe = [Completion { id: 0, res: 0 }; 1];
        let n = self.submit_and_wait(&[op], &mut cqe)?;
        assert_eq!(n, 1);
        if cqe[0].res < 0 {
            return Err(tempodb_primitives::Error::Io {
                errno: -cqe[0].res,
                context: "read_sync",
            });
        }
        if (cqe[0].res as u32) != len {
            return Err(tempodb_primitives::Error::Io {
                errno: 5, // EIO short read
                context: "read_sync short read",
            });
        }
        Ok(())
    }

    /// Convenience helper for synchronous single-buffer write from fixed slot `buf_idx`.
    fn write_sync(&mut self, file: FileId, offset: u64, len: u32, buf_idx: u16) -> Result<()> {
        let op = IoOp::write(1, file, offset, len, buf_idx);
        let mut cqe = [Completion { id: 0, res: 0 }; 1];
        let n = self.submit_and_wait(&[op], &mut cqe)?;
        assert_eq!(n, 1);
        if cqe[0].res < 0 {
            return Err(tempodb_primitives::Error::Io {
                errno: -cqe[0].res,
                context: "write_sync",
            });
        }
        if (cqe[0].res as u32) != len {
            return Err(tempodb_primitives::Error::Io {
                errno: 5,
                context: "write_sync short write",
            });
        }
        Ok(())
    }

    /// Convenience helper for synchronous `fdatasync`.
    fn sync_file(&mut self, file: FileId) -> Result<()> {
        let op = IoOp::fdatasync(1, file);
        let mut cqe = [Completion { id: 0, res: 0 }; 1];
        let n = self.submit_and_wait(&[op], &mut cqe)?;
        assert_eq!(n, 1);
        if cqe[0].res < 0 {
            return Err(tempodb_primitives::Error::Io {
                errno: -cqe[0].res,
                context: "sync_file",
            });
        }
        Ok(())
    }

    /// File byte capacity registered for `file`.
    fn file_size(&self, file: FileId) -> u64;

    /// Cumulative I/O statistics.
    fn stats(&self) -> IoStats;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_subpage_constructs_aligned_512b_op() {
        let op = IoOp::read_subpage(7, FileId::DATA, 1536, 3);
        assert_eq!(op.id, 7);
        assert_eq!(op.file, FileId::DATA);
        assert_eq!(op.kind, IoOpKind::Read);
        assert_eq!(op.offset, 1536);
        assert_eq!(op.len, SUBPAGE_SIZE as u32);
        assert_eq!(op.buf_idx, 3);
        assert!(op.is_sector_aligned());
    }

    #[test]
    #[should_panic(expected = "512B aligned")]
    fn read_subpage_rejects_unaligned_offset() {
        let _ = IoOp::read_subpage(1, FileId::DATA, 513, 0);
    }
}
