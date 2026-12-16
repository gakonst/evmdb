//! Direct Linux `io_uring` engine using raw x86_64 syscalls (zero external crates).
//!
//! Uses `O_DIRECT`, `IORING_SETUP_SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN | SUBMIT_ALL`,
//! registered fixed buffers (`IORING_REGISTER_BUFFERS`), and registered fixed files
//! (`IORING_REGISTER_FILES`) so hot-path I/O runs with zero allocations and minimal kernel CPU.

use crate::engine::{Completion, FileId, IoEngine, IoOp, IoOpKind, IoStats};
use crate::pool::AlignedPagePool;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering};
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use tempodb_primitives::{Error, PAGE_SIZE, Result};

// Linux x86_64 syscall numbers.
const SYS_CLOSE: usize = 3;
const SYS_MMAP: usize = 9;
const SYS_MUNMAP: usize = 11;
const SYS_PWRITE64: usize = 18;
const SYS_FDATASYNC: usize = 75;
const SYS_FTRUNCATE: usize = 77;
const SYS_OPENAT: usize = 257;
const SYS_FALLOCATE: usize = 285;
const SYS_IO_URING_SETUP: usize = 425;
const SYS_IO_URING_ENTER: usize = 426;
const SYS_IO_URING_REGISTER: usize = 427;

const AT_FDCWD: isize = -100;
const O_RDWR: usize = 0o2;
const O_CREAT: usize = 0o100;
const O_DSYNC: usize = 0o10000;
const O_DIRECT: usize = 0o40000;

const PROT_READ: usize = 1;
const PROT_WRITE: usize = 2;
const MAP_SHARED: usize = 0x01;
const MAP_POPULATE: usize = 0x08000;

const IORING_SETUP_CLAMP: u32 = 1 << 4;
const IORING_SETUP_SUBMIT_ALL: u32 = 1 << 7;
const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;

const IORING_ENTER_GETEVENTS: u32 = 1 << 0;

const IORING_REGISTER_BUFFERS: u32 = 0;
const IORING_UNREGISTER_BUFFERS: u32 = 1;
const IORING_REGISTER_FILES: u32 = 2;
const IORING_UNREGISTER_FILES: u32 = 3;

const IORING_OFF_SQ_RING: u64 = 0;
const IORING_OFF_CQ_RING: u64 = 0x0800_0000;
const IORING_OFF_SQES: u64 = 0x1000_0000;

const IORING_OP_FSYNC: u8 = 3;
const IORING_OP_READ_FIXED: u8 = 4;
const IORING_OP_WRITE_FIXED: u8 = 5;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;

const IOSQE_FIXED_FILE: u8 = 1 << 0;
const IORING_FSYNC_DATASYNC: u32 = 1 << 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off_or_addr2: u64,
    addr: u64,
    len: u32,
    op_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    pad2: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}

#[inline(always)]
unsafe fn syscall6(
    num: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
    a6: usize,
) -> isize {
    #[cfg(target_arch = "x86_64")]
    {
        let ret: isize;
        // SAFETY: Caller upholds Linux x86_64 syscall ABI invariants.
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") num => ret,
                in("rdi") a1,
                in("rsi") a2,
                in("rdx") a3,
                in("r10") a4,
                in("r8") a5,
                in("r9") a6,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack)
            );
        }
        ret
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (num, a1, a2, a3, a4, a5, a6);
        -38 // ENOSYS
    }
}

#[derive(Debug, Clone, Copy)]
pub struct UringConfig {
    pub sq_entries: u32,
    pub buf_count: usize,
    pub buf_size: usize,
    pub o_direct: bool,
    pub register_buffers: bool,
    pub register_files: bool,
}

impl Default for UringConfig {
    fn default() -> Self {
        Self {
            sq_entries: 256,
            buf_count: 256,
            buf_size: PAGE_SIZE,
            o_direct: true,
            register_buffers: true,
            register_files: true,
        }
    }
}

pub struct UringIo {
    ring_fd: i32,
    sq_ring_ptr: *mut u8,
    sq_ring_len: usize,
    cq_ring_ptr: *mut u8,
    cq_ring_len: usize,
    sqes_ptr: *mut IoUringSqe,
    sqes_len: usize,
    sq_head: *const AtomicU32,
    sq_tail: *const AtomicU32,
    sq_mask: u32,
    sq_array: *mut u32,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const IoUringCqe,
    pool: AlignedPagePool,
    buffers_registered: bool,
    files_registered: bool,
    fds: [i32; 16],
    sizes: [u64; 16],
    o_direct: bool,
    stats: IoStats,
}

impl core::fmt::Debug for UringIo {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UringIo")
            .field("ring_fd", &self.ring_fd)
            .field("buf_count", &self.pool.slot_count())
            .field("buf_size", &self.pool.slot_size())
            .field("buffers_registered", &self.buffers_registered)
            .field("files_registered", &self.files_registered)
            .field("stats", &self.stats)
            .finish()
    }
}

// SAFETY: UringIo is single-issuer (non-Sync), can be moved across threads before submitting.
unsafe impl Send for UringIo {}

impl UringIo {
    pub fn new(cfg: UringConfig) -> Result<Self> {
        assert_eq!(core::mem::size_of::<IoUringSqe>(), 64);
        assert_eq!(core::mem::size_of::<IoUringCqe>(), 16);
        assert_eq!(core::mem::size_of::<IoUringParams>(), 120);

        let pool = AlignedPagePool::new(cfg.buf_count, cfg.buf_size)?;

        // Try modern lowest-overhead flags first; gracefully fall back on older kernels.
        let mut params = IoUringParams {
            flags: IORING_SETUP_CLAMP
                | IORING_SETUP_SUBMIT_ALL
                | IORING_SETUP_COOP_TASKRUN
                | IORING_SETUP_SINGLE_ISSUER
                | IORING_SETUP_DEFER_TASKRUN,
            ..Default::default()
        };
        // SAFETY: params is a valid mutable IoUringParams struct.
        let mut fd = unsafe {
            syscall6(
                SYS_IO_URING_SETUP,
                cfg.sq_entries as usize,
                (&mut params as *mut IoUringParams) as usize,
                0,
                0,
                0,
                0,
            )
        };
        if fd < 0 {
            params = IoUringParams {
                flags: IORING_SETUP_CLAMP,
                ..Default::default()
            };
            // SAFETY: Fallback io_uring_setup without newer kernel flags.
            fd = unsafe {
                syscall6(
                    SYS_IO_URING_SETUP,
                    cfg.sq_entries as usize,
                    (&mut params as *mut IoUringParams) as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
        }
        if fd < 0 {
            return Err(Error::Io {
                errno: (-fd) as i32,
                context: "io_uring_setup",
            });
        }
        let ring_fd = fd as i32;

        let sq_ring_len = (params.sq_off.array as usize) + (params.sq_entries as usize) * 4;
        let cq_ring_len = (params.cq_off.cqes as usize)
            + (params.cq_entries as usize) * core::mem::size_of::<IoUringCqe>();
        let sqes_len = (params.sq_entries as usize) * core::mem::size_of::<IoUringSqe>();

        let sq_ring_ptr = mmap_ring(ring_fd, sq_ring_len, IORING_OFF_SQ_RING)?;
        let cq_ring_ptr = mmap_ring(ring_fd, cq_ring_len, IORING_OFF_CQ_RING)?;
        let sqes_ptr = mmap_ring(ring_fd, sqes_len, IORING_OFF_SQES)?.cast::<IoUringSqe>();

        // SAFETY: Offsets returned by the kernel are within the mapped ring regions.
        let (sq_head, sq_tail, sq_mask, sq_array, cq_head, cq_tail, cq_mask, cqes) = unsafe {
            (
                sq_ring_ptr
                    .add(params.sq_off.head as usize)
                    .cast::<AtomicU32>(),
                sq_ring_ptr
                    .add(params.sq_off.tail as usize)
                    .cast::<AtomicU32>(),
                *sq_ring_ptr
                    .add(params.sq_off.ring_mask as usize)
                    .cast::<u32>(),
                sq_ring_ptr.add(params.sq_off.array as usize).cast::<u32>(),
                cq_ring_ptr
                    .add(params.cq_off.head as usize)
                    .cast::<AtomicU32>(),
                cq_ring_ptr
                    .add(params.cq_off.tail as usize)
                    .cast::<AtomicU32>(),
                *cq_ring_ptr
                    .add(params.cq_off.ring_mask as usize)
                    .cast::<u32>(),
                cq_ring_ptr
                    .add(params.cq_off.cqes as usize)
                    .cast::<IoUringCqe>(),
            )
        };

        let mut io = Self {
            ring_fd,
            sq_ring_ptr,
            sq_ring_len,
            cq_ring_ptr,
            cq_ring_len,
            sqes_ptr,
            sqes_len,
            sq_head,
            sq_tail,
            sq_mask,
            sq_array,
            cq_head,
            cq_tail,
            cq_mask,
            cqes,
            pool,
            buffers_registered: false,
            files_registered: false,
            fds: [-1i32; 16],
            sizes: [0u64; 16],
            o_direct: cfg.o_direct,
            stats: IoStats::default(),
        };

        if cfg.register_buffers {
            io.try_register_buffers();
        }
        Ok(io)
    }

    fn try_register_buffers(&mut self) {
        // Linux caps IORING_REGISTER_BUFFERS at UIO_MAXIOV (1024) per call; register if within limit.
        let n = self.pool.slot_count();
        if n > 1024 {
            return;
        }
        let mut iovs = Vec::with_capacity(n);
        for i in 0..n {
            iovs.push(IoVec {
                iov_base: self.pool.slot_mut_ptr(i as u16).cast::<c_void>(),
                iov_len: self.pool.slot_size(),
            });
        }
        // SAFETY: All iov pointers point to our pinned AlignedPagePool for the lifetime of UringIo.
        let r = unsafe {
            syscall6(
                SYS_IO_URING_REGISTER,
                self.ring_fd as usize,
                IORING_REGISTER_BUFFERS as usize,
                iovs.as_ptr() as usize,
                iovs.len(),
                0,
                0,
            )
        };
        if r == 0 {
            self.buffers_registered = true;
        }
    }

    /// Open a file (with `O_DIRECT` when configured), preallocate & optionally pre-zero extents
    /// so WAL commits never pay filesystem extent-conversion journal stalls, and register fixed files.
    pub fn open_file(
        &mut self,
        id: FileId,
        path: &Path,
        prealloc_bytes: u64,
        prezero: bool,
        o_dsync: bool,
    ) -> Result<()> {
        let idx = id.0 as usize;
        if idx >= self.fds.len() {
            return Err(Error::InvalidConfig("FileId exceeds UringIo slots"));
        }
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| Error::InvalidInput("path contains interior NUL"))?;
        let mut flags = O_RDWR | O_CREAT;
        if self.o_direct {
            flags |= O_DIRECT;
        }
        if o_dsync {
            flags |= O_DSYNC;
        }
        // SAFETY: Valid NUL-terminated path passed to Linux openat.
        let mut fd = unsafe {
            syscall6(
                SYS_OPENAT,
                AT_FDCWD as usize,
                cpath.as_ptr() as usize,
                flags,
                0o644,
                0,
                0,
            )
        };
        // If filesystem does not support O_DIRECT (e.g., tmpfs), retry without O_DIRECT.
        if fd < 0 && self.o_direct && (-fd) == 22 {
            flags &= !O_DIRECT;
            // SAFETY: Valid retry without O_DIRECT.
            fd = unsafe {
                syscall6(
                    SYS_OPENAT,
                    AT_FDCWD as usize,
                    cpath.as_ptr() as usize,
                    flags,
                    0o644,
                    0,
                    0,
                )
            };
        }
        if fd < 0 {
            return Err(Error::Io {
                errno: (-fd) as i32,
                context: "UringIo::openat",
            });
        }
        let fd = fd as i32;

        if prealloc_bytes > 0 {
            // SAFETY: fallocate(fd, 0, 0, prealloc_bytes) reserves contiguous blocks.
            let fr = unsafe {
                syscall6(
                    SYS_FALLOCATE,
                    fd as usize,
                    0,
                    0,
                    prealloc_bytes as usize,
                    0,
                    0,
                )
            };
            if fr < 0 {
                // SAFETY: Fallback ftruncate when fallocate unsupported.
                let tr = unsafe {
                    syscall6(
                        SYS_FTRUNCATE,
                        fd as usize,
                        prealloc_bytes as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                };
                if tr < 0 {
                    // SAFETY: Close fd on failure.
                    unsafe { syscall6(SYS_CLOSE, fd as usize, 0, 0, 0, 0, 0) };
                    return Err(Error::Io {
                        errno: (-tr) as i32,
                        context: "UringIo::ftruncate",
                    });
                }
            }
            if prezero {
                // Pre-write aligned zero chunks to convert unwritten ext4 extents once at startup!
                let chunk_len = (1 << 20).min(prealloc_bytes as usize).max(PAGE_SIZE);
                let aligned_chunk = (chunk_len / PAGE_SIZE) * PAGE_SIZE;
                let zero_buf =
                    tempodb_primitives::AlignedBuf::new_zeroed(aligned_chunk, PAGE_SIZE)?;
                let mut off = 0u64;
                while off < prealloc_bytes {
                    let rem = (prealloc_bytes - off) as usize;
                    let wlen = rem.min(aligned_chunk);
                    // SAFETY: zero_buf is page-aligned and valid for wlen bytes.
                    let wr = unsafe {
                        syscall6(
                            SYS_PWRITE64,
                            fd as usize,
                            zero_buf.as_ptr() as usize,
                            wlen,
                            off as usize,
                            0,
                            0,
                        )
                    };
                    if wr < 0 {
                        // SAFETY: Close fd on failure.
                        unsafe { syscall6(SYS_CLOSE, fd as usize, 0, 0, 0, 0, 0) };
                        return Err(Error::Io {
                            errno: (-wr) as i32,
                            context: "UringIo::prezero pwrite64",
                        });
                    }
                    off += wr as u64;
                }
                // SAFETY: Ensure pre-zeroed extents are flushed once at startup.
                unsafe { syscall6(SYS_FDATASYNC, fd as usize, 0, 0, 0, 0, 0) };
            }
        }

        if self.fds[idx] >= 0 {
            // SAFETY: Closing previously registered fd.
            unsafe { syscall6(SYS_CLOSE, self.fds[idx] as usize, 0, 0, 0, 0, 0) };
        }
        self.fds[idx] = fd;
        self.sizes[idx] = prealloc_bytes;
        self.refresh_registered_files();
        Ok(())
    }

    fn refresh_registered_files(&mut self) {
        if self.files_registered {
            // SAFETY: Unregister existing fixed file table before re-registering.
            unsafe {
                syscall6(
                    SYS_IO_URING_REGISTER,
                    self.ring_fd as usize,
                    IORING_UNREGISTER_FILES as usize,
                    0,
                    0,
                    0,
                    0,
                );
            }
            self.files_registered = false;
        }
        // SAFETY: self.fds has 16 valid descriptors (or -1 for sparse entries).
        let r = unsafe {
            syscall6(
                SYS_IO_URING_REGISTER,
                self.ring_fd as usize,
                IORING_REGISTER_FILES as usize,
                self.fds.as_ptr() as usize,
                self.fds.len(),
                0,
                0,
            )
        };
        if r == 0 {
            self.files_registered = true;
        }
    }

    #[inline]
    pub fn buffers_registered(&self) -> bool {
        self.buffers_registered
    }

    #[inline]
    pub fn files_registered(&self) -> bool {
        self.files_registered
    }
}

impl IoEngine for UringIo {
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
        if ops.is_empty() {
            return Ok(0);
        }
        assert!(out.len() >= ops.len());
        self.stats.batches += 1;

        let max_sq = (self.sq_mask + 1) as usize;
        let mut submitted_total = 0usize;
        let mut completed_total = 0usize;

        while submitted_total < ops.len() {
            let chunk = (ops.len() - submitted_total).min(max_sq);
            // SAFETY: Single issuer owns SQ tail; atomic loads synchronize with kernel head.
            let mut tail = unsafe { (*self.sq_tail).load(Ordering::Relaxed) };
            for i in 0..chunk {
                let op = ops[submitted_total + i];
                assert!(
                    op.is_sector_aligned(),
                    "UringIo O_DIRECT requires 512B alignment"
                );
                let fidx = op.file.0 as usize;
                assert!(
                    fidx < self.fds.len() && self.fds[fidx] >= 0,
                    "unopened FileId"
                );

                let slot = (tail & self.sq_mask) as usize;
                let mut sqe = IoUringSqe {
                    user_data: op.id,
                    ..Default::default()
                };
                if self.files_registered {
                    sqe.flags |= IOSQE_FIXED_FILE;
                    sqe.fd = fidx as i32;
                } else {
                    sqe.fd = self.fds[fidx];
                }

                match op.kind {
                    IoOpKind::Read => {
                        assert!(
                            (op.len as usize) <= self.pool.slot_size(),
                            "UringIo read len exceeds fixed buffer slot size"
                        );
                        sqe.opcode = if self.buffers_registered {
                            IORING_OP_READ_FIXED
                        } else {
                            IORING_OP_READ
                        };
                        sqe.off_or_addr2 = op.offset;
                        sqe.addr = self.pool.slot_mut_ptr(op.buf_idx) as u64;
                        sqe.len = op.len;
                        sqe.buf_index = op.buf_idx;
                        self.stats.reads += 1;
                        self.stats.read_bytes += op.len as u64;
                    }
                    IoOpKind::Write => {
                        assert!(
                            (op.len as usize) <= self.pool.slot_size(),
                            "UringIo write len exceeds fixed buffer slot size"
                        );
                        sqe.opcode = if self.buffers_registered {
                            IORING_OP_WRITE_FIXED
                        } else {
                            IORING_OP_WRITE
                        };
                        sqe.off_or_addr2 = op.offset;
                        sqe.addr = self.pool.slot_ptr(op.buf_idx) as u64;
                        sqe.len = op.len;
                        sqe.buf_index = op.buf_idx;
                        self.stats.writes += 1;
                        self.stats.write_bytes += op.len as u64;
                    }
                    IoOpKind::Fdatasync => {
                        sqe.opcode = IORING_OP_FSYNC;
                        sqe.op_flags = IORING_FSYNC_DATASYNC;
                        self.stats.syncs += 1;
                    }
                }

                // SAFETY: slot is strictly within mapped sqes array and sq_array.
                unsafe {
                    ptr::write(self.sqes_ptr.add(slot), sqe);
                    ptr::write(self.sq_array.add(slot), slot as u32);
                }
                tail = tail.wrapping_add(1);
            }

            // Publish SQ tail with Release ordering before io_uring_enter.
            // SAFETY: sq_tail points into valid mapped SQ ring.
            unsafe {
                (*self.sq_tail).store(tail, Ordering::Release);
            }

            let mut to_submit = chunk;
            let mut waited = 0usize;
            while waited < chunk {
                let min_complete = chunk - waited;
                // SAFETY: Valid io_uring_enter syscall waiting for min_complete CQEs.
                let r = unsafe {
                    syscall6(
                        SYS_IO_URING_ENTER,
                        self.ring_fd as usize,
                        to_submit,
                        min_complete,
                        IORING_ENTER_GETEVENTS as usize,
                        0,
                        0,
                    )
                };
                if r < 0 {
                    let errno = (-r) as i32;
                    if errno == 4 {
                        // EINTR: retry wait.
                        to_submit = 0;
                        continue;
                    }
                    return Err(Error::Io {
                        errno,
                        context: "io_uring_enter",
                    });
                }
                to_submit = to_submit.saturating_sub(r as usize);

                // Reap available CQEs.
                // SAFETY: Acquire load synchronizes with kernel CQE writes.
                let mut head = unsafe { (*self.cq_head).load(Ordering::Relaxed) };
                // SAFETY: Acquire load on kernel-updated CQ tail.
                let cq_tail = unsafe { (*self.cq_tail).load(Ordering::Acquire) };
                while head != cq_tail && waited < chunk {
                    let cqe_idx = (head & self.cq_mask) as usize;
                    // SAFETY: cqe_idx is within mapped CQE array.
                    let cqe = unsafe { ptr::read(self.cqes.add(cqe_idx)) };
                    out[completed_total] = Completion {
                        id: cqe.user_data,
                        res: cqe.res,
                    };
                    completed_total += 1;
                    waited += 1;
                    head = head.wrapping_add(1);
                }
                // SAFETY: Release store returns reaped CQE slots to kernel.
                unsafe {
                    (*self.cq_head).store(head, Ordering::Release);
                }
            }
            submitted_total += chunk;
        }

        // Prevent unused warning on sq_head (available for diagnostics).
        let _ = self.sq_head;
        Ok(completed_total)
    }

    fn file_size(&self, file: FileId) -> u64 {
        self.sizes.get(file.0 as usize).copied().unwrap_or(0)
    }

    fn stats(&self) -> IoStats {
        self.stats
    }
}

impl Drop for UringIo {
    fn drop(&mut self) {
        if self.buffers_registered {
            // SAFETY: Best-effort cleanup of registered buffers.
            unsafe {
                syscall6(
                    SYS_IO_URING_REGISTER,
                    self.ring_fd as usize,
                    IORING_UNREGISTER_BUFFERS as usize,
                    0,
                    0,
                    0,
                    0,
                );
            }
        }
        if self.files_registered {
            // SAFETY: Best-effort cleanup of registered files.
            unsafe {
                syscall6(
                    SYS_IO_URING_REGISTER,
                    self.ring_fd as usize,
                    IORING_UNREGISTER_FILES as usize,
                    0,
                    0,
                    0,
                    0,
                );
            }
        }
        for &fd in &self.fds {
            if fd >= 0 {
                // SAFETY: Close opened file descriptors.
                unsafe { syscall6(SYS_CLOSE, fd as usize, 0, 0, 0, 0, 0) };
            }
        }
        // SAFETY: Unmap rings and close ring_fd.
        unsafe {
            syscall6(
                SYS_MUNMAP,
                self.sqes_ptr as usize,
                self.sqes_len,
                0,
                0,
                0,
                0,
            );
            syscall6(
                SYS_MUNMAP,
                self.cq_ring_ptr as usize,
                self.cq_ring_len,
                0,
                0,
                0,
                0,
            );
            syscall6(
                SYS_MUNMAP,
                self.sq_ring_ptr as usize,
                self.sq_ring_len,
                0,
                0,
                0,
                0,
            );
            syscall6(SYS_CLOSE, self.ring_fd as usize, 0, 0, 0, 0, 0);
        }
    }
}

fn mmap_ring(fd: i32, len: usize, offset: u64) -> Result<*mut u8> {
    // SAFETY: Standard io_uring ring mmap.
    let ptr = unsafe {
        syscall6(
            SYS_MMAP,
            0,
            len,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE,
            fd as usize,
            offset as usize,
        )
    };
    if ptr < 0 && ptr > -4096 {
        return Err(Error::Io {
            errno: (-ptr) as i32,
            context: "io_uring mmap",
        });
    }
    Ok(ptr as *mut u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uring_odirect_roundtrip_fixed_buffers() {
        let path =
            std::env::temp_dir().join(format!("tempodb_uring_test_{}.dat", std::process::id()));
        let mut io = UringIo::new(UringConfig {
            sq_entries: 64,
            buf_count: 16,
            buf_size: PAGE_SIZE,
            o_direct: true,
            register_buffers: true,
            register_files: true,
        })
        .expect("UringIo::new failed");

        io.open_file(FileId::DATA, &path, 64 * 1024, true, false)
            .expect("open_file failed");
        assert!(io.buffers_registered());
        assert!(io.files_registered());

        for i in 0..4u16 {
            io.buf_mut(i).fill((i as u8) + 0xA1);
        }
        let wops = [
            IoOp::write(1, FileId::DATA, 0, PAGE_SIZE as u32, 0),
            IoOp::write(2, FileId::DATA, 4096, PAGE_SIZE as u32, 1),
            IoOp::write(3, FileId::DATA, 8192, PAGE_SIZE as u32, 2),
            IoOp::write(4, FileId::DATA, 12288, PAGE_SIZE as u32, 3),
        ];
        let mut cqes = [Completion { id: 0, res: 0 }; 4];
        let n = io
            .submit_and_wait(&wops, &mut cqes)
            .expect("write batch failed");
        assert_eq!(n, 4);
        for c in &cqes {
            assert_eq!(c.res, PAGE_SIZE as i32);
        }
        io.sync_file(FileId::DATA).expect("sync_file failed");

        let rops = [
            IoOp::read(10, FileId::DATA, 0, PAGE_SIZE as u32, 4),
            IoOp::read(11, FileId::DATA, 4096, PAGE_SIZE as u32, 5),
            IoOp::read(12, FileId::DATA, 8192, PAGE_SIZE as u32, 6),
            IoOp::read(13, FileId::DATA, 12288, PAGE_SIZE as u32, 7),
        ];
        let n = io
            .submit_and_wait(&rops, &mut cqes)
            .expect("read batch failed");
        assert_eq!(n, 4);
        for i in 0..4u16 {
            assert!(io.buf(4 + i).iter().all(|&b| b == (i as u8) + 0xA1));
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn uring_odirect_subpage_512b_and_page_reads() {
        use tempodb_primitives::SUBPAGE_SIZE;

        let path = std::env::temp_dir().join(format!(
            "tempodb_uring_subpage_test_{}.dat",
            std::process::id()
        ));
        let mut io = UringIo::new(UringConfig {
            sq_entries: 64,
            buf_count: 16,
            buf_size: PAGE_SIZE,
            o_direct: true,
            register_buffers: true,
            register_files: true,
        })
        .expect("UringIo::new failed");

        io.open_file(FileId::DATA, &path, 64 * 1024, true, false)
            .expect("open_file failed");

        {
            let page = io.buf_mut(0);
            for sector in 0..8usize {
                let start = sector * SUBPAGE_SIZE;
                page[start..start + SUBPAGE_SIZE].fill(0x70 + sector as u8);
            }
        }
        io.write_sync(FileId::DATA, 4096, PAGE_SIZE as u32, 0)
            .expect("write_sync page failed");
        io.sync_file(FileId::DATA).expect("sync_file failed");

        let ops = [
            IoOp::read_subpage(100, FileId::DATA, 4096, 1),
            IoOp::read_subpage(101, FileId::DATA, 4096 + 2 * 512, 2),
            IoOp::read_subpage(102, FileId::DATA, 4096 + 7 * 512, 3),
            IoOp::read(103, FileId::DATA, 4096, PAGE_SIZE as u32, 4),
        ];
        let mut cqes = [Completion { id: 0, res: 0 }; 4];
        let n = io
            .submit_and_wait(&ops, &mut cqes)
            .expect("subpage read batch failed");
        assert_eq!(n, 4);
        for c in &cqes {
            match c.id {
                100..=102 => assert_eq!(c.res, SUBPAGE_SIZE as i32),
                103 => assert_eq!(c.res, PAGE_SIZE as i32),
                _ => unreachable!("unexpected op id"),
            }
        }

        assert!(io.buf(1)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x70));
        assert!(io.buf(2)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x72));
        assert!(io.buf(3)[..SUBPAGE_SIZE].iter().all(|&b| b == 0x77));
        assert!(
            io.buf(4)[5 * SUBPAGE_SIZE..6 * SUBPAGE_SIZE]
                .iter()
                .all(|&b| b == 0x75)
        );

        let _ = std::fs::remove_file(&path);
    }
}
