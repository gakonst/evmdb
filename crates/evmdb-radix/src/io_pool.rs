//! Per-worker pinned `io_uring` engine (256 registered fixed files + 256 fixed 4 KiB buffers)
//! with automatic `PreadIo` / POSIX `pread` fallback and `RawBlockIo` direct-extent support.

use crate::record::PARTITIONS;
use core::cell::RefCell;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::Arc;
use tempodb_io::{
    AlignedPagePool, Completion, FileId, IoBackendKind, IoEngine, IoOp, PassthroughConfig,
    PreadIo, RawBlockIo,
};
use tempodb_primitives::{AlignedBuf, Error, PAGE_SIZE, Result};

/// Default queue depth / fixed buffer count per worker ring.
pub const WORKER_RING_DEPTH: usize = 256;

/// Sequential MDTS burst buffer size (512 KiB) for bulk ingest and sliced compaction.
pub const MDTS_BURST_BYTES: usize = 512 * 1024;

#[cfg(target_os = "linux")]
const O_DIRECT_FLAG: i32 = 0o40000;

/// Open an existing or new partition file with `O_DIRECT` (falling back to buffered I/O
/// automatically if the underlying filesystem does not support `O_DIRECT`, e.g. tmpfs).
pub fn open_odirect_file(path: &Path, write: bool, create: bool, truncate: bool) -> Result<File> {
    #[cfg(target_os = "linux")]
    {
        let mut opts = OpenOptions::new();
        opts.read(true)
            .write(write)
            .create(create)
            .truncate(truncate)
            .custom_flags(O_DIRECT_FLAG);
        match opts.open(path) {
            Ok(f) => return Ok(f),
            Err(e) if e.raw_os_error() == Some(22) => {
                // EINVAL: filesystem (e.g. tmpfs) does not support O_DIRECT; retry buffered.
            }
            Err(e) => {
                return Err(Error::Io {
                    errno: e.raw_os_error().unwrap_or(5),
                    context: "open_odirect_file",
                });
            }
        }
    }
    let mut opts = OpenOptions::new();
    opts.read(true)
        .write(write)
        .create(create)
        .truncate(truncate);
    opts.open(path).map_err(|e| Error::Io {
        errno: e.raw_os_error().unwrap_or(5),
        context: "open_odirect_file_fallback",
    })
}

/// Write a page-aligned `AlignedBuf` slice at `offset` using `pwrite` (O_DIRECT safe).
pub fn write_all_aligned(file: &File, buf: &AlignedBuf, len: usize, offset: u64) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    file.write_all_at(&buf.as_slice()[..len], offset)
        .map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "write_all_aligned",
        })
}

/// Read an exact page-aligned slice into `AlignedBuf` at `offset` using `pread` (O_DIRECT safe).
pub fn read_exact_aligned(
    file: &File,
    buf: &mut AlignedBuf,
    len: usize,
    offset: u64,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    file.read_exact_at(&mut buf.as_mut_slice()[..len], offset)
        .map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "read_exact_aligned",
        })
}

/// One 4 KiB page read request routed to a partition file.
#[derive(Debug, Clone, Copy)]
pub struct PageReadReq {
    pub part_id: u8,
    pub page_idx: u32,
    pub user_tag: usize,
}

/// Snapshot of one partition's active file descriptor and generation for batched I/O.
#[derive(Debug, Clone)]
pub struct PartitionFdSlot {
    pub file: Arc<File>,
    pub generation: u64,
}

// ---------------------------------------------------------------------------
// Direct Linux x86_64 256-file single-issuer io_uring ring (zero external crates)
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux_uring {
    use super::*;

    const SYS_CLOSE: usize = 3;
    const SYS_MMAP: usize = 9;
    const SYS_MUNMAP: usize = 11;
    const SYS_IO_URING_SETUP: usize = 425;
    const SYS_IO_URING_ENTER: usize = 426;
    const SYS_IO_URING_REGISTER: usize = 427;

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
    const IORING_REGISTER_FILES_UPDATE: u32 = 6;

    const IORING_OFF_SQ_RING: u64 = 0;
    const IORING_OFF_CQ_RING: u64 = 0x0800_0000;
    const IORING_OFF_SQES: u64 = 0x1000_0000;

    const IORING_OP_READ_FIXED: u8 = 4;
    const IORING_OP_READ: u8 = 22;
    const IOSQE_FIXED_FILE: u8 = 1 << 0;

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

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoUringFilesUpdate {
        offset: u32,
        resv: u32,
        fds: u64,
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
        let ret: isize;
        // SAFETY: Caller satisfies Linux x86_64 syscall ABI invariants.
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

    fn mmap_ring(fd: i32, len: usize, offset: u64) -> Result<*mut u8> {
        // SAFETY: Valid io_uring ring mmap parameters.
        let p = unsafe {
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
        if p < 0 && p > -4096 {
            return Err(Error::Io {
                errno: (-p) as i32,
                context: "radix io_uring mmap",
            });
        }
        Ok(p as *mut u8)
    }

    /// Thread-pinned 256-partition single-issuer `io_uring` ring with fixed buffers and fixed files.
    pub(super) struct RadixUring {
        ring_fd: i32,
        sq_ring_ptr: *mut u8,
        sq_ring_len: usize,
        cq_ring_ptr: *mut u8,
        cq_ring_len: usize,
        sqes_ptr: *mut IoUringSqe,
        sqes_len: usize,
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
        seen_gens: [u64; PARTITIONS],
        registered_fds: [i32; PARTITIONS],
    }

    impl RadixUring {
        pub(super) fn new(depth: usize) -> Result<Self> {
            let depth = depth.clamp(16, 512);
            let pool = AlignedPagePool::new(depth, PAGE_SIZE)?;

            let mut params = IoUringParams {
                flags: IORING_SETUP_CLAMP
                    | IORING_SETUP_SUBMIT_ALL
                    | IORING_SETUP_COOP_TASKRUN
                    | IORING_SETUP_SINGLE_ISSUER
                    | IORING_SETUP_DEFER_TASKRUN,
                ..Default::default()
            };
            // SAFETY: params points to a valid mutable IoUringParams struct.
            let mut fd = unsafe {
                syscall6(
                    SYS_IO_URING_SETUP,
                    depth,
                    (&raw mut params) as usize,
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
                        depth,
                        (&raw mut params) as usize,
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
                    context: "radix io_uring_setup",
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

            // SAFETY: Offsets returned by the kernel lie inside the mapped ring buffers.
            let (sq_tail, sq_mask, sq_array, cq_head, cq_tail, cq_mask, cqes) = unsafe {
                (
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

            let mut ring = Self {
                ring_fd,
                sq_ring_ptr,
                sq_ring_len,
                cq_ring_ptr,
                cq_ring_len,
                sqes_ptr,
                sqes_len,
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
                seen_gens: [0u64; PARTITIONS],
                registered_fds: [-1i32; PARTITIONS],
            };
            ring.try_register_buffers();
            Ok(ring)
        }

        fn try_register_buffers(&mut self) {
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
            // SAFETY: Pointers remain pinned inside self.pool for the lifetime of RadixUring.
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

        fn ensure_files_synced<G>(
            &mut self,
            live_gens: &[AtomicU64; PARTITIONS],
            get_slot: &G,
            reqs: &[PageReadReq],
        ) where
            G: Fn(usize) -> Option<PartitionFdSlot>,
        {
            if !self.files_registered {
                // Hold Arc<File> handles alive across IORING_REGISTER_FILES.
                let mut held: Vec<PartitionFdSlot> = Vec::with_capacity(PARTITIONS);
                let mut any_valid = false;
                for p in 0..PARTITIONS {
                    if let Some(s) = get_slot(p) {
                        self.registered_fds[p] = s.file.as_raw_fd();
                        self.seen_gens[p] = s.generation;
                        held.push(s);
                        any_valid = true;
                    } else {
                        self.registered_fds[p] = -1;
                        self.seen_gens[p] = 0;
                    }
                }
                if !any_valid {
                    return;
                }
                // SAFETY: registered_fds holds 256 valid fds (pinned by `held`) or -1 sparse entries.
                let r = unsafe {
                    syscall6(
                        SYS_IO_URING_REGISTER,
                        self.ring_fd as usize,
                        IORING_REGISTER_FILES as usize,
                        self.registered_fds.as_ptr() as usize,
                        PARTITIONS,
                        0,
                        0,
                    )
                };
                drop(held);
                if r == 0 {
                    self.files_registered = true;
                }
                return;
            }

            // Fast lock-free check: only touch kernel table when a partition compacted.
            for req in reqs {
                let p = req.part_id as usize;
                let cur_gen = live_gens[p].load(Ordering::Acquire);
                if cur_gen == 0 || self.seen_gens[p] == cur_gen {
                    continue;
                }
                let Some(slot) = get_slot(p) else {
                    continue;
                };
                let fd = slot.file.as_raw_fd();
                let upd = IoUringFilesUpdate {
                    offset: p as u32,
                    resv: 0,
                    fds: (&raw const fd) as u64,
                };
                // SAFETY: upd points to a valid single-element fd array pinned by `slot`.
                let r = unsafe {
                    syscall6(
                        SYS_IO_URING_REGISTER,
                        self.ring_fd as usize,
                        IORING_REGISTER_FILES_UPDATE as usize,
                        (&raw const upd) as usize,
                        1,
                        0,
                        0,
                    )
                };
                let updated_gen = slot.generation;
                drop(slot);
                if r >= 0 {
                    self.registered_fds[p] = fd;
                    self.seen_gens[p] = updated_gen;
                } else {
                    // SAFETY: Unregister existing fixed file table before full refresh.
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
                    self.ensure_files_synced(live_gens, get_slot, reqs);
                    return;
                }
            }
        }

        pub(super) fn read_batch<G, F>(
            &mut self,
            live_gens: &[AtomicU64; PARTITIONS],
            get_slot: &G,
            reqs: &[PageReadReq],
            mut on_page: F,
        ) -> Result<()>
        where
            G: Fn(usize) -> Option<PartitionFdSlot>,
            F: FnMut(usize, &[u8; PAGE_SIZE]) -> Result<()>,
        {
            if reqs.is_empty() {
                return Ok(());
            }
            self.ensure_files_synced(live_gens, get_slot, reqs);

            let max_chunk = ((self.sq_mask + 1) as usize).min(self.pool.slot_count());
            let mut offset_idx = 0usize;
            let mut held_fallback: Vec<PartitionFdSlot> = Vec::new();

            while offset_idx < reqs.len() {
                let chunk = (reqs.len() - offset_idx).min(max_chunk);
                held_fallback.clear();
                // SAFETY: Single issuer owns SQ tail.
                let mut tail = unsafe { (*self.sq_tail).load(Ordering::Relaxed) };

                for i in 0..chunk {
                    let req = reqs[offset_idx + i];
                    let p = req.part_id as usize;
                    let buf_idx = i as u16;
                    let sq_slot = (tail & self.sq_mask) as usize;

                    let mut sqe = IoUringSqe {
                        user_data: ((buf_idx as u64) << 32) | ((offset_idx + i) as u64 & 0xFFFF_FFFF),
                        off_or_addr2: (req.page_idx as u64) * (PAGE_SIZE as u64),
                        addr: self.pool.slot_mut_ptr(buf_idx) as u64,
                        len: PAGE_SIZE as u32,
                        buf_index: buf_idx,
                        ..Default::default()
                    };
                    if self.files_registered {
                        sqe.flags |= IOSQE_FIXED_FILE;
                        sqe.fd = p as i32;
                    } else {
                        let slot = get_slot(p)
                            .ok_or(Error::InvalidInput("missing partition file slot"))?;
                        sqe.fd = slot.file.as_raw_fd();
                        held_fallback.push(slot);
                    }
                    sqe.opcode = if self.buffers_registered {
                        IORING_OP_READ_FIXED
                    } else {
                        IORING_OP_READ
                    };

                    // SAFETY: sq_slot is masked to valid mapped SQE and sq_array bounds.
                    unsafe {
                        ptr::write(self.sqes_ptr.add(sq_slot), sqe);
                        ptr::write(self.sq_array.add(sq_slot), sq_slot as u32);
                    }
                    tail = tail.wrapping_add(1);
                }

                // SAFETY: Publish SQ tail with Release ordering before io_uring_enter.
                unsafe {
                    (*self.sq_tail).store(tail, Ordering::Release);
                }

                let mut to_submit = chunk;
                let mut waited = 0usize;
                let mut first_err: Option<Error> = None;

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
                            to_submit = 0;
                            continue;
                        }
                        return Err(Error::Io {
                            errno,
                            context: "radix io_uring_enter",
                        });
                    }
                    to_submit = to_submit.saturating_sub(r as usize);

                    // SAFETY: Acquire load on kernel-updated CQ tail synchronizes CQE writes.
                    let mut head = unsafe { (*self.cq_head).load(Ordering::Relaxed) };
                    let cq_tail = unsafe { (*self.cq_tail).load(Ordering::Acquire) };
                    while head != cq_tail && waited < chunk {
                        let cqe_idx = (head & self.cq_mask) as usize;
                        // SAFETY: cqe_idx is within mapped CQE array.
                        let cqe = unsafe { ptr::read(self.cqes.add(cqe_idx)) };
                        let buf_idx = (cqe.user_data >> 32) as u16;
                        let req_idx = (cqe.user_data & 0xFFFF_FFFF) as usize;
                        if cqe.res < 0 {
                            if first_err.is_none() {
                                first_err = Some(Error::Io {
                                    errno: -cqe.res,
                                    context: "radix io_uring read cqe",
                                });
                            }
                        } else if (cqe.res as usize) != PAGE_SIZE {
                            if first_err.is_none() {
                                first_err = Some(Error::Io {
                                    errno: 5,
                                    context: "radix io_uring short page read",
                                });
                            }
                        } else if first_err.is_none() {
                            let buf_slice = self.pool.slot(buf_idx);
                            if let Ok(page_arr) = <&[u8; PAGE_SIZE]>::try_from(buf_slice)
                                && let Err(e) = on_page(reqs[req_idx].user_tag, page_arr)
                            {
                                first_err = Some(e);
                            }
                        }
                        waited += 1;
                        head = head.wrapping_add(1);
                    }
                    // SAFETY: Release store returns reaped CQE slots to the kernel.
                    unsafe {
                        (*self.cq_head).store(head, Ordering::Release);
                    }
                }

                if let Some(e) = first_err {
                    return Err(e);
                }
                offset_idx += chunk;
            }
            Ok(())
        }
    }

    impl Drop for RadixUring {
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
            // SAFETY: Unmap rings and close ring_fd.
            unsafe {
                syscall6(SYS_MUNMAP, self.sqes_ptr as usize, self.sqes_len, 0, 0, 0, 0);
                syscall6(SYS_MUNMAP, self.cq_ring_ptr as usize, self.cq_ring_len, 0, 0, 0, 0);
                syscall6(SYS_MUNMAP, self.sq_ring_ptr as usize, self.sq_ring_len, 0, 0, 0, 0);
                syscall6(SYS_CLOSE, self.ring_fd as usize, 0, 0, 0, 0, 0);
            }
        }
    }
}

enum ThreadIoBackend {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Uring(Box<linux_uring::RadixUring>),
    Pread(AlignedBuf),
}

impl ThreadIoBackend {
    fn new(prefer_uring: bool, depth: usize) -> Result<Self> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if prefer_uring && let Ok(ring) = linux_uring::RadixUring::new(depth) {
            return Ok(Self::Uring(Box::new(ring)));
        }
        let _ = (prefer_uring, depth);
        let buf = AlignedBuf::new_zeroed(PAGE_SIZE, PAGE_SIZE)?;
        Ok(Self::Pread(buf))
    }

    fn read_batch<G, F>(
        &mut self,
        live_gens: &[AtomicU64; PARTITIONS],
        get_slot: &G,
        reqs: &[PageReadReq],
        mut on_page: F,
    ) -> Result<()>
    where
        G: Fn(usize) -> Option<PartitionFdSlot>,
        F: FnMut(usize, &[u8; PAGE_SIZE]) -> Result<()>,
    {
        match self {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::Uring(ring) => ring.read_batch(live_gens, get_slot, reqs, on_page),
            Self::Pread(buf) => {
                let _ = live_gens;
                for req in reqs {
                    let slot = get_slot(req.part_id as usize)
                        .ok_or(Error::InvalidInput("missing partition file slot"))?;
                    let off = (req.page_idx as u64) * (PAGE_SIZE as u64);
                    slot.file
                        .read_exact_at(buf.as_mut_slice(), off)
                        .map_err(|e| Error::Io {
                            errno: e.raw_os_error().unwrap_or(5),
                            context: "radix pread fallback",
                        })?;
                    let page_arr = <&[u8; PAGE_SIZE]>::try_from(buf.as_slice())
                        .map_err(|_| Error::Corrupt("aligned page buf len mismatch"))?;
                    on_page(req.user_tag, page_arr)?;
                }
                Ok(())
            }
        }
    }
}

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

pub fn next_store_id() -> u64 {
    NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed)
}

thread_local! {
    static THREAD_RINGS: RefCell<HashMap<u64, ThreadIoBackend>> = RefCell::new(HashMap::new());
}

/// Remove a store's thread-local pinned ring from the calling thread (called on store drop).
pub fn evict_thread_ring(store_id: u64) {
    THREAD_RINGS.with(|map| {
        map.borrow_mut().remove(&store_id);
    });
}

/// Execute a batched 4 KiB `O_DIRECT` page read using the calling thread's pinned `io_uring` ring
/// (or `Pread` fallback if `io_uring` is unavailable or disabled).
pub fn read_pages_on_current_thread<G, F>(
    store_id: u64,
    prefer_uring: bool,
    ring_depth: usize,
    live_gens: &[AtomicU64; PARTITIONS],
    get_slot: G,
    reqs: &[PageReadReq],
    on_page: F,
) -> Result<()>
where
    G: Fn(usize) -> Option<PartitionFdSlot>,
    F: FnMut(usize, &[u8; PAGE_SIZE]) -> Result<()>,
{
    if reqs.is_empty() {
        return Ok(());
    }
    THREAD_RINGS.with(|cell| {
        let mut map = cell.borrow_mut();
        // Bound per-thread ring cache so repeated test open/drop cycles never accumulate rings.
        if !map.contains_key(&store_id) {
            if map.len() >= 4 {
                map.clear();
            }
            let backend = ThreadIoBackend::new(prefer_uring, ring_depth)?;
            map.insert(store_id, backend);
        }
        let backend = map.get_mut(&store_id).ok_or(Error::Closed)?;
        backend.read_batch(live_gens, &get_slot, reqs, on_page)
    })
}

/// Direct raw-block / preallocated single-extent I/O helper wrapping `tempodb_io::RawBlockIo`
/// and `tempodb_io::PreadIo` for raw block / direct extent micro-benchmarks.
#[derive(Debug)]
pub struct DirectExtentIo {
    engine: DirectExtentEngine,
    active_kind: IoBackendKind,
    total_pages: u32,
}

#[derive(Debug)]
enum DirectExtentEngine {
    Raw(Box<RawBlockIo>),
    Pread(Box<PreadIo>),
}

impl DirectExtentIo {
    /// Open a preallocated direct extent file or raw block device with `O_DIRECT` + fixed buffers.
    pub fn open(path: &Path, total_pages: u32, depth: usize, prefer_uring: bool) -> Result<Self> {
        let bytes = (total_pages as u64) * (PAGE_SIZE as u64);
        if prefer_uring {
            let cfg = PassthroughConfig {
                kind: IoBackendKind::RawBlock,
                sq_entries: depth as u32,
                buf_count: depth,
                buf_size: PAGE_SIZE,
                sqpoll: false,
                nvme_nsid: 1,
            };
            if let Ok(mut raw) = RawBlockIo::new(cfg)
                && raw.open_file(FileId::DATA, path, bytes, false, false).is_ok()
            {
                let active_kind = raw.active_backend();
                return Ok(Self {
                    engine: DirectExtentEngine::Raw(Box::new(raw)),
                    active_kind,
                    total_pages,
                });
            }
        }
        let mut pread = PreadIo::new(depth, PAGE_SIZE)?;
        pread.open_file(FileId::DATA, path, bytes)?;
        Ok(Self {
            engine: DirectExtentEngine::Pread(Box::new(pread)),
            active_kind: IoBackendKind::UringOdirect,
            total_pages,
        })
    }

    #[inline]
    pub fn active_backend(&self) -> IoBackendKind {
        self.active_kind
    }

    #[inline]
    pub fn total_pages(&self) -> u32 {
        self.total_pages
    }

    /// Write a batch of 4 KiB pages into the direct extent.
    pub fn write_page_batch(&mut self, start_page: u32, pages: &[[u8; PAGE_SIZE]]) -> Result<()> {
        match &mut self.engine {
            DirectExtentEngine::Raw(io) => submit_extent_writes(io.as_mut(), start_page, pages),
            DirectExtentEngine::Pread(io) => submit_extent_writes(io.as_mut(), start_page, pages),
        }
    }

    /// Read a batch of random 4 KiB page indices from the direct extent in one `io_uring` batch.
    pub fn read_page_batch<F>(&mut self, page_indices: &[u32], on_page: F) -> Result<usize>
    where
        F: FnMut(u32, &[u8]) -> Result<()>,
    {
        match &mut self.engine {
            DirectExtentEngine::Raw(io) => submit_extent_reads(io.as_mut(), page_indices, on_page),
            DirectExtentEngine::Pread(io) => {
                submit_extent_reads(io.as_mut(), page_indices, on_page)
            }
        }
    }

    pub fn sync(&mut self) -> Result<()> {
        match &mut self.engine {
            DirectExtentEngine::Raw(io) => io.sync_file(FileId::DATA),
            DirectExtentEngine::Pread(io) => io.sync_file(FileId::DATA),
        }
    }
}

fn submit_extent_writes<E: IoEngine>(
    io: &mut E,
    start_page: u32,
    pages: &[[u8; PAGE_SIZE]],
) -> Result<()> {
    let max_b = io.buf_count();
    let mut ops = Vec::with_capacity(max_b);
    let mut cqes = vec![Completion { id: 0, res: 0 }; max_b];
    let mut done = 0usize;
    while done < pages.len() {
        let chunk = (pages.len() - done).min(max_b);
        ops.clear();
        for i in 0..chunk {
            io.buf_mut(i as u16).copy_from_slice(&pages[done + i]);
            let page_idx = start_page + (done + i) as u32;
            ops.push(IoOp::write(
                i as u64,
                FileId::DATA,
                (page_idx as u64) * (PAGE_SIZE as u64),
                PAGE_SIZE as u32,
                i as u16,
            ));
        }
        let n = io.submit_and_wait(&ops, &mut cqes[..chunk])?;
        for c in &cqes[..n] {
            if c.res < 0 {
                return Err(Error::Io {
                    errno: -c.res,
                    context: "DirectExtentIo write",
                });
            }
        }
        done += chunk;
    }
    Ok(())
}

fn submit_extent_reads<E: IoEngine, F>(
    io: &mut E,
    page_indices: &[u32],
    mut on_page: F,
) -> Result<usize>
where
    F: FnMut(u32, &[u8]) -> Result<()>,
{
    let max_b = io.buf_count();
    let mut ops = Vec::with_capacity(max_b);
    let mut cqes = vec![Completion { id: 0, res: 0 }; max_b];
    let mut done = 0usize;
    let mut total_read = 0usize;
    while done < page_indices.len() {
        let chunk = (page_indices.len() - done).min(max_b);
        ops.clear();
        for i in 0..chunk {
            let page_idx = page_indices[done + i];
            ops.push(IoOp::read(
                ((i as u64) << 32) | (page_idx as u64),
                FileId::DATA,
                (page_idx as u64) * (PAGE_SIZE as u64),
                PAGE_SIZE as u32,
                i as u16,
            ));
        }
        let n = io.submit_and_wait(&ops, &mut cqes[..chunk])?;
        for c in &cqes[..n] {
            if c.res < 0 {
                return Err(Error::Io {
                    errno: -c.res,
                    context: "DirectExtentIo read",
                });
            }
            let buf_idx = (c.id >> 32) as u16;
            let page_idx = (c.id & 0xFFFF_FFFF) as u32;
            on_page(page_idx, io.buf(buf_idx))?;
            total_read += 1;
        }
        done += chunk;
    }
    Ok(total_read)
}
