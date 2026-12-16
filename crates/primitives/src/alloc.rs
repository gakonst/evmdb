use crate::error::{Error, Result};
use core::alloc::{GlobalAlloc, Layout};
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU64, Ordering};
use std::alloc::System;

/// Global allocator wrapper that counts allocations to verify zero-allocation hot paths.
#[derive(Debug)]
pub struct CountingAllocator;

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static DEALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static REALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocStats {
    pub allocs: u64,
    pub deallocs: u64,
    pub reallocs: u64,
    pub bytes: u64,
}

impl CountingAllocator {
    #[inline]
    pub fn snapshot() -> AllocStats {
        AllocStats {
            allocs: ALLOC_COUNT.load(Ordering::Relaxed),
            deallocs: DEALLOC_COUNT.load(Ordering::Relaxed),
            reallocs: REALLOC_COUNT.load(Ordering::Relaxed),
            bytes: ALLOC_BYTES.load(Ordering::Relaxed),
        }
    }
}

// SAFETY: Delegates directly to std::alloc::System while recording atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: Forwarded to System allocator with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded to System allocator with identical pointer and layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        // SAFETY: Forwarded to System allocator with identical arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Guard asserting zero heap allocations occurred between creation and verification.
#[derive(Debug)]
pub struct AllocGuard {
    start: AllocStats,
    label: &'static str,
}

impl AllocGuard {
    #[inline]
    pub fn enter(label: &'static str) -> Self {
        Self {
            start: CountingAllocator::snapshot(),
            label,
        }
    }

    #[inline]
    pub fn delta(&self) -> AllocStats {
        let now = CountingAllocator::snapshot();
        AllocStats {
            allocs: now.allocs.saturating_sub(self.start.allocs),
            deallocs: now.deallocs.saturating_sub(self.start.deallocs),
            reallocs: now.reallocs.saturating_sub(self.start.reallocs),
            bytes: now.bytes.saturating_sub(self.start.bytes),
        }
    }

    /// Assert zero heap allocations and reallocations occurred since `enter`.
    #[inline]
    pub fn assert_zero(&self) {
        let d = self.delta();
        assert!(
            d.allocs == 0 && d.reallocs == 0,
            "hot path '{}' performed heap allocation: allocs={}, reallocs={}, bytes={}",
            self.label,
            d.allocs,
            d.reallocs,
            d.bytes
        );
    }
}

/// Preallocated byte buffer with explicit alignment (e.g. 4096 for O_DIRECT) and optional THP advice.
#[derive(Debug)]
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
}

// SAFETY: AlignedBuf owns its allocation exclusively.
unsafe impl Send for AlignedBuf {}
// SAFETY: Shared references only allow immutable slice reads.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new_zeroed(len: usize, align: usize) -> Result<Self> {
        if len == 0 || !align.is_power_of_two() || align < 8 {
            return Err(Error::InvalidConfig(
                "AlignedBuf requires len > 0 and power-of-two align >= 8",
            ));
        }
        let layout = Layout::from_size_align(len, align)
            .map_err(|_| Error::InvalidConfig("AlignedBuf layout overflow"))?;
        // SAFETY: layout has non-zero size and valid power-of-two alignment.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(Error::InvalidConfig("AlignedBuf allocation failed"));
        };
        #[cfg(target_os = "linux")]
        if len >= (2 << 20) && align >= 4096 {
            advise_hugepage(ptr.as_ptr(), len);
        }
        Ok(Self { ptr, len, align })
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
    pub fn align(&self) -> usize {
        self.align
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for len bytes for the lifetime of self.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr is exclusively owned and valid for len bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if let Ok(layout) = Layout::from_size_align(self.len, self.align) {
            // SAFETY: ptr was allocated with this exact layout.
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn advise_hugepage(ptr: *mut u8, len: usize) {
    // MADV_HUGEPAGE = 14 on Linux x86_64/aarch64; SYS_madvise = 28 on x86_64, 233 on aarch64.
    const MADV_HUGEPAGE: usize = 14;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: Best-effort kernel hint on a valid owned mapping.
        unsafe {
            let mut _ret: isize;
            core::arch::asm!(
                "syscall",
                inlateout("rax") 28usize => _ret,
                in("rdi") ptr as usize,
                in("rsi") len,
                in("rdx") MADV_HUGEPAGE,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack)
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ptr, len, MADV_HUGEPAGE);
    }
}
