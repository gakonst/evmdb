//! Zero-allocation persistent thread pool with spin-yield-park generation barrier.

use core::fmt;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle, Thread};

const SPIN_ITERS: u32 = 4_000;
const YIELD_ITERS: u32 = 64;
const MAX_POOL_THREADS: usize = 65_535;

type JobTrampoline = unsafe fn(*const (), usize, usize);

#[repr(align(64))]
struct WorkerSlot {
    parked: AtomicBool,
}

impl WorkerSlot {
    const fn new() -> Self {
        Self {
            parked: AtomicBool::new(false),
        }
    }
}

#[repr(align(64))]
struct PoolShared {
    job_fn: AtomicPtr<()>,
    job_data: AtomicPtr<()>,
    /// Packed atomic: `(generation << 16) | (active_workers & 0xFFFF)`.
    /// Packing generation and active count into one atomic word prevents a non-participating
    /// worker from ever pairing an older generation with a newer dispatch's active count.
    epoch_and_active: AtomicU64,
    remaining: AtomicUsize,
    dispatch_lock: AtomicBool,
    panicked: AtomicBool,
    shutdown: AtomicBool,
    slots: Box<[WorkerSlot]>,
}

// SAFETY: PoolShared coordinates access to job_fn/job_data via atomic generation
// and remaining-worker completion barriers before caller returns or unwinds.
unsafe impl Send for PoolShared {}
// SAFETY: All fields use atomic synchronization.
unsafe impl Sync for PoolShared {}

struct WorkerDoneGuard<'a> {
    remaining: &'a AtomicUsize,
}

impl Drop for WorkerDoneGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.remaining.fetch_sub(1, Ordering::AcqRel);
    }
}

struct CallerGuard<'a> {
    shared: &'a PoolShared,
}

impl Drop for CallerGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let mut spins = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < SPIN_ITERS {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
            spins = spins.wrapping_add(1);
        }
        self.shared.job_fn.store(ptr::null_mut(), Ordering::Relaxed);
        self.shared
            .job_data
            .store(ptr::null_mut(), Ordering::Relaxed);
        self.shared.dispatch_lock.store(false, Ordering::Release);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn pin_current_thread(core_id: usize) {
    if core_id >= 64 {
        return;
    }
    let mask: u64 = 1u64 << core_id;
    // SAFETY: Linux SYS_sched_setaffinity (203) with pid=0 (calling thread),
    // cpusetsize=8, and a valid stack pointer to `mask`. Best-effort affinity hint.
    unsafe {
        let mut _ret: isize;
        core::arch::asm!(
            "syscall",
            inlateout("rax") 203usize => _ret,
            in("rdi") 0usize,
            in("rsi") core::mem::size_of::<u64>(),
            in("rdx") (&raw const mask) as usize,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn pin_current_thread(_core_id: usize) {}

fn worker_loop(shared: Arc<PoolShared>, worker_id: usize, pin_core: Option<usize>) {
    if let Some(core_id) = pin_core {
        pin_current_thread(core_id);
    }
    let slot_idx = worker_id - 1;
    let mut seen_gen = 0u64;

    loop {
        let mut packed = shared.epoch_and_active.load(Ordering::Acquire);
        let mut cur_gen = packed >> 16;
        if cur_gen == seen_gen {
            let mut spins = 0u32;
            loop {
                if spins < SPIN_ITERS {
                    core::hint::spin_loop();
                } else if spins < SPIN_ITERS + YIELD_ITERS {
                    thread::yield_now();
                } else {
                    shared.slots[slot_idx].parked.store(true, Ordering::SeqCst);
                    packed = shared.epoch_and_active.load(Ordering::SeqCst);
                    cur_gen = packed >> 16;
                    if cur_gen != seen_gen || shared.shutdown.load(Ordering::SeqCst) {
                        shared.slots[slot_idx]
                            .parked
                            .store(false, Ordering::Relaxed);
                        break;
                    }
                    thread::park();
                    shared.slots[slot_idx]
                        .parked
                        .store(false, Ordering::Relaxed);
                    spins = 0;
                }
                packed = shared.epoch_and_active.load(Ordering::Acquire);
                cur_gen = packed >> 16;
                if cur_gen != seen_gen || shared.shutdown.load(Ordering::Acquire) {
                    break;
                }
                spins += 1;
            }
        }

        if cur_gen == seen_gen && shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        seen_gen = cur_gen;

        let active = (packed & 0xFFFF) as usize;
        if worker_id < active {
            let _done = WorkerDoneGuard {
                remaining: &shared.remaining,
            };
            let fn_ptr = shared.job_fn.load(Ordering::Acquire);
            let data_ptr = shared.job_data.load(Ordering::Acquire);
            if !fn_ptr.is_null() {
                // SAFETY: `fn_ptr` was stored as a valid `JobTrampoline` function pointer
                // and `data_ptr` points to the caller's live `F` until `remaining == 0`.
                let trampoline: JobTrampoline = unsafe { core::mem::transmute(fn_ptr) };
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // SAFETY: `trampoline` and `data_ptr` match the caller's `F`.
                    unsafe { trampoline(data_ptr.cast_const(), worker_id, active) };
                }));
                if res.is_err() {
                    shared.panicked.store(true, Ordering::Release);
                }
            }
        }

        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
    }
}

/// Fixed-size persistent OS worker pool with zero hot-path heap allocations.
///
/// Spawns `num_threads - 1` persistent worker threads once at construction; the calling
/// thread executes as worker `0`. Uses a packed atomic generation/active barrier and
/// spin-yield-park wakeup so hot-path dispatches incur zero heap allocations and
/// sub-microsecond wakeup.
pub struct WorkerPool {
    num_threads: usize,
    shared: Arc<PoolShared>,
    threads: Box<[Thread]>,
    handles: Vec<JoinHandle<()>>,
}

impl fmt::Debug for WorkerPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerPool")
            .field("num_threads", &self.num_threads)
            .field("workers_alive", &self.handles.len())
            .finish()
    }
}

impl WorkerPool {
    /// Creates a persistent worker pool with `num_threads` total workers (caller = worker 0).
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.clamp(1, MAX_POOL_THREADS);
        let bg_count = num_threads - 1;
        let mut slots = Vec::with_capacity(bg_count);
        for _ in 0..bg_count {
            slots.push(WorkerSlot::new());
        }

        let shared = Arc::new(PoolShared {
            job_fn: AtomicPtr::new(ptr::null_mut()),
            job_data: AtomicPtr::new(ptr::null_mut()),
            epoch_and_active: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            dispatch_lock: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            slots: slots.into_boxed_slice(),
        });

        let avail = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let should_pin = avail >= num_threads && num_threads <= 64;

        let mut handles = Vec::with_capacity(bg_count);
        let mut threads = Vec::with_capacity(bg_count);
        for worker_id in 1..num_threads {
            let s = Arc::clone(&shared);
            let pin_core = should_pin.then_some(worker_id % avail);
            let handle = thread::spawn(move || worker_loop(s, worker_id, pin_core));
            threads.push(handle.thread().clone());
            handles.push(handle);
        }

        Self {
            num_threads,
            shared,
            threads: threads.into_boxed_slice(),
            handles,
        }
    }

    /// Total number of workers in the pool (including the calling thread as worker 0).
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes `f(worker_id, num_workers)` across all `self.num_threads()` workers
    /// with zero heap allocations.
    #[inline]
    pub fn execute<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.execute_n(self.num_threads, f);
    }

    /// Executes `f(worker_id, active_workers)` across `requested.clamp(1, self.num_threads())`
    /// workers with zero heap allocations.
    #[inline]
    pub fn execute_n<F>(&self, requested: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let active = requested.clamp(1, self.num_threads);
        if active <= 1 {
            f(0, 1);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            data: *const (),
            worker_id: usize,
            num_workers: usize,
        ) {
            // SAFETY: `data` points to the caller's live stack closure `F`.
            let f = unsafe { &*data.cast::<F>() };
            f(worker_id, num_workers);
        }

        // Serialize concurrent callers on &self if any.
        while self
            .shared
            .dispatch_lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }

        let fn_ptr = trampoline::<F> as JobTrampoline as *mut ();
        let data_ptr = (&raw const f).cast::<()>().cast_mut();

        self.shared.panicked.store(false, Ordering::Relaxed);
        self.shared.job_fn.store(fn_ptr, Ordering::Relaxed);
        self.shared.job_data.store(data_ptr, Ordering::Relaxed);
        self.shared.remaining.store(active - 1, Ordering::Release);

        // Publish packed (next_gen << 16) | active with SeqCst so parked-flag reads below
        // cannot be reordered before the generation update.
        let prev_gen = self.shared.epoch_and_active.load(Ordering::Relaxed) >> 16;
        let next_packed = ((prev_gen + 1) << 16) | (active as u64);
        self.shared
            .epoch_and_active
            .store(next_packed, Ordering::SeqCst);

        for idx in 0..(active - 1) {
            if self.shared.slots[idx].parked.load(Ordering::SeqCst) {
                self.threads[idx].unpark();
            }
        }

        {
            let _guard = CallerGuard {
                shared: &self.shared,
            };
            f(0, active);
        }

        assert!(
            !self.shared.panicked.load(Ordering::Acquire),
            "WorkerPool worker panicked during execute"
        );
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for t in &self.threads {
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::WorkerPool;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn worker_pool_executes_all_workers_and_subsets() {
        let pool = WorkerPool::new(8);
        assert_eq!(pool.num_threads(), 8);

        for round in 0..1_000usize {
            let sum = AtomicUsize::new(0);
            pool.execute(|wid, nw| {
                assert_eq!(nw, 8);
                sum.fetch_add(wid + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 36, "round {round}");

            let sub_sum = AtomicUsize::new(0);
            pool.execute_n(3, |wid, nw| {
                assert_eq!(nw, 3);
                sub_sum.fetch_add(wid + 1, Ordering::Relaxed);
            });
            assert_eq!(sub_sum.load(Ordering::Relaxed), 6, "subset round {round}");
        }
    }

    #[test]
    fn worker_pool_single_thread_works() {
        let pool = WorkerPool::new(1);
        assert_eq!(pool.num_threads(), 1);
        let ran = AtomicUsize::new(0);
        pool.execute(|wid, nw| {
            assert_eq!(wid, 0);
            assert_eq!(nw, 1);
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.load(Ordering::Relaxed), 1);
    }
}
