use core::sync::atomic::{AtomicU64, Ordering};
use tempodb_primitives::{AllocGuard, CountingAllocator, WorkerPool};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

#[test]
fn worker_pool_zero_allocs_1000_dispatches_16_threads() {
    let pool = WorkerPool::new(16);
    assert_eq!(pool.num_threads(), 16);

    // Warmup one dispatch so all worker threads are live and spinning.
    let warm = AtomicU64::new(0);
    pool.execute(|wid, nw| {
        assert_eq!(nw, 16);
        warm.fetch_add(wid as u64 + 1, Ordering::Relaxed);
    });
    assert_eq!(warm.load(Ordering::Relaxed), 136);

    let guard = AllocGuard::enter("worker_pool_1000_dispatches_16t");
    let total = AtomicU64::new(0);
    for _ in 0..1_000 {
        pool.execute(|wid, nw| {
            assert_eq!(nw, 16);
            total.fetch_add(wid as u64 + 1, Ordering::Relaxed);
        });
    }
    guard.assert_zero();
    assert_eq!(total.load(Ordering::Relaxed), 136_000);
}
