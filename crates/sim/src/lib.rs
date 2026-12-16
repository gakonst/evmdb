#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

#[cfg(test)]
#[global_allocator]
static TEST_ALLOC: tempodb_primitives::CountingAllocator = tempodb_primitives::CountingAllocator;

#[cfg(test)]
pub(crate) static ALLOC_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub mod canaries;
pub mod runner;

pub use canaries::{CanaryResult, run_all_canaries, test_canary};
pub use runner::{
    ScaleReport, SeedReport, V2DstReport, make_sim_io, make_v2_sim_io, run_scale_check, run_seed,
    run_v2_rungs_dst, verify_determinism,
};
