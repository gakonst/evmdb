#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod canaries;
pub mod runner;

pub use canaries::{CanaryResult, run_all_canaries, test_canary};
pub use runner::{
    ScaleReport, SeedReport, make_sim_io, run_scale_check, run_seed, verify_determinism,
};
