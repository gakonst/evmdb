//! Deterministic archive crash testing against an ordered-map reference model.
//! A seed fixes the workload, cut points, torn sectors and completion order.
#![forbid(unsafe_code)]

pub mod canaries;
mod oracle;
mod runner;
mod verify;

pub use canaries::{CanaryResult, run_all_canaries};
pub use oracle::RefArchiveOracle;
pub use runner::{SeedReport, SimConfig, run_seed, verify_determinism};

type Engine = archive_engine::HybridArchiveEngine<archive_io::SimIo>;
pub type SimResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[cfg(test)]
mod tests;
