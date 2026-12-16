#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod engine;
pub mod passthrough;
pub mod pool;
pub mod pread;
pub mod sim;
#[cfg(target_os = "linux")]
pub mod uring;

pub use engine::{Completion, FileId, IoEngine, IoOp, IoOpKind, IoStats, OpId, SubmitBatch};
pub use passthrough::{IoBackendKind, PassthroughConfig, RawBlockIo, probe_best_backend};
pub use pool::AlignedPagePool;
pub use pread::PreadIo;
pub use sim::{FaultConfig, SimIo};
#[cfg(target_os = "linux")]
pub use uring::{UringConfig, UringIo};
