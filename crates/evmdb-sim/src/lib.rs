//! Deterministic simulation testing (DST) + planted bug canaries for evmdb on-disk,
//! Option B crash recovery (Static Files + BAL / tx-replay fallback), EngineTree fork
//! overlays & reorgs, bounded-RAM CLOCK eviction, and batched cold disk reveals.

#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used, clippy::panic))]

pub mod canaries;
pub mod radix_dst;
pub mod recovery;
pub mod runner;
pub mod workload;

pub use canaries::{CanaryResult, EvmdbCanary, run_all_canaries, test_canary};
pub use radix_dst::{
    RadixCanary, RadixCanaryResult, RadixSeedReport, RadixSimConfig, run_all_radix_canaries,
    run_radix_seed, run_radix_seeds, test_radix_canary, verify_radix_determinism,
};
pub use recovery::{
    OptionBRecoveryReport, RecoveryMode, StaticFileBlock, StaticFilesStore, recover_option_b,
};
pub use runner::{SeedReport, SimConfig, TempSimDir, run_seed, run_seeds, verify_determinism};
pub use workload::{
    BlockBundle, KvOp, KvOracle, KvUndo, SimTx, TABLE_ACCOUNTS, TABLE_BYTECODE, TABLE_STORAGE,
    TABLE_TIP20_META, WorldParams,
};
