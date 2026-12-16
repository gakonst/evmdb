#![deny(unsafe_op_in_unsafe_fn)]

//! Multi-version concurrency control (MVCC) primitives for TempoDB.
//!
//! Provides sharded Block-STM multi-version memory with first-class commutative deltas
//! (DeltaAdd, SubBounded), conflict-aware hot-domain lane pinning, and unified
//! Day-0 optimistic / TIP-4 static DAG block scheduling.

pub mod key;
pub mod memory;
pub mod scheduler;

pub use key::{NUM_SHARDS, StateKey, key_hash, shard_of};
pub use memory::{
    MvCanaries, MvMemory, MvMemoryConfig, MvReadOrigin, MvReadResult, MvWrite, ReadEntry,
    apply_mv_write, u256_wrapping_add_u128, u256_wrapping_sub_u128,
};
pub use scheduler::{
    BlockExecReport, ConflictScheduler, ContentionDomain, LaneKind, LaneStats, MAX_HINT_KEYS,
    MAX_PINNED_LANES, SchedulerConfig, TxAccessHints, TxContext, TxHint,
};
pub use tempodb_primitives as primitives;

#[cfg(test)]
mod tests;
