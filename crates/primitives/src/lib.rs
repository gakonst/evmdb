#![deny(unsafe_op_in_unsafe_fn)]

pub mod alloc;
pub mod blake3;
pub mod checksum;
pub mod collections;
pub mod error;
pub mod fork;
pub mod keccak;
pub mod pool;
pub mod prng;
pub mod rlp;
pub mod types;

pub use alloc::{AlignedBuf, AllocGuard, AllocStats, CountingAllocator};
pub use blake3::{
    Blake3Hasher, blake3_256, blake3_hash_64, blake3_hash_64_x8, blake3_hash_64_x16,
    blake3_hash_leaf,
};
pub use checksum::{crc32c, crc32c_update, fast_hash_addr, fast_hash_slot, fast_hash64};
pub use collections::{StaticBitSet, StaticRing, StaticSlab, StaticVec};
pub use error::{Error, Refusal, Result};
pub use fork::{CommitmentMode, ForkPolicy, NonceMode};
pub use keccak::{KeccakHasher, keccak256, keccak256_x4, keccak256_x8};
pub use pool::WorkerPool;
pub use prng::{Prng, ZipfSampler};
pub use rlp::RlpBuf;
pub use types::{
    Account, Address, BlockNum, EMPTY_CODE_HASH, EMPTY_ROOT_HASH, EXPIRY_IMMORTAL, Epoch,
    ExpiryEpoch, H256, PAGE_SIZE, PageId, SECTOR_SIZE, SUBPAGE_SIZE, SliceId, SlotKey, U256,
};
