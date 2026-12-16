#![deny(unsafe_op_in_unsafe_fn)]

pub mod alloc;
pub mod checksum;
pub mod collections;
pub mod error;
pub mod keccak;
pub mod prng;
pub mod rlp;
pub mod types;

pub use alloc::{AlignedBuf, AllocGuard, AllocStats, CountingAllocator};
pub use checksum::{crc32c, crc32c_update, fast_hash_addr, fast_hash_slot, fast_hash64};
pub use collections::{StaticBitSet, StaticRing, StaticSlab, StaticVec};
pub use error::{Error, Refusal, Result};
pub use keccak::{KeccakHasher, keccak256, keccak256_x4, keccak256_x8};
pub use prng::{Prng, ZipfSampler};
pub use rlp::RlpBuf;
pub use types::{
    Account, Address, BlockNum, EMPTY_CODE_HASH, EMPTY_ROOT_HASH, Epoch, H256, PAGE_SIZE, PageId,
    SECTOR_SIZE, SliceId, SlotKey, U256,
};
