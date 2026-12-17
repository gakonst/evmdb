//! Native fixed-size binary state records for evmdb v2 (zero RLP on disk).

use core::cmp::Ordering;
use tempodb_primitives::{
    Account, Address, EMPTY_CODE_HASH, EMPTY_ROOT_HASH, H256, U256, keccak256,
};

/// Number of shared-nothing radix partitions (top 8 bits of hashed key).
/// Aligns 16:1 with ParallelR3's 16 top-level nibble shards.
pub const PARTITIONS: usize = 256;

/// Exact on-disk byte size of `DiskAccountRecord`.
pub const DISK_ACCOUNT_RECORD_SIZE: usize = 144;

/// Exact on-disk byte size of `DiskStorageRecord`.
pub const DISK_STORAGE_RECORD_SIZE: usize = 96;

/// Account record flag indicating a live account.
pub const ACCOUNT_FLAG_PRESENT: u32 = 1;

/// Account record flag indicating a deleted/tombstoned account.
pub const ACCOUNT_FLAG_TOMBSTONE: u32 = 0;

/// Compute partition ID for a hashed account address: top 8 bits of `keccak256(address)`.
#[inline]
pub const fn account_partition(hashed_addr: &H256) -> usize {
    hashed_addr.0[0] as usize
}

/// Compute partition ID for a hashed storage slot: top 8 bits of `keccak256(slot)`.
///
/// Partitioning storage by `hashed_slot[0]` spreads a single massive TIP-20 contract
/// (such as PATH_USD) uniformly across all 256 partitions and aligns 16:1 with
/// `ParallelR3`'s 16 top-level shards.
#[inline]
pub const fn storage_partition(hashed_slot: &H256) -> usize {
    hashed_slot.0[0] as usize
}

/// Hash a plain Ethereum address into its canonical 32-byte key.
#[inline]
pub fn hash_address(addr: &Address) -> H256 {
    keccak256(addr.as_bytes())
}

/// Hash a plain 32-byte storage slot into its canonical 32-byte key.
#[inline]
pub fn hash_slot(slot: &H256) -> H256 {
    keccak256(slot.as_bytes())
}

/// Account value including its canonical `storage_root`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccountWithRoot {
    pub nonce: u64,
    pub balance: U256,
    pub code_hash: H256,
    pub storage_root: H256,
}

impl Default for AccountWithRoot {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl AccountWithRoot {
    pub const EMPTY: Self = Self {
        nonce: 0,
        balance: U256::ZERO,
        code_hash: EMPTY_CODE_HASH,
        storage_root: EMPTY_ROOT_HASH,
    };

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nonce == 0
            && self.balance.is_zero()
            && self.code_hash == EMPTY_CODE_HASH
            && self.storage_root == EMPTY_ROOT_HASH
    }
}

impl From<Account> for AccountWithRoot {
    #[inline]
    fn from(a: Account) -> Self {
        Self {
            nonce: a.nonce,
            balance: a.balance,
            code_hash: a.code_hash,
            storage_root: a.storage_root,
        }
    }
}

impl From<AccountWithRoot> for Account {
    #[inline]
    fn from(a: AccountWithRoot) -> Self {
        Self {
            nonce: a.nonce,
            balance: a.balance,
            code_hash: a.code_hash,
            storage_root: a.storage_root,
        }
    }
}

/// Unified key type for batched prefetching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateKey {
    AccountHashed(H256),
    Account(Address),
    StorageHashed { hashed_addr: H256, hashed_slot: H256 },
    Storage { addr: Address, slot: H256 },
}

/// Fixed-size 144-byte native binary account record (zero RLP on disk).
///
/// Serialized deterministically in little-endian for integer fields and canonical
/// big-endian bytes for 256-bit EVM values (`balance`, `code_hash`, `storage_root`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskAccountRecord {
    pub hashed_addr: [u8; 32],
    pub nonce: u64,
    pub flags: u32,
    pub _pad: u32,
    pub balance: [u8; 32],
    pub code_hash: [u8; 32],
    pub storage_root: [u8; 32],
}

const _: () = assert!(core::mem::size_of::<DiskAccountRecord>() == DISK_ACCOUNT_RECORD_SIZE);

impl DiskAccountRecord {
    pub const ZEROED: Self = Self {
        hashed_addr: [0u8; 32],
        nonce: 0,
        flags: ACCOUNT_FLAG_TOMBSTONE,
        _pad: 0,
        balance: [0u8; 32],
        code_hash: [0u8; 32],
        storage_root: [0u8; 32],
    };

    #[inline]
    pub const fn present(hashed_addr: H256, acct: AccountWithRoot) -> Self {
        Self {
            hashed_addr: hashed_addr.0,
            nonce: acct.nonce,
            flags: ACCOUNT_FLAG_PRESENT,
            _pad: 0,
            balance: acct.balance.0,
            code_hash: acct.code_hash.0,
            storage_root: acct.storage_root.0,
        }
    }

    #[inline]
    pub const fn tombstone(hashed_addr: H256) -> Self {
        Self {
            hashed_addr: hashed_addr.0,
            nonce: 0,
            flags: ACCOUNT_FLAG_TOMBSTONE,
            _pad: 0,
            balance: [0u8; 32],
            code_hash: EMPTY_CODE_HASH.0,
            storage_root: EMPTY_ROOT_HASH.0,
        }
    }

    #[inline]
    pub const fn is_present(&self) -> bool {
        (self.flags & ACCOUNT_FLAG_PRESENT) != 0
    }

    #[inline]
    pub const fn is_tombstone(&self) -> bool {
        !self.is_present()
    }

    #[inline]
    pub const fn key(&self) -> H256 {
        H256(self.hashed_addr)
    }

    #[inline]
    pub const fn to_account(&self) -> Option<AccountWithRoot> {
        if !self.is_present() {
            return None;
        }
        Some(AccountWithRoot {
            nonce: self.nonce,
            balance: U256(self.balance),
            code_hash: H256(self.code_hash),
            storage_root: H256(self.storage_root),
        })
    }

    /// Deterministic little-endian serialization into a 144-byte slice.
    #[inline]
    pub fn write_to(&self, dst: &mut [u8]) {
        debug_assert!(dst.len() >= DISK_ACCOUNT_RECORD_SIZE);
        dst[0..32].copy_from_slice(&self.hashed_addr);
        dst[32..40].copy_from_slice(&self.nonce.to_le_bytes());
        dst[40..44].copy_from_slice(&self.flags.to_le_bytes());
        dst[44..48].copy_from_slice(&0u32.to_le_bytes());
        dst[48..80].copy_from_slice(&self.balance);
        dst[80..112].copy_from_slice(&self.code_hash);
        dst[112..144].copy_from_slice(&self.storage_root);
    }

    /// Deterministic little-endian deserialization from a 144-byte slice.
    #[inline]
    pub fn read_from(src: &[u8]) -> Self {
        debug_assert!(src.len() >= DISK_ACCOUNT_RECORD_SIZE);
        let mut hashed_addr = [0u8; 32];
        let mut balance = [0u8; 32];
        let mut code_hash = [0u8; 32];
        let mut storage_root = [0u8; 32];
        hashed_addr.copy_from_slice(&src[0..32]);
        let nonce = u64::from_le_bytes([
            src[32], src[33], src[34], src[35], src[36], src[37], src[38], src[39],
        ]);
        let flags = u32::from_le_bytes([src[40], src[41], src[42], src[43]]);
        balance.copy_from_slice(&src[48..80]);
        code_hash.copy_from_slice(&src[80..112]);
        storage_root.copy_from_slice(&src[112..144]);
        Self {
            hashed_addr,
            nonce,
            flags,
            _pad: 0,
            balance,
            code_hash,
            storage_root,
        }
    }
}

/// Fixed-size 96-byte native binary storage slot record (zero RLP on disk).
///
/// Zero `value` represents a tombstone / absent slot.
/// Sorted inside each partition (`hashed_slot[0]`) by `(hashed_slot, hashed_addr)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskStorageRecord {
    pub hashed_addr: [u8; 32],
    pub hashed_slot: [u8; 32],
    pub value: [u8; 32],
}

const _: () = assert!(core::mem::size_of::<DiskStorageRecord>() == DISK_STORAGE_RECORD_SIZE);

impl DiskStorageRecord {
    pub const ZEROED: Self = Self {
        hashed_addr: [0u8; 32],
        hashed_slot: [0u8; 32],
        value: [0u8; 32],
    };

    #[inline]
    pub const fn new(hashed_addr: H256, hashed_slot: H256, value: U256) -> Self {
        Self {
            hashed_addr: hashed_addr.0,
            hashed_slot: hashed_slot.0,
            value: value.0,
        }
    }

    #[inline]
    pub const fn tombstone(hashed_addr: H256, hashed_slot: H256) -> Self {
        Self {
            hashed_addr: hashed_addr.0,
            hashed_slot: hashed_slot.0,
            value: [0u8; 32],
        }
    }

    #[inline]
    pub fn is_tombstone(&self) -> bool {
        self.value == [0u8; 32]
    }

    #[inline]
    pub fn is_present(&self) -> bool {
        !self.is_tombstone()
    }

    #[inline]
    pub fn to_value(&self) -> Option<U256> {
        if self.is_tombstone() {
            None
        } else {
            Some(U256(self.value))
        }
    }

    /// Canonical sort comparison inside a storage partition: `(hashed_slot, hashed_addr)`.
    #[inline]
    pub fn cmp_key(&self, other: &Self) -> Ordering {
        self.hashed_slot
            .cmp(&other.hashed_slot)
            .then_with(|| self.hashed_addr.cmp(&other.hashed_addr))
    }

    /// Compare a record's key against a target `(hashed_addr, hashed_slot)`.
    #[inline]
    pub fn cmp_target(&self, hashed_addr: &H256, hashed_slot: &H256) -> Ordering {
        self.hashed_slot
            .cmp(&hashed_slot.0)
            .then_with(|| self.hashed_addr.cmp(&hashed_addr.0))
    }

    /// Deterministic serialization into a 96-byte slice.
    #[inline]
    pub fn write_to(&self, dst: &mut [u8]) {
        debug_assert!(dst.len() >= DISK_STORAGE_RECORD_SIZE);
        dst[0..32].copy_from_slice(&self.hashed_addr);
        dst[32..64].copy_from_slice(&self.hashed_slot);
        dst[64..96].copy_from_slice(&self.value);
    }

    /// Deterministic deserialization from a 96-byte slice.
    #[inline]
    pub fn read_from(src: &[u8]) -> Self {
        debug_assert!(src.len() >= DISK_STORAGE_RECORD_SIZE);
        let mut hashed_addr = [0u8; 32];
        let mut hashed_slot = [0u8; 32];
        let mut value = [0u8; 32];
        hashed_addr.copy_from_slice(&src[0..32]);
        hashed_slot.copy_from_slice(&src[32..64]);
        value.copy_from_slice(&src[64..96]);
        Self {
            hashed_addr,
            hashed_slot,
            value,
        }
    }
}

/// Compare raw serialized 96-byte storage record against `(hashed_addr, hashed_slot)` with zero copy.
#[inline]
pub fn cmp_raw_storage_record(raw: &[u8], hashed_addr: &H256, hashed_slot: &H256) -> Ordering {
    raw[32..64]
        .cmp(&hashed_slot.0)
        .then_with(|| raw[0..32].cmp(&hashed_addr.0))
}

/// Compare raw serialized 144-byte account record against `hashed_addr` with zero copy.
#[inline]
pub fn cmp_raw_account_record(raw: &[u8], hashed_addr: &H256) -> Ordering {
    raw[0..32].cmp(&hashed_addr.0)
}
