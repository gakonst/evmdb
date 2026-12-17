//! Production bounded-RAM Ethereum MPT trie wrapping `ParallelR3` / 16-shard `R3Shard`
//! (AVX-512F Keccak-256 + persistent `WorkerPool`) with CLOCK subtree re-blinding,
//! batched O_DIRECT cold reveals via `MerkleSlabBackend`, and fast cold checkpoint/reopen.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use tempodb_primitives::{
    Account, Address, BlockNum, EMPTY_ROOT_HASH, Epoch, Error, H256, Result, RlpBuf, SlotKey,
    StaticVec, U256, WorkerPool, keccak256,
};
use tempodb_r3::{LeafVal, NoopReveal, ParallelR3, R3Shard, R3Stats, RevealProvider, is_slab_full};

use crate::merkle_slab::{
    ACCOUNT_SCOPE_KEY, DiskMerkleSlabs, MerkleSlabBackend, MerkleSlabStats, PrefixNibbles,
    RevealQuery, SlabCheckpointMeta, SlabDirKey, SubtreeSummary,
};

/// Approximate RAM bytes accounted per resident account leaf entry (key + LeafVal + BTree overhead).
const LEAF_ENTRY_RAM_BYTES: usize = 240;
/// Approximate RAM bytes accounted per resident storage slot entry (key + compact SlotVal + BTree overhead).
const SLOT_ENTRY_RAM_BYTES: usize = 96;
/// Approximate RAM bytes accounted for a live R3Shard slab frame.
const LIVE_SHARD_BASE_RAM_BYTES: usize = 4096;
/// Minimum dirty slot count for a single contract to run with internal 16-shard
/// `WorkerPool` parallelism instead of the multi-contract parallel Phase 4 batch.
const MEGA_STORAGE_SLOT_THRESHOLD: usize = 2048;

/// Compact 35-byte RLP-encoded Ethereum storage slot value (RLP of U256 is at most 33 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotVal {
    bytes: [u8; 34],
    len: u8,
}

impl SlotVal {
    const EMPTY: Self = Self {
        bytes: [0u8; 34],
        len: 0,
    };

    #[inline]
    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn encode_u256(val: &U256) -> Self {
        if val.is_zero() {
            return Self::EMPTY;
        }
        let mut rlp = RlpBuf::<40>::new();
        rlp.encode_u256(val);
        let s = rlp.as_slice();
        let mut bytes = [0u8; 34];
        bytes[..s.len()].copy_from_slice(s);
        Self {
            bytes,
            len: s.len() as u8,
        }
    }

    #[inline]
    fn from_leaf_val(lv: &LeafVal) -> Result<Self> {
        let s = lv.as_slice();
        if s.len() > 34 {
            return Err(Error::InvalidInput("storage slot RLP exceeds 34 bytes"));
        }
        let mut bytes = [0u8; 34];
        bytes[..s.len()].copy_from_slice(s);
        Ok(Self {
            bytes,
            len: s.len() as u8,
        })
    }

    #[inline]
    fn to_leaf_val(self) -> LeafVal {
        let mut bytes = [0u8; tempodb_r3::MAX_LEAF_VAL_LEN];
        let n = self.len as usize;
        bytes[..n].copy_from_slice(&self.bytes[..n]);
        LeafVal {
            bytes,
            len: self.len,
        }
    }
}

/// Zero-overhead adapter allowing storage mutation paths to consume either raw `U256`
/// values directly (zero-copy from `CoalescedDelta`, deferring RLP encoding into parallel
/// workers) or pre-encoded `SlotVal` values (from `apply_undo`).
trait SlotUpdateVal: Copy + Sync {
    fn is_delete(self) -> bool;
    fn to_slot_val(self) -> SlotVal;
}

impl SlotUpdateVal for SlotVal {
    #[inline]
    fn is_delete(self) -> bool {
        self.is_empty()
    }

    #[inline]
    fn to_slot_val(self) -> SlotVal {
        self
    }
}

impl SlotUpdateVal for U256 {
    #[inline]
    fn is_delete(self) -> bool {
        self.is_zero()
    }

    #[inline]
    fn to_slot_val(self) -> SlotVal {
        SlotVal::encode_u256(&self)
    }
}

/// Compute inclusive `(lo, hi)` `H256` bounds for a nibble prefix so `BTreeMap::range`
/// resolves blinded-stub reveals in O(log N + K) instead of O(N) full-bucket scans.
#[inline]
fn prefix_h256_bounds(prefix: &[u8]) -> (H256, H256) {
    let mut lo = [0x00u8; 32];
    let mut hi = [0xffu8; 32];
    for (i, &nib) in prefix.iter().enumerate() {
        let byte = i >> 1;
        if byte >= 32 {
            break;
        }
        if (i & 1) == 0 {
            lo[byte] = (nib & 0x0f) << 4;
            hi[byte] = ((nib & 0x0f) << 4) | 0x0f;
        } else {
            lo[byte] = (lo[byte] & 0xf0) | (nib & 0x0f);
            hi[byte] = (hi[byte] & 0xf0) | (nib & 0x0f);
        }
    }
    (H256(lo), H256(hi))
}

/// Configuration for `EvmdbTrie`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvmdbTrieConfig {
    /// Strict RAM budget for resident trie subtrees (accounts + storages).
    /// Cold subtrees are flushed to `MerkleSlabBackend` and replaced with 32-byte
    /// blinded hash stubs whenever resident RAM exceeds this limit.
    pub max_ram_bytes: usize,
    /// Persistent `WorkerPool` thread count for 16-shard parallel Keccak-256 hashing.
    pub worker_threads: usize,
    /// Initial `StaticSlab` node capacity per R3 shard (automatically grown if a shard overflows).
    pub nodes_per_shard: usize,
    /// Slot count at which a hot storage trie promotes to a dedicated 16-shard `ParallelR3`.
    pub large_storage_threshold: usize,
}

impl Default for EvmdbTrieConfig {
    fn default() -> Self {
        Self {
            max_ram_bytes: 256 * 1024 * 1024, // 256 MiB
            worker_threads: 4,
            nodes_per_shard: 1024,
            large_storage_threshold: 256,
        }
    }
}

/// Block-level Ethereum state mutation delta applied atomically to `EvmdbTrie`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct StateDelta {
    /// Selfdestructed accounts: wipes BOTH the account leaf and its entire storage trie.
    /// Applied before `accounts` / `storage` so same-block recreate works cleanly.
    pub destroyed_accounts: Vec<Address>,
    /// Account updates (`Some(acc)` upserts nonce/balance/code_hash while attaching the
    /// live storage root; `None` deletes the account leaf).
    pub accounts: Vec<(Address, Option<Account>)>,
    /// Storage slot updates (`U256::ZERO` deletes the slot from the account's storage trie).
    pub storage: Vec<(Address, SlotKey, U256)>,
}

impl StateDelta {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.destroyed_accounts.is_empty() && self.accounts.is_empty() && self.storage.is_empty()
    }

    pub fn put_account(&mut self, addr: Address, acc: Account) {
        self.accounts.push((addr, Some(acc)));
    }

    pub fn delete_account(&mut self, addr: Address) {
        self.accounts.push((addr, None));
    }

    pub fn destroy_account(&mut self, addr: Address) {
        self.destroyed_accounts.push(addr);
    }

    pub fn put_slot(&mut self, addr: Address, slot: SlotKey, val: U256) {
        self.storage.push((addr, slot, val));
    }
}

/// Pre-hashed block-level Ethereum state mutation delta (accepting `H256` hashed
/// addresses and `H256` hashed storage slots directly without needing preimages).
///
/// Designed for direct ingestion from Reth `HashedAccounts`/`HashedStorages` migrations
/// and parallel BAL `HashedPostState` updates.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct HashedStateDelta {
    /// Selfdestructed hashed addresses: wipes BOTH the account leaf and its entire storage trie.
    pub destroyed_accounts: Vec<H256>,
    /// Hashed account updates (`Some(acc)` upserts nonce/balance/code_hash with live storage root;
    /// `None` deletes the account leaf).
    pub accounts: Vec<(H256, Option<Account>)>,
    /// Pre-hashed storage slot updates (`U256::ZERO` deletes the slot).
    pub storage: Vec<(H256, H256, U256)>,
}

impl HashedStateDelta {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.destroyed_accounts.is_empty() && self.accounts.is_empty() && self.storage.is_empty()
    }

    pub fn put_account(&mut self, hashed_addr: H256, acc: Account) {
        self.accounts.push((hashed_addr, Some(acc)));
    }

    pub fn delete_account(&mut self, hashed_addr: H256) {
        self.accounts.push((hashed_addr, None));
    }

    pub fn destroy_account(&mut self, hashed_addr: H256) {
        self.destroyed_accounts.push(hashed_addr);
    }

    pub fn put_slot(&mut self, hashed_addr: H256, hashed_slot: H256, val: U256) {
        self.storage.push((hashed_addr, hashed_slot, val));
    }
}

/// Per-account prior storage slot values captured for rollback.
pub type PriorStorageSlots = Vec<(H256, Option<LeafVal>)>;

/// Exact inverse state delta captured during `apply_delta_with_undo` so
/// EngineTree fork overlays and `reorg_to` roll back in O(dirty) bit-exactly.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UndoDelta {
    /// Prior hashed-account RLP values (`None` means account did not exist before).
    pub prior_accounts: Vec<(H256, Option<LeafVal>)>,
    /// Prior hashed-storage-slot RLP values per hashed account (`None` means slot did not exist).
    pub prior_storage: Vec<(H256, PriorStorageSlots)>,
    /// Accounts whose entire storage trie was wiped (re-populated on rollback via `prior_storage`).
    pub wiped_storages: Vec<H256>,
}

/// Runtime telemetry for `EvmdbTrie`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvmdbTrieStats {
    pub resident_ram_bytes: usize,
    pub max_ram_bytes: usize,
    pub account_live_shards: usize,
    pub account_blinded_shards: usize,
    pub account_resident_buckets: usize,
    pub account_blinded_buckets: usize,
    pub storage_resident_tries: usize,
    pub storage_blinded_tries: usize,
    pub subtrees_evicted: u64,
    pub storage_tries_evicted: u64,
    pub account_shards_evicted: u64,
    pub cold_reveal_batches: u64,
    pub cold_reveal_queries: u64,
    pub reveal_cache_ram_bytes: usize,
    pub reveal_cache_entries: usize,
    pub reveal_cache_hits: u64,
    pub reveal_cache_evictions: u64,
    pub r3_stats: R3Stats,
    pub slab_stats: MerkleSlabStats,
}

// ============================================================================
// Ethereum Account RLP Codec (zero external crates)
// ============================================================================

/// RLP-encode an Ethereum `Account` tuple `[nonce, balance, storage_root, code_hash]`.
pub fn encode_account_rlp(acc: &Account) -> Result<LeafVal> {
    let mut rlp = RlpBuf::<160>::new();
    rlp.encode_account(acc);
    LeafVal::from_slice(rlp.as_slice())
}

/// RLP-encode a non-zero Ethereum storage slot `U256`.
pub fn encode_slot_rlp(val: &U256) -> Result<LeafVal> {
    if val.is_zero() {
        return Ok(LeafVal::EMPTY);
    }
    let mut rlp = RlpBuf::<40>::new();
    rlp.encode_u256(val);
    LeafVal::from_slice(rlp.as_slice())
}

/// RLP-decode an Ethereum storage slot `U256`.
pub fn decode_slot_rlp(raw: &[u8]) -> Result<U256> {
    if raw.is_empty() {
        return Ok(U256::ZERO);
    }
    let mut pos = 0usize;
    let bytes = decode_rlp_bytes(raw, &mut pos)?;
    if pos != raw.len() {
        return Err(Error::Corrupt("trailing bytes in RLP slot value"));
    }
    U256::from_minimal_be(bytes).ok_or(Error::Corrupt("RLP slot exceeds 32 bytes"))
}

/// RLP-decode an Ethereum `Account` tuple `[nonce, balance, storage_root, code_hash]`.
pub fn decode_account_rlp(raw: &[u8]) -> Result<Account> {
    if raw.is_empty() {
        return Err(Error::Corrupt("empty account RLP"));
    }
    let b0 = raw[0];
    let (mut pos, payload_len) = if (0xc0..=0xf7).contains(&b0) {
        (1usize, (b0 - 0xc0) as usize)
    } else if b0 >= 0xf8 {
        let len_of_len = (b0 - 0xf7) as usize;
        if len_of_len == 0 || len_of_len > 8 || 1 + len_of_len > raw.len() {
            return Err(Error::Corrupt("invalid account RLP list length"));
        }
        let mut l = 0usize;
        for &b in &raw[1..1 + len_of_len] {
            l = (l << 8) | (b as usize);
        }
        (1 + len_of_len, l)
    } else {
        return Err(Error::Corrupt("account RLP is not a list"));
    };

    if pos + payload_len != raw.len() {
        return Err(Error::Corrupt("account RLP list length mismatch"));
    }

    let nonce_bytes = decode_rlp_bytes(raw, &mut pos)?;
    if nonce_bytes.len() > 8 {
        return Err(Error::Corrupt("account RLP nonce exceeds u64"));
    }
    let mut nonce = 0u64;
    for &b in nonce_bytes {
        nonce = (nonce << 8) | (b as u64);
    }

    let bal_bytes = decode_rlp_bytes(raw, &mut pos)?;
    let balance = U256::from_minimal_be(bal_bytes)
        .ok_or(Error::Corrupt("account RLP balance exceeds 32 bytes"))?;

    let sr_bytes = decode_rlp_bytes(raw, &mut pos)?;
    if sr_bytes.len() != 32 {
        return Err(Error::Corrupt("account RLP storage_root must be 32 bytes"));
    }
    let mut storage_root = [0u8; 32];
    storage_root.copy_from_slice(sr_bytes);

    let ch_bytes = decode_rlp_bytes(raw, &mut pos)?;
    if ch_bytes.len() != 32 {
        return Err(Error::Corrupt("account RLP code_hash must be 32 bytes"));
    }
    let mut code_hash = [0u8; 32];
    code_hash.copy_from_slice(ch_bytes);

    if pos != raw.len() {
        return Err(Error::Corrupt("trailing bytes in account RLP"));
    }

    Ok(Account {
        nonce,
        balance,
        storage_root: H256(storage_root),
        code_hash: H256(code_hash),
    })
}

fn decode_rlp_bytes<'a>(raw: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let b0 = *raw
        .get(*pos)
        .ok_or(Error::Corrupt("unexpected EOF in RLP item"))?;
    if b0 < 0x80 {
        let start = *pos;
        *pos += 1;
        Ok(&raw[start..start + 1])
    } else if b0 <= 0xb7 {
        let len = (b0 - 0x80) as usize;
        let start = *pos + 1;
        let end = start + len;
        if end > raw.len() {
            return Err(Error::Corrupt("RLP short string out of bounds"));
        }
        *pos = end;
        Ok(&raw[start..end])
    } else if b0 <= 0xbf {
        let len_of_len = (b0 - 0xb7) as usize;
        let len_start = *pos + 1;
        if len_of_len == 0 || len_of_len > 8 || len_start + len_of_len > raw.len() {
            return Err(Error::Corrupt("RLP long string header invalid"));
        }
        let mut len = 0usize;
        for &b in &raw[len_start..len_start + len_of_len] {
            len = (len << 8) | (b as usize);
        }
        let start = len_start + len_of_len;
        let end = start.saturating_add(len);
        if end > raw.len() {
            return Err(Error::Corrupt("RLP long string out of bounds"));
        }
        *pos = end;
        Ok(&raw[start..end])
    } else {
        Err(Error::Corrupt("unexpected RLP list where bytes expected"))
    }
}

// ============================================================================
// Internal Account & Storage Subtree Structures
// ============================================================================

#[derive(Debug)]
enum AccountShardSlot {
    Empty,
    Live(Box<R3Shard>),
    ColdBlinded { root_hash: H256 },
}

#[derive(Debug, Clone)]
enum AccountBucket {
    Empty,
    Resident {
        leaves: BTreeMap<H256, LeafVal>,
        dirty_for_slab: bool,
        clock_ref: bool,
        last_epoch: Epoch,
    },
    Blinded {
        leaf_count: u32,
    },
}

impl AccountBucket {
    #[inline]
    fn is_non_empty(&self) -> bool {
        match self {
            Self::Empty => false,
            Self::Resident { leaves, .. } => !leaves.is_empty(),
            Self::Blinded { leaf_count } => *leaf_count > 0,
        }
    }

    #[inline]
    fn ram_bytes(&self) -> usize {
        match self {
            Self::Resident { leaves, .. } => leaves.len() * LEAF_ENTRY_RAM_BYTES,
            Self::Empty | Self::Blinded { .. } => 0,
        }
    }
}

#[derive(Debug, Clone)]
enum StorageBucket {
    Empty,
    Resident {
        leaves: BTreeMap<H256, SlotVal>,
        dirty_for_slab: bool,
        clock_ref: bool,
    },
    Blinded {
        leaf_count: u32,
    },
}

impl StorageBucket {
    #[inline]
    fn ram_bytes(&self) -> usize {
        match self {
            Self::Resident { leaves, .. } => leaves.len() * SLOT_ENTRY_RAM_BYTES,
            Self::Empty | Self::Blinded { .. } => 0,
        }
    }
}

#[derive(Debug)]
enum StorageTrieEntry {
    /// Evicted cold storage trie replaced in RAM by a 32-byte blinded hash stub.
    Blinded { storage_root: H256, leaf_count: u32 },
    /// Small/medium resident storage trie hashed via the shared `ParallelR3` engine.
    ResidentSmall {
        leaves: BTreeMap<H256, SlotVal>,
        storage_root: H256,
        dirty_root: bool,
        dirty_for_slab: bool,
        clock_ref: bool,
        last_epoch: Epoch,
    },
    /// Large hot storage trie backed by its own persistent 16-shard `ParallelR3`.
    ResidentLarge {
        r3: Box<ParallelR3>,
        buckets: Box<[StorageBucket; 16]>,
        storage_root: H256,
        dirty_root: bool,
        clock_ref: bool,
        last_epoch: Epoch,
    },
}

impl StorageTrieEntry {
    #[inline]
    fn storage_root_cached(&self) -> H256 {
        match self {
            Self::Blinded { storage_root, .. }
            | Self::ResidentSmall { storage_root, .. }
            | Self::ResidentLarge { storage_root, .. } => *storage_root,
        }
    }

    #[inline]
    fn ram_bytes(&self) -> usize {
        match self {
            Self::Blinded { .. } => 0,
            Self::ResidentSmall { leaves, .. } => leaves.len() * SLOT_ENTRY_RAM_BYTES,
            Self::ResidentLarge { r3, buckets, .. } => {
                let b_ram: usize = buckets.iter().map(StorageBucket::ram_bytes).sum();
                b_ram + r3.live_ram_bytes()
            }
        }
    }
}

// ============================================================================
// Co-Located Merkle Reveal Cache & Provider Hook
// ============================================================================

/// Approximate RAM bytes accounted for a cached `SubtreeSummary` hint entry.
#[inline]
fn summary_hint_ram_bytes(summary: &SubtreeSummary) -> usize {
    256 + summary.leaves.len() * core::mem::size_of::<(H256, LeafVal)>()
}

/// Trait for storage layers (such as a co-located 4 KiB radix page store) that serve
/// pre-fetched `SubtreeSummary` reveal hints directly from RAM alongside leaf state reads.
pub trait CoLocatedRevealProvider {
    /// Lookup pre-fetched leaves matching `query` from RAM, returning `Some(sorted_leaves)`
    /// on a complete hit (zero additional `merkle_slab` disk reads) or `None` on a miss.
    fn lookup_reveal_hint(&mut self, query: &RevealQuery) -> Option<Vec<(H256, LeafVal)>>;
}

#[derive(Debug, Clone)]
struct CachedHintEntry {
    #[allow(dead_code)]
    origin_key: H256,
    summary: SubtreeSummary,
    ram_bytes: usize,
    clock_ref: bool,
}

enum HintResolution {
    Hit(Vec<(H256, LeafVal)>),
    Partial {
        cached_leaves: Vec<(H256, LeafVal)>,
        missing_queries: Vec<RevealQuery>,
    },
    Miss,
}

/// Bounded-RAM CLOCK-evictable cache of pre-populated co-located `SubtreeSummary` reveal hints.
///
/// When a storage layer reads a co-located 4 KiB radix page containing both leaf state and
/// subtree summaries, inserting those summaries here allows `EvmdbTrie` and `ParallelR3` to
/// reveal blinded subtrees directly from RAM with ZERO additional `merkle_slab` disk reads.
#[derive(Debug, Default, Clone)]
pub struct CoLocatedRevealCache {
    entries: BTreeMap<SlabDirKey, CachedHintEntry>,
    ram_bytes: usize,
    clock_cursor: usize,
    hits: u64,
    evictions: u64,
}

impl CoLocatedRevealCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.ram_bytes
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.ram_bytes = 0;
        self.clock_cursor = 0;
    }

    /// Insert a single co-located `SubtreeSummary` keyed by `(summary.scope_key, summary.prefix)`.
    pub fn insert_summary(&mut self, origin_key: H256, mut summary: SubtreeSummary) {
        summary.leaves.sort_by_key(|(k, _)| *k);
        summary.leaves.dedup_by_key(|(k, _)| *k);
        let bytes = summary_hint_ram_bytes(&summary);
        let key = SlabDirKey {
            scope_key: summary.scope_key,
            prefix: summary.prefix,
        };
        if let Some(old) = self.entries.insert(
            key,
            CachedHintEntry {
                origin_key,
                summary,
                ram_bytes: bytes,
                clock_ref: true,
            },
        ) {
            self.ram_bytes = self.ram_bytes.saturating_sub(old.ram_bytes);
        }
        self.ram_bytes = self.ram_bytes.saturating_add(bytes);
    }

    /// Batch-insert co-located reveal hints produced from 4 KiB radix page reads.
    ///
    /// Each `SubtreeSummary` uses its own `scope_key` (`ACCOUNT_SCOPE_KEY` for account
    /// subtrees, `hashed_address.0` for storage subtrees) and `prefix` for indexing.
    pub fn insert_hints(&mut self, hints: &[(H256, Vec<SubtreeSummary>)]) {
        for (origin_key, summaries) in hints {
            for summary in summaries {
                self.insert_summary(*origin_key, summary.clone());
            }
        }
    }

    /// Invalidate any cached summaries overlapping `(scope_key, prefix)` (exact match,
    /// covering ancestors, and covered descendants) after a trie mutation so stale hints
    /// can never be served on future reveals.
    pub fn invalidate_overlapping(&mut self, scope_key: &[u8; 32], prefix: PrefixNibbles) {
        if self.entries.is_empty() {
            return;
        }
        let mut to_remove: Vec<SlabDirKey> = Vec::new();
        // Remove covering ancestors (strict prefixes of `prefix`).
        for plen in 0..prefix.len() {
            let anc = SlabDirKey {
                scope_key: *scope_key,
                prefix: prefix.truncate(plen),
            };
            if self.entries.contains_key(&anc) {
                to_remove.push(anc);
            }
        }
        // Remove exact match and all covered descendants under `prefix`.
        let start = SlabDirKey {
            scope_key: *scope_key,
            prefix,
        };
        for (k, _) in self
            .entries
            .range(start..)
            .take_while(|(k, _)| k.scope_key == *scope_key && k.prefix.starts_with(&prefix))
        {
            to_remove.push(*k);
        }
        for k in to_remove {
            if let Some(old) = self.entries.remove(&k) {
                self.ram_bytes = self.ram_bytes.saturating_sub(old.ram_bytes);
            }
        }
    }

    /// Invalidate every cached summary belonging to `scope_key` (e.g. on storage wipe).
    pub fn invalidate_scope(&mut self, scope_key: &[u8; 32]) {
        self.invalidate_overlapping(scope_key, PrefixNibbles::EMPTY);
    }

    /// Run a two-pass CLOCK eviction sweep over cached reveal hints until
    /// `self.ram_bytes <= target_ram_bytes`. Returns the number of evicted hint entries.
    pub fn evict_clock_to(&mut self, target_ram_bytes: usize) -> u64 {
        if self.ram_bytes <= target_ram_bytes || self.entries.is_empty() {
            return 0;
        }
        let keys: Vec<SlabDirKey> = self.entries.keys().copied().collect();
        let n = keys.len();
        let start = self.clock_cursor % n;
        let mut visited = start;
        let mut evicted = 0u64;

        for pass in 0..2u8 {
            for step in 0..n {
                if self.ram_bytes <= target_ram_bytes {
                    break;
                }
                let idx = (start + step) % n;
                visited = (idx + 1) % n;
                let key = keys[idx];
                let evict_now = match self.entries.get_mut(&key) {
                    Some(entry) => {
                        if entry.clock_ref && pass == 0 {
                            entry.clock_ref = false;
                            false
                        } else {
                            true
                        }
                    }
                    None => false,
                };
                if evict_now && let Some(old) = self.entries.remove(&key) {
                    self.ram_bytes = self.ram_bytes.saturating_sub(old.ram_bytes);
                    self.evictions += 1;
                    evicted += 1;
                }
            }
            if self.ram_bytes <= target_ram_bytes {
                break;
            }
        }
        self.clock_cursor = if self.entries.is_empty() { 0 } else { visited };
        evicted
    }

    /// Resolve a `RevealQuery` against cached hints, cross-checking `backend`'s in-RAM
    /// directory when assembling descendant summaries so partial hints never lose siblings.
    fn resolve_query<B: MerkleSlabBackend>(
        &mut self,
        query: &RevealQuery,
        backend: &B,
    ) -> HintResolution {
        if self.entries.is_empty() {
            return HintResolution::Miss;
        }

        // 1. Exact prefix match.
        let exact_key = SlabDirKey {
            scope_key: query.scope_key,
            prefix: query.prefix,
        };
        if let Some(entry) = self.entries.get_mut(&exact_key) {
            entry.clock_ref = true;
            self.hits += 1;
            let leaves = entry
                .summary
                .leaves
                .iter()
                .copied()
                .filter(|(k, _)| query.prefix.matches_h256(k))
                .collect();
            return HintResolution::Hit(leaves);
        }

        // 2. Covering ancestor prefix match.
        let mut plen = query.prefix.len();
        while plen > 0 {
            plen -= 1;
            let anc_key = SlabDirKey {
                scope_key: query.scope_key,
                prefix: query.prefix.truncate(plen),
            };
            if let Some(entry) = self.entries.get_mut(&anc_key) {
                entry.clock_ref = true;
                self.hits += 1;
                let leaves = entry
                    .summary
                    .leaves
                    .iter()
                    .copied()
                    .filter(|(k, _)| query.prefix.matches_h256(k))
                    .collect();
                return HintResolution::Hit(leaves);
            }
        }

        // 3. Descendant summaries under (scope_key, prefix).
        let matched_keys: Vec<SlabDirKey> = self
            .entries
            .range(exact_key..)
            .take_while(|(k, _)| {
                k.scope_key == query.scope_key && k.prefix.starts_with(&query.prefix)
            })
            .map(|(k, _)| *k)
            .collect();
        if matched_keys.is_empty() {
            return HintResolution::Miss;
        }

        let disk_prefixes: Vec<PrefixNibbles> = backend
            .list_scope_entries(&query.scope_key)
            .into_iter()
            .filter_map(|(p, _)| {
                if p.starts_with(&query.prefix) {
                    Some(p)
                } else {
                    None
                }
            })
            .collect();

        if disk_prefixes.is_empty() {
            // Pure co-located mode (nothing persisted under this prefix in merkle_slab):
            // cached descendant summaries are authoritative.
            let mut leaves = Vec::new();
            for ck in matched_keys {
                if let Some(entry) = self.entries.get_mut(&ck) {
                    entry.clock_ref = true;
                    for &(k, v) in &entry.summary.leaves {
                        if query.prefix.matches_h256(&k) {
                            leaves.push((k, v));
                        }
                    }
                }
            }
            leaves.sort_by_key(|(k, _)| *k);
            leaves.dedup_by_key(|(k, _)| *k);
            self.hits += 1;
            return HintResolution::Hit(leaves);
        }

        // Check coverage of every on-disk prefix beneath query.prefix.
        let mut missing_queries = Vec::new();
        let mut used_cached: BTreeSet<SlabDirKey> = BTreeSet::new();
        for dp in disk_prefixes {
            let mut covered = false;
            for &ck in &matched_keys {
                if dp.starts_with(&ck.prefix) {
                    used_cached.insert(ck);
                    covered = true;
                }
            }
            if !covered {
                missing_queries.push(RevealQuery {
                    scope_key: query.scope_key,
                    prefix: dp,
                });
            }
        }

        if used_cached.is_empty() {
            return HintResolution::Miss;
        }

        let mut cached_leaves = Vec::new();
        for ck in used_cached {
            if let Some(entry) = self.entries.get_mut(&ck) {
                entry.clock_ref = true;
                for &(k, v) in &entry.summary.leaves {
                    if query.prefix.matches_h256(&k) {
                        cached_leaves.push((k, v));
                    }
                }
            }
        }
        cached_leaves.sort_by_key(|(k, _)| *k);
        cached_leaves.dedup_by_key(|(k, _)| *k);
        self.hits += 1;

        if missing_queries.is_empty() {
            HintResolution::Hit(cached_leaves)
        } else {
            HintResolution::Partial {
                cached_leaves,
                missing_queries,
            }
        }
    }

    /// Borrow a scoped `tempodb_r3::RevealProvider` view backed strictly by this RAM cache
    /// so `ParallelR3` / `R3Shard` can reveal blinded nodes with ZERO disk I/O.
    pub fn scoped_provider(&mut self, scope_key: [u8; 32]) -> ScopedRevealCacheProvider<'_> {
        ScopedRevealCacheProvider {
            scope_key,
            cache: self,
        }
    }
}

impl CoLocatedRevealProvider for CoLocatedRevealCache {
    fn lookup_reveal_hint(&mut self, query: &RevealQuery) -> Option<Vec<(H256, LeafVal)>> {
        if self.entries.is_empty() {
            return None;
        }

        let exact_key = SlabDirKey {
            scope_key: query.scope_key,
            prefix: query.prefix,
        };
        if let Some(entry) = self.entries.get_mut(&exact_key) {
            entry.clock_ref = true;
            self.hits += 1;
            return Some(
                entry
                    .summary
                    .leaves
                    .iter()
                    .copied()
                    .filter(|(k, _)| query.prefix.matches_h256(k))
                    .collect(),
            );
        }

        let mut plen = query.prefix.len();
        while plen > 0 {
            plen -= 1;
            let anc_key = SlabDirKey {
                scope_key: query.scope_key,
                prefix: query.prefix.truncate(plen),
            };
            if let Some(entry) = self.entries.get_mut(&anc_key) {
                entry.clock_ref = true;
                self.hits += 1;
                return Some(
                    entry
                        .summary
                        .leaves
                        .iter()
                        .copied()
                        .filter(|(k, _)| query.prefix.matches_h256(k))
                        .collect(),
                );
            }
        }

        let matched_keys: Vec<SlabDirKey> = self
            .entries
            .range(exact_key..)
            .take_while(|(k, _)| {
                k.scope_key == query.scope_key && k.prefix.starts_with(&query.prefix)
            })
            .map(|(k, _)| *k)
            .collect();
        if matched_keys.is_empty() {
            return None;
        }

        let mut leaves = Vec::new();
        for ck in matched_keys {
            if let Some(entry) = self.entries.get_mut(&ck) {
                entry.clock_ref = true;
                for &(k, v) in &entry.summary.leaves {
                    if query.prefix.matches_h256(&k) {
                        leaves.push((k, v));
                    }
                }
            }
        }
        leaves.sort_by_key(|(k, _)| *k);
        leaves.dedup_by_key(|(k, _)| *k);
        self.hits += 1;
        Some(leaves)
    }
}

/// Scoped `tempodb_r3::RevealProvider` adapter over `CoLocatedRevealCache` for direct use
/// with `ParallelR3` / `R3Shard` (zero disk I/O).
#[derive(Debug)]
pub struct ScopedRevealCacheProvider<'a> {
    scope_key: [u8; 32],
    cache: &'a mut CoLocatedRevealCache,
}

impl RevealProvider for ScopedRevealCacheProvider<'_> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        let pref = PrefixNibbles::from_slice(prefix)?;
        let query = RevealQuery {
            scope_key: self.scope_key,
            prefix: pref,
        };
        let leaves = self
            .cache
            .lookup_reveal_hint(&query)
            .ok_or(Error::NotFound)?;
        for item in leaves {
            out.push(item)?;
        }
        Ok(())
    }
}

/// Reveal provider serving `R3Shard::materialize_blinded` directly from already
/// pre-loaded resident buckets or co-located reveal hints (zero extra disk I/O during
/// `R3Shard::upsert`).
struct BucketReveal<'a, B: MerkleSlabBackend> {
    scope_key: [u8; 32],
    buckets: &'a [AccountBucket; 256],
    reveal_cache: &'a mut CoLocatedRevealCache,
    backend: &'a mut B,
}

impl<B: MerkleSlabBackend> RevealProvider for BucketReveal<'_, B> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        let pref = PrefixNibbles::from_slice(prefix)?;
        let (lo, hi) = prefix_h256_bounds(prefix);
        if prefix.len() >= 2 {
            let idx = ((prefix[0] as usize) << 4) | (prefix[1] as usize);
            if let AccountBucket::Resident { leaves, .. } = &self.buckets[idx] {
                for (&k, &v) in leaves.range(lo..=hi) {
                    out.push((k, v))?;
                }
                return Ok(());
            }
        } else if prefix.len() == 1 {
            let n0 = prefix[0] as usize;
            let mut all_resident = true;
            for n1 in 0..16 {
                if matches!(self.buckets[(n0 << 4) | n1], AccountBucket::Blinded { .. }) {
                    all_resident = false;
                    break;
                }
            }
            if all_resident {
                for n1 in 0..16 {
                    if let AccountBucket::Resident { leaves, .. } = &self.buckets[(n0 << 4) | n1] {
                        for (&k, &v) in leaves.range(lo..=hi) {
                            out.push((k, v))?;
                        }
                    }
                }
                return Ok(());
            }
        }
        // Check co-located reveal cache before touching merkle_slab disk backend.
        let query = RevealQuery {
            scope_key: self.scope_key,
            prefix: pref,
        };
        if let HintResolution::Hit(items) = self.reveal_cache.resolve_query(&query, self.backend) {
            for item in items {
                out.push(item)?;
            }
            return Ok(());
        }
        // Fallback safety net if a prefix was not pre-loaded by reveal_batch or hints.
        let res = self.backend.read_batch(&[query])?;
        if let Some(items) = res.into_iter().next() {
            for item in items {
                out.push(item)?;
            }
        }
        Ok(())
    }
}

/// Lock-free per-shard reveal provider reading strictly from one resident `StorageBucket`
/// in O(log N + K) so all 16 storage shards can upsert + hash in parallel on `WorkerPool`.
struct SingleSlotBucketReveal<'a>(&'a StorageBucket);

impl RevealProvider for SingleSlotBucketReveal<'_> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        if let StorageBucket::Resident { leaves, .. } = self.0 {
            let (lo, hi) = prefix_h256_bounds(prefix);
            for (&k, &sv) in leaves.range(lo..=hi) {
                out.push((k, sv.to_leaf_val()))?;
            }
        }
        Ok(())
    }
}

/// Lock-free per-shard reveal provider reading strictly from one account shard's 16
/// two-nibble buckets in O(log N + K) for 16-shard parallel account upsert + hash.
struct SingleAccountShardReveal<'a>(&'a [AccountBucket]);

impl RevealProvider for SingleAccountShardReveal<'_> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        let (lo, hi) = prefix_h256_bounds(prefix);
        if prefix.len() >= 2 {
            let n1 = (prefix[1] & 0x0f) as usize;
            match &self.0[n1] {
                AccountBucket::Resident { leaves, .. } => {
                    for (&k, &v) in leaves.range(lo..=hi) {
                        out.push((k, v))?;
                    }
                    Ok(())
                }
                AccountBucket::Empty => Ok(()),
                AccountBucket::Blinded { .. } => Err(Error::NotFound),
            }
        } else {
            for b in self.0 {
                match b {
                    AccountBucket::Resident { leaves, .. } => {
                        for (&k, &v) in leaves.range(lo..=hi) {
                            out.push((k, v))?;
                        }
                    }
                    AccountBucket::Empty => {}
                    AccountBucket::Blinded { .. } => return Err(Error::NotFound),
                }
            }
            Ok(())
        }
    }
}

struct StorageBucketReveal<'a, B: MerkleSlabBackend> {
    scope_key: [u8; 32],
    buckets: &'a [StorageBucket; 16],
    reveal_cache: &'a mut CoLocatedRevealCache,
    backend: &'a mut B,
}

impl<B: MerkleSlabBackend> RevealProvider for StorageBucketReveal<'_, B> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        let pref = PrefixNibbles::from_slice(prefix)?;
        if !prefix.is_empty() {
            let n0 = prefix[0] as usize;
            if let StorageBucket::Resident { leaves, .. } = &self.buckets[n0] {
                let (lo, hi) = prefix_h256_bounds(prefix);
                for (&k, &sv) in leaves.range(lo..=hi) {
                    out.push((k, sv.to_leaf_val()))?;
                }
                return Ok(());
            }
        }
        let query = RevealQuery {
            scope_key: self.scope_key,
            prefix: pref,
        };
        if let HintResolution::Hit(items) = self.reveal_cache.resolve_query(&query, self.backend) {
            for item in items {
                out.push(item)?;
            }
            return Ok(());
        }
        let res = self.backend.read_batch(&[query])?;
        if let Some(items) = res.into_iter().next() {
            for item in items {
                out.push(item)?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// Coalesced Block Delta (internal deduplicated representation)
// ============================================================================

#[derive(Debug, Default)]
struct CoalescedDelta {
    destroyed: HashSet<H256>,
    /// Hashed address -> Option<Account> (last write wins).
    accounts: HashMap<H256, Option<Account>>,
    /// Flat per-account deduplicated storage mutations: `(hashed_addr, Vec<(hashed_slot, val)>)`.
    /// `U256::ZERO` means delete. Zero inner HashMaps / zero SipHash on the direct flat fast path.
    storage: Vec<(H256, Vec<(H256, U256)>)>,
}

impl CoalescedDelta {
    fn from_state_delta(delta: &StateDelta) -> Result<Self> {
        let mut out = Self {
            destroyed: HashSet::with_capacity(delta.destroyed_accounts.len()),
            accounts: HashMap::with_capacity(delta.accounts.len()),
            storage: Vec::new(),
        };
        for addr in &delta.destroyed_accounts {
            let h = keccak256(addr.as_bytes());
            out.destroyed.insert(h);
        }
        for (addr, acc_opt) in &delta.accounts {
            let h = keccak256(addr.as_bytes());
            out.accounts.insert(h, *acc_opt);
        }
        if !delta.storage.is_empty() {
            let mut addr_hash_cache: HashMap<Address, H256> = HashMap::new();
            let mut map: HashMap<H256, HashMap<H256, U256>> = HashMap::new();
            for (addr, slot, val) in &delta.storage {
                let ha = *addr_hash_cache
                    .entry(*addr)
                    .or_insert_with(|| keccak256(addr.as_bytes()));
                let hs = keccak256(slot.as_be_bytes());
                map.entry(ha).or_default().insert(hs, *val);
            }
            out.storage = map
                .into_iter()
                .map(|(ha, m)| (ha, m.into_iter().collect()))
                .collect();
        }
        Ok(out)
    }

    fn from_hashed_delta(delta: &HashedStateDelta) -> Result<Self> {
        let mut out = Self {
            destroyed: HashSet::with_capacity(delta.destroyed_accounts.len()),
            accounts: HashMap::with_capacity(delta.accounts.len()),
            storage: Vec::new(),
        };
        for &h in &delta.destroyed_accounts {
            out.destroyed.insert(h);
        }
        for &(h, acc_opt) in &delta.accounts {
            out.accounts.insert(h, acc_opt);
        }
        if !delta.storage.is_empty() {
            let mut map: HashMap<H256, HashMap<H256, U256>> = HashMap::new();
            for &(ha, hs, val) in &delta.storage {
                map.entry(ha).or_default().insert(hs, val);
            }
            out.storage = map
                .into_iter()
                .map(|(ha, m)| (ha, m.into_iter().collect()))
                .collect();
        }
        Ok(out)
    }

    fn all_touched_accounts(&self) -> Vec<H256> {
        let cap = self.destroyed.len() + self.accounts.len() + self.storage.len();
        let mut seen = HashSet::with_capacity(cap);
        let mut out = Vec::with_capacity(cap);
        for &h in &self.destroyed {
            if seen.insert(h) {
                out.push(h);
            }
        }
        for &h in self.accounts.keys() {
            if seen.insert(h) {
                out.push(h);
            }
        }
        for (h, _) in &self.storage {
            if seen.insert(*h) {
                out.push(*h);
            }
        }
        out
    }
}

// ============================================================================
// EvmdbTrie
// ============================================================================

/// Production Ethereum MPT state trie with bounded-RAM CLOCK re-blinding,
/// flat on-disk Merkle summary slabs, batched O_DIRECT cold reveals, and
/// 16-shard parallel AVX-512F Keccak-256 hashing via `WorkerPool`.
pub struct EvmdbTrie<B: MerkleSlabBackend> {
    config: EvmdbTrieConfig,
    backend: B,
    reveal_cache: CoLocatedRevealCache,
    pool: WorkerPool,
    /// 16 top-level account trie shards (`R3Shard`), individually evictable to 32-byte stubs.
    account_shards: [AccountShardSlot; 16],
    /// 256 two-nibble account subtree buckets for fine-grained CLOCK eviction and slab persistence.
    account_buckets: Box<[AccountBucket; 256]>,
    /// Per-account storage tries (either resident or 32-byte blinded hash stubs).
    storage_tries: HashMap<H256, StorageTrieEntry>,
    /// Reusable 16-shard `ParallelR3` engine for hashing small/medium storage tries.
    storage_r3_scratch: ParallelR3,
    /// Pending durable tombstones for emptied account buckets (index 0..256).
    pending_account_tombstones: BTreeSet<u8>,
    /// Pending durable tombstones for emptied/selfdestructed storage tries.
    pending_storage_tombstones: BTreeSet<H256>,
    /// Cached canonical account trie state root.
    cached_state_root: H256,
    state_root_dirty: bool,
    /// Monotonic epoch incremented per commit for CLOCK pinning.
    current_epoch: Epoch,
    /// Persistent CLOCK hands.
    account_clock_hand: usize,
    shard_clock_hand: usize,
    storage_clock_cursor: usize,
    /// Cumulative counters.
    subtrees_evicted: u64,
    storage_tries_evicted: u64,
    account_shards_evicted: u64,
    cold_reveal_batches: u64,
    cold_reveal_queries: u64,
    cumulative_r3_stats: R3Stats,
}

impl<B: MerkleSlabBackend> core::fmt::Debug for EvmdbTrie<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EvmdbTrie")
            .field("config", &self.config)
            .field("cached_state_root", &self.cached_state_root)
            .field("current_epoch", &self.current_epoch)
            .field("resident_ram_bytes", &self.resident_ram_bytes())
            .field("storage_tries_len", &self.storage_tries.len())
            .finish()
    }
}

impl<B: MerkleSlabBackend> EvmdbTrie<B> {
    /// Construct a fresh empty `EvmdbTrie` backed by `backend`.
    pub fn new(config: EvmdbTrieConfig, backend: B) -> Result<Self> {
        if config.max_ram_bytes == 0 {
            return Err(Error::InvalidConfig("max_ram_bytes must be > 0"));
        }
        let nodes_per_shard = config.nodes_per_shard.max(64);
        let worker_threads = config.worker_threads.max(1);
        let cfg = EvmdbTrieConfig {
            nodes_per_shard,
            worker_threads,
            large_storage_threshold: config.large_storage_threshold.max(32),
            ..config
        };

        let account_shards = core::array::from_fn(|_| AccountShardSlot::Empty);
        let account_buckets = Box::new(core::array::from_fn(|_| AccountBucket::Empty));

        Ok(Self {
            config: cfg,
            backend,
            reveal_cache: CoLocatedRevealCache::new(),
            pool: WorkerPool::new(worker_threads),
            account_shards,
            account_buckets,
            storage_tries: HashMap::new(),
            storage_r3_scratch: ParallelR3::new_auto_grow(64),
            pending_account_tombstones: BTreeSet::new(),
            pending_storage_tombstones: BTreeSet::new(),
            cached_state_root: EMPTY_ROOT_HASH,
            state_root_dirty: false,
            current_epoch: 0,
            account_clock_hand: 0,
            shard_clock_hand: 0,
            storage_clock_cursor: 0,
            subtrees_evicted: 0,
            storage_tries_evicted: 0,
            account_shards_evicted: 0,
            cold_reveal_batches: 0,
            cold_reveal_queries: 0,
            cumulative_r3_stats: R3Stats::default(),
        })
    }

    /// Reopen a cold `EvmdbTrie` from an already-opened `MerkleSlabBackend` and
    /// `SlabCheckpointMeta` without scanning any leaf records (reads only slab footers).
    pub fn reopen_with_backend(
        config: EvmdbTrieConfig,
        backend: B,
        meta: &SlabCheckpointMeta,
    ) -> Result<Self> {
        let mut trie = Self::new(config, backend)?;
        trie.current_epoch = meta.block_num;
        trie.cached_state_root = meta.state_root;
        trie.state_root_dirty = false;

        // Restore all 16 account shards as 32-byte blinded stubs (zero leaf reads!).
        for s in 0..16usize {
            if (meta.shard_present_mask & (1u16 << s)) != 0 {
                trie.account_shards[s] = AccountShardSlot::ColdBlinded {
                    root_hash: meta.shard_roots[s],
                };
            }
        }

        // Populate blinded bucket and storage stubs purely from the compact DRAM directory
        // (which was rebuilt strictly from slab footers).
        let entries = trie.backend.all_dir_entries();
        let mut storage_max_slab: HashMap<H256, u32> = HashMap::new();
        for (dir_key, loc) in entries {
            if dir_key.scope_key == ACCOUNT_SCOPE_KEY {
                if dir_key.prefix.len() == 2 {
                    let idx = ((dir_key.prefix.nibble(0) as usize) << 4)
                        | (dir_key.prefix.nibble(1) as usize);
                    trie.account_buckets[idx] = AccountBucket::Blinded {
                        leaf_count: loc.leaf_count,
                    };
                }
            } else {
                let ha = H256(dir_key.scope_key);
                match trie.storage_tries.get_mut(&ha) {
                    Some(StorageTrieEntry::Blinded {
                        storage_root,
                        leaf_count,
                    }) => {
                        let prev_slab = storage_max_slab.get(&ha).copied().unwrap_or(0);
                        if loc.slab_id >= prev_slab {
                            *storage_root = loc.root_hash;
                            storage_max_slab.insert(ha, loc.slab_id);
                        }
                        *leaf_count = leaf_count.saturating_add(loc.leaf_count);
                    }
                    _ => {
                        storage_max_slab.insert(ha, loc.slab_id);
                        trie.storage_tries.insert(
                            ha,
                            StorageTrieEntry::Blinded {
                                storage_root: loc.root_hash,
                                leaf_count: loc.leaf_count,
                            },
                        );
                    }
                }
            }
        }

        Ok(trie)
    }

    #[inline]
    pub fn config(&self) -> EvmdbTrieConfig {
        self.config
    }

    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Pre-populate co-located `SubtreeSummary` reveal hints read alongside leaf state
    /// from 4 KiB radix pages so subsequent reveals consume them from RAM with ZERO
    /// additional disk reads to `MerkleSlabBackend`.
    ///
    /// Each `SubtreeSummary` is indexed by its own `scope_key` (`ACCOUNT_SCOPE_KEY` for
    /// account subtrees, `hashed_address.0` for storage subtrees) and `prefix`.
    /// Cached hints are accounted in `resident_ram_bytes()` and participate cleanly in
    /// bounded-RAM CLOCK eviction (`max_ram_bytes`) and mutation invalidation.
    pub fn prepopulate_reveal_hints(&mut self, hints: &[(H256, Vec<SubtreeSummary>)]) {
        self.reveal_cache.insert_hints(hints);
    }

    /// Clear all cached co-located reveal hints from RAM.
    pub fn clear_reveal_hints(&mut self) {
        self.reveal_cache.clear();
    }

    /// Inspect the co-located reveal hint cache.
    #[inline]
    pub fn reveal_cache(&self) -> &CoLocatedRevealCache {
        &self.reveal_cache
    }

    /// Mutably access the co-located reveal hint cache.
    #[inline]
    pub fn reveal_cache_mut(&mut self) -> &mut CoLocatedRevealCache {
        &mut self.reveal_cache
    }

    #[inline]
    pub fn cached_state_root(&self) -> H256 {
        self.cached_state_root
    }

    /// Current logical resident RAM bytes across account trie, resident storage tries,
    /// and pre-populated co-located reveal hints.
    pub fn resident_ram_bytes(&self) -> usize {
        let mut bytes = self.reveal_cache.ram_bytes();
        for slot in &self.account_shards {
            if let AccountShardSlot::Live(sh) = slot {
                bytes += LIVE_SHARD_BASE_RAM_BYTES + sh.live_ram_bytes();
            }
        }
        for b in self.account_buckets.iter() {
            bytes += b.ram_bytes();
        }
        for st in self.storage_tries.values() {
            bytes += st.ram_bytes();
        }
        bytes
    }

    /// Snapshot of live trie and slab telemetry.
    pub fn stats(&self) -> EvmdbTrieStats {
        let mut account_live_shards = 0usize;
        let mut account_blinded_shards = 0usize;
        let mut r3_stats = self.cumulative_r3_stats;
        for slot in &self.account_shards {
            match slot {
                AccountShardSlot::Live(sh) => {
                    account_live_shards += 1;
                    add_r3_stats(&mut r3_stats, sh.stats);
                }
                AccountShardSlot::ColdBlinded { .. } => {
                    account_blinded_shards += 1;
                }
                AccountShardSlot::Empty => {}
            }
        }
        add_r3_stats(&mut r3_stats, self.storage_r3_scratch.total_stats());

        let mut account_resident_buckets = 0usize;
        let mut account_blinded_buckets = 0usize;
        for b in self.account_buckets.iter() {
            match b {
                AccountBucket::Resident { leaves, .. } if !leaves.is_empty() => {
                    account_resident_buckets += 1;
                }
                AccountBucket::Blinded { leaf_count } if *leaf_count > 0 => {
                    account_blinded_buckets += 1;
                }
                _ => {}
            }
        }

        let mut storage_resident_tries = 0usize;
        let mut storage_blinded_tries = 0usize;
        for st in self.storage_tries.values() {
            match st {
                StorageTrieEntry::Blinded { .. } => storage_blinded_tries += 1,
                StorageTrieEntry::ResidentSmall { .. } => storage_resident_tries += 1,
                StorageTrieEntry::ResidentLarge { r3, .. } => {
                    storage_resident_tries += 1;
                    add_r3_stats(&mut r3_stats, r3.total_stats());
                }
            }
        }

        EvmdbTrieStats {
            resident_ram_bytes: self.resident_ram_bytes(),
            max_ram_bytes: self.config.max_ram_bytes,
            account_live_shards,
            account_blinded_shards,
            account_resident_buckets,
            account_blinded_buckets,
            storage_resident_tries,
            storage_blinded_tries,
            subtrees_evicted: self.subtrees_evicted,
            storage_tries_evicted: self.storage_tries_evicted,
            account_shards_evicted: self.account_shards_evicted,
            cold_reveal_batches: self.cold_reveal_batches,
            cold_reveal_queries: self.cold_reveal_queries,
            reveal_cache_ram_bytes: self.reveal_cache.ram_bytes(),
            reveal_cache_entries: self.reveal_cache.len(),
            reveal_cache_hits: self.reveal_cache.hits(),
            reveal_cache_evictions: self.reveal_cache.evictions(),
            r3_stats,
            slab_stats: self.backend.stats(),
        }
    }

    /// Collect all missing blinded paths touched by `delta` across BOTH accounts and
    /// storages and load them in ONE batched O_DIRECT read via `MerkleSlabBackend::read_batch`.
    pub fn reveal_batch(&mut self, delta: &StateDelta) -> Result<usize> {
        let coalesced = CoalescedDelta::from_state_delta(delta)?;
        let touched = coalesced.all_touched_accounts();
        self.reveal_batch_coalesced(&coalesced, &touched, false)
    }

    /// Collect all missing blinded paths touched by a pre-hashed `HashedStateDelta`
    /// and load them in ONE batched O_DIRECT read.
    pub fn reveal_hashed_batch(&mut self, delta: &HashedStateDelta) -> Result<usize> {
        let coalesced = CoalescedDelta::from_hashed_delta(delta)?;
        let touched = coalesced.all_touched_accounts();
        self.reveal_batch_coalesced(&coalesced, &touched, false)
    }

    /// Internal batched reveal supporting optional undo capture (which also reveals
    /// storage tries about to be wiped by selfdestruct so rollback can restore them).
    fn reveal_batch_coalesced(
        &mut self,
        coalesced: &CoalescedDelta,
        touched_accounts: &[H256],
        need_undo: bool,
    ) -> Result<usize> {
        if touched_accounts.is_empty() {
            return Ok(0);
        }

        // Categorize needed reveals so every single one lands in ONE read_batch call.
        let mut cold_shards_to_hydrate: BTreeSet<u8> = BTreeSet::new();
        let mut account_buckets_to_reveal: BTreeSet<u8> = BTreeSet::new();
        let mut blinded_storages_to_reveal: BTreeSet<H256> = BTreeSet::new();
        let mut large_storage_buckets_to_reveal: BTreeSet<(H256, u8)> = BTreeSet::new();

        for &ha in touched_accounts {
            let n0 = ha.nibble(0);
            let n1 = ha.nibble(1);
            let bidx = (n0 << 4) | n1;

            match &self.account_shards[n0 as usize] {
                AccountShardSlot::ColdBlinded { .. } => {
                    cold_shards_to_hydrate.insert(n0);
                }
                AccountShardSlot::Live(_) => {
                    if matches!(
                        self.account_buckets[bidx as usize],
                        AccountBucket::Blinded { .. }
                    ) {
                        account_buckets_to_reveal.insert(bidx);
                    }
                    // If this account may be deleted, check whether shard n0 could collapse
                    // to a sole remaining blinded sibling bucket.
                    let is_delete = coalesced.destroyed.contains(&ha)
                        || matches!(coalesced.accounts.get(&ha), Some(None));
                    if is_delete {
                        let base = (n0 as usize) << 4;
                        let non_empty_count = (0..16usize)
                            .filter(|&j| self.account_buckets[base + j].is_non_empty())
                            .count();
                        if non_empty_count <= 2 {
                            for j in 0..16usize {
                                if matches!(
                                    self.account_buckets[base + j],
                                    AccountBucket::Blinded { .. }
                                ) {
                                    account_buckets_to_reveal.insert((base + j) as u8);
                                }
                            }
                        }
                    }
                }
                AccountShardSlot::Empty => {}
            }
        }

        // Storage tries needing reveal:
        // 1. Any storage trie with slot writes (unless wiped by selfdestruct first without needing undo).
        for (ha, slots) in &coalesced.storage {
            let ha = *ha;
            let wiped_first = coalesced.destroyed.contains(&ha);
            if wiped_first && !need_undo {
                continue;
            }
            match self.storage_tries.get(&ha) {
                Some(StorageTrieEntry::Blinded { .. }) => {
                    blinded_storages_to_reveal.insert(ha);
                }
                Some(StorageTrieEntry::ResidentLarge { buckets, .. }) => {
                    if wiped_first && need_undo {
                        // Need all blinded buckets to record full undo before wipe.
                        for (nib, b) in buckets.iter().enumerate() {
                            if matches!(b, StorageBucket::Blinded { .. }) {
                                large_storage_buckets_to_reveal.insert((ha, nib as u8));
                            }
                        }
                    } else {
                        for &(hs, val) in slots {
                            let sn0 = hs.nibble(0);
                            if matches!(buckets[sn0 as usize], StorageBucket::Blinded { .. }) {
                                large_storage_buckets_to_reveal.insert((ha, sn0));
                            }
                            if val.is_zero() {
                                // Check for branch collapse on delete.
                                let non_empty = buckets
                                    .iter()
                                    .filter(|b| !matches!(b, StorageBucket::Empty))
                                    .count();
                                if non_empty <= 2 {
                                    for (nib, b) in buckets.iter().enumerate() {
                                        if matches!(b, StorageBucket::Blinded { .. }) {
                                            large_storage_buckets_to_reveal.insert((ha, nib as u8));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 2. Selfdestructed accounts when need_undo is true (must capture old slots before wiping).
        if need_undo {
            for &ha in &coalesced.destroyed {
                match self.storage_tries.get(&ha) {
                    Some(StorageTrieEntry::Blinded { .. }) => {
                        blinded_storages_to_reveal.insert(ha);
                    }
                    Some(StorageTrieEntry::ResidentLarge { buckets, .. }) => {
                        for (nib, b) in buckets.iter().enumerate() {
                            if matches!(b, StorageBucket::Blinded { .. }) {
                                large_storage_buckets_to_reveal.insert((ha, nib as u8));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Build unified RevealQuery batch.
        #[derive(Clone, Copy)]
        enum QueryTag {
            ColdAccountShard(u8),
            AccountBucket(u8),
            BlindedStorage(H256),
            LargeStorageBucket(H256, u8),
        }

        let mut queries: Vec<RevealQuery> = Vec::new();
        let mut tags: Vec<QueryTag> = Vec::new();

        for &n0 in &cold_shards_to_hydrate {
            queries.push(RevealQuery {
                scope_key: ACCOUNT_SCOPE_KEY,
                prefix: PrefixNibbles::from_one_nibble(n0),
            });
            tags.push(QueryTag::ColdAccountShard(n0));
        }
        for &bidx in &account_buckets_to_reveal {
            let n0 = bidx >> 4;
            if cold_shards_to_hydrate.contains(&n0) {
                continue;
            }
            let n1 = bidx & 0x0f;
            queries.push(RevealQuery {
                scope_key: ACCOUNT_SCOPE_KEY,
                prefix: PrefixNibbles::from_two_nibbles(n0, n1),
            });
            tags.push(QueryTag::AccountBucket(bidx));
        }
        for &ha in &blinded_storages_to_reveal {
            queries.push(RevealQuery {
                scope_key: ha.0,
                prefix: PrefixNibbles::EMPTY,
            });
            tags.push(QueryTag::BlindedStorage(ha));
        }
        for &(ha, sn0) in &large_storage_buckets_to_reveal {
            queries.push(RevealQuery {
                scope_key: ha.0,
                prefix: PrefixNibbles::from_one_nibble(sn0),
            });
            tags.push(QueryTag::LargeStorageBucket(ha, sn0));
        }

        if queries.is_empty() {
            return Ok(0);
        }

        // Consume co-located reveal hints from RAM first; only remaining misses hit merkle_slab
        // in ONE batched O_DIRECT read across accounts + storages!
        let revealed = self.read_batch_with_hints(&queries, true)?;

        let epoch = self.current_epoch;
        for (tag, leaves) in tags.into_iter().zip(revealed) {
            match tag {
                QueryTag::ColdAccountShard(n0) => {
                    self.hydrate_cold_account_shard(n0, leaves, epoch)?;
                }
                QueryTag::AccountBucket(bidx) => {
                    let mut map = BTreeMap::new();
                    for (k, v) in leaves {
                        map.insert(k, v);
                    }
                    self.account_buckets[bidx as usize] = if map.is_empty() {
                        AccountBucket::Empty
                    } else {
                        AccountBucket::Resident {
                            leaves: map,
                            dirty_for_slab: false,
                            clock_ref: true,
                            last_epoch: epoch,
                        }
                    };
                }
                QueryTag::BlindedStorage(ha) => {
                    self.hydrate_blinded_storage(ha, leaves, epoch)?;
                }
                QueryTag::LargeStorageBucket(ha, sn0) => {
                    if let Some(StorageTrieEntry::ResidentLarge { buckets, .. }) =
                        self.storage_tries.get_mut(&ha)
                    {
                        let mut map = BTreeMap::new();
                        for (k, v) in leaves {
                            map.insert(k, SlotVal::from_leaf_val(&v)?);
                        }
                        buckets[sn0 as usize] = if map.is_empty() {
                            StorageBucket::Empty
                        } else {
                            StorageBucket::Resident {
                                leaves: map,
                                dirty_for_slab: false,
                                clock_ref: true,
                            }
                        };
                    }
                }
            }
        }

        Ok(queries.len())
    }

    /// Resolve `queries` from pre-populated co-located reveal hints in RAM first,
    /// falling back to ONE batched `backend.read_batch` call strictly for cache misses.
    fn read_batch_with_hints(
        &mut self,
        queries: &[RevealQuery],
        count_cold_stats: bool,
    ) -> Result<Vec<Vec<(H256, LeafVal)>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }

        let mut results: Vec<Vec<(H256, LeafVal)>> = vec![Vec::new(); queries.len()];
        let mut disk_queries: Vec<RevealQuery> = Vec::new();
        let mut disk_targets: Vec<usize> = Vec::new();

        for (i, q) in queries.iter().enumerate() {
            match self.reveal_cache.resolve_query(q, &self.backend) {
                HintResolution::Hit(leaves) => {
                    results[i] = leaves;
                }
                HintResolution::Partial {
                    cached_leaves,
                    missing_queries,
                } => {
                    results[i] = cached_leaves;
                    for mq in missing_queries {
                        disk_queries.push(mq);
                        disk_targets.push(i);
                    }
                }
                HintResolution::Miss => {
                    disk_queries.push(*q);
                    disk_targets.push(i);
                }
            }
        }

        if !disk_queries.is_empty() {
            let disk_results = self.backend.read_batch(&disk_queries)?;
            if count_cold_stats {
                self.cold_reveal_batches += 1;
                self.cold_reveal_queries += disk_queries.len() as u64;
            }
            for (target_idx, leaves) in disk_targets.into_iter().zip(disk_results) {
                let dst = &mut results[target_idx];
                if dst.is_empty() {
                    *dst = leaves;
                } else {
                    dst.extend(leaves);
                    dst.sort_by_key(|(k, _)| *k);
                    dst.dedup_by_key(|(k, _)| *k);
                }
            }
        }

        Ok(results)
    }

    fn hydrate_cold_account_shard(
        &mut self,
        n0: u8,
        leaves: Vec<(H256, LeafVal)>,
        epoch: Epoch,
    ) -> Result<()> {
        let expected_hash = match self.account_shards[n0 as usize] {
            AccountShardSlot::ColdBlinded { root_hash } => root_hash,
            _ => return Ok(()),
        };

        let init_cap = (leaves.len() / 2 + 64).clamp(256, 8192);
        let mut shard = R3Shard::new_auto_grow(n0, init_cap);
        let mut noop = NoopReveal;

        // Partition revealed leaves into the 16 two-nibble buckets of shard n0.
        let base = (n0 as usize) << 4;
        let mut per_bucket: [BTreeMap<H256, LeafVal>; 16] =
            core::array::from_fn(|_| BTreeMap::new());
        for (k, v) in leaves {
            shard.upsert(&k, v, 1, epoch, &mut noop)?;
            let n1 = k.nibble(1) as usize;
            per_bucket[n1].insert(k, v);
        }

        let got_hash = shard.compute_root()?;
        if got_hash != expected_hash {
            return Err(Error::RootMismatch {
                expected: expected_hash.0,
                actual: got_hash.0,
            });
        }

        for (n1, map) in per_bucket.into_iter().enumerate() {
            self.account_buckets[base + n1] = if map.is_empty() {
                AccountBucket::Empty
            } else {
                AccountBucket::Resident {
                    leaves: map,
                    dirty_for_slab: false,
                    clock_ref: true,
                    last_epoch: epoch,
                }
            };
        }
        self.account_shards[n0 as usize] = AccountShardSlot::Live(Box::new(shard));
        Ok(())
    }

    fn hydrate_blinded_storage(
        &mut self,
        ha: H256,
        leaves: Vec<(H256, LeafVal)>,
        epoch: Epoch,
    ) -> Result<()> {
        let expected_root = match self.storage_tries.get(&ha) {
            Some(StorageTrieEntry::Blinded { storage_root, .. }) => *storage_root,
            _ => return Ok(()),
        };

        if leaves.len() >= self.config.large_storage_threshold {
            // Do NOT preallocate `leaves.len() / 4 + 64` per shard: StaticSlab auto-grows
            // smoothly per shard only as needed so cold blinded subtries use tiny RAM!
            let init_cap = (leaves.len() / 32).clamp(256, 8192);
            let mut r3 = ParallelR3::new_auto_grow(init_cap);

            let mut shard_leaves: [Vec<(H256, LeafVal)>; 16] = core::array::from_fn(|_| Vec::new());
            let per_shard_est = leaves.len() / 16 + 16;
            for b in &mut shard_leaves {
                b.reserve(per_shard_est);
            }
            for (k, v) in leaves {
                shard_leaves[k.nibble(0) as usize].push((k, v));
            }

            let mut maps: [BTreeMap<H256, SlotVal>; 16] = core::array::from_fn(|_| BTreeMap::new());
            let worker_count = self.pool.num_threads().clamp(1, 16);
            if worker_count > 1 {
                struct SyncPtr<T>(*mut T);
                // SAFETY: WorkerPool assigns strictly disjoint shard indices 0..16.
                unsafe impl<T: Send> Sync for SyncPtr<T> {}
                impl<T> SyncPtr<T> {
                    #[inline]
                    fn ptr(&self) -> *mut T {
                        self.0
                    }
                }

                let mut results: [Result<()>; 16] = core::array::from_fn(|_| Ok(()));
                let shards_ptr = SyncPtr(r3.shards_mut().as_mut_ptr());
                let maps_ptr = SyncPtr(maps.as_mut_ptr());
                let res_ptr = SyncPtr(results.as_mut_ptr());

                self.pool.execute_n(worker_count, |w, nw| {
                    let chunk = 16usize.div_ceil(nw);
                    let base = w * chunk;
                    let end = (base + chunk).min(16);
                    let mut noop = NoopReveal;
                    for (s, batch) in shard_leaves.iter().enumerate().take(end).skip(base) {
                        if batch.is_empty() {
                            continue;
                        }
                        // SAFETY: Index `s` is unique to worker `w` and < 16.
                        let shard = unsafe { &mut *shards_ptr.ptr().add(s) };
                        // SAFETY: Index `s` is unique to worker `w` and < 16.
                        let map = unsafe { &mut *maps_ptr.ptr().add(s) };
                        // SAFETY: Index `s` is unique to worker `w` and < 16.
                        let res = unsafe { &mut *res_ptr.ptr().add(s) };
                        for &(k, v) in batch {
                            if let Err(e) = shard.upsert(&k, v, 1, epoch, &mut noop) {
                                *res = Err(e);
                                break;
                            }
                            match SlotVal::from_leaf_val(&v) {
                                Ok(sv) => {
                                    map.insert(k, sv);
                                }
                                Err(e) => {
                                    *res = Err(e);
                                    break;
                                }
                            }
                        }
                        if res.is_ok()
                            && let Err(e) = shard.compute_root()
                        {
                            *res = Err(e);
                        }
                    }
                });
                for r in results {
                    r?;
                }
            } else {
                let mut noop = NoopReveal;
                for (s, batch) in shard_leaves.iter().enumerate() {
                    if batch.is_empty() {
                        continue;
                    }
                    let shard = &mut r3.shards_mut()[s];
                    for &(k, v) in batch {
                        shard.upsert(&k, v, 1, epoch, &mut noop)?;
                        maps[s].insert(k, SlotVal::from_leaf_val(&v)?);
                    }
                    let _ = shard.compute_root()?;
                }
            }

            let got = r3.finalize_root_after_shards()?;
            if got != expected_root {
                return Err(Error::RootMismatch {
                    expected: expected_root.0,
                    actual: got.0,
                });
            }
            let was_unsharded = self
                .backend
                .lookup_dir(&ha.0, PrefixNibbles::EMPTY)
                .is_some();
            let mut buckets: [StorageBucket; 16] = core::array::from_fn(|_| StorageBucket::Empty);
            for (i, map) in maps.into_iter().enumerate() {
                if !map.is_empty() {
                    buckets[i] = StorageBucket::Resident {
                        leaves: map,
                        dirty_for_slab: was_unsharded,
                        clock_ref: true,
                    };
                }
            }
            self.storage_tries.insert(
                ha,
                StorageTrieEntry::ResidentLarge {
                    r3: Box::new(r3),
                    buckets: Box::new(buckets),
                    storage_root: got,
                    dirty_root: false,
                    clock_ref: true,
                    last_epoch: epoch,
                },
            );
        } else {
            let mut map = BTreeMap::new();
            for (k, v) in leaves {
                map.insert(k, SlotVal::from_leaf_val(&v)?);
            }
            let got = self.hash_small_storage_leaves(&map, epoch)?;
            if got != expected_root {
                return Err(Error::RootMismatch {
                    expected: expected_root.0,
                    actual: got.0,
                });
            }
            self.storage_tries.insert(
                ha,
                StorageTrieEntry::ResidentSmall {
                    leaves: map,
                    storage_root: got,
                    dirty_root: false,
                    dirty_for_slab: false,
                    clock_ref: true,
                    last_epoch: epoch,
                },
            );
        }
        Ok(())
    }

    fn hash_small_storage_leaves(
        &mut self,
        leaves: &BTreeMap<H256, SlotVal>,
        epoch: Epoch,
    ) -> Result<H256> {
        if leaves.is_empty() {
            return Ok(EMPTY_ROOT_HASH);
        }
        self.storage_r3_scratch.clear();
        let mut noop = NoopReveal;
        for (&k, &sv) in leaves {
            self.storage_r3_scratch
                .upsert(&k, sv.to_leaf_val(), epoch, &mut noop)?;
        }
        self.storage_r3_scratch.compute_root_with_pool(&self.pool)
    }

    /// Apply a block `StateDelta`, reveal any touched blinded subtrees in ONE batched
    /// O_DIRECT read, compute the exact Ethereum MPT `state_root` via 16-shard AVX-512F
    /// Keccak-256 + `WorkerPool`, and strictly enforce `max_ram_bytes` via CLOCK eviction.
    pub fn apply_delta(&mut self, block_num: BlockNum, delta: &StateDelta) -> Result<H256> {
        if delta.is_empty() {
            return self.state_root();
        }
        let coalesced = CoalescedDelta::from_state_delta(delta)?;
        let (root, _) = self.apply_coalesced_internal(block_num, &coalesced, false, true)?;
        Ok(root)
    }

    /// Apply a pre-hashed `HashedStateDelta` directly (no preimages required) with
    /// batched cold reveal, parallel 16-shard hashing, and CLOCK RAM enforcement.
    pub fn apply_hashed_delta(
        &mut self,
        block_num: BlockNum,
        delta: &HashedStateDelta,
    ) -> Result<H256> {
        if delta.is_empty() {
            return self.state_root();
        }
        let coalesced = CoalescedDelta::from_hashed_delta(delta)?;
        let (root, _) = self.apply_coalesced_internal(block_num, &coalesced, false, true)?;
        Ok(root)
    }

    /// Apply a pre-hashed block delta directly from a pre-coalesced `HashMap` storage map
    /// with batched cold reveal, parallel storage + account hashing, and CLOCK RAM enforcement.
    pub fn apply_prehashed_direct_delta(
        &mut self,
        block_num: BlockNum,
        accounts: &[(H256, Option<Account>)],
        destroyed: &[H256],
        storage: std::collections::HashMap<H256, std::collections::HashMap<H256, U256>>,
    ) -> Result<H256> {
        let flat_storage: Vec<(H256, Vec<(H256, U256)>)> = storage
            .into_iter()
            .map(|(ha, m)| (ha, m.into_iter().collect()))
            .collect();
        self.apply_prehashed_flat_delta(block_num, accounts, destroyed, flat_storage)
    }

    /// Apply a pre-hashed block delta directly from flat deduplicated per-contract slot vectors
    /// (zero inner `HashMap` allocations, zero SipHash) with batched cold reveal, parallel
    /// storage + account hashing, and CLOCK RAM enforcement.
    pub fn apply_prehashed_flat_delta(
        &mut self,
        block_num: BlockNum,
        accounts: &[(H256, Option<Account>)],
        destroyed: &[H256],
        storage: Vec<(H256, Vec<(H256, U256)>)>,
    ) -> Result<H256> {
        if accounts.is_empty() && destroyed.is_empty() && storage.is_empty() {
            return self.state_root();
        }
        let mut coalesced = CoalescedDelta {
            destroyed: HashSet::with_capacity(destroyed.len()),
            accounts: HashMap::with_capacity(accounts.len()),
            storage,
        };
        for &h in destroyed {
            coalesced.destroyed.insert(h);
        }
        for &(h, acc_opt) in accounts {
            coalesced.accounts.insert(h, acc_opt);
        }
        let (root, _) = self.apply_coalesced_internal(block_num, &coalesced, false, true)?;
        Ok(root)
    }

    /// Speculatively compute the exact Ethereum MPT `state_root` for a flat pre-hashed block
    /// delta WITHOUT mutating canonical trie state (applies with undo capture, skips CLOCK
    /// slab eviction, and immediately rolls back via `apply_undo` in O(dirty)).
    pub fn preview_prehashed_flat_root(
        &mut self,
        block_num: BlockNum,
        accounts: &[(H256, Option<Account>)],
        destroyed: &[H256],
        storage: Vec<(H256, Vec<(H256, U256)>)>,
    ) -> Result<H256> {
        if accounts.is_empty() && destroyed.is_empty() && storage.is_empty() {
            return self.state_root();
        }
        let mut coalesced = CoalescedDelta {
            destroyed: HashSet::with_capacity(destroyed.len()),
            accounts: HashMap::with_capacity(accounts.len()),
            storage,
        };
        for &h in destroyed {
            coalesced.destroyed.insert(h);
        }
        for &(h, acc_opt) in accounts {
            coalesced.accounts.insert(h, acc_opt);
        }
        let (root, undo) = self.apply_coalesced_internal(block_num, &coalesced, true, false)?;
        let _ = self.apply_undo(block_num, &undo)?;
        Ok(root)
    }

    /// Apply a block `StateDelta` and return both the exact Ethereum MPT `state_root`
    /// and an `UndoDelta` capable of rolling back this block in O(dirty).
    pub fn apply_delta_with_undo(
        &mut self,
        block_num: BlockNum,
        delta: &StateDelta,
    ) -> Result<(H256, UndoDelta)> {
        if delta.is_empty() {
            let r = self.state_root()?;
            return Ok((r, UndoDelta::default()));
        }
        let coalesced = CoalescedDelta::from_state_delta(delta)?;
        self.apply_coalesced_internal(block_num, &coalesced, true, true)
    }

    /// Apply a pre-hashed `HashedStateDelta` and return `(state_root, UndoDelta)`.
    pub fn apply_hashed_delta_with_undo(
        &mut self,
        block_num: BlockNum,
        delta: &HashedStateDelta,
    ) -> Result<(H256, UndoDelta)> {
        if delta.is_empty() {
            let r = self.state_root()?;
            return Ok((r, UndoDelta::default()));
        }
        let coalesced = CoalescedDelta::from_hashed_delta(delta)?;
        self.apply_coalesced_internal(block_num, &coalesced, true, true)
    }

    /// Speculatively evaluate a delta without running slab eviction (used by fork overlays).
    pub(crate) fn apply_delta_speculative(
        &mut self,
        block_num: BlockNum,
        delta: &StateDelta,
    ) -> Result<(H256, UndoDelta)> {
        if delta.is_empty() {
            let r = self.state_root()?;
            return Ok((r, UndoDelta::default()));
        }
        let coalesced = CoalescedDelta::from_state_delta(delta)?;
        self.apply_coalesced_internal(block_num, &coalesced, true, false)
    }

    /// Speculatively evaluate a pre-hashed delta without running slab eviction.
    pub(crate) fn apply_hashed_delta_speculative(
        &mut self,
        block_num: BlockNum,
        delta: &HashedStateDelta,
    ) -> Result<(H256, UndoDelta)> {
        if delta.is_empty() {
            let r = self.state_root()?;
            return Ok((r, UndoDelta::default()));
        }
        let coalesced = CoalescedDelta::from_hashed_delta(delta)?;
        self.apply_coalesced_internal(block_num, &coalesced, true, false)
    }

    fn apply_coalesced_internal(
        &mut self,
        block_num: BlockNum,
        coalesced: &CoalescedDelta,
        capture_undo: bool,
        enforce_budget: bool,
    ) -> Result<(H256, UndoDelta)> {
        self.current_epoch = self.current_epoch.max(block_num) + 1;
        let epoch = self.current_epoch;

        let touched_accounts = coalesced.all_touched_accounts();

        // Phase 1: ONE batched O_DIRECT cold reveal for every blinded account + storage path!
        let _ = self.reveal_batch_coalesced(coalesced, &touched_accounts, capture_undo)?;

        let mut undo = UndoDelta::default();

        // Phase 2: Capture prior account leaves if undo requested.
        if capture_undo {
            undo.prior_accounts.reserve(touched_accounts.len());
            for &ha in &touched_accounts {
                let prior = self.lookup_resident_account_leaf(&ha);
                undo.prior_accounts.push((ha, prior));
            }
        }

        // Phase 3: Wipe storage tries of selfdestructed accounts BEFORE Phase 4 so same-block
        // recreate works cleanly. Account leaf deletions are batched into Phase 5+6 below.
        for &ha in &coalesced.destroyed {
            if capture_undo {
                let old_slots = self.snapshot_resident_storage(&ha);
                if !old_slots.is_empty() {
                    undo.prior_storage.push((
                        ha,
                        old_slots.into_iter().map(|(k, v)| (k, Some(v))).collect(),
                    ));
                }
                undo.wiped_storages.push(ha);
            }
            self.wipe_storage_trie(ha);
        }

        // Phase 4: Capture prior storage slots for undo (if requested), then apply
        // storage slot mutations and recompute affected storage roots in parallel.
        if capture_undo {
            for (ha, slots) in &coalesced.storage {
                let ha = *ha;
                if !coalesced.destroyed.contains(&ha) {
                    let mut prior_slots = Vec::with_capacity(slots.len());
                    for &(hs, _) in slots {
                        let prev = self.lookup_resident_slot_leaf(&ha, &hs);
                        prior_slots.push((hs, prev));
                    }
                    undo.prior_storage.push((ha, prior_slots));
                }
            }
        }
        let updated_storage_roots =
            self.apply_phase4_storage_mutations(&coalesced.storage, epoch)?;

        // Phase 5+6: Collect final per-shard account mutations, then run 16-shard parallel
        // upsert + bucket update + AVX-512F Keccak-256 compute_root in ONE WorkerPool pass!
        let mut acct_updates: [Vec<(H256, LeafVal)>; 16] = core::array::from_fn(|_| Vec::new());
        let mut total_acct_updates = 0usize;
        for &ha in &touched_accounts {
            let maybe_lv = if let Some(acc_opt) = coalesced.accounts.get(&ha) {
                match acc_opt {
                    Some(acc) => {
                        let mut full = *acc;
                        full.storage_root = self.current_storage_root_cached(&ha);
                        Some(encode_account_rlp(&full)?)
                    }
                    None => Some(LeafVal::EMPTY),
                }
            } else if coalesced.destroyed.contains(&ha) {
                Some(LeafVal::EMPTY)
            } else if let Some(&new_sr) = updated_storage_roots.get(&ha) {
                // Storage changed without an explicit account entry in delta:
                // preserve existing nonce/balance/code_hash if account exists.
                if let Some(existing_lv) = self.lookup_resident_account_leaf(&ha) {
                    let mut acc = decode_account_rlp(existing_lv.as_slice())?;
                    if acc.storage_root != new_sr {
                        acc.storage_root = new_sr;
                        Some(encode_account_rlp(&acc)?)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(lv) = maybe_lv {
                acct_updates[ha.nibble(0) as usize].push((ha, lv));
                total_acct_updates += 1;
            }
        }

        let root = if total_acct_updates == 0 {
            self.state_root()?
        } else {
            self.apply_account_updates_and_compute_root(&acct_updates, epoch)?
        };

        // Phase 7: Strictly enforce max_ram_bytes via CLOCK eviction to MerkleSlabBackend.
        if enforce_budget && self.resident_ram_bytes() > self.config.max_ram_bytes {
            let _ = self.enforce_ram_budget(block_num)?;
        }

        Ok((root, undo))
    }

    /// Apply pre-sharded account leaf updates across all 16 shards and compute the exact
    /// Ethereum MPT `state_root` in ONE fused `WorkerPool` dispatch.
    fn apply_account_updates_and_compute_root(
        &mut self,
        acct_updates: &[Vec<(H256, LeafVal)>; 16],
        epoch: Epoch,
    ) -> Result<H256> {
        // Check if every touched shard is ready for lock-free parallel execution (no ColdBlinded
        // shards and no Blinded buckets in any shard receiving updates).
        let mut can_parallel = true;
        let mut active_update_shards = 0usize;
        let mut touched_buckets = [false; 256];

        for (s, batch) in acct_updates.iter().enumerate() {
            if batch.is_empty() {
                continue;
            }
            active_update_shards += 1;
            let has_non_empty = batch.iter().any(|(_, v)| !v.is_empty());
            match &self.account_shards[s] {
                AccountShardSlot::ColdBlinded { .. } => {
                    can_parallel = false;
                    break;
                }
                AccountShardSlot::Empty => {
                    if has_non_empty {
                        let init_cap = self.config.nodes_per_shard.clamp(64, 4096);
                        self.account_shards[s] = AccountShardSlot::Live(Box::new(
                            R3Shard::new_auto_grow(s as u8, init_cap),
                        ));
                    }
                }
                AccountShardSlot::Live(_) => {}
            }
            let base = s << 4;
            for &(ha, val) in batch {
                let n1 = ha.nibble(1) as usize;
                let bidx = base + n1;
                touched_buckets[bidx] = true;
                if matches!(self.account_buckets[bidx], AccountBucket::Blinded { .. }) {
                    can_parallel = false;
                    break;
                }
                if !val.is_empty() {
                    self.pending_account_tombstones.remove(&(bidx as u8));
                }
            }
            if !can_parallel {
                break;
            }
        }

        if !can_parallel {
            // Safety fallback: apply via sequential path with full BucketReveal backend fallback.
            for batch in acct_updates {
                for &(ha, val) in batch {
                    self.upsert_account_leaf(ha, val, epoch)?;
                }
            }
            self.state_root_dirty = true;
            return self.state_root();
        }

        // Invalidate co-located reveal hints ONCE per touched 2-nibble bucket.
        if !self.reveal_cache.is_empty() {
            for (bidx, &touched) in touched_buckets.iter().enumerate() {
                if touched {
                    self.reveal_cache.invalidate_overlapping(
                        &ACCOUNT_SCOPE_KEY,
                        PrefixNibbles::from_two_nibbles((bidx >> 4) as u8, (bidx & 0x0f) as u8),
                    );
                }
            }
        }

        let worker_count = self.pool.num_threads().clamp(1, 16);
        let mut results: [Result<Option<H256>>; 16] = core::array::from_fn(|_| Ok(None));
        let mut emptied_buckets: [u16; 16] = [0u16; 16];
        let mut fallback_needed = [false; 16];

        if worker_count > 1 && active_update_shards >= 2 {
            struct SyncPtr<T>(*mut T);
            // SAFETY: WorkerPool assigns strictly disjoint shard indices 0..16.
            unsafe impl<T: Send> Sync for SyncPtr<T> {}
            impl<T> SyncPtr<T> {
                #[inline]
                fn ptr(&self) -> *mut T {
                    self.0
                }
            }

            let shards_ptr = SyncPtr(self.account_shards.as_mut_ptr());
            let buckets_ptr = SyncPtr(self.account_buckets.as_mut_ptr());
            let res_ptr = SyncPtr(results.as_mut_ptr());
            let emp_ptr = SyncPtr(emptied_buckets.as_mut_ptr());
            let fb_ptr = SyncPtr(fallback_needed.as_mut_ptr());

            self.pool.execute_n(worker_count, |w, nw| {
                let chunk = 16usize.div_ceil(nw);
                let base = w * chunk;
                let end = (base + chunk).min(16);
                for (s, batch) in acct_updates.iter().enumerate().take(end).skip(base) {
                    // SAFETY: Index `s` is uniquely assigned to worker `w` and < 16.
                    let slot = unsafe { &mut *shards_ptr.ptr().add(s) };
                    // SAFETY: Disjoint 16-bucket slice `[s*16 .. s*16+16]` belongs solely to shard `s`.
                    let shard_buckets =
                        unsafe { core::slice::from_raw_parts_mut(buckets_ptr.ptr().add(s << 4), 16) };
                    // SAFETY: Index `s` is uniquely assigned to worker `w` and < 16.
                    let out = unsafe { &mut *res_ptr.ptr().add(s) };
                    // SAFETY: Index `s` is uniquely assigned to worker `w` and < 16.
                    let emp = unsafe { &mut *emp_ptr.ptr().add(s) };
                    // SAFETY: Index `s` is uniquely assigned to worker `w` and < 16.
                    let fb = unsafe { &mut *fb_ptr.ptr().add(s) };

                    if !batch.is_empty()
                        && let AccountShardSlot::Live(sh) = slot
                    {
                            let mut err: Option<Error> = None;
                            for &(ha, val) in batch {
                                let n1 = ha.nibble(1) as usize;
                                let ures = {
                                    let mut prov = SingleAccountShardReveal(shard_buckets);
                                    sh.upsert(&ha, val, 1, epoch, &mut prov)
                                };
                                match ures {
                                    Ok(()) => {}
                                    Err(Error::NotFound) => {
                                        *fb = true;
                                        break;
                                    }
                                    Err(e) => {
                                        err = Some(e);
                                        break;
                                    }
                                }
                                match &mut shard_buckets[n1] {
                                    AccountBucket::Resident {
                                        leaves,
                                        dirty_for_slab,
                                        clock_ref,
                                        last_epoch,
                                    } => {
                                        if val.is_empty() {
                                            leaves.remove(&ha);
                                        } else {
                                            leaves.insert(ha, val);
                                        }
                                        *dirty_for_slab = true;
                                        *clock_ref = true;
                                        *last_epoch = epoch;
                                        if leaves.is_empty() {
                                            shard_buckets[n1] = AccountBucket::Empty;
                                            *emp |= 1u16 << n1;
                                        }
                                    }
                                    AccountBucket::Empty => {
                                        if !val.is_empty() {
                                            let mut m = BTreeMap::new();
                                            m.insert(ha, val);
                                            shard_buckets[n1] = AccountBucket::Resident {
                                                leaves: m,
                                                dirty_for_slab: true,
                                                clock_ref: true,
                                                last_epoch: epoch,
                                            };
                                        }
                                    }
                                    AccountBucket::Blinded { .. } => {
                                        *fb = true;
                                        break;
                                    }
                                }
                            }
                            if let Some(e) = err {
                                *out = Err(e);
                                continue;
                            }
                            if *fb {
                                continue;
                            }
                    }

                    *out = match slot {
                        AccountShardSlot::Empty => Ok(None),
                        AccountShardSlot::ColdBlinded { root_hash } => Ok(Some(*root_hash)),
                        AccountShardSlot::Live(sh) => {
                            if sh.is_empty() {
                                Ok(None)
                            } else {
                                sh.compute_root().map(Some)
                            }
                        }
                    };
                }
            });
        } else {
            for s in 0..16usize {
                let base_b = s << 4;
                let batch = &acct_updates[s];
                if !batch.is_empty()
                    && let AccountShardSlot::Live(sh) = &mut self.account_shards[s]
                {
                        let shard_buckets = &mut self.account_buckets[base_b..base_b + 16];
                        for &(ha, val) in batch {
                            let n1 = ha.nibble(1) as usize;
                            let ures = {
                                let mut prov = SingleAccountShardReveal(shard_buckets);
                                sh.upsert(&ha, val, 1, epoch, &mut prov)
                            };
                            match ures {
                                Ok(()) => {}
                                Err(Error::NotFound) => {
                                    fallback_needed[s] = true;
                                    break;
                                }
                                Err(e) => return Err(e),
                            }
                            match &mut shard_buckets[n1] {
                                AccountBucket::Resident {
                                    leaves,
                                    dirty_for_slab,
                                    clock_ref,
                                    last_epoch,
                                } => {
                                    if val.is_empty() {
                                        leaves.remove(&ha);
                                    } else {
                                        leaves.insert(ha, val);
                                    }
                                    *dirty_for_slab = true;
                                    *clock_ref = true;
                                    *last_epoch = epoch;
                                    if leaves.is_empty() {
                                        shard_buckets[n1] = AccountBucket::Empty;
                                        emptied_buckets[s] |= 1u16 << n1;
                                    }
                                }
                                AccountBucket::Empty => {
                                    if !val.is_empty() {
                                        let mut m = BTreeMap::new();
                                        m.insert(ha, val);
                                        shard_buckets[n1] = AccountBucket::Resident {
                                            leaves: m,
                                            dirty_for_slab: true,
                                            clock_ref: true,
                                            last_epoch: epoch,
                                        };
                                    }
                                }
                                AccountBucket::Blinded { .. } => {
                                    fallback_needed[s] = true;
                                    break;
                                }
                            }
                        }
                }
                if !fallback_needed[s] {
                    results[s] = match &mut self.account_shards[s] {
                        AccountShardSlot::Empty => Ok(None),
                        AccountShardSlot::ColdBlinded { root_hash } => Ok(Some(*root_hash)),
                        AccountShardSlot::Live(sh) => {
                            if sh.is_empty() {
                                Ok(None)
                            } else {
                                sh.compute_root().map(Some)
                            }
                        }
                    };
                }
            }
        }

        // Handle any rare shard that hit an unrevealed blinded sibling inside SingleAccountShardReveal.
        let mut any_fallback = false;
        for (s, &fb) in fallback_needed.iter().enumerate() {
            if fb {
                any_fallback = true;
                for &(ha, val) in &acct_updates[s] {
                    self.upsert_account_leaf(ha, val, epoch)?;
                }
            }
        }

        // Record tombstones for emptied account buckets and release empty live shards.
        for s in 0..16usize {
            let mask = emptied_buckets[s];
            if mask != 0 {
                for n1 in 0..16usize {
                    if (mask & (1u16 << n1)) != 0 {
                        let pref = PrefixNibbles::from_two_nibbles(s as u8, n1 as u8);
                        if self.backend.lookup_dir(&ACCOUNT_SCOPE_KEY, pref).is_some() {
                            self.pending_account_tombstones.insert(((s << 4) | n1) as u8);
                        }
                    }
                }
            }
            if let AccountShardSlot::Live(sh) = &self.account_shards[s]
                && sh.is_empty()
                && let AccountShardSlot::Live(old) =
                    core::mem::replace(&mut self.account_shards[s], AccountShardSlot::Empty)
            {
                add_r3_stats(&mut self.cumulative_r3_stats, old.stats);
            }
        }

        if any_fallback {
            self.state_root_dirty = true;
            return self.state_root();
        }

        let mut shard_hashes: [Option<H256>; 16] = [None; 16];
        let mut non_empty = 0usize;
        for (s, r) in results.into_iter().enumerate() {
            let h_opt = r?;
            if h_opt.is_some() {
                non_empty += 1;
            }
            shard_hashes[s] = h_opt;
        }

        let root = if non_empty == 0 {
            EMPTY_ROOT_HASH
        } else if non_empty == 1 {
            self.state_root_dirty = true;
            return self.state_root();
        } else {
            combine_top_shard_hashes(&shard_hashes)
        };

        self.cached_state_root = root;
        self.state_root_dirty = false;
        Ok(root)
    }

    /// Roll back a previously applied block using its `UndoDelta` in O(dirty).
    pub fn apply_undo(&mut self, block_num: BlockNum, undo: &UndoDelta) -> Result<H256> {
        self.current_epoch = self.current_epoch.max(block_num) + 1;
        let epoch = self.current_epoch;

        // Ensure all account buckets / storage tries touched by the undo are resident!
        let mut fake = CoalescedDelta::default();
        for &(ha, _) in &undo.prior_accounts {
            fake.accounts.insert(ha, None);
        }
        for (ha, slots) in &undo.prior_storage {
            let mut v = Vec::with_capacity(slots.len());
            for &(hs, _) in slots {
                v.push((hs, U256::ZERO));
            }
            fake.storage.push((*ha, v));
        }
        let touched = fake.all_touched_accounts();
        let _ = self.reveal_batch_coalesced(&fake, &touched, false)?;

        // Restore wiped storages first (clear any post-selfdestruct recreated slots).
        for &ha in &undo.wiped_storages {
            self.wipe_storage_trie(ha);
        }

        // Restore prior storage slots.
        for (ha, prior_slots) in &undo.prior_storage {
            let mut slot_vec = Vec::with_capacity(prior_slots.len());
            for &(hs, prev_opt) in prior_slots {
                let sv = match prev_opt {
                    Some(lv) => SlotVal::from_leaf_val(&lv)?,
                    None => SlotVal::EMPTY,
                };
                slot_vec.push((hs, sv));
            }
            let _ = self.apply_storage_mutations(*ha, &slot_vec, epoch)?;
        }

        // Restore prior account leaves verbatim (includes exact prior storage_root!).
        for &(ha, prev_opt) in &undo.prior_accounts {
            self.upsert_account_leaf(ha, prev_opt.unwrap_or(LeafVal::EMPTY), epoch)?;
        }

        self.state_root_dirty = true;
        self.state_root()
    }

    fn lookup_resident_account_leaf(&self, ha: &H256) -> Option<LeafVal> {
        let bidx = ((ha.nibble(0) as usize) << 4) | (ha.nibble(1) as usize);
        match &self.account_buckets[bidx] {
            AccountBucket::Resident { leaves, .. } => leaves.get(ha).copied(),
            _ => None,
        }
    }

    fn lookup_resident_slot_leaf(&self, ha: &H256, hs: &H256) -> Option<LeafVal> {
        match self.storage_tries.get(ha) {
            Some(StorageTrieEntry::ResidentSmall { leaves, .. }) => {
                leaves.get(hs).map(|sv| sv.to_leaf_val())
            }
            Some(StorageTrieEntry::ResidentLarge { buckets, .. }) => {
                let sn0 = hs.nibble(0) as usize;
                match &buckets[sn0] {
                    StorageBucket::Resident { leaves, .. } => {
                        leaves.get(hs).map(|sv| sv.to_leaf_val())
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn snapshot_resident_storage(&self, ha: &H256) -> Vec<(H256, LeafVal)> {
        match self.storage_tries.get(ha) {
            Some(StorageTrieEntry::ResidentSmall { leaves, .. }) => {
                leaves.iter().map(|(&k, &sv)| (k, sv.to_leaf_val())).collect()
            }
            Some(StorageTrieEntry::ResidentLarge { buckets, .. }) => {
                let mut out = Vec::new();
                for b in buckets.iter() {
                    if let StorageBucket::Resident { leaves, .. } = b {
                        out.extend(leaves.iter().map(|(&k, &sv)| (k, sv.to_leaf_val())));
                    }
                }
                out
            }
            _ => Vec::new(),
        }
    }

    fn current_storage_root_cached(&self, ha: &H256) -> H256 {
        self.storage_tries
            .get(ha)
            .map(StorageTrieEntry::storage_root_cached)
            .unwrap_or(EMPTY_ROOT_HASH)
    }

    fn wipe_storage_trie(&mut self, ha: H256) {
        self.reveal_cache.invalidate_scope(&ha.0);
        if let Some(StorageTrieEntry::ResidentLarge { r3, .. }) = self.storage_tries.remove(&ha) {
            add_r3_stats(&mut self.cumulative_r3_stats, r3.total_stats());
        }
        if !self.backend.list_scope_entries(&ha.0).is_empty() {
            self.pending_storage_tombstones.insert(ha);
        }
    }

    /// Phase 4: Apply storage slot mutations across all touched contracts and compute
    /// their updated storage roots.
    ///
    /// Mega-contracts (`>= MEGA_STORAGE_SLOT_THRESHOLD` dirty slots) and any contract
    /// requiring cold bucket reveal fallback run via `apply_storage_mutations` (full
    /// 16-shard `WorkerPool` parallelism per contract). All remaining resident/new
    /// contracts (`>= 2` contracts with `< MEGA_STORAGE_SLOT_THRESHOLD` dirty slots)
    /// execute IN PARALLEL across `self.pool` in ONE dispatch via `AtomicUsize`
    /// work-stealing (sorted descending by estimated work) with ZERO nested pool calls.
    fn apply_phase4_storage_mutations(
        &mut self,
        storage: &[(H256, Vec<(H256, U256)>)],
        epoch: Epoch,
    ) -> Result<HashMap<H256, H256>> {
        let mut updated_storage_roots: HashMap<H256, H256> =
            HashMap::with_capacity(storage.len());

        if storage.len() < 2 || self.pool.num_threads() <= 1 {
            for (ha, slots) in storage {
                let ha = *ha;
                let new_sr = self.apply_storage_mutations(ha, slots.as_slice(), epoch)?;
                updated_storage_roots.insert(ha, new_sr);
            }
            return Ok(updated_storage_roots);
        }

        let mut mega_or_fallback: Vec<(H256, &[(H256, U256)])> = Vec::new();
        let mut parallel_candidates: Vec<(H256, &[(H256, U256)], usize)> =
            Vec::with_capacity(storage.len());

        for (ha, slots) in storage {
            let ha = *ha;
            let slot_slice = slots.as_slice();
            if slot_slice.is_empty() {
                updated_storage_roots.insert(ha, self.current_storage_root_cached(&ha));
                continue;
            }
            if slot_slice.len() >= MEGA_STORAGE_SLOT_THRESHOLD {
                mega_or_fallback.push((ha, slot_slice));
                continue;
            }
            match self.storage_tries.get(&ha) {
                None => {
                    parallel_candidates.push((ha, slot_slice, slot_slice.len()));
                }
                Some(StorageTrieEntry::ResidentSmall { leaves, .. }) => {
                    parallel_candidates.push((ha, slot_slice, leaves.len() + slot_slice.len()));
                }
                Some(StorageTrieEntry::ResidentLarge { buckets, .. }) => {
                    let any_blinded = buckets
                        .iter()
                        .any(|b| matches!(b, StorageBucket::Blinded { .. }));
                    let touched_blinded = any_blinded
                        && slot_slice.iter().any(|(hs, _)| {
                            matches!(buckets[hs.nibble(0) as usize], StorageBucket::Blinded { .. })
                        });
                    if touched_blinded {
                        mega_or_fallback.push((ha, slot_slice));
                    } else {
                        parallel_candidates.push((ha, slot_slice, slot_slice.len()));
                    }
                }
                Some(StorageTrieEntry::Blinded { .. }) => {
                    mega_or_fallback.push((ha, slot_slice));
                }
            }
        }

        // Mega-contracts (>= 2048 dirty slots) get full 16-shard WorkerPool parallelism;
        // rare blinded-bucket fallbacks use the full StorageBucketReveal path.
        for (ha, slot_map) in mega_or_fallback {
            let new_sr = self.apply_storage_mutations(ha, slot_map, epoch)?;
            updated_storage_roots.insert(ha, new_sr);
        }

        if parallel_candidates.is_empty() {
            return Ok(updated_storage_roots);
        }
        if parallel_candidates.len() == 1 {
            let (ha, slot_map, _) = parallel_candidates[0];
            let new_sr = self.apply_storage_mutations(ha, slot_map, epoch)?;
            updated_storage_roots.insert(ha, new_sr);
            return Ok(updated_storage_roots);
        }

        // LPT scheduling: sort descending by estimated work so the largest remaining
        // contracts are claimed first while other workers dynamically steal smaller ones.
        parallel_candidates.sort_unstable_by(|a, b| b.2.cmp(&a.2));

        let mut jobs: Vec<ParallelStorageJob<'_, U256>> =
            Vec::with_capacity(parallel_candidates.len());
        for (ha, slot_map, _) in parallel_candidates {
            let entry = self.storage_tries.remove(&ha);
            jobs.push(ParallelStorageJob {
                ha,
                slot_map,
                entry,
                result: Ok(InlineStorageOutcome::EMPTY),
            });
        }

        let job_count = jobs.len();
        let worker_count = self.pool.num_threads().min(job_count);
        let large_storage_threshold = self.config.large_storage_threshold;
        let next_idx = AtomicUsize::new(0);
        let mut worker_stats: Vec<R3Stats> = vec![R3Stats::default(); worker_count];

        struct SyncPtr<T>(*mut T);
        // SAFETY: `next_idx.fetch_add(1)` assigns each job index to at most one worker,
        // and each worker writes strictly to its own `worker_stats[w]` slot.
        unsafe impl<T: Send> Sync for SyncPtr<T> {}
        impl<T> SyncPtr<T> {
            #[inline]
            fn ptr(&self) -> *mut T {
                self.0
            }
        }

        let jobs_ptr = SyncPtr(jobs.as_mut_ptr());
        let stats_ptr = SyncPtr(worker_stats.as_mut_ptr());

        // ZERO nested self.pool calls inside this worker closure!
        self.pool.execute_n(worker_count, |w, _nw| {
            let mut small_scratch: Option<ParallelR3> = None;
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= job_count {
                    break;
                }
                // SAFETY: `idx` is uniquely claimed by this worker via atomic fetch_add and < job_count.
                let job = unsafe { &mut *jobs_ptr.ptr().add(idx) };
                job.result = apply_storage_entry_inline(
                    &mut job.entry,
                    job.slot_map,
                    epoch,
                    large_storage_threshold,
                    &mut small_scratch,
                );
            }
            if let Some(scratch) = small_scratch {
                // SAFETY: Worker ID `w` is unique in `0..worker_count`.
                let stats_slot = unsafe { &mut *stats_ptr.ptr().add(w) };
                *stats_slot = scratch.total_stats();
            }
        });

        for st in worker_stats {
            add_r3_stats(&mut self.cumulative_r3_stats, st);
        }

        let mut first_err: Option<Error> = None;
        for job in jobs {
            match job.result {
                Ok(outcome) => {
                    if !self.reveal_cache.is_empty() {
                        if outcome.invalidate_full_scope {
                            self.reveal_cache.invalidate_scope(&job.ha.0);
                        } else if outcome.touched_shard_mask != 0 {
                            for s in 0..16u8 {
                                if (outcome.touched_shard_mask & (1u16 << s)) != 0 {
                                    self.reveal_cache.invalidate_overlapping(
                                        &job.ha.0,
                                        PrefixNibbles::from_one_nibble(s),
                                    );
                                }
                            }
                        }
                    }
                    if outcome.wrote_non_empty {
                        self.pending_storage_tombstones.remove(&job.ha);
                    }
                    if outcome.is_now_empty {
                        if let Some(StorageTrieEntry::ResidentLarge { r3, .. }) = job.entry {
                            add_r3_stats(&mut self.cumulative_r3_stats, r3.total_stats());
                        }
                        if !self.backend.list_scope_entries(&job.ha.0).is_empty() {
                            self.pending_storage_tombstones.insert(job.ha);
                        }
                    } else if let Some(entry) = job.entry {
                        self.storage_tries.insert(job.ha, entry);
                    }
                    updated_storage_roots.insert(job.ha, outcome.new_root);
                }
                Err(e) => {
                    if let Some(entry) = job.entry {
                        self.storage_tries.insert(job.ha, entry);
                    }
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(updated_storage_roots)
    }

    fn apply_storage_mutations<V: SlotUpdateVal>(
        &mut self,
        ha: H256,
        slot_map: &[(H256, V)],
        epoch: Epoch,
    ) -> Result<H256> {
        if slot_map.is_empty() {
            return Ok(self.current_storage_root_cached(&ha));
        }

        // Remove from pending tombstones if non-empty slots are being written.
        let has_non_empty = slot_map.iter().any(|(_, v)| !v.is_delete());
        if has_non_empty {
            self.pending_storage_tombstones.remove(&ha);
        }

        // Ensure an entry exists if inserting non-empty slots.
        if let std::collections::hash_map::Entry::Vacant(e) = self.storage_tries.entry(ha) {
            if !has_non_empty {
                return Ok(EMPTY_ROOT_HASH);
            }
            e.insert(StorageTrieEntry::ResidentSmall {
                leaves: BTreeMap::new(),
                storage_root: EMPTY_ROOT_HASH,
                dirty_root: true,
                dirty_for_slab: true,
                clock_ref: true,
                last_epoch: epoch,
            });
        }

        // Determine if ResidentSmall needs promotion to ResidentLarge.
        let should_promote = match self.storage_tries.get(&ha) {
            Some(StorageTrieEntry::ResidentSmall { leaves, .. }) => {
                leaves.len() + slot_map.len() >= self.config.large_storage_threshold
            }
            _ => false,
        };
        if should_promote {
            self.promote_storage_to_large(ha, epoch)?;
        }

        let mut entry = self
            .storage_tries
            .remove(&ha)
            .ok_or(Error::Corrupt("missing storage trie entry"))?;

        let (new_root, is_now_empty) = match &mut entry {
            StorageTrieEntry::ResidentSmall {
                leaves,
                storage_root,
                dirty_root,
                dirty_for_slab,
                clock_ref,
                last_epoch,
            } => {
                for &(hs, val) in slot_map {
                    let sv = val.to_slot_val();
                    if sv.is_empty() {
                        leaves.remove(&hs);
                    } else {
                        leaves.insert(hs, sv);
                    }
                }
                if !self.reveal_cache.is_empty() {
                    self.reveal_cache.invalidate_scope(&ha.0);
                }
                *dirty_for_slab = true;
                *clock_ref = true;
                *last_epoch = epoch;
                if leaves.is_empty() {
                    *storage_root = EMPTY_ROOT_HASH;
                    *dirty_root = false;
                    (EMPTY_ROOT_HASH, true)
                } else {
                    let r = self.hash_small_storage_leaves(leaves, epoch)?;
                    *storage_root = r;
                    *dirty_root = false;
                    (r, false)
                }
            }
            StorageTrieEntry::ResidentLarge {
                r3,
                buckets,
                storage_root,
                dirty_root,
                clock_ref,
                last_epoch,
            } => {
                // Partition dirty slots across the 16 shards using compact 35-byte SlotVal
                // so upsert + bucket update + hash execute IN PARALLEL across all 16 shards!
                let est_per_shard = if slot_map.len() >= 64 {
                    slot_map.len() / 16 + 4
                } else {
                    0
                };
                let mut shard_updates: [Vec<(H256, SlotVal)>; 16] =
                    core::array::from_fn(|_| Vec::with_capacity(est_per_shard));
                for &(hs, val) in slot_map {
                    shard_updates[hs.nibble(0) as usize].push((hs, val.to_slot_val()));
                }

                let mut any_blinded_touched = false;
                let mut active_shards = 0usize;
                for (s, batch) in shard_updates.iter().enumerate() {
                    if !batch.is_empty() {
                        active_shards += 1;
                        if matches!(buckets[s], StorageBucket::Blinded { .. }) {
                            any_blinded_touched = true;
                        }
                        if !self.reveal_cache.is_empty() {
                            self.reveal_cache.invalidate_overlapping(
                                &ha.0,
                                PrefixNibbles::from_one_nibble(s as u8),
                            );
                        }
                    }
                }

                if any_blinded_touched {
                    // Rare safety fallback if a touched shard bucket was still blinded.
                    for (sn0, batch) in shard_updates.iter().enumerate() {
                        for &(hs, sv) in batch {
                            let lv = sv.to_leaf_val();
                            let upsert_res = {
                                let mut prov = StorageBucketReveal {
                                    scope_key: ha.0,
                                    buckets,
                                    reveal_cache: &mut self.reveal_cache,
                                    backend: &mut self.backend,
                                };
                                r3.upsert(&hs, lv, epoch, &mut prov)
                            };
                            if let Err(e) = upsert_res {
                                self.storage_tries.insert(ha, entry);
                                return Err(e);
                            }
                            match &mut buckets[sn0] {
                                StorageBucket::Resident {
                                    leaves,
                                    dirty_for_slab,
                                    clock_ref: b_ref,
                                } => {
                                    if sv.is_empty() {
                                        leaves.remove(&hs);
                                    } else {
                                        leaves.insert(hs, sv);
                                    }
                                    *dirty_for_slab = true;
                                    *b_ref = true;
                                }
                                StorageBucket::Empty | StorageBucket::Blinded { .. } => {
                                    let mut m = BTreeMap::new();
                                    if !sv.is_empty() {
                                        m.insert(hs, sv);
                                    }
                                    buckets[sn0] = StorageBucket::Resident {
                                        leaves: m,
                                        dirty_for_slab: true,
                                        clock_ref: true,
                                    };
                                }
                            }
                        }
                    }
                    let r = r3.compute_root_with_pool(&self.pool)?;
                    *storage_root = r;
                    *dirty_root = false;
                    *clock_ref = true;
                    *last_epoch = epoch;
                    (r, r == EMPTY_ROOT_HASH)
                } else {
                    let worker_count = self.pool.num_threads().clamp(1, 16);
                    if worker_count > 1 && (active_shards >= 2 || slot_map.len() >= 16) {
                        struct SyncPtr<T>(*mut T);
                        // SAFETY: WorkerPool assigns strictly disjoint shard indices 0..16.
                        unsafe impl<T: Send> Sync for SyncPtr<T> {}
                        impl<T> SyncPtr<T> {
                            #[inline]
                            fn ptr(&self) -> *mut T {
                                self.0
                            }
                        }

                        let mut results: [Result<()>; 16] = core::array::from_fn(|_| Ok(()));
                        let shards_ptr = SyncPtr(r3.shards_mut().as_mut_ptr());
                        let buckets_ptr = SyncPtr(buckets.as_mut_ptr());
                        let res_ptr = SyncPtr(results.as_mut_ptr());

                        self.pool.execute_n(worker_count, |w, nw| {
                            let chunk = 16usize.div_ceil(nw);
                            let base = w * chunk;
                            let end = (base + chunk).min(16);
                            for (s, batch) in shard_updates.iter().enumerate().take(end).skip(base) {
                                // SAFETY: Index `s` is uniquely assigned to worker `w` and < 16.
                                let shard = unsafe { &mut *shards_ptr.ptr().add(s) };
                                // SAFETY: Index `s` is uniquely assigned to worker `w` and < 16.
                                let bucket = unsafe { &mut *buckets_ptr.ptr().add(s) };
                                // SAFETY: Index `s` is uniquely assigned to worker `w` and < 16.
                                let out = unsafe { &mut *res_ptr.ptr().add(s) };
                                for &(hs, sv) in batch {
                                    let lv = sv.to_leaf_val();
                                    let ures = {
                                        let mut prov = SingleSlotBucketReveal(bucket);
                                        shard.upsert(&hs, lv, 1, epoch, &mut prov)
                                    };
                                    if let Err(e) = ures {
                                        *out = Err(e);
                                        break;
                                    }
                                    match bucket {
                                        StorageBucket::Resident {
                                            leaves,
                                            dirty_for_slab,
                                            clock_ref: b_ref,
                                        } => {
                                            if sv.is_empty() {
                                                leaves.remove(&hs);
                                            } else {
                                                leaves.insert(hs, sv);
                                            }
                                            *dirty_for_slab = true;
                                            *b_ref = true;
                                        }
                                        StorageBucket::Empty => {
                                            if !sv.is_empty() {
                                                let mut m = BTreeMap::new();
                                                m.insert(hs, sv);
                                                *bucket = StorageBucket::Resident {
                                                    leaves: m,
                                                    dirty_for_slab: true,
                                                    clock_ref: true,
                                                };
                                            }
                                        }
                                        StorageBucket::Blinded { .. } => {}
                                    }
                                }
                                if out.is_ok()
                                    && let Err(e) = shard.compute_root()
                                {
                                    *out = Err(e);
                                }
                            }
                        });
                        for r in results {
                            if let Err(e) = r {
                                self.storage_tries.insert(ha, entry);
                                return Err(e);
                            }
                        }
                    } else {
                        for (s, batch) in shard_updates.iter().enumerate() {
                            let shard = &mut r3.shards_mut()[s];
                            let bucket = &mut buckets[s];
                            for &(hs, sv) in batch {
                                let lv = sv.to_leaf_val();
                                let ures = {
                                    let mut prov = SingleSlotBucketReveal(bucket);
                                    shard.upsert(&hs, lv, 1, epoch, &mut prov)
                                };
                                if let Err(e) = ures {
                                    self.storage_tries.insert(ha, entry);
                                    return Err(e);
                                }
                                match bucket {
                                    StorageBucket::Resident {
                                        leaves,
                                        dirty_for_slab,
                                        clock_ref: b_ref,
                                    } => {
                                        if sv.is_empty() {
                                            leaves.remove(&hs);
                                        } else {
                                            leaves.insert(hs, sv);
                                        }
                                        *dirty_for_slab = true;
                                        *b_ref = true;
                                    }
                                    StorageBucket::Empty => {
                                        if !sv.is_empty() {
                                            let mut m = BTreeMap::new();
                                            m.insert(hs, sv);
                                            *bucket = StorageBucket::Resident {
                                                leaves: m,
                                                dirty_for_slab: true,
                                                clock_ref: true,
                                            };
                                        }
                                    }
                                    StorageBucket::Blinded { .. } => {}
                                }
                            }
                            if let Err(e) = shard.compute_root() {
                                self.storage_tries.insert(ha, entry);
                                return Err(e);
                            }
                        }
                    }
                    let r = r3.finalize_root_after_shards()?;
                    *storage_root = r;
                    *dirty_root = false;
                    *clock_ref = true;
                    *last_epoch = epoch;
                    (r, r == EMPTY_ROOT_HASH)
                }
            }
            StorageTrieEntry::Blinded { .. } => {
                self.storage_tries.insert(ha, entry);
                return Err(Error::Corrupt(
                    "blinded storage trie was not revealed before mutation",
                ));
            }
        };

        if is_now_empty {
            if let StorageTrieEntry::ResidentLarge { r3, .. } = entry {
                add_r3_stats(&mut self.cumulative_r3_stats, r3.total_stats());
            }
            if !self.backend.list_scope_entries(&ha.0).is_empty() {
                self.pending_storage_tombstones.insert(ha);
            }
        } else {
            self.storage_tries.insert(ha, entry);
        }

        Ok(new_root)
    }

    fn promote_storage_to_large(&mut self, ha: H256, epoch: Epoch) -> Result<()> {
        let Some(StorageTrieEntry::ResidentSmall {
            leaves,
            storage_root,
            ..
        }) = self.storage_tries.remove(&ha)
        else {
            return Ok(());
        };

        let init_cap = (leaves.len() / 32).clamp(256, 8192);
        let mut r3 = ParallelR3::new_auto_grow(init_cap);
        let mut shard_batches: [Vec<(H256, LeafVal)>; 16] = core::array::from_fn(|_| Vec::new());
        let mut maps: [BTreeMap<H256, SlotVal>; 16] = core::array::from_fn(|_| BTreeMap::new());
        for (k, sv) in leaves {
            let s = k.nibble(0) as usize;
            shard_batches[s].push((k, sv.to_leaf_val()));
            maps[s].insert(k, sv);
        }
        r3.upsert_sharded_with_pool(&shard_batches, epoch, &self.pool)?;

        let mut buckets: [StorageBucket; 16] = core::array::from_fn(|_| StorageBucket::Empty);
        for (i, m) in maps.into_iter().enumerate() {
            if !m.is_empty() {
                buckets[i] = StorageBucket::Resident {
                    leaves: m,
                    dirty_for_slab: true,
                    clock_ref: true,
                };
            }
        }
        self.storage_tries.insert(
            ha,
            StorageTrieEntry::ResidentLarge {
                r3: Box::new(r3),
                buckets: Box::new(buckets),
                storage_root,
                dirty_root: false,
                clock_ref: true,
                last_epoch: epoch,
            },
        );
        Ok(())
    }

    fn upsert_account_leaf(&mut self, ha: H256, val: LeafVal, epoch: Epoch) -> Result<()> {
        let n0 = ha.nibble(0) as usize;
        let n1 = ha.nibble(1) as usize;
        let bidx = (n0 << 4) | n1;

        if matches!(self.account_shards[n0], AccountShardSlot::Empty) {
            if val.is_empty() {
                return Ok(());
            }
            let init_cap = self.config.nodes_per_shard.clamp(64, 4096);
            self.account_shards[n0] =
                AccountShardSlot::Live(Box::new(R3Shard::new_auto_grow(n0 as u8, init_cap)));
        }

        if !val.is_empty() {
            self.pending_account_tombstones.remove(&(bidx as u8));
        }

        // Upsert into R3Shard FIRST using PRE-mutation bucket leaves for blinded stub hash verification!
        let mut shard_box =
            match core::mem::replace(&mut self.account_shards[n0], AccountShardSlot::Empty) {
                AccountShardSlot::Live(sh) => sh,
                other => {
                    self.account_shards[n0] = other;
                    return Err(Error::Corrupt(
                        "cold account shard was not hydrated before upsert",
                    ));
                }
            };

        let upsert_res = {
            let mut prov = BucketReveal {
                scope_key: ACCOUNT_SCOPE_KEY,
                buckets: &self.account_buckets,
                reveal_cache: &mut self.reveal_cache,
                backend: &mut self.backend,
            };
            shard_box.upsert(&ha, val, 1, epoch, &mut prov)
        };

        if let Err(e) = upsert_res {
            if is_slab_full(&e) {
                self.grow_account_shard(n0 as u8, &mut shard_box, epoch)?;
                let mut prov = BucketReveal {
                    scope_key: ACCOUNT_SCOPE_KEY,
                    buckets: &self.account_buckets,
                    reveal_cache: &mut self.reveal_cache,
                    backend: &mut self.backend,
                };
                shard_box.upsert(&ha, val, 1, epoch, &mut prov)?;
            } else {
                self.account_shards[n0] = AccountShardSlot::Live(shard_box);
                return Err(e);
            }
        }

        if shard_box.is_empty() {
            add_r3_stats(&mut self.cumulative_r3_stats, shard_box.stats);
            self.account_shards[n0] = AccountShardSlot::Empty;
        } else {
            self.account_shards[n0] = AccountShardSlot::Live(shard_box);
        }

        // Now update the 2-nibble account bucket with the post-mutation leaf.
        match &mut self.account_buckets[bidx] {
            AccountBucket::Resident {
                leaves,
                dirty_for_slab,
                clock_ref,
                last_epoch,
            } => {
                if val.is_empty() {
                    leaves.remove(&ha);
                } else {
                    leaves.insert(ha, val);
                }
                *dirty_for_slab = true;
                *clock_ref = true;
                *last_epoch = epoch;
                if leaves.is_empty() {
                    self.account_buckets[bidx] = AccountBucket::Empty;
                    let pref = PrefixNibbles::from_two_nibbles(n0 as u8, n1 as u8);
                    if self.backend.lookup_dir(&ACCOUNT_SCOPE_KEY, pref).is_some() {
                        self.pending_account_tombstones.insert(bidx as u8);
                    }
                }
            }
            AccountBucket::Empty => {
                if !val.is_empty() {
                    let mut m = BTreeMap::new();
                    m.insert(ha, val);
                    self.account_buckets[bidx] = AccountBucket::Resident {
                        leaves: m,
                        dirty_for_slab: true,
                        clock_ref: true,
                        last_epoch: epoch,
                    };
                }
            }
            AccountBucket::Blinded { .. } => {
                return Err(Error::Corrupt(
                    "blinded account bucket was not revealed before upsert",
                ));
            }
        }
        self.reveal_cache.invalidate_overlapping(
            &ACCOUNT_SCOPE_KEY,
            PrefixNibbles::from_two_nibbles(n0 as u8, n1 as u8),
        );
        Ok(())
    }

    fn grow_account_shard(
        &mut self,
        n0: u8,
        shard_box: &mut Box<R3Shard>,
        epoch: Epoch,
    ) -> Result<()> {
        let base = (n0 as usize) << 4;
        let mut queries = Vec::new();
        let mut idxs = Vec::new();
        for n1 in 0..16usize {
            if matches!(
                self.account_buckets[base + n1],
                AccountBucket::Blinded { .. }
            ) {
                queries.push(RevealQuery {
                    scope_key: ACCOUNT_SCOPE_KEY,
                    prefix: PrefixNibbles::from_two_nibbles(n0, n1 as u8),
                });
                idxs.push(base + n1);
            }
        }
        if !queries.is_empty() {
            let res = self.read_batch_with_hints(&queries, false)?;
            for (bidx, leaves) in idxs.into_iter().zip(res) {
                let mut m = BTreeMap::new();
                for (k, v) in leaves {
                    m.insert(k, v);
                }
                self.account_buckets[bidx] = if m.is_empty() {
                    AccountBucket::Empty
                } else {
                    AccountBucket::Resident {
                        leaves: m,
                        dirty_for_slab: false,
                        clock_ref: true,
                        last_epoch: epoch,
                    }
                };
            }
        }

        let mut total_leaves = 0usize;
        for n1 in 0..16usize {
            if let AccountBucket::Resident { leaves, .. } = &self.account_buckets[base + n1] {
                total_leaves += leaves.len();
            }
        }
        let new_cap = (shard_box.capacity() * 2).max(total_leaves * 3 + 128);
        add_r3_stats(&mut self.cumulative_r3_stats, shard_box.stats);
        let mut new_shard = R3Shard::new(n0, new_cap);
        let mut noop = NoopReveal;
        for n1 in 0..16usize {
            if let AccountBucket::Resident { leaves, .. } = &self.account_buckets[base + n1] {
                for (&k, &v) in leaves {
                    new_shard.upsert(&k, v, 1, epoch, &mut noop)?;
                }
            }
        }
        **shard_box = new_shard;
        Ok(())
    }

    /// Compute and return the exact Ethereum MPT `state_root` across all 16 account shards
    /// in parallel using the persistent `WorkerPool` and AVX-512F Keccak-256.
    pub fn state_root(&mut self) -> Result<H256> {
        if !self.state_root_dirty {
            return Ok(self.cached_state_root);
        }

        let mut non_empty = 0usize;
        let mut sole_nib = 0usize;
        for (i, slot) in self.account_shards.iter().enumerate() {
            match slot {
                AccountShardSlot::Empty => {}
                AccountShardSlot::Live(sh) => {
                    if !sh.is_empty() {
                        non_empty += 1;
                        sole_nib = i;
                    }
                }
                AccountShardSlot::ColdBlinded { .. } => {
                    non_empty += 1;
                    sole_nib = i;
                }
            }
        }

        if non_empty == 0 {
            self.cached_state_root = EMPTY_ROOT_HASH;
            self.state_root_dirty = false;
            return Ok(EMPTY_ROOT_HASH);
        }

        if non_empty == 1 {
            // Single non-empty shard requires prepending leading nibble into the shard root.
            if matches!(
                self.account_shards[sole_nib],
                AccountShardSlot::ColdBlinded { .. }
            ) {
                let res = self.read_batch_with_hints(
                    &[RevealQuery {
                        scope_key: ACCOUNT_SCOPE_KEY,
                        prefix: PrefixNibbles::from_one_nibble(sole_nib as u8),
                    }],
                    false,
                )?;
                let leaves = res.into_iter().next().unwrap_or_default();
                let epoch = self.current_epoch;
                self.hydrate_cold_account_shard(sole_nib as u8, leaves, epoch)?;
            }
            let root = match &mut self.account_shards[sole_nib] {
                AccountShardSlot::Live(sh) => {
                    sh.compute_root_with_leading_nibble(sole_nib as u8)?
                }
                _ => EMPTY_ROOT_HASH,
            };
            self.cached_state_root = root;
            self.state_root_dirty = false;
            return Ok(root);
        }

        // >= 2 non-empty shards: compute all Live shards in parallel on persistent WorkerPool!
        let mut shard_hashes: [Option<H256>; 16] = [None; 16];
        let mut results: [Result<Option<H256>>; 16] = core::array::from_fn(|_| Ok(None));

        let worker_count = self.pool.num_threads().clamp(1, 16);
        if worker_count > 1 {
            struct SyncPtr<T>(*mut T);
            // SAFETY: WorkerPool dispatches strictly disjoint shard indices 0..16.
            unsafe impl<T: Send> Sync for SyncPtr<T> {}
            impl<T> SyncPtr<T> {
                #[inline]
                fn ptr(&self) -> *mut T {
                    self.0
                }
            }

            let slots_ptr = SyncPtr(self.account_shards.as_mut_ptr());
            let res_ptr = SyncPtr(results.as_mut_ptr());

            self.pool.execute_n(worker_count, |w, nw| {
                let chunk = 16usize.div_ceil(nw);
                let base = w * chunk;
                let end = (base + chunk).min(16);
                for s in base..end {
                    // SAFETY: Index s is uniquely assigned to worker w and < 16.
                    let slot = unsafe { &mut *slots_ptr.ptr().add(s) };
                    // SAFETY: Index s is uniquely assigned to worker w and < 16.
                    let out = unsafe { &mut *res_ptr.ptr().add(s) };
                    *out = match slot {
                        AccountShardSlot::Empty => Ok(None),
                        AccountShardSlot::ColdBlinded { root_hash } => Ok(Some(*root_hash)),
                        AccountShardSlot::Live(sh) => {
                            if sh.is_empty() {
                                Ok(None)
                            } else {
                                sh.compute_root().map(Some)
                            }
                        }
                    };
                }
            });
            for (s, r) in results.into_iter().enumerate() {
                shard_hashes[s] = r?;
            }
        } else {
            for (s, slot) in self.account_shards.iter_mut().enumerate() {
                shard_hashes[s] = match slot {
                    AccountShardSlot::Empty => None,
                    AccountShardSlot::ColdBlinded { root_hash } => Some(*root_hash),
                    AccountShardSlot::Live(sh) => {
                        if sh.is_empty() {
                            None
                        } else {
                            Some(sh.compute_root()?)
                        }
                    }
                };
            }
        }

        let root = combine_top_shard_hashes(&shard_hashes);
        self.cached_state_root = root;
        self.state_root_dirty = false;
        Ok(root)
    }

    /// Return the exact Ethereum MPT storage root for `addr`.
    pub fn storage_root(&mut self, addr: &Address) -> Result<H256> {
        let ha = keccak256(addr.as_bytes());
        Ok(self.current_storage_root_cached(&ha))
    }

    /// Return the exact Ethereum MPT storage root for pre-hashed `hashed_addr`.
    pub fn storage_root_hashed(&self, hashed_addr: &H256) -> H256 {
        self.current_storage_root_cached(hashed_addr)
    }

    /// Read a raw RLP account leaf by pre-hashed address, revealing its blinded bucket if cold.
    pub fn read_hashed_account_leaf(&mut self, ha: H256) -> Result<Option<LeafVal>> {
        let n0 = ha.nibble(0);
        let n1 = ha.nibble(1);
        let bidx = ((n0 as usize) << 4) | (n1 as usize);

        if matches!(self.account_buckets[bidx], AccountBucket::Blinded { .. }) {
            let res = self.read_batch_with_hints(
                &[RevealQuery {
                    scope_key: ACCOUNT_SCOPE_KEY,
                    prefix: PrefixNibbles::from_two_nibbles(n0, n1),
                }],
                true,
            )?;
            let leaves = res.into_iter().next().unwrap_or_default();
            let mut map = BTreeMap::new();
            for (k, v) in leaves {
                map.insert(k, v);
            }
            self.account_buckets[bidx] = if map.is_empty() {
                AccountBucket::Empty
            } else {
                AccountBucket::Resident {
                    leaves: map,
                    dirty_for_slab: false,
                    clock_ref: true,
                    last_epoch: self.current_epoch,
                }
            };
        }

        Ok(self.lookup_resident_account_leaf(&ha))
    }

    /// Read an account by pre-hashed address, revealing its blinded bucket if cold on disk.
    pub fn get_hashed_account(&mut self, hashed_addr: &H256) -> Result<Option<Account>> {
        match self.read_hashed_account_leaf(*hashed_addr)? {
            Some(lv) => Ok(Some(decode_account_rlp(lv.as_slice())?)),
            None => Ok(None),
        }
    }

    /// Read an account, automatically revealing its blinded bucket if cold on disk.
    pub fn get_account(&mut self, addr: &Address) -> Result<Option<Account>> {
        let ha = keccak256(addr.as_bytes());
        self.get_hashed_account(&ha)
    }

    /// Read a raw RLP storage slot leaf by pre-hashed `(hashed_addr, hashed_slot)`,
    /// revealing from disk if cold.
    pub fn read_hashed_slot_leaf(&mut self, ha: H256, hs: H256) -> Result<Option<LeafVal>> {
        if matches!(
            self.storage_tries.get(&ha),
            Some(StorageTrieEntry::Blinded { .. })
        ) {
            let res = self.read_batch_with_hints(
                &[RevealQuery {
                    scope_key: ha.0,
                    prefix: PrefixNibbles::EMPTY,
                }],
                true,
            )?;
            let leaves = res.into_iter().next().unwrap_or_default();
            let epoch = self.current_epoch;
            self.hydrate_blinded_storage(ha, leaves, epoch)?;
        } else if let Some(StorageTrieEntry::ResidentLarge { buckets, .. }) =
            self.storage_tries.get(&ha)
        {
            let sn0 = hs.nibble(0);
            if matches!(buckets[sn0 as usize], StorageBucket::Blinded { .. }) {
                let res = self.read_batch_with_hints(
                    &[RevealQuery {
                        scope_key: ha.0,
                        prefix: PrefixNibbles::from_one_nibble(sn0),
                    }],
                    true,
                )?;
                let leaves = res.into_iter().next().unwrap_or_default();
                let mut map = BTreeMap::new();
                for (k, v) in leaves {
                    map.insert(k, SlotVal::from_leaf_val(&v)?);
                }
                if let Some(StorageTrieEntry::ResidentLarge { buckets, .. }) =
                    self.storage_tries.get_mut(&ha)
                {
                    buckets[sn0 as usize] = if map.is_empty() {
                        StorageBucket::Empty
                    } else {
                        StorageBucket::Resident {
                            leaves: map,
                            dirty_for_slab: false,
                            clock_ref: true,
                        }
                    };
                }
            }
        }

        Ok(self.lookup_resident_slot_leaf(&ha, &hs))
    }

    /// Snapshot all storage leaves for pre-hashed `ha`, revealing from disk if cold.
    pub(crate) fn snapshot_all_hashed_storage_leaves(
        &mut self,
        ha: H256,
    ) -> Result<Vec<(H256, LeafVal)>> {
        if matches!(
            self.storage_tries.get(&ha),
            Some(StorageTrieEntry::Blinded { .. })
        ) {
            let res = self.read_batch_with_hints(
                &[RevealQuery {
                    scope_key: ha.0,
                    prefix: PrefixNibbles::EMPTY,
                }],
                true,
            )?;
            let leaves = res.into_iter().next().unwrap_or_default();
            let epoch = self.current_epoch;
            self.hydrate_blinded_storage(ha, leaves, epoch)?;
        } else if let Some(StorageTrieEntry::ResidentLarge { buckets, .. }) =
            self.storage_tries.get(&ha)
        {
            let mut queries = Vec::new();
            let mut nibs = Vec::new();
            for (nib, b) in buckets.iter().enumerate() {
                if matches!(b, StorageBucket::Blinded { .. }) {
                    queries.push(RevealQuery {
                        scope_key: ha.0,
                        prefix: PrefixNibbles::from_one_nibble(nib as u8),
                    });
                    nibs.push(nib);
                }
            }
            if !queries.is_empty() {
                let res = self.read_batch_with_hints(&queries, true)?;
                if let Some(StorageTrieEntry::ResidentLarge { buckets, .. }) =
                    self.storage_tries.get_mut(&ha)
                {
                    for (nib, leaves) in nibs.into_iter().zip(res) {
                        let mut map = BTreeMap::new();
                        for (k, v) in leaves {
                            map.insert(k, SlotVal::from_leaf_val(&v)?);
                        }
                        buckets[nib] = if map.is_empty() {
                            StorageBucket::Empty
                        } else {
                            StorageBucket::Resident {
                                leaves: map,
                                dirty_for_slab: false,
                                clock_ref: true,
                            }
                        };
                    }
                }
            }
        }
        Ok(self.snapshot_resident_storage(&ha))
    }

    /// Read a storage slot by pre-hashed `(hashed_addr, hashed_slot)`.
    pub fn get_hashed_slot(&mut self, hashed_addr: &H256, hashed_slot: &H256) -> Result<U256> {
        match self.read_hashed_slot_leaf(*hashed_addr, *hashed_slot)? {
            Some(lv) => decode_slot_rlp(lv.as_slice()),
            None => Ok(U256::ZERO),
        }
    }

    /// Read a storage slot, automatically revealing its blinded storage trie if cold on disk.
    pub fn get_slot(&mut self, addr: &Address, slot: &SlotKey) -> Result<U256> {
        let ha = keccak256(addr.as_bytes());
        let hs = keccak256(slot.as_be_bytes());
        self.get_hashed_slot(&ha, &hs)
    }

    /// Strictly enforce `config.max_ram_bytes` by running CLOCK eviction over cold
    /// storage tries, account subtree buckets, and internal `R3Shard` nodes, flushing
    /// all dirty evicted summaries into ONE immutable flat CRC32C slab.
    pub fn enforce_ram_budget(&mut self, block_num: BlockNum) -> Result<u64> {
        let _ = self.state_root()?;
        let mut ram = self.resident_ram_bytes();
        if ram <= self.config.max_ram_bytes {
            return Ok(0);
        }

        let target = (self.config.max_ram_bytes * 3) / 4;
        let mut pending_summaries: Vec<SubtreeSummary> = Vec::new();
        let mut evicted_count = 0u64;
        let min_reader_epoch = self.current_epoch.saturating_add(1);

        // -1. CLOCK-evict cold co-located reveal hints first (zero disk writes needed!).
        if !self.reveal_cache.is_empty() && ram > target {
            let before = self.reveal_cache.ram_bytes();
            let non_cache_ram = ram.saturating_sub(before);
            let cache_target = target.saturating_sub(non_cache_ram);
            let cache_evicted = self.reveal_cache.evict_clock_to(cache_target);
            let after = self.reveal_cache.ram_bytes();
            ram = ram.saturating_sub(before.saturating_sub(after));
            evicted_count += cache_evicted;
            if ram <= target {
                return Ok(evicted_count);
            }
        }

        // 0a. First re-blind cold internal R3Shard nodes inside large hot storage tries
        // (zero disk writes! Compact StorageBuckets remain resident in RAM so subsequent
        // hot block writes reveal only touched stubs in O(log N + K) without disk I/O).
        if ram > target {
            for entry in self.storage_tries.values_mut() {
                if ram <= target {
                    break;
                }
                if let StorageTrieEntry::ResidentLarge { r3, .. } = entry {
                    let before_r3 = r3.live_ram_bytes();
                    if before_r3 > 0 {
                        r3.set_watermarks(1, 2);
                        let freed = r3.evict_all(min_reader_epoch);
                        if freed > 0 {
                            let after_r3 = r3.live_ram_bytes();
                            ram = ram.saturating_sub(before_r3.saturating_sub(after_r3));
                            self.subtrees_evicted += freed;
                            evicted_count += freed;
                        }
                    }
                }
            }
        }

        // 0b. Re-blind cold 1-nibble buckets inside large hot storage tries
        // (only if the scope is already sharded on disk).
        if ram > target {
            for (&ha, entry) in &mut self.storage_tries {
                if ram <= target {
                    break;
                }
                if self
                    .backend
                    .lookup_dir(&ha.0, PrefixNibbles::EMPTY)
                    .is_some()
                {
                    continue;
                }
                if let StorageTrieEntry::ResidentLarge {
                    r3,
                    buckets,
                    storage_root,
                    ..
                } = entry
                {
                    let mut reblinded_any = false;
                    for (nib, b) in buckets.iter_mut().enumerate() {
                        if ram <= target {
                            break;
                        }
                        let evict_b = match b {
                            StorageBucket::Resident { clock_ref, .. } => {
                                if *clock_ref {
                                    *clock_ref = false;
                                    false
                                } else {
                                    true
                                }
                            }
                            _ => false,
                        };
                        if evict_b {
                            let freed_b = b.ram_bytes();
                            let prev = core::mem::replace(b, StorageBucket::Empty);
                            if let StorageBucket::Resident {
                                leaves,
                                dirty_for_slab,
                                ..
                            } = prev
                            {
                                let cnt = leaves.len() as u32;
                                if dirty_for_slab && cnt > 0 {
                                    pending_summaries.push(build_slot_bucket_summary(
                                        ha.0,
                                        PrefixNibbles::from_one_nibble(nib as u8),
                                        *storage_root,
                                        leaves,
                                    ));
                                }
                                *b = if cnt == 0 {
                                    StorageBucket::Empty
                                } else {
                                    StorageBucket::Blinded { leaf_count: cnt }
                                };
                                ram = ram.saturating_sub(freed_b);
                                reblinded_any = true;
                                evicted_count += 1;
                            }
                        }
                    }
                    if reblinded_any {
                        let before_r3 = r3.live_ram_bytes();
                        r3.set_watermarks(1, 2);
                        let _ = r3.evict_all(min_reader_epoch);
                        let after_r3 = r3.live_ram_bytes();
                        ram = ram.saturating_sub(before_r3.saturating_sub(after_r3));
                    }
                }
            }
        }

        // 1. CLOCK sweep over resident storage tries (two passes: second-chance, then evict).
        if ram > target && !self.storage_tries.is_empty() {
            let mut storage_keys: Vec<H256> = self
                .storage_tries
                .iter()
                .filter_map(|(&k, v)| match v {
                    StorageTrieEntry::Blinded { .. } => None,
                    _ => Some(k),
                })
                .collect();
            storage_keys.sort_unstable();
            let n_storage = storage_keys.len();
            if n_storage > 0 {
                let start = self.storage_clock_cursor % n_storage;
                let mut visited = 0usize;
                for pass in 0..2u8 {
                    for step in 0..n_storage {
                        if ram <= target {
                            break;
                        }
                        let idx = (start + step) % n_storage;
                        visited = (idx + 1) % n_storage;
                        let ha = storage_keys[idx];
                        let evict_now = match self.storage_tries.get_mut(&ha) {
                            Some(StorageTrieEntry::ResidentSmall { clock_ref, .. })
                            | Some(StorageTrieEntry::ResidentLarge { clock_ref, .. }) => {
                                if *clock_ref && pass == 0 {
                                    *clock_ref = false;
                                    false
                                } else {
                                    true
                                }
                            }
                            _ => false,
                        };
                        if evict_now && let Some(entry) = self.storage_tries.remove(&ha) {
                            let freed_ram = entry.ram_bytes();
                            let blinded = self.evict_storage_entry_to_summaries(
                                ha,
                                entry,
                                &mut pending_summaries,
                            );
                            self.storage_tries.insert(ha, blinded);
                            ram = ram.saturating_sub(freed_ram);
                            self.storage_tries_evicted += 1;
                            self.subtrees_evicted += 1;
                            evicted_count += 1;
                        }
                    }
                    if ram <= target {
                        break;
                    }
                }
                self.storage_clock_cursor = visited;
            }
        }

        // 2. CLOCK sweep over the 256 two-nibble account buckets.
        if ram > target {
            for pass in 0..2u8 {
                for _ in 0..256 {
                    if ram <= target {
                        break;
                    }
                    let bidx = self.account_clock_hand;
                    self.account_clock_hand = (bidx + 1) & 0xff;
                    let evict_now = match &mut self.account_buckets[bidx] {
                        AccountBucket::Resident { clock_ref, .. } => {
                            if *clock_ref && pass == 0 {
                                *clock_ref = false;
                                false
                            } else {
                                true
                            }
                        }
                        _ => false,
                    };
                    if evict_now {
                        let freed_b = self.account_buckets[bidx].ram_bytes();
                        let prev = core::mem::replace(
                            &mut self.account_buckets[bidx],
                            AccountBucket::Empty,
                        );
                        if let AccountBucket::Resident {
                            leaves,
                            dirty_for_slab,
                            ..
                        } = prev
                        {
                            let n0 = (bidx >> 4) as u8;
                            let n1 = (bidx & 0x0f) as u8;
                            let pref = PrefixNibbles::from_two_nibbles(n0, n1);
                            let count = leaves.len() as u32;
                            if dirty_for_slab {
                                let summary = build_bucket_summary(
                                    ACCOUNT_SCOPE_KEY,
                                    pref,
                                    H256::ZERO,
                                    leaves,
                                );
                                pending_summaries.push(summary);
                            }
                            self.account_buckets[bidx] = if count == 0 {
                                AccountBucket::Empty
                            } else {
                                AccountBucket::Blinded { leaf_count: count }
                            };
                            ram = ram.saturating_sub(freed_b);
                            self.subtrees_evicted += 1;
                            evicted_count += 1;
                        }
                    }
                }
                if ram <= target {
                    break;
                }
            }
        }

        // 3. Emit any pending tombstones alongside evicted summaries.
        self.drain_tombstones_into(&mut pending_summaries);

        // 4. Write all dirty summaries into ONE immutable CRC32C flat slab BEFORE re-blinding R3Shards!
        if !pending_summaries.is_empty() {
            let _ = self.backend.write_slab(block_num, &mut pending_summaries)?;
        }

        // 5. Trigger internal R3Shard CLOCK re-blinding on live shards (replaces cold
        // internal TrieNode subtrees with 32-byte NodeRef::Blinded stubs!).
        if ram > target {
            for slot in &mut self.account_shards {
                if ram <= target {
                    break;
                }
                if let AccountShardSlot::Live(sh) = slot {
                    let before_sh = sh.live_ram_bytes();
                    sh.set_watermarks(1, 2);
                    let freed = sh.evict_to_watermark(min_reader_epoch);
                    if freed > 0 {
                        let after_sh = sh.live_ram_bytes();
                        ram = ram.saturating_sub(before_sh.saturating_sub(after_sh));
                        self.subtrees_evicted += freed;
                        evicted_count += freed;
                    }
                }
            }
        }

        // 6. If RAM STILL exceeds max_ram_bytes (e.g. ultra-tiny budget), evict entire cold
        // live R3Shards to 32-byte ColdBlinded { root_hash } stubs (first flushing any
        // remaining dirty buckets inside those shards).
        if ram > self.config.max_ram_bytes {
            let mut shard_flush = Vec::new();
            for _ in 0..16 {
                if ram <= target {
                    break;
                }
                let s = self.shard_clock_hand;
                self.shard_clock_hand = (s + 1) & 0x0f;
                if let AccountShardSlot::Live(sh) = &mut self.account_shards[s] {
                    if sh.is_empty() {
                        continue;
                    }
                    let shard_ram = LIVE_SHARD_BASE_RAM_BYTES + sh.live_ram_bytes();
                    let root_hash = sh.compute_root()?;
                    // Flush all resident buckets of shard s first so slab has 100% of leaves.
                    let base = s << 4;
                    for n1 in 0..16usize {
                        let bidx = base + n1;
                        if matches!(self.account_buckets[bidx], AccountBucket::Resident { .. }) {
                            let freed_b = self.account_buckets[bidx].ram_bytes();
                            let prev = core::mem::replace(
                                &mut self.account_buckets[bidx],
                                AccountBucket::Empty,
                            );
                            if let AccountBucket::Resident {
                                leaves,
                                dirty_for_slab,
                                ..
                            } = prev
                            {
                                let count = leaves.len() as u32;
                                if dirty_for_slab {
                                    let pref = PrefixNibbles::from_two_nibbles(s as u8, n1 as u8);
                                    shard_flush.push(build_bucket_summary(
                                        ACCOUNT_SCOPE_KEY,
                                        pref,
                                        H256::ZERO,
                                        leaves,
                                    ));
                                }
                                self.account_buckets[bidx] = if count == 0 {
                                    AccountBucket::Empty
                                } else {
                                    AccountBucket::Blinded { leaf_count: count }
                                };
                                ram = ram.saturating_sub(freed_b);
                            }
                        }
                    }
                    // Estimate remaining RAM early by replacing shard right after flushing.
                    if let AccountShardSlot::Live(old) = core::mem::replace(
                        &mut self.account_shards[s],
                        AccountShardSlot::ColdBlinded { root_hash },
                    ) {
                        add_r3_stats(&mut self.cumulative_r3_stats, old.stats);
                    }
                    ram = ram.saturating_sub(shard_ram);
                    self.account_shards_evicted += 1;
                    self.subtrees_evicted += 1;
                    evicted_count += 1;
                }
            }
            if !shard_flush.is_empty() {
                let _ = self.backend.write_slab(block_num, &mut shard_flush)?;
            }
        }

        Ok(evicted_count)
    }

    fn evict_storage_entry_to_summaries(
        &mut self,
        ha: H256,
        entry: StorageTrieEntry,
        out: &mut Vec<SubtreeSummary>,
    ) -> StorageTrieEntry {
        match entry {
            StorageTrieEntry::Blinded {
                storage_root,
                leaf_count,
            } => StorageTrieEntry::Blinded {
                storage_root,
                leaf_count,
            },
            StorageTrieEntry::ResidentSmall {
                leaves,
                storage_root,
                dirty_for_slab,
                ..
            } => {
                let count = leaves.len() as u32;
                if dirty_for_slab {
                    out.push(build_slot_bucket_summary(
                        ha.0,
                        PrefixNibbles::EMPTY,
                        storage_root,
                        leaves,
                    ));
                }
                StorageTrieEntry::Blinded {
                    storage_root,
                    leaf_count: count,
                }
            }
            StorageTrieEntry::ResidentLarge {
                r3,
                buckets,
                storage_root,
                ..
            } => {
                add_r3_stats(&mut self.cumulative_r3_stats, r3.total_stats());
                let mut total_leaves = 0u32;
                let mut wrote_non_empty = false;
                let mut wrote_tombstone = false;
                let mut fallback_bucket: Option<(u8, BTreeMap<H256, SlotVal>)> = None;
                for (nib, b) in buckets.into_iter().enumerate() {
                    match b {
                        StorageBucket::Empty => {}
                        StorageBucket::Blinded { leaf_count } => {
                            total_leaves = total_leaves.saturating_add(leaf_count);
                        }
                        StorageBucket::Resident {
                            leaves,
                            dirty_for_slab,
                            ..
                        } => {
                            let cnt = leaves.len() as u32;
                            total_leaves = total_leaves.saturating_add(cnt);
                            if dirty_for_slab {
                                let pref = PrefixNibbles::from_one_nibble(nib as u8);
                                if cnt == 0 {
                                    out.push(SubtreeSummary::tombstone(ha.0, pref));
                                    wrote_tombstone = true;
                                } else {
                                    out.push(build_slot_bucket_summary(
                                        ha.0,
                                        pref,
                                        storage_root,
                                        leaves,
                                    ));
                                    wrote_non_empty = true;
                                }
                            } else if cnt > 0 && fallback_bucket.is_none() {
                                fallback_bucket = Some((nib as u8, leaves));
                            }
                        }
                    }
                }
                if wrote_tombstone
                    && !wrote_non_empty
                    && let Some((nib, leaves)) = fallback_bucket
                {
                    out.push(build_slot_bucket_summary(
                        ha.0,
                        PrefixNibbles::from_one_nibble(nib),
                        storage_root,
                        leaves,
                    ));
                }
                StorageTrieEntry::Blinded {
                    storage_root,
                    leaf_count: total_leaves,
                }
            }
        }
    }

    fn drain_tombstones_into(&mut self, out: &mut Vec<SubtreeSummary>) {
        let acct_tombs: Vec<u8> = self.pending_account_tombstones.iter().copied().collect();
        self.pending_account_tombstones.clear();
        for bidx in acct_tombs {
            if matches!(self.account_buckets[bidx as usize], AccountBucket::Empty) {
                let pref = PrefixNibbles::from_two_nibbles(bidx >> 4, bidx & 0x0f);
                out.push(SubtreeSummary::tombstone(ACCOUNT_SCOPE_KEY, pref));
            }
        }

        let st_tombs: Vec<H256> = self.pending_storage_tombstones.iter().copied().collect();
        self.pending_storage_tombstones.clear();
        for ha in st_tombs {
            if !self.storage_tries.contains_key(&ha) {
                out.push(SubtreeSummary::tombstone(ha.0, PrefixNibbles::EMPTY));
            }
        }
    }

    /// Flush all dirty resident account & storage subtrees to immutable flat CRC32C
    /// slabs and persist atomic `SlabCheckpointMeta` for fast cold restart.
    pub fn checkpoint_to_slabs(
        &mut self,
        block_num: BlockNum,
        block_hash: H256,
    ) -> Result<SlabCheckpointMeta> {
        let state_root = self.state_root()?;
        let mut dirty_summaries: Vec<SubtreeSummary> = Vec::new();

        // Collect dirty account buckets (keeping them resident in RAM!).
        for (bidx, bucket) in self.account_buckets.iter_mut().enumerate() {
            if let AccountBucket::Resident {
                leaves,
                dirty_for_slab,
                ..
            } = bucket
                && *dirty_for_slab
            {
                let pref = PrefixNibbles::from_two_nibbles((bidx >> 4) as u8, (bidx & 0x0f) as u8);
                if leaves.is_empty() {
                    dirty_summaries.push(SubtreeSummary::tombstone(ACCOUNT_SCOPE_KEY, pref));
                } else {
                    let mut child_mask = 0u16;
                    let depth = pref.len();
                    if depth < 64 {
                        for k in leaves.keys() {
                            child_mask |= 1u16 << (k.nibble(depth) as u16);
                        }
                    }
                    let vec_leaves: Vec<(H256, LeafVal)> =
                        leaves.iter().map(|(&k, &v)| (k, v)).collect();
                    dirty_summaries.push(SubtreeSummary {
                        scope_key: ACCOUNT_SCOPE_KEY,
                        prefix: pref,
                        root_hash: H256::ZERO,
                        inline_len: 0,
                        inline_bytes: [0u8; 32],
                        child_mask,
                        leaves: vec_leaves,
                    });
                }
                *dirty_for_slab = false;
            }
        }

        // Collect dirty storage tries (keeping them resident in RAM!).
        for (&ha, entry) in &mut self.storage_tries {
            match entry {
                StorageTrieEntry::Blinded { .. } => {}
                StorageTrieEntry::ResidentSmall {
                    leaves,
                    storage_root,
                    dirty_for_slab,
                    ..
                } => {
                    if *dirty_for_slab {
                        if leaves.is_empty() {
                            dirty_summaries
                                .push(SubtreeSummary::tombstone(ha.0, PrefixNibbles::EMPTY));
                        } else {
                            dirty_summaries.push(build_slot_bucket_summary_ref(
                                ha.0,
                                PrefixNibbles::EMPTY,
                                *storage_root,
                                leaves,
                            ));
                        }
                        *dirty_for_slab = false;
                    }
                }
                StorageTrieEntry::ResidentLarge {
                    buckets,
                    storage_root,
                    ..
                } => {
                    let mut wrote_non_empty = false;
                    let mut wrote_tombstone = false;
                    for (nib, b) in buckets.iter_mut().enumerate() {
                        if let StorageBucket::Resident {
                            leaves,
                            dirty_for_slab,
                            ..
                        } = b
                            && *dirty_for_slab
                        {
                            let pref = PrefixNibbles::from_one_nibble(nib as u8);
                            if leaves.is_empty() {
                                dirty_summaries.push(SubtreeSummary::tombstone(ha.0, pref));
                                wrote_tombstone = true;
                            } else {
                                dirty_summaries.push(build_slot_bucket_summary_ref(
                                    ha.0,
                                    pref,
                                    *storage_root,
                                    leaves,
                                ));
                                wrote_non_empty = true;
                            }
                            *dirty_for_slab = false;
                        }
                    }
                    if wrote_tombstone && !wrote_non_empty {
                        for (nib, b) in buckets.iter().enumerate() {
                            if let StorageBucket::Resident { leaves, .. } = b
                                && !leaves.is_empty()
                            {
                                let pref = PrefixNibbles::from_one_nibble(nib as u8);
                                dirty_summaries.push(build_slot_bucket_summary_ref(
                                    ha.0,
                                    pref,
                                    *storage_root,
                                    leaves,
                                ));
                                break;
                            }
                        }
                    }
                }
            }
        }

        self.drain_tombstones_into(&mut dirty_summaries);

        if !dirty_summaries.is_empty() {
            let _ = self.backend.write_slab(block_num, &mut dirty_summaries)?;
        }

        // Capture exact 16 top-level shard root hashes.
        let mut shard_present_mask = 0u16;
        let mut shard_roots = [H256::ZERO; 16];
        for (s, slot) in self.account_shards.iter_mut().enumerate() {
            match slot {
                AccountShardSlot::Empty => {}
                AccountShardSlot::ColdBlinded { root_hash } => {
                    shard_present_mask |= 1u16 << s;
                    shard_roots[s] = *root_hash;
                }
                AccountShardSlot::Live(sh) => {
                    if !sh.is_empty() {
                        shard_present_mask |= 1u16 << s;
                        shard_roots[s] = sh.compute_root()?;
                    }
                }
            }
        }

        let meta = SlabCheckpointMeta {
            block_num,
            block_hash,
            state_root,
            shard_present_mask,
            shard_roots,
            active_slab_ids: self.backend.active_slab_ids(),
        };
        self.backend.write_checkpoint_meta(&meta)?;
        Ok(meta)
    }
}

impl EvmdbTrie<DiskMerkleSlabs> {
    /// Fast cold restart from a directory of flat Merkle slabs and `SlabCheckpointMeta`
    /// without scanning full state.
    pub fn reopen_from_slabs(
        dir: &Path,
        meta: &SlabCheckpointMeta,
        config: EvmdbTrieConfig,
    ) -> Result<Self> {
        let backend = DiskMerkleSlabs::reopen_from_meta(dir, meta)?;
        Self::reopen_with_backend(config, backend, meta)
    }

    /// Convenience cold restart loading `merkle_meta.bin` automatically from `dir`.
    pub fn reopen_from_dir(
        dir: &Path,
        config: EvmdbTrieConfig,
    ) -> Result<(Self, SlabCheckpointMeta)> {
        let meta = DiskMerkleSlabs::load_checkpoint_meta(dir)?.ok_or(Error::NotFound)?;
        let trie = Self::reopen_from_slabs(dir, &meta, config)?;
        Ok((trie, meta))
    }
}

fn build_bucket_summary(
    scope_key: [u8; 32],
    prefix: PrefixNibbles,
    root_hash: H256,
    leaves: BTreeMap<H256, LeafVal>,
) -> SubtreeSummary {
    let mut child_mask = 0u16;
    let depth = prefix.len();
    if depth < 64 {
        for k in leaves.keys() {
            child_mask |= 1u16 << (k.nibble(depth) as u16);
        }
    }
    let vec_leaves: Vec<(H256, LeafVal)> = leaves.into_iter().collect();
    SubtreeSummary {
        scope_key,
        prefix,
        root_hash,
        inline_len: 0,
        inline_bytes: [0u8; 32],
        child_mask,
        leaves: vec_leaves,
    }
}

fn build_slot_bucket_summary(
    scope_key: [u8; 32],
    prefix: PrefixNibbles,
    root_hash: H256,
    leaves: BTreeMap<H256, SlotVal>,
) -> SubtreeSummary {
    build_slot_bucket_summary_ref(scope_key, prefix, root_hash, &leaves)
}

fn build_slot_bucket_summary_ref(
    scope_key: [u8; 32],
    prefix: PrefixNibbles,
    root_hash: H256,
    leaves: &BTreeMap<H256, SlotVal>,
) -> SubtreeSummary {
    let mut child_mask = 0u16;
    let depth = prefix.len();
    if depth < 64 {
        for k in leaves.keys() {
            child_mask |= 1u16 << (k.nibble(depth) as u16);
        }
    }
    let vec_leaves: Vec<(H256, LeafVal)> = leaves
        .iter()
        .map(|(&k, &sv)| (k, sv.to_leaf_val()))
        .collect();
    SubtreeSummary {
        scope_key,
        prefix,
        root_hash,
        inline_len: 0,
        inline_bytes: [0u8; 32],
        child_mask,
        leaves: vec_leaves,
    }
}

fn combine_top_shard_hashes(shard_hashes: &[Option<H256>; 16]) -> H256 {
    let mut payload = RlpBuf::<640>::new();
    for h_opt in shard_hashes {
        match h_opt {
            None => payload.push_raw_byte(0x80),
            Some(h) => payload.encode_bytes(h.as_bytes()),
        }
    }
    payload.push_raw_byte(0x80);

    let mut out = RlpBuf::<660>::new();
    out.encode_list_header(payload.len());
    out.push_raw_slice(payload.as_slice());
    keccak256(out.as_slice())
}

#[derive(Debug, Clone, Copy)]
struct InlineStorageOutcome {
    new_root: H256,
    is_now_empty: bool,
    wrote_non_empty: bool,
    invalidate_full_scope: bool,
    touched_shard_mask: u16,
}

impl InlineStorageOutcome {
    const EMPTY: Self = Self {
        new_root: EMPTY_ROOT_HASH,
        is_now_empty: false,
        wrote_non_empty: false,
        invalidate_full_scope: false,
        touched_shard_mask: 0,
    };
}

struct ParallelStorageJob<'a, V: SlotUpdateVal> {
    ha: H256,
    slot_map: &'a [(H256, V)],
    entry: Option<StorageTrieEntry>,
    result: Result<InlineStorageOutcome>,
}

/// Apply all slot mutations for a single disjoint contract storage trie strictly inline
/// on the calling worker thread (ZERO `WorkerPool` calls — safe to invoke inside
/// `WorkerPool::execute_n` without any deadlock risk).
fn apply_storage_entry_inline<V: SlotUpdateVal>(
    entry_opt: &mut Option<StorageTrieEntry>,
    slot_map: &[(H256, V)],
    epoch: Epoch,
    large_storage_threshold: usize,
    small_scratch: &mut Option<ParallelR3>,
) -> Result<InlineStorageOutcome> {
    if slot_map.is_empty() {
        let cur_root = entry_opt
            .as_ref()
            .map(StorageTrieEntry::storage_root_cached)
            .unwrap_or(EMPTY_ROOT_HASH);
        return Ok(InlineStorageOutcome {
            new_root: cur_root,
            ..InlineStorageOutcome::EMPTY
        });
    }

    if entry_opt.is_none() {
        let has_non_empty = slot_map.iter().any(|(_, v)| !v.is_delete());
        if !has_non_empty {
            return Ok(InlineStorageOutcome::EMPTY);
        }
        if slot_map.len() >= large_storage_threshold {
            let init_cap = (slot_map.len() / 32).clamp(256, 8192);
            *entry_opt = Some(StorageTrieEntry::ResidentLarge {
                r3: Box::new(ParallelR3::new_auto_grow(init_cap)),
                buckets: Box::new(core::array::from_fn(|_| StorageBucket::Empty)),
                storage_root: EMPTY_ROOT_HASH,
                dirty_root: true,
                clock_ref: true,
                last_epoch: epoch,
            });
        } else {
            *entry_opt = Some(StorageTrieEntry::ResidentSmall {
                leaves: BTreeMap::new(),
                storage_root: EMPTY_ROOT_HASH,
                dirty_root: true,
                dirty_for_slab: true,
                clock_ref: true,
                last_epoch: epoch,
            });
        }
    }

    // Inline promotion from ResidentSmall -> ResidentLarge when crossing threshold.
    let mut promoted_from_small = false;
    let should_promote = matches!(
        entry_opt.as_ref(),
        Some(StorageTrieEntry::ResidentSmall { leaves, .. })
            if leaves.len() + slot_map.len() >= large_storage_threshold
    );
    if should_promote {
        let promoted = match entry_opt.as_ref() {
            Some(StorageTrieEntry::ResidentSmall {
                leaves,
                storage_root,
                ..
            }) => {
                let init_cap = (leaves.len() / 32).clamp(256, 8192);
                let mut r3 = ParallelR3::new_auto_grow(init_cap);
                let mut noop = NoopReveal;
                for (&k, &sv) in leaves {
                    let s = k.nibble(0) as usize;
                    r3.shards_mut()[s].upsert(&k, sv.to_leaf_val(), 1, epoch, &mut noop)?;
                }
                Some((r3, *storage_root))
            }
            _ => None,
        };
        if let Some((r3, storage_root)) = promoted
            && let Some(StorageTrieEntry::ResidentSmall { leaves, .. }) = entry_opt.take()
        {
            let mut maps: [BTreeMap<H256, SlotVal>; 16] =
                core::array::from_fn(|_| BTreeMap::new());
            for (k, sv) in leaves {
                maps[k.nibble(0) as usize].insert(k, sv);
            }
            let mut buckets: [StorageBucket; 16] =
                core::array::from_fn(|_| StorageBucket::Empty);
            for (i, m) in maps.into_iter().enumerate() {
                if !m.is_empty() {
                    buckets[i] = StorageBucket::Resident {
                        leaves: m,
                        dirty_for_slab: true,
                        clock_ref: true,
                    };
                }
            }
            *entry_opt = Some(StorageTrieEntry::ResidentLarge {
                r3: Box::new(r3),
                buckets: Box::new(buckets),
                storage_root,
                dirty_root: false,
                clock_ref: true,
                last_epoch: epoch,
            });
            promoted_from_small = true;
        }
    }

    let Some(entry) = entry_opt.as_mut() else {
        return Err(Error::Corrupt("missing storage trie entry"));
    };

    match entry {
        StorageTrieEntry::ResidentSmall {
            leaves,
            storage_root,
            dirty_root,
            dirty_for_slab,
            clock_ref,
            last_epoch,
        } => {
            let mut wrote_non_empty = false;
            for &(hs, val) in slot_map {
                let sv = val.to_slot_val();
                if sv.is_empty() {
                    leaves.remove(&hs);
                } else {
                    wrote_non_empty = true;
                    leaves.insert(hs, sv);
                }
            }
            *dirty_for_slab = true;
            *clock_ref = true;
            *last_epoch = epoch;
            if leaves.is_empty() {
                *storage_root = EMPTY_ROOT_HASH;
                *dirty_root = false;
                Ok(InlineStorageOutcome {
                    new_root: EMPTY_ROOT_HASH,
                    is_now_empty: true,
                    wrote_non_empty,
                    invalidate_full_scope: true,
                    touched_shard_mask: 0,
                })
            } else {
                let scratch = small_scratch.get_or_insert_with(|| ParallelR3::new_auto_grow(64));
                scratch.clear();
                let mut noop = NoopReveal;
                for (&k, &sv) in leaves.iter() {
                    scratch.upsert(&k, sv.to_leaf_val(), epoch, &mut noop)?;
                }
                let r = scratch.compute_root(1)?;
                *storage_root = r;
                *dirty_root = false;
                Ok(InlineStorageOutcome {
                    new_root: r,
                    is_now_empty: false,
                    wrote_non_empty,
                    invalidate_full_scope: true,
                    touched_shard_mask: 0,
                })
            }
        }
        StorageTrieEntry::ResidentLarge {
            r3,
            buckets,
            storage_root,
            dirty_root,
            clock_ref,
            last_epoch,
        } => {
            let est_per_shard = if slot_map.len() >= 64 {
                slot_map.len() / 16 + 4
            } else {
                0
            };
            let mut shard_updates: [Vec<(H256, SlotVal)>; 16] =
                core::array::from_fn(|_| Vec::with_capacity(est_per_shard));
            let mut wrote_non_empty = false;
            for &(hs, val) in slot_map {
                let sv = val.to_slot_val();
                if !sv.is_empty() {
                    wrote_non_empty = true;
                }
                shard_updates[hs.nibble(0) as usize].push((hs, sv));
            }

            let mut touched_shard_mask = 0u16;
            for (s, batch) in shard_updates.iter().enumerate() {
                let shard = &mut r3.shards_mut()[s];
                let bucket = &mut buckets[s];
                if !batch.is_empty() {
                    touched_shard_mask |= 1u16 << s;
                    for &(hs, sv) in batch {
                        let lv = sv.to_leaf_val();
                        let mut prov = SingleSlotBucketReveal(bucket);
                        shard.upsert(&hs, lv, 1, epoch, &mut prov)?;
                        match bucket {
                            StorageBucket::Resident {
                                leaves,
                                dirty_for_slab,
                                clock_ref: b_ref,
                            } => {
                                if sv.is_empty() {
                                    leaves.remove(&hs);
                                } else {
                                    leaves.insert(hs, sv);
                                }
                                *dirty_for_slab = true;
                                *b_ref = true;
                            }
                            StorageBucket::Empty => {
                                if !sv.is_empty() {
                                    let mut m = BTreeMap::new();
                                    m.insert(hs, sv);
                                    *bucket = StorageBucket::Resident {
                                        leaves: m,
                                        dirty_for_slab: true,
                                        clock_ref: true,
                                    };
                                }
                            }
                            StorageBucket::Blinded { .. } => {
                                return Err(Error::Corrupt(
                                    "blinded storage bucket was not revealed before inline mutation",
                                ));
                            }
                        }
                    }
                }
                let _ = shard.compute_root()?;
            }

            let r = r3.finalize_root_after_shards()?;
            *storage_root = r;
            *dirty_root = false;
            *clock_ref = true;
            *last_epoch = epoch;
            Ok(InlineStorageOutcome {
                new_root: r,
                is_now_empty: r == EMPTY_ROOT_HASH,
                wrote_non_empty,
                invalidate_full_scope: promoted_from_small,
                touched_shard_mask,
            })
        }
        StorageTrieEntry::Blinded { .. } => Err(Error::Corrupt(
            "blinded storage trie was not revealed before mutation",
        )),
    }
}

#[inline]
fn add_r3_stats(dst: &mut R3Stats, src: R3Stats) {
    dst.hashes_computed += src.hashes_computed;
    dst.simd_x8_batches += src.simd_x8_batches;
    dst.nodes_reblinded += src.nodes_reblinded;
    dst.stubs_revealed += src.stubs_revealed;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merkle_slab::InMemoryMerkleSlabs;
    use tempodb_primitives::{EMPTY_CODE_HASH, Prng};

    fn make_hashed_account(rng: &mut Prng, nonce: u64) -> Account {
        let mut bal = [0u8; 32];
        bal[16..24].copy_from_slice(&rng.next_u64().to_be_bytes());
        bal[24..32].copy_from_slice(&rng.next_u64().to_be_bytes());
        let code_hash = if nonce.is_multiple_of(3) {
            keccak256(&nonce.to_le_bytes())
        } else {
            EMPTY_CODE_HASH
        };
        Account {
            nonce,
            balance: U256::from_be_bytes(bal),
            storage_root: EMPTY_ROOT_HASH,
            code_hash,
        }
    }

    fn hashed_slot_key(contract_idx: usize, slot_idx: usize) -> H256 {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&(contract_idx as u64).to_le_bytes());
        buf[8..16].copy_from_slice(&(slot_idx as u64).to_le_bytes());
        keccak256(&buf)
    }

    fn to_hashed_delta(
        accounts: &[(H256, Option<Account>)],
        destroyed: &[H256],
        storage: &HashMap<H256, HashMap<H256, U256>>,
    ) -> HashedStateDelta {
        let mut d = HashedStateDelta::new();
        d.destroyed_accounts.extend_from_slice(destroyed);
        d.accounts.extend_from_slice(accounts);
        for (&ha, sm) in storage {
            for (&hs, &val) in sm {
                d.storage.push((ha, hs, val));
            }
        }
        d
    }

    #[test]
    fn parallel_phase4_and_direct_delta_bit_exact_32_contracts() {
        let mut rng = Prng::from_seed(0x5A17_3201);
        let num_contracts = 32usize;
        let contract_addrs: Vec<H256> = (0..num_contracts)
            .map(|i| keccak256(Address::from_u64((i + 1) as u64).as_bytes()))
            .collect();

        // Contract 0: mega-contract (3,000 slots >= MEGA_STORAGE_SLOT_THRESHOLD).
        // Contracts 1..32: 31 medium contracts with 50..=300 slots (spanning both
        // ResidentSmall < 256 and ResidentLarge >= 256).
        let slot_counts: Vec<usize> = (0..num_contracts)
            .map(|i| {
                if i == 0 {
                    3_000
                } else {
                    50 + ((i * 37) % 251)
                }
            })
            .collect();

        let seq_cfg = EvmdbTrieConfig {
            max_ram_bytes: 256 * 1024 * 1024,
            worker_threads: 1,
            nodes_per_shard: 512,
            large_storage_threshold: 256,
        };
        let par_cfg = EvmdbTrieConfig {
            worker_threads: 8,
            ..seq_cfg
        };

        let mut seq_trie = EvmdbTrie::new(seq_cfg, InMemoryMerkleSlabs::new()).unwrap();
        let mut par_hashed_trie = EvmdbTrie::new(par_cfg, InMemoryMerkleSlabs::new()).unwrap();
        let mut par_direct_trie = EvmdbTrie::new(par_cfg, InMemoryMerkleSlabs::new()).unwrap();

        // Block 1: Seed all 32 contracts (1 mega-contract with 3,000 slots + 31 medium contracts).
        let mut b1_accounts: Vec<(H256, Option<Account>)> = Vec::with_capacity(num_contracts);
        let mut b1_storage: HashMap<H256, HashMap<H256, U256>> =
            HashMap::with_capacity(num_contracts);
        for (c, (&ha, &n)) in contract_addrs.iter().zip(&slot_counts).enumerate() {
            b1_accounts.push((ha, Some(make_hashed_account(&mut rng, (c + 1) as u64))));
            let mut sm = HashMap::with_capacity(n);
            for s in 0..n {
                let hs = hashed_slot_key(c, s);
                let val = U256::from_u64(((c as u64 + 1) << 20) | (s as u64 + 1));
                sm.insert(hs, val);
            }
            b1_storage.insert(ha, sm);
        }

        let b1_hashed = to_hashed_delta(&b1_accounts, &[], &b1_storage);
        let r1_seq = seq_trie.apply_hashed_delta(1, &b1_hashed).unwrap();
        let r1_par_hashed = par_hashed_trie.apply_hashed_delta(1, &b1_hashed).unwrap();
        let r1_par_direct = par_direct_trie
            .apply_prehashed_direct_delta(1, &b1_accounts, &[], b1_storage)
            .unwrap();

        assert_eq!(r1_par_hashed, r1_seq, "block 1 parallel apply_hashed_delta mismatch");
        assert_eq!(r1_par_direct, r1_seq, "block 1 apply_prehashed_direct_delta mismatch");
        for &ha in &contract_addrs {
            assert_eq!(
                par_direct_trie.storage_root_hashed(&ha),
                seq_trie.storage_root_hashed(&ha),
                "block 1 storage_root mismatch for {ha:?}"
            );
        }

        // Block 2: Mega-contract updates/deletes/inserts (>= 2048 dirty slots), medium contract
        // updates/deletes/inline promotions across 256 threshold, full storage wipes via
        // zero-deletions, destroyed accounts, same-block destroy+recreate, and account deletion.
        let mut b2_accounts: Vec<(H256, Option<Account>)> = Vec::new();
        let mut b2_destroyed: Vec<H256> = Vec::new();
        let mut b2_storage: HashMap<H256, HashMap<H256, U256>> =
            HashMap::with_capacity(num_contracts);

        // Mega-contract 0: 1,200 updates + 900 zero-deletions + 600 inserts = 2,700 dirty slots.
        {
            let ha = contract_addrs[0];
            b2_accounts.push((ha, Some(make_hashed_account(&mut rng, 100))));
            let mut sm = HashMap::with_capacity(2_700);
            for s in 0..1_200usize {
                sm.insert(
                    hashed_slot_key(0, s),
                    U256::from_u64(0x2000_0000 + s as u64 + 1),
                );
            }
            for s in 1_200..2_100usize {
                sm.insert(hashed_slot_key(0, s), U256::ZERO);
            }
            for s in 3_000..3_600usize {
                sm.insert(
                    hashed_slot_key(0, s),
                    U256::from_u64(0x3000_0000 + s as u64 + 1),
                );
            }
            b2_storage.insert(ha, sm);
        }

        // Medium contracts 1..=27 (except 21 and 26): updates + zero-deletions + 80 new inserts
        // (triggers inline ResidentSmall -> ResidentLarge promotions for contracts near 256 slots).
        for (c, (&ha, &n)) in contract_addrs
            .iter()
            .zip(&slot_counts)
            .enumerate()
            .skip(1)
            .take(27)
        {
            if c == 21 || c == 26 {
                continue;
            }
            if c.is_multiple_of(2) {
                // Leave odd contracts without explicit account entry to also test
                // storage-only account storage_root refresh in Phase 5+6.
                b2_accounts.push((ha, Some(make_hashed_account(&mut rng, 200 + c as u64))));
            }
            let mut sm = HashMap::with_capacity(n + 80);
            for s in 0..n {
                if s.is_multiple_of(4) {
                    sm.insert(hashed_slot_key(c, s), U256::ZERO);
                } else if s.is_multiple_of(2) {
                    sm.insert(
                        hashed_slot_key(c, s),
                        U256::from_u64(0x4000_0000 + (c as u64) * 1000 + s as u64 + 1),
                    );
                }
            }
            for s in n..(n + 80) {
                sm.insert(
                    hashed_slot_key(c, s),
                    U256::from_u64(0x5000_0000 + (c as u64) * 1000 + s as u64 + 1),
                );
            }
            b2_storage.insert(ha, sm);
        }

        // Contract 21 (74 slots -> stays ResidentSmall) and Contract 26 (259 slots -> ResidentLarge):
        // zero-delete EVERY slot to test full storage emptying in parallel Phase 4.
        for c in [21usize, 26usize] {
            let ha = contract_addrs[c];
            let n = slot_counts[c];
            let mut sm = HashMap::with_capacity(n);
            for s in 0..n {
                sm.insert(hashed_slot_key(c, s), U256::ZERO);
            }
            b2_storage.insert(ha, sm);
        }

        // Contracts 28 and 29: destroyed accounts (wiped without recreate).
        b2_destroyed.push(contract_addrs[28]);
        b2_destroyed.push(contract_addrs[29]);

        // Contract 30: destroyed AND recreated in the same block with 75 new slots.
        {
            let ha = contract_addrs[30];
            b2_destroyed.push(ha);
            b2_accounts.push((ha, Some(make_hashed_account(&mut rng, 999))));
            let mut sm = HashMap::with_capacity(75);
            for s in 0..75usize {
                sm.insert(
                    hashed_slot_key(30, 5_000 + s),
                    U256::from_u64(0x6000_0000 + s as u64 + 1),
                );
            }
            b2_storage.insert(ha, sm);
        }

        // Contract 31: explicit account deletion (None) + partial slot zero-deletions.
        {
            let ha = contract_addrs[31];
            b2_accounts.push((ha, None));
            let mut sm = HashMap::with_capacity(20);
            for s in 0..20usize {
                sm.insert(hashed_slot_key(31, s), U256::ZERO);
            }
            b2_storage.insert(ha, sm);
        }

        let b2_hashed = to_hashed_delta(&b2_accounts, &b2_destroyed, &b2_storage);
        let r2_seq = seq_trie.apply_hashed_delta(2, &b2_hashed).unwrap();
        let r2_par_hashed = par_hashed_trie.apply_hashed_delta(2, &b2_hashed).unwrap();
        let r2_par_direct = par_direct_trie
            .apply_prehashed_direct_delta(2, &b2_accounts, &b2_destroyed, b2_storage)
            .unwrap();

        assert_eq!(r2_par_hashed, r2_seq, "block 2 parallel apply_hashed_delta mismatch");
        assert_eq!(r2_par_direct, r2_seq, "block 2 apply_prehashed_direct_delta mismatch");
        assert_eq!(par_direct_trie.storage_root_hashed(&contract_addrs[21]), EMPTY_ROOT_HASH);
        assert_eq!(par_direct_trie.storage_root_hashed(&contract_addrs[26]), EMPTY_ROOT_HASH);
        assert_eq!(par_direct_trie.storage_root_hashed(&contract_addrs[28]), EMPTY_ROOT_HASH);
        assert_eq!(par_direct_trie.storage_root_hashed(&contract_addrs[29]), EMPTY_ROOT_HASH);
        for &ha in &contract_addrs {
            assert_eq!(
                par_direct_trie.storage_root_hashed(&ha),
                seq_trie.storage_root_hashed(&ha),
                "block 2 storage_root mismatch for {ha:?}"
            );
        }

        // Block 3: Follow-up mutations across mega-contract + re-populated & promoted contracts.
        let mut b3_accounts: Vec<(H256, Option<Account>)> = Vec::new();
        let mut b3_storage: HashMap<H256, HashMap<H256, U256>> = HashMap::new();
        {
            let ha = contract_addrs[0];
            let mut sm = HashMap::with_capacity(2_200);
            for s in 0..1_100usize {
                sm.insert(hashed_slot_key(0, s), U256::ZERO);
            }
            for s in 1_200..2_300usize {
                sm.insert(
                    hashed_slot_key(0, s),
                    U256::from_u64(0x7000_0000 + s as u64 + 1),
                );
            }
            b3_storage.insert(ha, sm);
        }
        for (c, &ha) in contract_addrs.iter().enumerate().skip(1).take(20) {
            let mut sm = HashMap::with_capacity(60);
            for s in 0..30usize {
                sm.insert(hashed_slot_key(c, s), U256::ZERO);
            }
            for s in 30..60usize {
                sm.insert(
                    hashed_slot_key(c, s),
                    U256::from_u64(0x8000_0000 + (c as u64) * 100 + s as u64 + 1),
                );
            }
            b3_storage.insert(ha, sm);
        }
        // Re-create previously destroyed contract 28 with 100 slots.
        {
            let ha = contract_addrs[28];
            b3_accounts.push((ha, Some(make_hashed_account(&mut rng, 3001))));
            let mut sm = HashMap::with_capacity(100);
            for s in 0..100usize {
                sm.insert(
                    hashed_slot_key(28, s),
                    U256::from_u64(0x9000_0000 + s as u64 + 1),
                );
            }
            b3_storage.insert(ha, sm);
        }

        let b3_hashed = to_hashed_delta(&b3_accounts, &[], &b3_storage);
        let b3_flat_preview: Vec<(H256, Vec<(H256, U256)>)> = b3_storage
            .iter()
            .map(|(&ha, sm)| (ha, sm.iter().map(|(&hs, &v)| (hs, v)).collect()))
            .collect();
        let b3_flat_apply = b3_flat_preview.clone();

        // Speculative preview_prehashed_flat_root must match block 3 root bit-for-bit
        // AND leave canonical trie state (block 2 root) 100% unchanged!
        let r3_preview = par_direct_trie
            .preview_prehashed_flat_root(3, &b3_accounts, &[], b3_flat_preview)
            .unwrap();
        assert_eq!(
            par_direct_trie.state_root().unwrap(),
            r2_seq,
            "preview_prehashed_flat_root mutated canonical trie state"
        );

        let r3_seq = seq_trie.apply_hashed_delta(3, &b3_hashed).unwrap();
        let r3_par_hashed = par_hashed_trie.apply_hashed_delta(3, &b3_hashed).unwrap();
        let r3_par_flat = par_direct_trie
            .apply_prehashed_flat_delta(3, &b3_accounts, &[], b3_flat_apply)
            .unwrap();

        assert_eq!(r3_preview, r3_seq, "block 3 preview_prehashed_flat_root mismatch");
        assert_eq!(r3_par_hashed, r3_seq, "block 3 parallel apply_hashed_delta mismatch");
        assert_eq!(r3_par_flat, r3_seq, "block 3 apply_prehashed_flat_delta mismatch");

        // Empty flat delta must be a no-op returning the exact same state_root.
        let r4_empty = par_direct_trie
            .apply_prehashed_flat_delta(4, &[], &[], Vec::new())
            .unwrap();
        assert_eq!(r4_empty, r3_seq);
    }
}
