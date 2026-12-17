//! Production bounded-RAM Ethereum MPT trie wrapping `ParallelR3` / 16-shard `R3Shard`
//! (AVX-512F Keccak-256 + persistent `WorkerPool`) with CLOCK subtree re-blinding,
//! batched O_DIRECT cold reveals via `MerkleSlabBackend`, and fast cold checkpoint/reopen.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use tempodb_primitives::{
    Account, Address, BlockNum, EMPTY_ROOT_HASH, Epoch, Error, H256, Result, RlpBuf, SlotKey,
    StaticVec, U256, WorkerPool, keccak256,
};
use tempodb_r3::{LeafVal, NoopReveal, ParallelR3, R3Shard, R3Stats, RevealProvider, is_slab_full};

use crate::merkle_slab::{
    ACCOUNT_SCOPE_KEY, DiskMerkleSlabs, MerkleSlabBackend, MerkleSlabStats, PrefixNibbles,
    RevealQuery, SlabCheckpointMeta, SubtreeSummary,
};

/// Approximate RAM bytes accounted per resident leaf entry (key + value + BTree node overhead).
const LEAF_ENTRY_RAM_BYTES: usize = 240;
/// Approximate RAM bytes accounted per live R3 trie node in RAM.
const TRIE_NODE_RAM_BYTES: usize = 1024;
/// Approximate RAM bytes accounted for a live R3Shard slab frame.
const LIVE_SHARD_BASE_RAM_BYTES: usize = 4096;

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
        leaves: BTreeMap<H256, LeafVal>,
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
            Self::Resident { leaves, .. } => leaves.len() * LEAF_ENTRY_RAM_BYTES,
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
        leaves: BTreeMap<H256, LeafVal>,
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
            Self::ResidentSmall { leaves, .. } => leaves.len() * LEAF_ENTRY_RAM_BYTES,
            Self::ResidentLarge { r3, buckets, .. } => {
                let b_ram: usize = buckets.iter().map(StorageBucket::ram_bytes).sum();
                b_ram + (r3.total_live_nodes() as usize) * TRIE_NODE_RAM_BYTES
            }
        }
    }
}

/// Reveal provider serving `R3Shard::materialize_blinded` directly from already
/// pre-loaded resident buckets (zero extra disk I/O during `R3Shard::upsert`).
struct BucketReveal<'a, B: MerkleSlabBackend> {
    scope_key: [u8; 32],
    buckets: &'a [AccountBucket; 256],
    backend: &'a mut B,
}

impl<B: MerkleSlabBackend> RevealProvider for BucketReveal<'_, B> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        let pref = PrefixNibbles::from_slice(prefix)?;
        if prefix.len() >= 2 {
            let idx = ((prefix[0] as usize) << 4) | (prefix[1] as usize);
            if let AccountBucket::Resident { leaves, .. } = &self.buckets[idx] {
                for (&k, &v) in leaves {
                    if pref.matches_h256(&k) {
                        out.push((k, v))?;
                    }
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
                        for (&k, &v) in leaves {
                            if pref.matches_h256(&k) {
                                out.push((k, v))?;
                            }
                        }
                    }
                }
                return Ok(());
            }
        }
        // Fallback safety net if a prefix was not pre-loaded by reveal_batch.
        let res = self.backend.read_batch(&[RevealQuery {
            scope_key: self.scope_key,
            prefix: pref,
        }])?;
        if let Some(items) = res.into_iter().next() {
            for item in items {
                out.push(item)?;
            }
        }
        Ok(())
    }
}

struct StorageBucketReveal<'a, B: MerkleSlabBackend> {
    scope_key: [u8; 32],
    buckets: &'a [StorageBucket; 16],
    backend: &'a mut B,
}

impl<B: MerkleSlabBackend> RevealProvider for StorageBucketReveal<'_, B> {
    fn reveal_leaves(&mut self, prefix: &[u8], out: &mut StaticVec<(H256, LeafVal)>) -> Result<()> {
        out.clear();
        let pref = PrefixNibbles::from_slice(prefix)?;
        if !prefix.is_empty() {
            let n0 = prefix[0] as usize;
            if let StorageBucket::Resident { leaves, .. } = &self.buckets[n0] {
                for (&k, &v) in leaves {
                    if pref.matches_h256(&k) {
                        out.push((k, v))?;
                    }
                }
                return Ok(());
            }
        }
        let res = self.backend.read_batch(&[RevealQuery {
            scope_key: self.scope_key,
            prefix: pref,
        }])?;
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
    destroyed: BTreeSet<H256>,
    /// Hashed address -> Option<Account> (last write wins).
    accounts: BTreeMap<H256, Option<Account>>,
    /// Hashed address -> (Hashed slot -> LeafVal; EMPTY means delete).
    storage: BTreeMap<H256, BTreeMap<H256, LeafVal>>,
}

impl CoalescedDelta {
    fn from_state_delta(delta: &StateDelta) -> Result<Self> {
        let mut out = Self::default();
        for addr in &delta.destroyed_accounts {
            let h = keccak256(addr.as_bytes());
            out.destroyed.insert(h);
        }
        for (addr, acc_opt) in &delta.accounts {
            let h = keccak256(addr.as_bytes());
            out.accounts.insert(h, *acc_opt);
        }
        for (addr, slot, val) in &delta.storage {
            let ha = keccak256(addr.as_bytes());
            let hs = keccak256(slot.as_be_bytes());
            let lv = encode_slot_rlp(val)?;
            out.storage.entry(ha).or_default().insert(hs, lv);
        }
        Ok(out)
    }

    fn from_hashed_delta(delta: &HashedStateDelta) -> Result<Self> {
        let mut out = Self::default();
        for &h in &delta.destroyed_accounts {
            out.destroyed.insert(h);
        }
        for &(h, acc_opt) in &delta.accounts {
            out.accounts.insert(h, acc_opt);
        }
        for &(ha, hs, val) in &delta.storage {
            let lv = encode_slot_rlp(&val)?;
            out.storage.entry(ha).or_default().insert(hs, lv);
        }
        Ok(out)
    }

    fn all_touched_accounts(&self) -> BTreeSet<H256> {
        let mut set = BTreeSet::new();
        for &h in &self.destroyed {
            set.insert(h);
        }
        for &h in self.accounts.keys() {
            set.insert(h);
        }
        for &h in self.storage.keys() {
            set.insert(h);
        }
        set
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
            pool: WorkerPool::new(worker_threads),
            account_shards,
            account_buckets,
            storage_tries: HashMap::new(),
            storage_r3_scratch: ParallelR3::new(nodes_per_shard.max(256)),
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

    #[inline]
    pub fn cached_state_root(&self) -> H256 {
        self.cached_state_root
    }

    /// Current logical resident RAM bytes across account trie and resident storage tries.
    pub fn resident_ram_bytes(&self) -> usize {
        let mut bytes = 0usize;
        for slot in &self.account_shards {
            if let AccountShardSlot::Live(sh) = slot {
                bytes +=
                    LIVE_SHARD_BASE_RAM_BYTES + (sh.live_nodes() as usize) * TRIE_NODE_RAM_BYTES;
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
            r3_stats,
            slab_stats: self.backend.stats(),
        }
    }

    /// Collect all missing blinded paths touched by `delta` across BOTH accounts and
    /// storages and load them in ONE batched O_DIRECT read via `MerkleSlabBackend::read_batch`.
    pub fn reveal_batch(&mut self, delta: &StateDelta) -> Result<usize> {
        let coalesced = CoalescedDelta::from_state_delta(delta)?;
        self.reveal_batch_coalesced(&coalesced, false)
    }

    /// Collect all missing blinded paths touched by a pre-hashed `HashedStateDelta`
    /// and load them in ONE batched O_DIRECT read.
    pub fn reveal_hashed_batch(&mut self, delta: &HashedStateDelta) -> Result<usize> {
        let coalesced = CoalescedDelta::from_hashed_delta(delta)?;
        self.reveal_batch_coalesced(&coalesced, false)
    }

    /// Internal batched reveal supporting optional undo capture (which also reveals
    /// storage tries about to be wiped by selfdestruct so rollback can restore them).
    fn reveal_batch_coalesced(
        &mut self,
        coalesced: &CoalescedDelta,
        need_undo: bool,
    ) -> Result<usize> {
        let touched_accounts = coalesced.all_touched_accounts();
        if touched_accounts.is_empty() {
            return Ok(0);
        }

        // Categorize needed reveals so every single one lands in ONE read_batch call.
        let mut cold_shards_to_hydrate: BTreeSet<u8> = BTreeSet::new();
        let mut account_buckets_to_reveal: BTreeSet<u8> = BTreeSet::new();
        let mut blinded_storages_to_reveal: BTreeSet<H256> = BTreeSet::new();
        let mut large_storage_buckets_to_reveal: BTreeSet<(H256, u8)> = BTreeSet::new();

        for &ha in &touched_accounts {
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
        for (&ha, slots) in &coalesced.storage {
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
                        for (&hs, lv) in slots {
                            let sn0 = hs.nibble(0);
                            if matches!(buckets[sn0 as usize], StorageBucket::Blinded { .. }) {
                                large_storage_buckets_to_reveal.insert((ha, sn0));
                            }
                            if lv.is_empty() {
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

        // ONE batched O_DIRECT read across all accounts + storages!
        let revealed = self.backend.read_batch(&queries)?;
        self.cold_reveal_batches += 1;
        self.cold_reveal_queries += queries.len() as u64;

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
                            map.insert(k, v);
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

        let cap = self.config.nodes_per_shard.max(leaves.len() * 3 + 64);
        let mut shard = R3Shard::new(n0, cap);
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
            let cap = self.config.nodes_per_shard.max((leaves.len() / 4) + 64);
            let mut r3 = ParallelR3::new(cap);
            let mut noop = NoopReveal;
            let mut buckets: [StorageBucket; 16] = core::array::from_fn(|_| StorageBucket::Empty);
            let mut maps: [BTreeMap<H256, LeafVal>; 16] = core::array::from_fn(|_| BTreeMap::new());
            for (k, v) in leaves {
                r3.upsert(&k, v, epoch, &mut noop)?;
                maps[k.nibble(0) as usize].insert(k, v);
            }
            let got = r3.compute_root_with_pool(&self.pool)?;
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
                map.insert(k, v);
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
        leaves: &BTreeMap<H256, LeafVal>,
        epoch: Epoch,
    ) -> Result<H256> {
        if leaves.is_empty() {
            return Ok(EMPTY_ROOT_HASH);
        }
        self.storage_r3_scratch.clear();
        let mut noop = NoopReveal;
        for (&k, &v) in leaves {
            if let Err(e) = self.storage_r3_scratch.upsert(&k, v, epoch, &mut noop) {
                if is_slab_full(&e) {
                    let new_cap = (leaves.len() * 2).max(512);
                    add_r3_stats(
                        &mut self.cumulative_r3_stats,
                        self.storage_r3_scratch.total_stats(),
                    );
                    self.storage_r3_scratch = ParallelR3::new(new_cap);
                    for (&rk, &rv) in leaves {
                        self.storage_r3_scratch.upsert(&rk, rv, epoch, &mut noop)?;
                    }
                    break;
                }
                return Err(e);
            }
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

        // Phase 1: ONE batched O_DIRECT cold reveal for every blinded account + storage path!
        let _ = self.reveal_batch_coalesced(coalesced, capture_undo)?;

        let mut undo = UndoDelta::default();

        // Phase 2: Capture prior account leaves if undo requested.
        let touched_accounts = coalesced.all_touched_accounts();
        if capture_undo {
            for &ha in &touched_accounts {
                let prior = self.lookup_resident_account_leaf(&ha);
                undo.prior_accounts.push((ha, prior));
            }
        }

        // Phase 3: Apply selfdestructs (wipe storage trie + delete account leaf).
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
            self.upsert_account_leaf(ha, LeafVal::EMPTY, epoch)?;
        }

        // Phase 4: Apply storage slot mutations and recompute affected storage roots.
        let mut updated_storage_roots: BTreeMap<H256, H256> = BTreeMap::new();
        for (&ha, slot_map) in &coalesced.storage {
            if capture_undo && !coalesced.destroyed.contains(&ha) {
                let mut prior_slots = Vec::with_capacity(slot_map.len());
                for &hs in slot_map.keys() {
                    let prev = self.lookup_resident_slot_leaf(&ha, &hs);
                    prior_slots.push((hs, prev));
                }
                undo.prior_storage.push((ha, prior_slots));
            }
            let new_sr = self.apply_storage_mutations(ha, slot_map, epoch)?;
            updated_storage_roots.insert(ha, new_sr);
        }

        // Phase 5: Apply explicit account mutations + propagate updated storage roots.
        for &ha in &touched_accounts {
            if let Some(acc_opt) = coalesced.accounts.get(&ha) {
                match acc_opt {
                    Some(acc) => {
                        let mut full = *acc;
                        full.storage_root = self.current_storage_root_cached(&ha);
                        let lv = encode_account_rlp(&full)?;
                        self.upsert_account_leaf(ha, lv, epoch)?;
                    }
                    None => {
                        self.upsert_account_leaf(ha, LeafVal::EMPTY, epoch)?;
                    }
                }
            } else if let Some(&new_sr) = updated_storage_roots.get(&ha) {
                // Storage changed without an explicit account entry in delta:
                // preserve existing nonce/balance/code_hash if account exists.
                if let Some(existing_lv) = self.lookup_resident_account_leaf(&ha) {
                    let mut acc = decode_account_rlp(existing_lv.as_slice())?;
                    if acc.storage_root != new_sr {
                        acc.storage_root = new_sr;
                        let lv = encode_account_rlp(&acc)?;
                        self.upsert_account_leaf(ha, lv, epoch)?;
                    }
                }
            }
        }

        // Phase 6: Compute exact 16-shard Ethereum MPT state root via WorkerPool + AVX-512F Keccak-256.
        self.state_root_dirty = true;
        let root = self.state_root()?;

        // Phase 7: Strictly enforce max_ram_bytes via CLOCK eviction to MerkleSlabBackend.
        if enforce_budget && self.resident_ram_bytes() > self.config.max_ram_bytes {
            let _ = self.enforce_ram_budget(block_num)?;
        }

        Ok((root, undo))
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
            let m = fake.storage.entry(*ha).or_default();
            for &(hs, _) in slots {
                m.insert(hs, LeafVal::EMPTY);
            }
        }
        let _ = self.reveal_batch_coalesced(&fake, false)?;

        // Restore wiped storages first (clear any post-selfdestruct recreated slots).
        for &ha in &undo.wiped_storages {
            self.wipe_storage_trie(ha);
        }

        // Restore prior storage slots.
        for (ha, prior_slots) in &undo.prior_storage {
            let mut slot_map = BTreeMap::new();
            for &(hs, prev_opt) in prior_slots {
                slot_map.insert(hs, prev_opt.unwrap_or(LeafVal::EMPTY));
            }
            let _ = self.apply_storage_mutations(*ha, &slot_map, epoch)?;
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
            Some(StorageTrieEntry::ResidentSmall { leaves, .. }) => leaves.get(hs).copied(),
            Some(StorageTrieEntry::ResidentLarge { buckets, .. }) => {
                let sn0 = hs.nibble(0) as usize;
                match &buckets[sn0] {
                    StorageBucket::Resident { leaves, .. } => leaves.get(hs).copied(),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn snapshot_resident_storage(&self, ha: &H256) -> Vec<(H256, LeafVal)> {
        match self.storage_tries.get(ha) {
            Some(StorageTrieEntry::ResidentSmall { leaves, .. }) => {
                leaves.iter().map(|(&k, &v)| (k, v)).collect()
            }
            Some(StorageTrieEntry::ResidentLarge { buckets, .. }) => {
                let mut out = Vec::new();
                for b in buckets.iter() {
                    if let StorageBucket::Resident { leaves, .. } = b {
                        out.extend(leaves.iter().map(|(&k, &v)| (k, v)));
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
        if let Some(StorageTrieEntry::ResidentLarge { r3, .. }) = self.storage_tries.remove(&ha) {
            add_r3_stats(&mut self.cumulative_r3_stats, r3.total_stats());
        }
        if !self.backend.list_scope_entries(&ha.0).is_empty() {
            self.pending_storage_tombstones.insert(ha);
        }
    }

    fn apply_storage_mutations(
        &mut self,
        ha: H256,
        slot_map: &BTreeMap<H256, LeafVal>,
        epoch: Epoch,
    ) -> Result<H256> {
        if slot_map.is_empty() {
            return Ok(self.current_storage_root_cached(&ha));
        }

        // Remove from pending tombstones if non-empty slots are being written.
        let has_non_empty = slot_map.values().any(|v| !v.is_empty());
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
                for (&hs, &lv) in slot_map {
                    if lv.is_empty() {
                        leaves.remove(&hs);
                    } else {
                        leaves.insert(hs, lv);
                    }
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
                for (&hs, &lv) in slot_map {
                    let sn0 = hs.nibble(0) as usize;
                    // Upsert into ParallelR3 FIRST using PRE-mutation bucket leaves for reveal verification!
                    let upsert_res = {
                        let mut prov = StorageBucketReveal {
                            scope_key: ha.0,
                            buckets,
                            backend: &mut self.backend,
                        };
                        r3.upsert(&hs, lv, epoch, &mut prov)
                    };
                    if let Err(e) = upsert_res {
                        if is_slab_full(&e) {
                            // Rebuild ParallelR3 with 2x capacity from all 16 buckets.
                            self.grow_large_storage_r3(ha, r3, buckets, epoch)?;
                            let mut prov = StorageBucketReveal {
                                scope_key: ha.0,
                                buckets,
                                backend: &mut self.backend,
                            };
                            r3.upsert(&hs, lv, epoch, &mut prov)?;
                        } else {
                            self.storage_tries.insert(ha, entry);
                            return Err(e);
                        }
                    }

                    // Now update the resident bucket with the post-mutation leaf.
                    match &mut buckets[sn0] {
                        StorageBucket::Resident {
                            leaves,
                            dirty_for_slab,
                            clock_ref: b_ref,
                        } => {
                            if lv.is_empty() {
                                leaves.remove(&hs);
                            } else {
                                leaves.insert(hs, lv);
                            }
                            *dirty_for_slab = true;
                            *b_ref = true;
                        }
                        StorageBucket::Empty => {
                            if !lv.is_empty() {
                                let mut m = BTreeMap::new();
                                m.insert(hs, lv);
                                buckets[sn0] = StorageBucket::Resident {
                                    leaves: m,
                                    dirty_for_slab: true,
                                    clock_ref: true,
                                };
                            }
                        }
                        StorageBucket::Blinded { .. } => {
                            // Should already have been revealed; safety fallback.
                            let mut m = BTreeMap::new();
                            if !lv.is_empty() {
                                m.insert(hs, lv);
                            }
                            buckets[sn0] = StorageBucket::Resident {
                                leaves: m,
                                dirty_for_slab: true,
                                clock_ref: true,
                            };
                        }
                    }
                }
                let r = r3.compute_root_with_pool(&self.pool)?;
                *storage_root = r;
                *dirty_root = false;
                *clock_ref = true;
                *last_epoch = epoch;
                (r, r == EMPTY_ROOT_HASH)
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

        let cap = self.config.nodes_per_shard.max((leaves.len() / 4) + 128);
        let mut r3 = ParallelR3::new(cap);
        let mut noop = NoopReveal;
        let mut maps: [BTreeMap<H256, LeafVal>; 16] = core::array::from_fn(|_| BTreeMap::new());
        for (k, v) in leaves {
            r3.upsert(&k, v, epoch, &mut noop)?;
            maps[k.nibble(0) as usize].insert(k, v);
        }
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

    fn grow_large_storage_r3(
        &mut self,
        ha: H256,
        r3: &mut Box<ParallelR3>,
        buckets: &mut Box<[StorageBucket; 16]>,
        epoch: Epoch,
    ) -> Result<()> {
        // Reveal any still-blinded buckets for this scope so we can rebuild cleanly.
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
            let res = self.backend.read_batch(&queries)?;
            for (nib, leaves) in nibs.into_iter().zip(res) {
                let mut m = BTreeMap::new();
                for (k, v) in leaves {
                    m.insert(k, v);
                }
                buckets[nib] = StorageBucket::Resident {
                    leaves: m,
                    dirty_for_slab: false,
                    clock_ref: true,
                };
            }
        }
        let total_leaves: usize = buckets
            .iter()
            .map(|b| match b {
                StorageBucket::Resident { leaves, .. } => leaves.len(),
                _ => 0,
            })
            .sum();
        let new_cap = (total_leaves / 2 + 256).max(self.config.nodes_per_shard * 2);
        add_r3_stats(&mut self.cumulative_r3_stats, r3.total_stats());
        let mut new_r3 = ParallelR3::new(new_cap);
        let mut noop = NoopReveal;
        for b in buckets.iter() {
            if let StorageBucket::Resident { leaves, .. } = b {
                for (&k, &v) in leaves {
                    new_r3.upsert(&k, v, epoch, &mut noop)?;
                }
            }
        }
        **r3 = new_r3;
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
            self.account_shards[n0] = AccountShardSlot::Live(Box::new(R3Shard::new(
                n0 as u8,
                self.config.nodes_per_shard,
            )));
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
            let res = self.backend.read_batch(&queries)?;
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
                let res = self.backend.read_batch(&[RevealQuery {
                    scope_key: ACCOUNT_SCOPE_KEY,
                    prefix: PrefixNibbles::from_one_nibble(sole_nib as u8),
                }])?;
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
            let res = self.backend.read_batch(&[RevealQuery {
                scope_key: ACCOUNT_SCOPE_KEY,
                prefix: PrefixNibbles::from_two_nibbles(n0, n1),
            }])?;
            self.cold_reveal_batches += 1;
            self.cold_reveal_queries += 1;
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
            let res = self.backend.read_batch(&[RevealQuery {
                scope_key: ha.0,
                prefix: PrefixNibbles::EMPTY,
            }])?;
            self.cold_reveal_batches += 1;
            self.cold_reveal_queries += 1;
            let leaves = res.into_iter().next().unwrap_or_default();
            let epoch = self.current_epoch;
            self.hydrate_blinded_storage(ha, leaves, epoch)?;
        } else if let Some(StorageTrieEntry::ResidentLarge { buckets, .. }) =
            self.storage_tries.get(&ha)
        {
            let sn0 = hs.nibble(0);
            if matches!(buckets[sn0 as usize], StorageBucket::Blinded { .. }) {
                let res = self.backend.read_batch(&[RevealQuery {
                    scope_key: ha.0,
                    prefix: PrefixNibbles::from_one_nibble(sn0),
                }])?;
                self.cold_reveal_batches += 1;
                self.cold_reveal_queries += 1;
                let leaves = res.into_iter().next().unwrap_or_default();
                let mut map = BTreeMap::new();
                for (k, v) in leaves {
                    map.insert(k, v);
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
            let res = self.backend.read_batch(&[RevealQuery {
                scope_key: ha.0,
                prefix: PrefixNibbles::EMPTY,
            }])?;
            self.cold_reveal_batches += 1;
            self.cold_reveal_queries += 1;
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
                let res = self.backend.read_batch(&queries)?;
                self.cold_reveal_batches += 1;
                self.cold_reveal_queries += queries.len() as u64;
                if let Some(StorageTrieEntry::ResidentLarge { buckets, .. }) =
                    self.storage_tries.get_mut(&ha)
                {
                    for (nib, leaves) in nibs.into_iter().zip(res) {
                        let mut map = BTreeMap::new();
                        for (k, v) in leaves {
                            map.insert(k, v);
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
        if self.resident_ram_bytes() <= self.config.max_ram_bytes {
            return Ok(0);
        }

        let target = (self.config.max_ram_bytes * 3) / 4;
        let mut pending_summaries: Vec<SubtreeSummary> = Vec::new();
        let mut evicted_count = 0u64;

        // 0. First re-blind cold 1-nibble buckets inside large hot storage tries
        // (only if the scope is already sharded on disk, or flushing all buckets together).
        for (&ha, entry) in &mut self.storage_tries {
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
                        let prev = core::mem::replace(b, StorageBucket::Empty);
                        if let StorageBucket::Resident {
                            leaves,
                            dirty_for_slab,
                            ..
                        } = prev
                        {
                            let cnt = leaves.len() as u32;
                            if dirty_for_slab && cnt > 0 {
                                pending_summaries.push(build_bucket_summary(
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
                            reblinded_any = true;
                            evicted_count += 1;
                        }
                    }
                }
                if reblinded_any {
                    r3.set_watermarks(1, 2);
                    let _ = r3.evict_all(self.current_epoch.saturating_add(1));
                }
            }
        }

        // 1. CLOCK sweep over resident storage tries (two passes: second-chance, then evict).
        let mut storage_keys: Vec<H256> = self.storage_tries.keys().copied().collect();
        storage_keys.sort_unstable();
        let n_storage = storage_keys.len();
        if n_storage > 0 {
            let start = self.storage_clock_cursor % n_storage;
            let mut visited = 0usize;
            for pass in 0..2u8 {
                for step in 0..n_storage {
                    if self.resident_ram_bytes() <= target {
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
                        let blinded = self.evict_storage_entry_to_summaries(
                            ha,
                            entry,
                            &mut pending_summaries,
                        );
                        self.storage_tries.insert(ha, blinded);
                        self.storage_tries_evicted += 1;
                        self.subtrees_evicted += 1;
                        evicted_count += 1;
                    }
                }
            }
            self.storage_clock_cursor = visited;
        }

        // 2. CLOCK sweep over the 256 two-nibble account buckets.
        if self.resident_ram_bytes() > target {
            for pass in 0..2u8 {
                for _ in 0..256 {
                    if self.resident_ram_bytes() <= target {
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
                            self.subtrees_evicted += 1;
                            evicted_count += 1;
                        }
                    }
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
        let min_reader_epoch = self.current_epoch.saturating_add(1);
        if self.resident_ram_bytes() > target {
            for slot in &mut self.account_shards {
                if let AccountShardSlot::Live(sh) = slot {
                    sh.set_watermarks(1, 2);
                    let freed = sh.evict_to_watermark(min_reader_epoch);
                    if freed > 0 {
                        self.subtrees_evicted += freed;
                        evicted_count += freed;
                    }
                }
            }
        }

        // 6. If RAM STILL exceeds max_ram_bytes (e.g. ultra-tiny budget), evict entire cold
        // live R3Shards to 32-byte ColdBlinded { root_hash } stubs (first flushing any
        // remaining dirty buckets inside those shards).
        if self.resident_ram_bytes() > self.config.max_ram_bytes {
            let mut shard_flush = Vec::new();
            let mut shards_to_blind = Vec::new();
            for _ in 0..16 {
                if self.resident_ram_bytes() <= target {
                    break;
                }
                let s = self.shard_clock_hand;
                self.shard_clock_hand = (s + 1) & 0x0f;
                if let AccountShardSlot::Live(sh) = &mut self.account_shards[s] {
                    if sh.is_empty() {
                        continue;
                    }
                    let root_hash = sh.compute_root()?;
                    // Flush all resident buckets of shard s first so slab has 100% of leaves.
                    let base = s << 4;
                    for n1 in 0..16usize {
                        let bidx = base + n1;
                        if matches!(self.account_buckets[bidx], AccountBucket::Resident { .. }) {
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
                            }
                        }
                    }
                    shards_to_blind.push((s, root_hash));
                    // Estimate remaining RAM early by replacing shard right after flushing.
                    if let AccountShardSlot::Live(old) = core::mem::replace(
                        &mut self.account_shards[s],
                        AccountShardSlot::ColdBlinded { root_hash },
                    ) {
                        add_r3_stats(&mut self.cumulative_r3_stats, old.stats);
                    }
                    self.account_shards_evicted += 1;
                    self.subtrees_evicted += 1;
                    evicted_count += 1;
                }
            }
            if !shard_flush.is_empty() {
                let _ = self.backend.write_slab(block_num, &mut shard_flush)?;
            }
            let _ = shards_to_blind;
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
                    out.push(build_bucket_summary(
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
                let mut fallback_bucket: Option<(u8, BTreeMap<H256, LeafVal>)> = None;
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
                                    out.push(build_bucket_summary(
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
                    out.push(build_bucket_summary(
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
                    dirty_summaries.push(build_bucket_summary(
                        ACCOUNT_SCOPE_KEY,
                        pref,
                        H256::ZERO,
                        leaves.clone(),
                    ));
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
                            dirty_summaries.push(build_bucket_summary(
                                ha.0,
                                PrefixNibbles::EMPTY,
                                *storage_root,
                                leaves.clone(),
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
                                dirty_summaries.push(build_bucket_summary(
                                    ha.0,
                                    pref,
                                    *storage_root,
                                    leaves.clone(),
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
                                dirty_summaries.push(build_bucket_summary(
                                    ha.0,
                                    pref,
                                    *storage_root,
                                    leaves.clone(),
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

#[inline]
fn add_r3_stats(dst: &mut R3Stats, src: R3Stats) {
    dst.hashes_computed += src.hashes_computed;
    dst.simd_x8_batches += src.simd_x8_batches;
    dst.nodes_reblinded += src.nodes_reblinded;
    dst.stubs_revealed += src.stubs_revealed;
}
