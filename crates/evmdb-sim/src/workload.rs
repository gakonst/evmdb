//! Deterministic Ethereum + TIP-20 state/KV workload generator, transaction executor,
//! reference KV oracle, and bit-exact parity verifiers.

use std::collections::{BTreeMap, BTreeSet};

use evmdb_disk::{EvmdbDiskStore, ForkId};
use evmdb_trie::{
    EvmdbTrie, HashedStateDelta, MerkleSlabBackend, StateDelta, decode_account_rlp,
    encode_account_rlp, encode_slot_rlp,
};
use tempodb_primitives::{
    Account, Address, EMPTY_CODE_HASH, EMPTY_ROOT_HASH, Error, H256, KeccakHasher, Prng, Result,
    SlotKey, U256, keccak256,
};
use tempodb_r3::RefStateOracle;

/// Canonical table IDs stored in `EvmdbDiskStore`.
pub const TABLE_ACCOUNTS: u8 = 0;
pub const TABLE_STORAGE: u8 = 1;
pub const TABLE_BYTECODE: u8 = 2;
pub const TABLE_TIP20_META: u8 = 3;

/// Single KV mutation: `(table_id, key, Option<value>)` where `None` is a tombstone.
pub type KvOp = (u8, Vec<u8>, Option<Vec<u8>>);

/// Exact inverse KV operations to roll back canonical L0 writes during an EngineTree reorg.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct KvUndo {
    pub prior: Vec<KvOp>,
}

/// Deterministic Ethereum + TIP-20 workload parameters.
#[derive(Debug, Clone)]
pub struct WorldParams {
    pub addresses: Vec<Address>,
    pub slots: Vec<SlotKey>,
    pub tip20_tokens: Vec<Address>,
    pub hot_slots: Vec<SlotKey>,
}

impl WorldParams {
    pub fn generate(seed: u64, num_accounts: usize, num_slots: usize) -> Self {
        let mut rng = Prng::from_seed(seed ^ 0x51A7_E001_CAFE_BEEFu64);
        let mut addresses = Vec::with_capacity(num_accounts);
        for i in 0..num_accounts {
            let mut raw = [0u8; 20];
            let h = keccak256(&(seed.wrapping_add(i as u64)).to_le_bytes());
            raw.copy_from_slice(&h.0[..20]);
            // Ensure deterministic uniqueness across small pools.
            raw[18] = ((i >> 8) & 0xff) as u8;
            raw[19] = (i & 0xff) as u8;
            addresses.push(Address(raw));
        }

        let mut slots = Vec::with_capacity(num_slots);
        for i in 0..num_slots {
            let v = if i < 6 {
                // Low-index Solidity/TIP-20 metadata slots (totalSupply, feeVault, etc.)
                U256::from_u64(i as u64)
            } else {
                let mut be = [0u8; 32];
                let a = rng.next_u64();
                let b = rng.next_u64();
                be[0..8].copy_from_slice(&a.to_be_bytes());
                be[8..16].copy_from_slice(&b.to_be_bytes());
                be[24..32].copy_from_slice(&(i as u64).to_be_bytes());
                U256::from_be_bytes(be)
            };
            slots.push(v);
        }

        let tip20_count = 3.min(addresses.len());
        let tip20_tokens = addresses[..tip20_count].to_vec();
        let hot_count = 4.min(slots.len());
        let hot_slots = slots[..hot_count].to_vec();

        Self {
            addresses,
            slots,
            tip20_tokens,
            hot_slots,
        }
    }
}

/// Deterministic transaction specification persisted in Static Files for Option B
/// full tx-replay fallback recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimTx {
    /// Order-sensitive TIP-20 transfer: debits sender balance slot, credits receiver
    /// balance slot, coalesces hot fee/volume counter slot, and bumps sender nonce.
    Tip20Transfer {
        token: Address,
        from: Address,
        to: Address,
        amount: u64,
        fee: u64,
        hot_fee_slot: SlotKey,
    },
    /// Account nonce/balance update with optional synthetic contract bytecode deployment
    /// (bytecode >= 600 B exercises multi-sector `SECTOR_MAGIC_LARGE` disk slab entries).
    AccountUpdate {
        addr: Address,
        balance_add: u64,
        bump_nonce: bool,
        deploy_code_seed: Option<(u64, usize)>,
    },
    /// Direct storage slot write (`U256::ZERO` triggers MPT zero-deletion & KV tombstone).
    StorageWrite {
        addr: Address,
        slot: SlotKey,
        value: U256,
    },
    /// Explicit account deletion (removes account leaf only).
    AccountDelete { addr: Address },
    /// Selfdestruct (wipes account leaf + entire storage trie), optionally recreating
    /// the account + one fresh slot in the same block.
    Selfdestruct {
        addr: Address,
        recreate: Option<(u64, SlotKey, U256)>,
    },
}

/// Complete block execution artifact containing transactions (for tx-replay fallback),
/// BAL / post-state-diff (`StateDelta` & `HashedStateDelta`), and canonical KV mutations.
#[derive(Debug, Clone)]
pub struct BlockBundle {
    pub block_num: u64,
    pub block_hash: H256,
    pub parent_hash: H256,
    pub txs: Vec<SimTx>,
    pub delta: StateDelta,
    pub kv_ops: Vec<KvOp>,
}

/// Reference exact KV oracle mirroring all tables in `EvmdbDiskStore`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct KvOracle {
    entries: BTreeMap<(u8, Vec<u8>), Vec<u8>>,
}

impl KvOracle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apply_op(&mut self, table_id: u8, key: Vec<u8>, value: Option<Vec<u8>>) -> KvOp {
        let prev = match value {
            Some(v) => self.entries.insert((table_id, key.clone()), v),
            None => self.entries.remove(&(table_id, key.clone())),
        };
        (table_id, key, prev)
    }

    pub fn apply_ops(&mut self, ops: &[KvOp]) -> KvUndo {
        // Record earliest prior value per unique (table_id, key) so rollback restores pre-block state.
        let mut seen: BTreeSet<(u8, Vec<u8>)> = BTreeSet::new();
        let mut prior = Vec::new();
        for (tid, k, v) in ops {
            let key_pair = (*tid, k.clone());
            if seen.insert(key_pair.clone()) {
                let prev = self.entries.get(&key_pair).cloned();
                prior.push((*tid, k.clone(), prev));
            }
            match v {
                Some(val) => {
                    self.entries.insert(key_pair, val.clone());
                }
                None => {
                    self.entries.remove(&key_pair);
                }
            }
        }
        KvUndo { prior }
    }

    pub fn apply_undo(&mut self, undo: &KvUndo) {
        for (tid, k, v) in &undo.prior {
            match v {
                Some(val) => {
                    self.entries.insert((*tid, k.clone()), val.clone());
                }
                None => {
                    self.entries.remove(&(*tid, k.clone()));
                }
            }
        }
    }

    pub fn get(&self, table_id: u8, key: &[u8]) -> Option<&[u8]> {
        self.entries
            .get(&(table_id, key.to_vec()))
            .map(Vec::as_slice)
    }

    pub fn scan_table(&self, table_id: u8) -> Vec<(Vec<u8>, Vec<u8>)> {
        self.entries
            .iter()
            .filter(|((tid, _), _)| *tid == table_id)
            .map(|((_, k), v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn scan_prefix(&self, table_id: u8, prefix: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
        self.entries
            .iter()
            .filter(|((tid, k), _)| *tid == table_id && k.starts_with(prefix))
            .map(|((_, k), v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn scan_range(
        &self,
        table_id: u8,
        start: &[u8],
        end: Option<&[u8]>,
    ) -> Vec<(Vec<u8>, Vec<u8>)> {
        self.entries
            .iter()
            .filter(|((tid, k), _)| {
                if *tid != table_id {
                    return false;
                }
                let ge_start = k.as_slice() >= start;
                let lt_end = match end {
                    Some(e) => k.as_slice() < e,
                    None => true,
                };
                ge_start && lt_end
            })
            .map(|((_, k), v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Deterministic cryptographic digest over every live `(table_id, key, value)` entry.
    pub fn digest(&self) -> H256 {
        let mut hasher = KeccakHasher::new();
        for ((tid, k), v) in &self.entries {
            hasher.update(&[*tid]);
            hasher.update(&(k.len() as u32).to_le_bytes());
            hasher.update(k);
            hasher.update(&(v.len() as u32).to_le_bytes());
            hasher.update(v);
        }
        hasher.finalize()
    }
}

/// Canonical 52-byte key for `TABLE_STORAGE`: `address (20 B) || slot_be (32 B)`.
pub fn storage_kv_key(addr: &Address, slot: &SlotKey) -> Vec<u8> {
    let mut k = Vec::with_capacity(52);
    k.extend_from_slice(addr.as_bytes());
    k.extend_from_slice(slot.as_be_bytes());
    k
}

/// Canonical 24-byte key for `TABLE_TIP20_META`: `token_address (20 B) || tag (4 B)`.
pub fn tip20_meta_key(token: &Address, tag: u32) -> Vec<u8> {
    let mut k = Vec::with_capacity(24);
    k.extend_from_slice(token.as_bytes());
    k.extend_from_slice(&tag.to_be_bytes());
    k
}

/// Derive a deterministic TIP-20 balance storage slot for `holder`.
pub fn tip20_balance_slot(holder: &Address) -> SlotKey {
    let mut buf = [0u8; 32];
    buf[0..12].copy_from_slice(b"TIP20_BAL_V1");
    buf[12..32].copy_from_slice(holder.as_bytes());
    U256::from_be_bytes(keccak256(&buf).0)
}

/// Deterministically synthesize contract bytecode of `len` bytes from `seed`.
pub fn synth_bytecode(code_seed: u64, len: usize) -> Vec<u8> {
    let mut rng = Prng::from_seed(code_seed ^ 0xC0DE_BA5E_1111_2222u64);
    let mut out = vec![0u8; len];
    let mut i = 0usize;
    while i < len {
        let w = rng.next_u64().to_le_bytes();
        let take = (len - i).min(8);
        out[i..i + take].copy_from_slice(&w[..take]);
        i += take;
    }
    out
}

/// Derive a deterministic block hash from `(seed, block_num, branch_tag)`.
pub fn make_block_hash(seed: u64, block_num: u64, branch_tag: u64) -> H256 {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(&seed.to_le_bytes());
    buf[8..16].copy_from_slice(&block_num.to_le_bytes());
    buf[16..24].copy_from_slice(&branch_tag.to_le_bytes());
    keccak256(&buf)
}

/// Convert a raw `StateDelta` into a pre-hashed `HashedStateDelta`.
pub fn to_hashed_delta(delta: &StateDelta) -> HashedStateDelta {
    let mut h = HashedStateDelta::new();
    for &addr in &delta.destroyed_accounts {
        h.destroy_account(keccak256(addr.as_bytes()));
    }
    for &(addr, acc_opt) in &delta.accounts {
        let ha = keccak256(addr.as_bytes());
        match acc_opt {
            Some(acc) => h.put_account(ha, acc),
            None => h.delete_account(ha),
        }
    }
    for &(addr, slot, val) in &delta.storage {
        h.put_slot(
            keccak256(addr.as_bytes()),
            keccak256(slot.as_be_bytes()),
            val,
        );
    }
    h
}

/// Apply a `StateDelta` to `RefStateOracle` with exact `EvmdbTrie` semantics.
pub fn apply_delta_to_oracle(oracle: &mut RefStateOracle, delta: &StateDelta) {
    for &addr in &delta.destroyed_accounts {
        oracle.destroy_account(addr);
    }
    for &(addr, acc_opt) in &delta.accounts {
        oracle.put_account(addr, acc_opt);
    }
    for &(addr, slot, val) in &delta.storage {
        oracle.put_slot(addr, slot, val);
    }
}

/// Read-only state provider abstraction so `execute_txs` works identically against:
/// 1. `RefStateOracle` + `KvOracle` (oracle generation), AND
/// 2. Live reopened `EvmdbTrie` + `EvmdbDiskStore` (Option B tx-replay fallback recovery!).
pub trait SimStateView {
    fn read_account(&mut self, addr: &Address) -> Result<Option<Account>>;
    fn read_slot(&mut self, addr: &Address, slot: &SlotKey) -> Result<U256>;
    fn list_account_storage_keys(&mut self, addr: &Address) -> Result<Vec<Vec<u8>>>;
}

/// Oracle-backed `SimStateView` used during forward block generation.
#[derive(Debug)]
pub struct OracleStateView<'a> {
    pub oracle: &'a RefStateOracle,
    pub kv: &'a KvOracle,
}

impl SimStateView for OracleStateView<'_> {
    fn read_account(&mut self, addr: &Address) -> Result<Option<Account>> {
        Ok(self.oracle.get_account(addr))
    }

    fn read_slot(&mut self, addr: &Address, slot: &SlotKey) -> Result<U256> {
        Ok(self.oracle.get_slot(addr, slot))
    }

    fn list_account_storage_keys(&mut self, addr: &Address) -> Result<Vec<Vec<u8>>> {
        Ok(self
            .kv
            .scan_prefix(TABLE_STORAGE, addr.as_bytes())
            .into_iter()
            .map(|(k, _)| k)
            .collect())
    }
}

/// Live `EvmdbTrie` + `EvmdbDiskStore` backed `SimStateView` used during authentic
/// Option B full tx-replay fallback recovery!
#[derive(Debug)]
pub struct LiveStateView<'a, B: MerkleSlabBackend> {
    pub trie: &'a mut EvmdbTrie<B>,
    pub disk: &'a EvmdbDiskStore,
}

impl<B: MerkleSlabBackend> SimStateView for LiveStateView<'_, B> {
    fn read_account(&mut self, addr: &Address) -> Result<Option<Account>> {
        self.trie.get_account(addr)
    }

    fn read_slot(&mut self, addr: &Address, slot: &SlotKey) -> Result<U256> {
        self.trie.get_slot(addr, slot)
    }

    fn list_account_storage_keys(&mut self, addr: &Address) -> Result<Vec<Vec<u8>>> {
        let iter = self.disk.scan_prefix(TABLE_STORAGE, addr.as_bytes())?;
        let mut keys = Vec::new();
        for item in iter {
            let (k, _) = item?;
            keys.push(k);
        }
        Ok(keys)
    }
}

#[inline]
fn u256_low_u64(v: U256) -> u64 {
    let b = v.as_be_bytes();
    u64::from_be_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]])
}

#[inline]
fn u256_add_u64(v: U256, add: u64) -> U256 {
    let cur = u256_low_u64(v);
    U256::from_u64(cur.saturating_add(add))
}

/// Execute a sequence of `SimTx` deterministically against `view` (handling intra-block
/// read-after-write dependencies!) to produce the exact `StateDelta` and `Vec<KvOp>`.
///
/// Notice that because `EvmdbTrie` applies `destroyed_accounts` before `accounts`/`storage`,
/// we only schedule `Selfdestruct` at most once per address at the start of a block, or track
/// exact end-of-block state per touched address so `delta` and `kv_ops` are always canonical
/// and 100% reproducible by both BAL replay and full tx-replay fallback!
pub fn execute_txs<V: SimStateView>(
    view: &mut V,
    block_num: u64,
    txs: &[SimTx],
) -> Result<(StateDelta, Vec<KvOp>)> {
    let mut destroyed: BTreeSet<Address> = BTreeSet::new();
    let mut acc_cache: BTreeMap<Address, Option<Account>> = BTreeMap::new();
    let mut slot_cache: BTreeMap<(Address, SlotKey), U256> = BTreeMap::new();
    let mut extra_kv_ops: Vec<KvOp> = Vec::new();
    let mut wiped_storage_kv_keys: BTreeSet<Vec<u8>> = BTreeSet::new();

    let load_account = |addr: Address,
                        view: &mut V,
                        destroyed: &BTreeSet<Address>,
                        acc_cache: &mut BTreeMap<Address, Option<Account>>|
     -> Result<Option<Account>> {
        if let Some(cached) = acc_cache.get(&addr) {
            return Ok(*cached);
        }
        if destroyed.contains(&addr) {
            return Ok(None);
        }
        let acc = view.read_account(&addr)?;
        acc_cache.insert(addr, acc);
        Ok(acc)
    };

    let load_slot = |addr: Address,
                     slot: SlotKey,
                     view: &mut V,
                     destroyed: &BTreeSet<Address>,
                     slot_cache: &mut BTreeMap<(Address, SlotKey), U256>|
     -> Result<U256> {
        if let Some(&v) = slot_cache.get(&(addr, slot)) {
            return Ok(v);
        }
        if destroyed.contains(&addr) {
            return Ok(U256::ZERO);
        }
        let v = view.read_slot(&addr, &slot)?;
        slot_cache.insert((addr, slot), v);
        Ok(v)
    };

    for (tx_idx, tx) in txs.iter().enumerate() {
        match tx {
            SimTx::Tip20Transfer {
                token,
                from,
                to,
                amount,
                fee,
                hot_fee_slot,
            } => {
                // Ensure token contract account exists.
                let mut tok_acc = load_account(*token, view, &destroyed, &mut acc_cache)?
                    .unwrap_or(Account {
                        nonce: 1,
                        balance: U256::ZERO,
                        storage_root: EMPTY_ROOT_HASH,
                        code_hash: keccak256(token.as_bytes()),
                    });
                tok_acc.nonce = tok_acc.nonce.saturating_add(1);
                acc_cache.insert(*token, Some(tok_acc));

                // Bump sender nonce & ensure sender exists.
                let mut from_acc = load_account(*from, view, &destroyed, &mut acc_cache)?
                    .unwrap_or(Account {
                        nonce: 0,
                        balance: U256::from_u64(1_000_000),
                        storage_root: EMPTY_ROOT_HASH,
                        code_hash: EMPTY_CODE_HASH,
                    });
                from_acc.nonce = from_acc.nonce.saturating_add(1);
                acc_cache.insert(*from, Some(from_acc));

                // Order-sensitive TIP-20 balance updates on token contract storage!
                let from_slot = tip20_balance_slot(from);
                let to_slot = tip20_balance_slot(to);
                let from_bal = u256_low_u64(load_slot(
                    *token,
                    from_slot,
                    view,
                    &destroyed,
                    &mut slot_cache,
                )?);
                // Fund sender implicitly if low so transfers remain lively & order-sensitive:
                // mix previous balance + amount so reversing tx order yields a different result!
                let effective_from = if from_bal >= *amount {
                    from_bal - *amount
                } else {
                    from_bal.wrapping_add(*amount ^ ((tx_idx as u64 + 1) * 0x9E37))
                };
                slot_cache.insert((*token, from_slot), U256::from_u64(effective_from));

                let to_bal = u256_low_u64(load_slot(
                    *token,
                    to_slot,
                    view,
                    &destroyed,
                    &mut slot_cache,
                )?);
                // Non-commutative mix (multiply-add with tx_idx) makes intra-block tx order critical!
                let new_to = to_bal
                    .wrapping_mul(3)
                    .wrapping_add(*amount)
                    .wrapping_add((tx_idx as u64) + 1);
                slot_cache.insert((*token, to_slot), U256::from_u64(new_to));

                // Coalescing hot fee/volume slot on the TIP-20 token contract.
                let cur_fee = load_slot(*token, *hot_fee_slot, view, &destroyed, &mut slot_cache)?;
                let next_fee = u256_add_u64(cur_fee, *fee);
                slot_cache.insert((*token, *hot_fee_slot), next_fee);

                // Also update TABLE_TIP20_META (exercises multi-table coalescing & prefix scans).
                let meta_key = tip20_meta_key(token, 1);
                let mut meta_val = Vec::with_capacity(16);
                meta_val.extend_from_slice(&block_num.to_le_bytes());
                meta_val.extend_from_slice(&u256_low_u64(next_fee).to_le_bytes());
                extra_kv_ops.push((TABLE_TIP20_META, meta_key, Some(meta_val)));
            }
            SimTx::AccountUpdate {
                addr,
                balance_add,
                bump_nonce,
                deploy_code_seed,
            } => {
                let mut acc =
                    load_account(*addr, view, &destroyed, &mut acc_cache)?.unwrap_or(Account {
                        nonce: 0,
                        balance: U256::ZERO,
                        storage_root: EMPTY_ROOT_HASH,
                        code_hash: EMPTY_CODE_HASH,
                    });
                acc.balance = u256_add_u64(acc.balance, *balance_add);
                if *bump_nonce {
                    acc.nonce = acc.nonce.saturating_add(1);
                }
                if let Some((cseed, clen)) = deploy_code_seed {
                    let code = synth_bytecode(*cseed, *clen);
                    let ch = keccak256(&code);
                    acc.code_hash = ch;
                    extra_kv_ops.push((TABLE_BYTECODE, ch.0.to_vec(), Some(code)));
                }
                acc_cache.insert(*addr, Some(acc));
            }
            SimTx::StorageWrite { addr, slot, value } => {
                // Ensure account exists so storage root updates affect MPT state_root!
                if load_account(*addr, view, &destroyed, &mut acc_cache)?.is_none() {
                    acc_cache.insert(
                        *addr,
                        Some(Account {
                            nonce: 1,
                            balance: U256::from_u64(10),
                            storage_root: EMPTY_ROOT_HASH,
                            code_hash: EMPTY_CODE_HASH,
                        }),
                    );
                }
                slot_cache.insert((*addr, *slot), *value);
            }
            SimTx::AccountDelete { addr } => {
                acc_cache.insert(*addr, None);
            }
            SimTx::Selfdestruct { addr, recreate } => {
                // Collect existing storage keys on disk to tombstone in TABLE_STORAGE.
                for k in view.list_account_storage_keys(addr)? {
                    wiped_storage_kv_keys.insert(k);
                }
                // Drop any earlier intra-block slot writes for this address.
                slot_cache.retain(|(a, _), _| a != addr);
                destroyed.insert(*addr);
                acc_cache.insert(*addr, None);

                if let Some((new_nonce, fresh_slot, fresh_val)) = recreate {
                    acc_cache.insert(
                        *addr,
                        Some(Account {
                            nonce: *new_nonce,
                            balance: U256::from_u64(block_num.saturating_mul(777) + 1),
                            storage_root: EMPTY_ROOT_HASH,
                            code_hash: EMPTY_CODE_HASH,
                        }),
                    );
                    slot_cache.insert((*addr, *fresh_slot), *fresh_val);
                }
            }
        }
    }

    // Materialize canonical StateDelta + matching KvOps.
    let mut delta = StateDelta::new();
    let mut kv_ops: Vec<KvOp> = Vec::new();

    for &addr in &destroyed {
        delta.destroy_account(addr);
        kv_ops.push((TABLE_ACCOUNTS, addr.as_bytes().to_vec(), None));
    }
    for wiped_key in wiped_storage_kv_keys {
        kv_ops.push((TABLE_STORAGE, wiped_key, None));
    }

    for (&addr, &acc_opt) in &acc_cache {
        match acc_opt {
            Some(mut acc) => {
                // Store canonical account tuple (with storage_root zeroed in raw KV or normalized;
                // EvmdbTrie attaches the live storage_root in the account MPT leaf).
                acc.storage_root = EMPTY_ROOT_HASH;
                delta.put_account(addr, acc);
                let enc = encode_account_rlp(&acc)?;
                kv_ops.push((
                    TABLE_ACCOUNTS,
                    addr.as_bytes().to_vec(),
                    Some(enc.as_slice().to_vec()),
                ));
            }
            None => {
                if !destroyed.contains(&addr) {
                    delta.delete_account(addr);
                }
                kv_ops.push((TABLE_ACCOUNTS, addr.as_bytes().to_vec(), None));
            }
        }
    }

    for (&(addr, slot), &val) in &slot_cache {
        delta.put_slot(addr, slot, val);
        let skey = storage_kv_key(&addr, &slot);
        if val.is_zero() {
            kv_ops.push((TABLE_STORAGE, skey, None));
        } else {
            let enc = encode_slot_rlp(&val)?;
            kv_ops.push((TABLE_STORAGE, skey, Some(enc.as_slice().to_vec())));
        }
    }

    kv_ops.extend(extra_kv_ops);

    Ok((delta, kv_ops))
}

/// Generate a rich deterministic transaction list for `block_num`.
pub fn generate_block_txs(
    rng: &mut Prng,
    params: &WorldParams,
    block_num: u64,
    tx_count: usize,
    allow_selfdestruct: bool,
) -> Vec<SimTx> {
    let mut txs = Vec::with_capacity(tx_count + 2);
    let mut destroyed_in_block: BTreeSet<Address> = BTreeSet::new();

    // Optional selfdestruct (and same-block recreate) placed FIRST in the block so
    // StateDelta's destroyed_accounts ordering matches sequential tx replay 100%!
    if allow_selfdestruct && block_num > 2 && rng.next_u64().is_multiple_of(3) {
        // Never selfdestruct TIP-20 token contracts in the first 3 addresses unless chosen explicitly.
        let pool_start = params
            .tip20_tokens
            .len()
            .min(params.addresses.len().saturating_sub(1));
        let pool_len = (params.addresses.len() - pool_start).max(1);
        let addr = params.addresses[pool_start + ((rng.next_u64() as usize) % pool_len)];
        let recreate = if rng.next_u64().is_multiple_of(2) {
            let fresh_slot = params.slots[(rng.next_u64() as usize) % params.slots.len()];
            let fresh_val =
                U256::from_u64(block_num.saturating_mul(997) + (rng.next_u64() % 500) + 1);
            Some((block_num * 10 + 1, fresh_slot, fresh_val))
        } else {
            None
        };
        destroyed_in_block.insert(addr);
        txs.push(SimTx::Selfdestruct { addr, recreate });
    }

    for i in 0..tx_count {
        let roll = rng.next_u64() % 100;
        if roll < 38 && !params.tip20_tokens.is_empty() && params.addresses.len() >= 2 {
            // TIP-20 transfer with hot-slot coalescing!
            let token = params.tip20_tokens[(rng.next_u64() as usize) % params.tip20_tokens.len()];
            // Zipf-like bias toward first 12 accounts to create heavy multi-block coalescing.
            let hot_pool = 12.min(params.addresses.len());
            let from_idx = if rng.next_u64() % 100 < 70 {
                (rng.next_u64() as usize) % hot_pool
            } else {
                (rng.next_u64() as usize) % params.addresses.len()
            };
            let to_idx = if rng.next_u64() % 100 < 70 {
                (rng.next_u64() as usize) % hot_pool
            } else {
                (rng.next_u64() as usize) % params.addresses.len()
            };
            let from = params.addresses[from_idx];
            let to = params.addresses[to_idx];
            let hot_fee_slot = params.hot_slots[(rng.next_u64() as usize) % params.hot_slots.len()];
            let amount = (rng.next_u64() % 500) + 1;
            let fee = (rng.next_u64() % 25) + 1;
            txs.push(SimTx::Tip20Transfer {
                token,
                from,
                to,
                amount,
                fee,
                hot_fee_slot,
            });
        } else if roll < 62 {
            // Account update (occasionally deploying >500 B bytecode for SECTOR_MAGIC_LARGE).
            let addr = params.addresses[(rng.next_u64() as usize) % params.addresses.len()];
            if destroyed_in_block.contains(&addr) {
                continue;
            }
            let deploy_code_seed = if rng.next_u64().is_multiple_of(8) {
                let len = 640 + ((rng.next_u64() as usize) % 900);
                Some((block_num * 10_000 + i as u64, len))
            } else {
                None
            };
            txs.push(SimTx::AccountUpdate {
                addr,
                balance_add: (rng.next_u64() % 10_000) + 1,
                bump_nonce: true,
                deploy_code_seed,
            });
        } else if roll < 92 {
            // Storage write (30% chance of zero-deletion!).
            let addr = params.addresses[(rng.next_u64() as usize) % params.addresses.len()];
            if destroyed_in_block.contains(&addr) {
                continue;
            }
            let slot = if rng.next_u64() % 100 < 40 {
                // Hot slot overwrite / zero-deletion.
                params.hot_slots[(rng.next_u64() as usize) % params.hot_slots.len()]
            } else {
                params.slots[(rng.next_u64() as usize) % params.slots.len()]
            };
            let value = if rng.next_u64() % 100 < 30 {
                U256::ZERO
            } else {
                U256::from_u64(
                    block_num
                        .saturating_mul(100_000)
                        .saturating_add(i as u64)
                        .saturating_add(1),
                )
            };
            txs.push(SimTx::StorageWrite { addr, slot, value });
        } else {
            // Account deletion (avoid deleting TIP-20 contracts so transfers stay active).
            let pool_start = params
                .tip20_tokens
                .len()
                .min(params.addresses.len().saturating_sub(1));
            let pool_len = (params.addresses.len() - pool_start).max(1);
            let addr = params.addresses[pool_start + ((rng.next_u64() as usize) % pool_len)];
            if destroyed_in_block.contains(&addr) {
                continue;
            }
            txs.push(SimTx::AccountDelete { addr });
        }
    }

    txs
}

/// Apply `kv_ops` to canonical L0 of `EvmdbDiskStore`.
pub fn apply_kv_ops_canonical(disk: &EvmdbDiskStore, ops: &[KvOp]) -> Result<()> {
    disk.put_batch(ops.iter().cloned())
}

/// Apply `kv_ops` into an isolated fork overlay of `EvmdbDiskStore`.
pub fn apply_kv_ops_fork(disk: &EvmdbDiskStore, fork_id: ForkId, ops: &[KvOp]) -> Result<()> {
    for (tid, k, v) in ops {
        disk.put_fork(fork_id, *tid, k.clone(), v.clone())?;
    }
    Ok(())
}

/// Verify 100% bit-exact Ethereum MPT `state_root`, account/slot trie lookups,
/// AND full `EvmdbDiskStore` point, batched cold multi-get, and range/prefix scan parity!
pub fn verify_full_parity<B: MerkleSlabBackend>(
    trie: &mut EvmdbTrie<B>,
    disk: &EvmdbDiskStore,
    oracle: &RefStateOracle,
    kv_oracle: &KvOracle,
    params: &WorldParams,
    full_scan: bool,
) -> Result<()> {
    // 1. 100% bit-exact Ethereum MPT state_root!
    let got_root = trie.state_root()?;
    let exp_root = oracle.state_root();
    if got_root != exp_root {
        return Err(Error::RootMismatch {
            expected: exp_root.0,
            actual: got_root.0,
        });
    }

    // 2. Verify EvmdbTrie account + storage_root + slot point lookups.
    let sample_addrs = if full_scan {
        params.addresses.len()
    } else {
        16.min(params.addresses.len())
    };
    let sample_slots = if full_scan {
        params.slots.len()
    } else {
        6.min(params.slots.len())
    };

    for &addr in params.addresses.iter().take(sample_addrs) {
        let got_acc = trie.get_account(&addr)?;
        let exp_acc = oracle.get_account(&addr);
        if got_acc != exp_acc {
            return Err(Error::Corrupt("trie get_account diverged from oracle"));
        }
        let got_sr = trie.storage_root(&addr)?;
        let exp_sr = oracle.storage_root(&addr);
        if got_sr != exp_sr {
            return Err(Error::RootMismatch {
                expected: exp_sr.0,
                actual: got_sr.0,
            });
        }
        for &slot in params.slots.iter().take(sample_slots) {
            let got_slot = trie.get_slot(&addr, &slot)?;
            let exp_slot = oracle.get_slot(&addr, &slot);
            if got_slot != exp_slot {
                return Err(Error::Corrupt("trie get_slot diverged from oracle"));
            }
        }
    }

    // 3. Verify EvmdbDiskStore batched cold/warm multi-get (get_batch / prewarm).
    let mut batch_owned: Vec<(u8, Vec<u8>)> = Vec::with_capacity(sample_addrs + sample_addrs * 2);
    for &addr in params.addresses.iter().take(sample_addrs) {
        batch_owned.push((TABLE_ACCOUNTS, addr.as_bytes().to_vec()));
        for &slot in params.slots.iter().take(2.min(params.slots.len())) {
            batch_owned.push((TABLE_STORAGE, storage_kv_key(&addr, &slot)));
        }
    }
    let batch_refs: Vec<(u8, &[u8])> = batch_owned
        .iter()
        .map(|(tid, k)| (*tid, k.as_slice()))
        .collect();
    let got_batch = disk.get_batch(&batch_refs)?;
    if got_batch.len() != batch_refs.len() {
        return Err(Error::Corrupt("disk get_batch length mismatch"));
    }
    for (i, &(tid, k)) in batch_refs.iter().enumerate() {
        let exp = kv_oracle.get(tid, k);
        if got_batch[i].as_deref() != exp {
            return Err(Error::Corrupt("disk get_batch diverged from KvOracle"));
        }
        // Spot-check single-key get() on every 4th key.
        if i.is_multiple_of(4) {
            let single = disk.get(tid, k)?;
            if single.as_deref() != exp {
                return Err(Error::Corrupt("disk point get diverged from KvOracle"));
            }
        }
    }

    // 4. Verify streaming scan_table & scan_prefix parity across all 4 tables!
    if full_scan {
        for tid in [
            TABLE_ACCOUNTS,
            TABLE_STORAGE,
            TABLE_BYTECODE,
            TABLE_TIP20_META,
        ] {
            let exp_rows = kv_oracle.scan_table(tid);
            let iter = disk.scan_table(tid)?;
            let mut got_rows = Vec::with_capacity(exp_rows.len());
            for item in iter {
                got_rows.push(item?);
            }
            if got_rows != exp_rows {
                return Err(Error::Corrupt("disk scan_table diverged from KvOracle"));
            }
        }

        // Prefix scan check on TIP-20 token contracts in TABLE_STORAGE.
        for &tok in &params.tip20_tokens {
            let exp_pref = kv_oracle.scan_prefix(TABLE_STORAGE, tok.as_bytes());
            let iter = disk.scan_prefix(TABLE_STORAGE, tok.as_bytes())?;
            let mut got_pref = Vec::with_capacity(exp_pref.len());
            for item in iter {
                got_pref.push(item?);
            }
            if got_pref != exp_pref {
                return Err(Error::Corrupt(
                    "disk scan_prefix(TABLE_STORAGE, token) diverged from KvOracle",
                ));
            }
        }
    }

    // Sanity check account RLP decoding on a live disk account.
    if let Some((k, v)) = kv_oracle.scan_table(TABLE_ACCOUNTS).first() {
        let _ = decode_account_rlp(v)?;
        let got = disk.get(TABLE_ACCOUNTS, k)?;
        if got.as_deref() != Some(v.as_slice()) {
            return Err(Error::Corrupt("disk live account lookup mismatch"));
        }
    }

    Ok(())
}

/// Verify an unpromoted fork overlay in `EvmdbDiskStore` matches `fork_kv` without
/// leaking into canonical L0!
pub fn verify_fork_kv_parity(
    disk: &EvmdbDiskStore,
    fork_id: ForkId,
    fork_kv: &KvOracle,
    canonical_kv: &KvOracle,
    params: &WorldParams,
) -> Result<()> {
    // Verify fork get_batch_fork + get_fork on accounts and hot slots.
    let mut keys: Vec<(u8, Vec<u8>)> = Vec::new();
    for &addr in params.addresses.iter().take(24.min(params.addresses.len())) {
        keys.push((TABLE_ACCOUNTS, addr.as_bytes().to_vec()));
        for &slot in params.hot_slots.iter().take(2.min(params.hot_slots.len())) {
            keys.push((TABLE_STORAGE, storage_kv_key(&addr, &slot)));
        }
    }
    let refs: Vec<(u8, &[u8])> = keys.iter().map(|(t, k)| (*t, k.as_slice())).collect();

    let got_fork = disk.get_batch_fork(fork_id, &refs)?;
    for (i, &(tid, k)) in refs.iter().enumerate() {
        if got_fork[i].as_deref() != fork_kv.get(tid, k) {
            return Err(Error::Corrupt(
                "disk get_batch_fork diverged from fork KvOracle",
            ));
        }
        if i.is_multiple_of(5) && disk.get_fork(fork_id, tid, k)?.as_deref() != fork_kv.get(tid, k)
        {
            return Err(Error::Corrupt("disk get_fork diverged from fork KvOracle"));
        }
    }

    // Verify fork scan_range_fork on TABLE_ACCOUNTS matches fork_kv!
    let exp_accs = fork_kv.scan_table(TABLE_ACCOUNTS);
    let it = disk.scan_range_fork(fork_id, TABLE_ACCOUNTS, &[], None)?;
    let mut got_accs = Vec::with_capacity(exp_accs.len());
    for item in it {
        got_accs.push(item?);
    }
    if got_accs != exp_accs {
        return Err(Error::Corrupt(
            "disk scan_range_fork(TABLE_ACCOUNTS) diverged from fork KvOracle",
        ));
    }

    // Verify canonical L0 was NOT polluted by the unpromoted fork!
    let got_canon = disk.get_batch(&refs)?;
    for (i, &(tid, k)) in refs.iter().enumerate() {
        if got_canon[i].as_deref() != canonical_kv.get(tid, k) {
            return Err(Error::Corrupt(
                "unpromoted fork overlay bled into canonical L0!",
            ));
        }
    }

    Ok(())
}
