use std::collections::BTreeMap;
use tempodb_primitives::{
    Account, Address, EMPTY_ROOT_HASH, H256, RlpBuf, SlotKey, U256, keccak256,
};

use crate::hp::{NibblePath, common_prefix_len, encode_hp};

#[derive(Debug, Default, Clone)]
pub struct RefMpt {
    entries: BTreeMap<H256, Vec<u8>>,
}

impl RefMpt {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, hashed_key: H256, rlp_value: Vec<u8>) {
        if rlp_value.is_empty() {
            self.entries.remove(&hashed_key);
        } else {
            self.entries.insert(hashed_key, rlp_value);
        }
    }

    pub fn remove(&mut self, hashed_key: &H256) {
        self.entries.remove(hashed_key);
    }

    pub fn get(&self, hashed_key: &H256) -> Option<&[u8]> {
        self.entries.get(hashed_key).map(|v| v.as_slice())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn root(&self) -> H256 {
        if self.entries.is_empty() {
            return EMPTY_ROOT_HASH;
        }
        let items: Vec<(NibblePath, &[u8])> = self
            .entries
            .iter()
            .map(|(k, v)| (NibblePath::from_h256(k), v.as_slice()))
            .collect();
        let node_rlp = encode_subtree(&items, 0);
        keccak256(&node_rlp)
    }
}

fn encode_child_ref(child_rlp: &[u8], out: &mut RlpBuf<640>) {
    if child_rlp.len() < 32 {
        out.push_raw_slice(child_rlp);
    } else {
        let h = keccak256(child_rlp);
        out.encode_bytes(h.as_bytes());
    }
}

fn encode_subtree(items: &[(NibblePath, &[u8])], depth: usize) -> Vec<u8> {
    assert!(!items.is_empty());
    if items.len() == 1 {
        let (path, val) = &items[0];
        let mut hp_buf = [0u8; 33];
        let hp = encode_hp(&path.as_slice()[depth..], true, false, &mut hp_buf);
        let mut payload = RlpBuf::<256>::new();
        payload.encode_bytes(hp);
        payload.encode_bytes(val);
        let mut out = RlpBuf::<280>::new();
        out.encode_list_header(payload.len());
        out.push_raw_slice(payload.as_slice());
        return out.as_slice().to_vec();
    }

    let first = &items[0].0.as_slice()[depth..];
    let last = &items[items.len() - 1].0.as_slice()[depth..];
    let cpl = common_prefix_len(first, last);

    if cpl > 0 {
        let child_rlp = encode_subtree(items, depth + cpl);
        let mut hp_buf = [0u8; 33];
        let hp = encode_hp(&first[..cpl], false, false, &mut hp_buf);
        let mut payload = RlpBuf::<640>::new();
        payload.encode_bytes(hp);
        encode_child_ref(&child_rlp, &mut payload);
        let mut out = RlpBuf::<660>::new();
        out.encode_list_header(payload.len());
        out.push_raw_slice(payload.as_slice());
        return out.as_slice().to_vec();
    }

    let mut payload = RlpBuf::<640>::new();
    let mut idx = 0usize;
    let mut branch_val: Option<&[u8]> = None;
    if items[0].0.len as usize == depth {
        branch_val = Some(items[0].1);
        idx = 1;
    }

    for nib in 0u8..16 {
        let start = idx;
        while idx < items.len() && items[idx].0.as_slice()[depth] == nib {
            idx += 1;
        }
        if start == idx {
            payload.push_raw_byte(0x80);
        } else {
            let child_rlp = encode_subtree(&items[start..idx], depth + 1);
            encode_child_ref(&child_rlp, &mut payload);
        }
    }
    match branch_val {
        Some(v) => payload.encode_bytes(v),
        None => payload.push_raw_byte(0x80),
    }

    let mut out = RlpBuf::<660>::new();
    out.encode_list_header(payload.len());
    out.push_raw_slice(payload.as_slice());
    out.as_slice().to_vec()
}

#[derive(Debug, Default, Clone)]
pub struct RefStateOracle {
    pub accounts: BTreeMap<Address, Account>,
    pub storage: BTreeMap<Address, BTreeMap<SlotKey, U256>>,
    pub ndb_slots: BTreeMap<SlotKey, U256>,
}

impl RefStateOracle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put_account(&mut self, addr: Address, acc: Option<Account>) {
        match acc {
            Some(a) => {
                self.accounts.insert(addr, a);
            }
            None => {
                self.accounts.remove(&addr);
            }
        }
    }

    pub fn put_slot(&mut self, addr: Address, slot: SlotKey, val: U256) {
        if val.is_zero() {
            if let Some(m) = self.storage.get_mut(&addr) {
                m.remove(&slot);
                if m.is_empty() {
                    self.storage.remove(&addr);
                }
            }
        } else {
            self.storage.entry(addr).or_default().insert(slot, val);
        }
    }

    pub fn destroy_account(&mut self, addr: Address) {
        self.accounts.remove(&addr);
        self.storage.remove(&addr);
    }

    pub fn put_ndb_slot(&mut self, slot: SlotKey, val: U256) {
        if val.is_zero() {
            self.ndb_slots.remove(&slot);
        } else {
            self.ndb_slots.insert(slot, val);
        }
    }

    pub fn get_account(&self, addr: &Address) -> Option<Account> {
        let mut acc = *self.accounts.get(addr)?;
        acc.storage_root = self.storage_root(addr);
        Some(acc)
    }

    pub fn get_slot(&self, addr: &Address, slot: &SlotKey) -> U256 {
        self.storage
            .get(addr)
            .and_then(|m| m.get(slot))
            .copied()
            .unwrap_or(U256::ZERO)
    }

    pub fn get_ndb_slot(&self, slot: &SlotKey) -> U256 {
        self.ndb_slots.get(slot).copied().unwrap_or(U256::ZERO)
    }

    pub fn storage_root(&self, addr: &Address) -> H256 {
        let Some(m) = self.storage.get(addr) else {
            return EMPTY_ROOT_HASH;
        };
        if m.is_empty() {
            return EMPTY_ROOT_HASH;
        }
        let mut mpt = RefMpt::new();
        for (slot, val) in m {
            if !val.is_zero() {
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(val);
                mpt.insert(keccak256(slot.as_be_bytes()), rlp.as_slice().to_vec());
            }
        }
        mpt.root()
    }

    pub fn ndb_root(&self) -> H256 {
        if self.ndb_slots.is_empty() {
            return EMPTY_ROOT_HASH;
        }
        let mut mpt = RefMpt::new();
        for (slot, val) in &self.ndb_slots {
            if !val.is_zero() {
                let mut rlp = RlpBuf::<40>::new();
                rlp.encode_u256(val);
                mpt.insert(keccak256(slot.as_be_bytes()), rlp.as_slice().to_vec());
            }
        }
        mpt.root()
    }

    pub fn state_root(&self) -> H256 {
        let mut mpt = RefMpt::new();
        for (addr, acc) in &self.accounts {
            let mut full = *acc;
            full.storage_root = self.storage_root(addr);
            let mut rlp = RlpBuf::<160>::new();
            rlp.encode_account(&full);
            mpt.insert(keccak256(addr.as_bytes()), rlp.as_slice().to_vec());
        }
        mpt.root()
    }
}
