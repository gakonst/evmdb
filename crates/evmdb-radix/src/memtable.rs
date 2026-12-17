//! Per-partition L0 coalescing memtable (flat open-addressed table, zero per-key Vec allocations).

use crate::record::{DiskAccountRecord, DiskStorageRecord};
use tempodb_primitives::{H256, checksum::mix64};

const INITIAL_CAP: usize = 64;

#[derive(Debug, Clone, Copy)]
struct AccountSlot {
    occupied: bool,
    record: DiskAccountRecord,
}

impl AccountSlot {
    const EMPTY: Self = Self {
        occupied: false,
        record: DiskAccountRecord::ZEROED,
    };
}

#[derive(Debug, Clone, Copy)]
struct StorageSlot {
    occupied: bool,
    record: DiskStorageRecord,
}

impl StorageSlot {
    const EMPTY: Self = Self {
        occupied: false,
        record: DiskStorageRecord::ZEROED,
    };
}

#[inline]
fn hash_account_key(k: &[u8; 32]) -> usize {
    let w0 = u64::from_le_bytes([k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]]);
    let w1 = u64::from_le_bytes([k[8], k[9], k[10], k[11], k[12], k[13], k[14], k[15]]);
    let w2 = u64::from_le_bytes([k[16], k[17], k[18], k[19], k[20], k[21], k[22], k[23]]);
    let w3 = u64::from_le_bytes([k[24], k[25], k[26], k[27], k[28], k[29], k[30], k[31]]);
    mix64(w0 ^ mix64(w1 ^ mix64(w2 ^ w3))) as usize
}

#[inline]
fn hash_storage_key(addr: &[u8; 32], slot: &[u8; 32]) -> usize {
    let a = hash_account_key(addr) as u64;
    let s = hash_account_key(slot) as u64;
    mix64(a ^ mix64(s ^ 0x9e37_79b9_7f4a_7c15)) as usize
}

/// Flat open-addressed coalescing memtable for one radix partition.
///
/// Repeated writes to the same account or storage slot overwrite the inline slot in place
/// with zero heap allocations, coalescing multi-block write churn before sliced compaction.
#[derive(Debug, Default)]
pub struct PartitionMemtable {
    accounts: Vec<AccountSlot>,
    account_len: usize,
    account_writes: u64,
    storage: Vec<StorageSlot>,
    storage_len: usize,
    storage_writes: u64,
}

impl PartitionMemtable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn account_len(&self) -> usize {
        self.account_len
    }

    #[inline]
    pub fn storage_len(&self) -> usize {
        self.storage_len
    }

    #[inline]
    pub fn total_len(&self) -> usize {
        self.account_len + self.storage_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.account_len == 0 && self.storage_len == 0
    }

    #[inline]
    pub fn total_writes(&self) -> u64 {
        self.account_writes + self.storage_writes
    }

    /// Write coalescing ratio: `writes_accepted / unique_keys_in_L0`.
    #[inline]
    pub fn coalescing_ratio(&self) -> f64 {
        let unique = self.total_len();
        if unique == 0 {
            1.0
        } else {
            (self.total_writes() as f64) / (unique as f64)
        }
    }

    /// Exact backing RAM bytes used by this partition's L0 memtable.
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.accounts.capacity() * core::mem::size_of::<AccountSlot>()
            + self.storage.capacity() * core::mem::size_of::<StorageSlot>()
    }

    fn grow_accounts(&mut self, new_cap: usize) {
        let cap = new_cap.next_power_of_two().max(INITIAL_CAP);
        let mut next = vec![AccountSlot::EMPTY; cap];
        let mask = cap - 1;
        for slot in &self.accounts {
            if !slot.occupied {
                continue;
            }
            let mut idx = hash_account_key(&slot.record.hashed_addr) & mask;
            while next[idx].occupied {
                idx = (idx + 1) & mask;
            }
            next[idx] = *slot;
        }
        self.accounts = next;
    }

    fn grow_storage(&mut self, new_cap: usize) {
        let cap = new_cap.next_power_of_two().max(INITIAL_CAP);
        let mut next = vec![StorageSlot::EMPTY; cap];
        let mask = cap - 1;
        for slot in &self.storage {
            if !slot.occupied {
                continue;
            }
            let mut idx = hash_storage_key(&slot.record.hashed_addr, &slot.record.hashed_slot) & mask;
            while next[idx].occupied {
                idx = (idx + 1) & mask;
            }
            next[idx] = *slot;
        }
        self.storage = next;
    }

    /// Insert or coalesce an account record (present or tombstone) in L0.
    pub fn put_account(&mut self, rec: DiskAccountRecord) {
        self.account_writes = self.account_writes.saturating_add(1);
        if self.accounts.is_empty() {
            self.grow_accounts(INITIAL_CAP);
        } else if (self.account_len + 1) * 10 >= self.accounts.len() * 7 {
            self.grow_accounts(self.accounts.len() * 2);
        }
        let mask = self.accounts.len() - 1;
        let mut idx = hash_account_key(&rec.hashed_addr) & mask;
        loop {
            let slot = &mut self.accounts[idx];
            if !slot.occupied {
                slot.occupied = true;
                slot.record = rec;
                self.account_len += 1;
                return;
            }
            if slot.record.hashed_addr == rec.hashed_addr {
                slot.record = rec;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Look up a hashed account in L0. Returns `Some(rec)` (check `rec.is_tombstone()`) or `None`.
    #[inline]
    pub fn get_account(&self, hashed_addr: &H256) -> Option<DiskAccountRecord> {
        if self.account_len == 0 {
            return None;
        }
        let mask = self.accounts.len() - 1;
        let mut idx = hash_account_key(&hashed_addr.0) & mask;
        loop {
            let slot = &self.accounts[idx];
            if !slot.occupied {
                return None;
            }
            if slot.record.hashed_addr == hashed_addr.0 {
                return Some(slot.record);
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Insert or coalesce a storage slot record (zero value = tombstone) in L0.
    pub fn put_storage(&mut self, rec: DiskStorageRecord) {
        self.storage_writes = self.storage_writes.saturating_add(1);
        if self.storage.is_empty() {
            self.grow_storage(INITIAL_CAP);
        } else if (self.storage_len + 1) * 10 >= self.storage.len() * 7 {
            self.grow_storage(self.storage.len() * 2);
        }
        let mask = self.storage.len() - 1;
        let mut idx = hash_storage_key(&rec.hashed_addr, &rec.hashed_slot) & mask;
        loop {
            let slot = &mut self.storage[idx];
            if !slot.occupied {
                slot.occupied = true;
                slot.record = rec;
                self.storage_len += 1;
                return;
            }
            if slot.record.hashed_slot == rec.hashed_slot
                && slot.record.hashed_addr == rec.hashed_addr
            {
                slot.record = rec;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Look up a hashed storage key in L0.
    #[inline]
    pub fn get_storage(&self, hashed_addr: &H256, hashed_slot: &H256) -> Option<DiskStorageRecord> {
        if self.storage_len == 0 {
            return None;
        }
        let mask = self.storage.len() - 1;
        let mut idx = hash_storage_key(&hashed_addr.0, &hashed_slot.0) & mask;
        loop {
            let slot = &self.storage[idx];
            if !slot.occupied {
                return None;
            }
            if slot.record.hashed_slot == hashed_slot.0
                && slot.record.hashed_addr == hashed_addr.0
            {
                return Some(slot.record);
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Drain all L0 account records sorted by `hashed_addr`, resetting the account L0 table.
    pub fn drain_sorted_accounts(&mut self) -> Vec<DiskAccountRecord> {
        if self.account_len == 0 {
            self.account_writes = 0;
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.account_len);
        for slot in &self.accounts {
            if slot.occupied {
                out.push(slot.record);
            }
        }
        out.sort_unstable_by_key(|a| a.hashed_addr);
        self.accounts.clear();
        self.accounts.shrink_to_fit();
        self.account_len = 0;
        self.account_writes = 0;
        out
    }

    /// Drain all L0 storage records sorted by `(hashed_slot, hashed_addr)`, resetting storage L0.
    pub fn drain_sorted_storage(&mut self) -> Vec<DiskStorageRecord> {
        if self.storage_len == 0 {
            self.storage_writes = 0;
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.storage_len);
        for slot in &self.storage {
            if slot.occupied {
                out.push(slot.record);
            }
        }
        out.sort_unstable_by(|a, b| a.cmp_key(b));
        self.storage.clear();
        self.storage.shrink_to_fit();
        self.storage_len = 0;
        self.storage_writes = 0;
        out
    }
}
