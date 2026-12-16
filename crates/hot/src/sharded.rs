use crate::table::{HotAccountTable, HotLookup, HotSlotTable};
use core::sync::atomic::{AtomicU64, Ordering};
use tempodb_primitives::{Account, Address, Refusal, U256, fast_hash_addr, fast_hash_slot};

/// Number of cache-line-aligned disjoint shards for lock-free 16-core parallel access.
pub const HOT_SHARDS: usize = 16;

const SHARD_MASK: usize = HOT_SHARDS - 1;
/// Distinct seed from intra-shard table hashing so shard selection and bucket index are independent.
const SHARD_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Cache-line-aligned shard owning an independent account table, slot table, and hit counters.
#[repr(align(64))]
#[derive(Debug)]
pub struct HotShard {
    pub accounts: HotAccountTable,
    pub slots: HotSlotTable,
    pub seq: AtomicU64,
    pub hits: u64,
    pub neg_hits: u64,
    pub misses: u64,
}

impl HotShard {
    /// Allocate a shard with power-of-two account and slot capacities (each >= 64).
    pub fn with_capacity_pow2(account_cap: usize, slot_cap: usize) -> Self {
        Self {
            accounts: HotAccountTable::with_capacity_pow2(account_cap),
            slots: HotSlotTable::with_capacity_pow2(slot_cap),
            seq: AtomicU64::new(0),
            hits: 0,
            neg_hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub fn get_account(&mut self, addr: &Address) -> HotLookup<Account> {
        let res = self.accounts.get(addr);
        match res {
            HotLookup::Present(_) => self.hits += 1,
            HotLookup::Absent => self.neg_hits += 1,
            HotLookup::Miss => self.misses += 1,
        }
        res
    }

    #[inline]
    pub fn insert_account(
        &mut self,
        addr: Address,
        account: Option<Account>,
        dirty: bool,
    ) -> core::result::Result<(), Refusal> {
        self.accounts.insert(addr, account, dirty)?;
        self.seq.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    #[inline]
    pub fn get_slot(&mut self, addr: &Address, slot: &U256) -> HotLookup<U256> {
        let res = self.slots.get(addr, slot);
        match res {
            HotLookup::Present(_) => self.hits += 1,
            HotLookup::Absent => self.neg_hits += 1,
            HotLookup::Miss => self.misses += 1,
        }
        res
    }

    #[inline]
    pub fn insert_slot(
        &mut self,
        addr: Address,
        slot: U256,
        value: U256,
        dirty: bool,
    ) -> core::result::Result<(), Refusal> {
        self.slots.insert(addr, slot, value, dirty)?;
        self.seq.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn clear(&mut self) {
        self.accounts.clear();
        self.slots.clear();
        self.hits = 0;
        self.neg_hits = 0;
        self.misses = 0;
        self.seq.fetch_add(1, Ordering::Relaxed);
    }
}

/// Aggregated statistics across all shards in a `ShardedHotTable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShardedHotStats {
    pub hits: u64,
    pub neg_hits: u64,
    pub misses: u64,
    pub live_accounts: usize,
    pub live_slots: usize,
    pub account_capacity: usize,
    pub slot_capacity: usize,
}

/// 16-way sharded hot-tier cache allocated once at startup with zero hot-path allocations.
#[derive(Debug)]
pub struct ShardedHotTable {
    shards: Box<[HotShard; HOT_SHARDS]>,
}

impl ShardedHotTable {
    /// Allocate `HOT_SHARDS` shards, each with the given power-of-two account and slot capacities.
    pub fn with_per_shard_capacity_pow2(
        account_cap_per_shard: usize,
        slot_cap_per_shard: usize,
    ) -> Self {
        let shards = Box::new(core::array::from_fn(|_| {
            HotShard::with_capacity_pow2(account_cap_per_shard, slot_cap_per_shard)
        }));
        Self { shards }
    }

    /// Allocate `HOT_SHARDS` shards targeting at least `total_account_cap` and `total_slot_cap`
    /// total entries across all shards (rounded up to >= 64 power-of-two per shard).
    pub fn with_capacity_pow2(total_account_cap: usize, total_slot_cap: usize) -> Self {
        let acct_per_shard = (total_account_cap.div_ceil(HOT_SHARDS))
            .max(64)
            .next_power_of_two();
        let slot_per_shard = (total_slot_cap.div_ceil(HOT_SHARDS))
            .max(64)
            .next_power_of_two();
        Self::with_per_shard_capacity_pow2(acct_per_shard, slot_per_shard)
    }

    /// Deterministic shard index in `0..HOT_SHARDS` for an account address.
    #[inline]
    pub fn shard_for_account(addr: &Address) -> usize {
        ((fast_hash_addr(SHARD_SEED, addr) >> 60) as usize) & SHARD_MASK
    }

    /// Deterministic shard index in `0..HOT_SHARDS` for a storage slot `(addr, slot)`.
    #[inline]
    pub fn shard_for_slot(addr: &Address, slot: &U256) -> usize {
        ((fast_hash_slot(SHARD_SEED, addr, slot) >> 60) as usize) & SHARD_MASK
    }

    #[inline]
    pub fn shard(&self, idx: usize) -> &HotShard {
        &self.shards[idx]
    }

    #[inline]
    pub fn shard_mut(&mut self, idx: usize) -> &mut HotShard {
        &mut self.shards[idx]
    }

    #[inline]
    pub fn shards(&self) -> &[HotShard; HOT_SHARDS] {
        &self.shards
    }

    /// Expose all shards mutably for lock-free disjoint-shard parallel access across threads.
    #[inline]
    pub fn shards_mut(&mut self) -> &mut [HotShard; HOT_SHARDS] {
        &mut self.shards
    }

    #[inline]
    pub fn get_account(&mut self, addr: &Address) -> HotLookup<Account> {
        let idx = Self::shard_for_account(addr);
        self.shards[idx].get_account(addr)
    }

    #[inline]
    pub fn insert_account(
        &mut self,
        addr: Address,
        account: Option<Account>,
        dirty: bool,
    ) -> core::result::Result<(), Refusal> {
        let idx = Self::shard_for_account(&addr);
        self.shards[idx].insert_account(addr, account, dirty)
    }

    #[inline]
    pub fn get_slot(&mut self, addr: &Address, slot: &U256) -> HotLookup<U256> {
        let idx = Self::shard_for_slot(addr, slot);
        self.shards[idx].get_slot(addr, slot)
    }

    #[inline]
    pub fn insert_slot(
        &mut self,
        addr: Address,
        slot: U256,
        value: U256,
        dirty: bool,
    ) -> core::result::Result<(), Refusal> {
        let idx = Self::shard_for_slot(&addr, &slot);
        self.shards[idx].insert_slot(addr, slot, value, dirty)
    }

    /// EIP-6780 destroy wipe: mark all resident slots for `addr` as Absent across all shards.
    pub fn wipe_account_slots(&mut self, addr: &Address) {
        for shard in self.shards.iter_mut() {
            shard.slots.wipe_account_slots(addr);
        }
    }

    pub fn mark_all_clean(&mut self) {
        for shard in self.shards.iter_mut() {
            shard.accounts.mark_all_clean();
            shard.slots.mark_all_clean();
        }
    }

    pub fn clear(&mut self) {
        for shard in self.shards.iter_mut() {
            shard.clear();
        }
    }

    pub fn stats(&self) -> ShardedHotStats {
        let mut s = ShardedHotStats::default();
        for shard in self.shards.iter() {
            s.hits += shard.hits;
            s.neg_hits += shard.neg_hits;
            s.misses += shard.misses;
            s.live_accounts += shard.accounts.len();
            s.live_slots += shard.slots.len();
            s.account_capacity += shard.accounts.capacity();
            s.slot_capacity += shard.slots.capacity();
        }
        s
    }
}
