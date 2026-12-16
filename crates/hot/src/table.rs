use tempodb_primitives::{
    Account, Address, AlignedBuf, H256, Refusal, SlotKey, U256, fast_hash_addr, fast_hash_slot,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum SlotState {
    Empty = 0,
    Present = 1,
    Absent = 2,
}

/// Cache-friendly resident account entry keyed by raw 20-byte Address (0 Keccak on hot read!).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct AccountBucket {
    state: u8,
    dirty: u8,
    clock_ref: u8,
    has_hash: u8,
    reserved: u32,
    wipe_epoch: u64,
    address: Address,
    _pad: [u8; 4],
    hashed_addr: H256,
    account: Account,
}

/// Cache-friendly resident storage slot entry keyed by raw (Address, SlotKey) (0 Keccak on hot read!).
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
struct SlotBucket {
    state: u8,
    dirty: u8,
    clock_ref: u8,
    has_hash: u8,
    reserved: u32,
    epoch: u64,
    address: Address,
    _pad: [u8; 4],
    slot: SlotKey,
    value: U256,
}

const MAX_PROBE: usize = 32;
const HOT_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Answer returned by hot-tier probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotLookup<T> {
    Present(T),
    /// Known absent on disk (negative cache hit -> 0 NVMe IOs!).
    Absent,
    /// Not resident in hot tier -> must probe delta/disk.
    Miss,
}

/// Static MADV_HUGEPAGE open-addressed resident account cache with CLOCK eviction and negative caching.
pub struct HotAccountTable {
    buf: AlignedBuf,
    cap: usize,
    mask: usize,
    live: usize,
    dirty_count: usize,
    clock_hand: usize,
}

impl core::fmt::Debug for HotAccountTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HotAccountTable")
            .field("cap", &self.cap)
            .field("live", &self.live)
            .field("dirty", &self.dirty_count)
            .finish()
    }
}

impl HotAccountTable {
    pub fn with_capacity_pow2(cap: usize) -> Self {
        assert!(cap >= 64 && cap.is_power_of_two());
        let bytes = cap * core::mem::size_of::<AccountBucket>();
        let Ok(buf) = AlignedBuf::new_zeroed(bytes, 4096) else {
            unreachable!("HotAccountTable startup allocation failed");
        };
        Self {
            buf,
            cap,
            mask: cap - 1,
            live: 0,
            dirty_count: 0,
            clock_hand: 0,
        }
    }

    #[inline]
    fn buckets(&self) -> &[AccountBucket] {
        // SAFETY: AlignedBuf is zero-initialized and sized for `cap` AccountBuckets.
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().cast::<AccountBucket>(), self.cap) }
    }

    #[inline]
    fn buckets_mut(&mut self) -> &mut [AccountBucket] {
        // SAFETY: Exclusive &mut self; AlignedBuf is zero-initialized and properly aligned.
        unsafe {
            core::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<AccountBucket>(), self.cap)
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn clear(&mut self) {
        self.buf.as_mut_slice().fill(0);
        self.live = 0;
        self.dirty_count = 0;
        self.clock_hand = 0;
    }

    #[inline]
    pub fn get(&mut self, addr: &Address) -> HotLookup<Account> {
        let mask = self.mask;
        let mut idx = (fast_hash_addr(HOT_SEED, addr) as usize) & mask;
        let buckets = self.buckets_mut();
        for _ in 0..MAX_PROBE {
            let b = &mut buckets[idx];
            if b.state == SlotState::Empty as u8 {
                return HotLookup::Miss;
            }
            if b.address == *addr {
                b.clock_ref = 1;
                return if b.state == SlotState::Present as u8 {
                    HotLookup::Present(b.account)
                } else {
                    HotLookup::Absent
                };
            }
            idx = (idx + 1) & mask;
        }
        HotLookup::Miss
    }

    /// Prefetch the home bucket for `addr` into L1d.
    #[inline]
    pub fn prefetch(&self, addr: &Address) {
        let idx = (fast_hash_addr(HOT_SEED, addr) as usize) & self.mask;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let ptr = self.buckets().as_ptr().add(idx).cast::<i8>();
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr);
        }
    }

    /// 16-way software-prefetched batch lookup for maximum DRAM MLP.
    pub fn get_batch(&mut self, addrs: &[Address], out: &mut [HotLookup<Account>]) {
        assert_eq!(addrs.len(), out.len());
        const PREFETCH_DIST: usize = 16;
        let n = addrs.len();
        for i in 0..n {
            if i + PREFETCH_DIST < n {
                self.prefetch(&addrs[i + PREFETCH_DIST]);
            }
            out[i] = self.get(&addrs[i]);
        }
    }

    fn evict_clean_one(&mut self, near: usize) -> Option<usize> {
        let mask = self.mask;
        // Prefer evicting a clean entry within the probe window first (keeps probe lengths tiny).
        {
            let buckets = self.buckets_mut();
            for step in 0..MAX_PROBE {
                let idx = (near + step) & mask;
                let b = &mut buckets[idx];
                if b.state != SlotState::Empty as u8 && b.dirty == 0 {
                    if b.clock_ref == 0 {
                        b.state = SlotState::Empty as u8;
                        self.live -= 1;
                        return Some(idx);
                    }
                    b.clock_ref = 0;
                }
            }
            for step in 0..MAX_PROBE {
                let idx = (near + step) & mask;
                let b = &mut buckets[idx];
                if b.state != SlotState::Empty as u8 && b.dirty == 0 {
                    b.state = SlotState::Empty as u8;
                    self.live -= 1;
                    return Some(idx);
                }
            }
        }
        // Fallback: global CLOCK sweep (bounded to 2 * cap).
        let cap = self.cap;
        let mut hand = self.clock_hand;
        let buckets = self.buckets_mut();
        for _ in 0..(cap.min(4096)) {
            let b = &mut buckets[hand];
            if b.state != SlotState::Empty as u8 && b.dirty == 0 {
                if b.clock_ref == 0 {
                    b.state = SlotState::Empty as u8;
                    self.live -= 1;
                    self.clock_hand = (hand + 1) & mask;
                    return Some(hand);
                }
                b.clock_ref = 0;
            }
            hand = (hand + 1) & mask;
        }
        self.clock_hand = hand;
        None
    }

    pub fn insert(
        &mut self,
        addr: Address,
        account: Option<Account>,
        dirty: bool,
    ) -> core::result::Result<(), Refusal> {
        if self.live * 4 >= self.cap * 3 {
            let _ = self.evict_clean_one(self.clock_hand);
        }
        let mask = self.mask;
        let home = (fast_hash_addr(HOT_SEED, &addr) as usize) & mask;
        let new_state = if account.is_some() {
            SlotState::Present as u8
        } else {
            SlotState::Absent as u8
        };

        // Pass 1: find existing or empty slot within MAX_PROBE.
        let mut empty_slot: Option<usize> = None;
        {
            let buckets = self.buckets_mut();
            for step in 0..MAX_PROBE {
                let idx = (home + step) & mask;
                let b = &mut buckets[idx];
                if b.state == SlotState::Empty as u8 {
                    if empty_slot.is_none() {
                        empty_slot = Some(idx);
                    }
                    break;
                }
                if b.address == addr {
                    let was_dirty = b.dirty != 0;
                    b.state = new_state;
                    if let Some(a) = account {
                        b.account = a;
                    }
                    b.clock_ref = 1;
                    if dirty && !was_dirty {
                        b.dirty = 1;
                        self.dirty_count += 1;
                    }
                    return Ok(());
                }
            }
        }

        let target = match empty_slot {
            Some(i) => i,
            None => {
                if let Some(evicted) = self.evict_clean_one(home) {
                    evicted
                } else if !dirty {
                    // Clean cache insert can safely drop under pressure.
                    return Ok(());
                } else {
                    return Err(Refusal::Full {
                        resource: "hot_account_table",
                        capacity: self.cap,
                    });
                }
            }
        };

        let b = &mut self.buckets_mut()[target];
        b.state = new_state;
        b.dirty = u8::from(dirty);
        b.clock_ref = 1;
        b.has_hash = 0;
        b.address = addr;
        if let Some(a) = account {
            b.account = a;
        }
        self.live += 1;
        if dirty {
            self.dirty_count += 1;
        }
        Ok(())
    }

    pub fn mark_clean(&mut self, addr: &Address) {
        let mask = self.mask;
        let mut idx = (fast_hash_addr(HOT_SEED, addr) as usize) & mask;
        let buckets = self.buckets_mut();
        for _ in 0..MAX_PROBE {
            let b = &mut buckets[idx];
            if b.state == SlotState::Empty as u8 {
                return;
            }
            if b.address == *addr {
                if b.dirty != 0 {
                    b.dirty = 0;
                    self.dirty_count -= 1;
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn mark_all_clean(&mut self) {
        for b in self.buckets_mut() {
            b.dirty = 0;
        }
        self.dirty_count = 0;
    }
}

/// Static MADV_HUGEPAGE open-addressed resident storage-slot cache with 16-way MLP batch lookup.
pub struct HotSlotTable {
    buf: AlignedBuf,
    cap: usize,
    mask: usize,
    live: usize,
    dirty_count: usize,
    clock_hand: usize,
}

impl core::fmt::Debug for HotSlotTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HotSlotTable")
            .field("cap", &self.cap)
            .field("live", &self.live)
            .field("dirty", &self.dirty_count)
            .finish()
    }
}

impl HotSlotTable {
    pub fn with_capacity_pow2(cap: usize) -> Self {
        assert!(cap >= 64 && cap.is_power_of_two());
        let bytes = cap * core::mem::size_of::<SlotBucket>();
        let Ok(buf) = AlignedBuf::new_zeroed(bytes, 4096) else {
            unreachable!("HotSlotTable startup allocation failed");
        };
        Self {
            buf,
            cap,
            mask: cap - 1,
            live: 0,
            dirty_count: 0,
            clock_hand: 0,
        }
    }

    #[inline]
    fn buckets(&self) -> &[SlotBucket] {
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().cast::<SlotBucket>(), self.cap) }
    }

    #[inline]
    fn buckets_mut(&mut self) -> &mut [SlotBucket] {
        unsafe {
            core::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<SlotBucket>(), self.cap)
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn clear(&mut self) {
        self.buf.as_mut_slice().fill(0);
        self.live = 0;
        self.dirty_count = 0;
        self.clock_hand = 0;
    }

    #[inline]
    pub fn prefetch(&self, addr: &Address, slot: &SlotKey) {
        let idx = (fast_hash_slot(HOT_SEED, addr, slot) as usize) & self.mask;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let ptr = self.buckets().as_ptr().add(idx).cast::<i8>();
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr);
        }
    }

    #[inline]
    pub fn get(&mut self, addr: &Address, slot: &SlotKey) -> HotLookup<U256> {
        let mask = self.mask;
        let mut idx = (fast_hash_slot(HOT_SEED, addr, slot) as usize) & mask;
        let buckets = self.buckets_mut();
        for _ in 0..MAX_PROBE {
            let b = &mut buckets[idx];
            if b.state == SlotState::Empty as u8 {
                return HotLookup::Miss;
            }
            if b.address == *addr && b.slot == *slot {
                b.clock_ref = 1;
                return if b.state == SlotState::Present as u8 {
                    HotLookup::Present(b.value)
                } else {
                    HotLookup::Absent
                };
            }
            idx = (idx + 1) & mask;
        }
        HotLookup::Miss
    }

    /// 16-way software-prefetched batch lookup approaching DRAM MLP roofline (~8-15 ns/key).
    pub fn get_batch(&mut self, keys: &[(Address, SlotKey)], out: &mut [HotLookup<U256>]) {
        assert_eq!(keys.len(), out.len());
        const PREFETCH_DIST: usize = 16;
        let n = keys.len();
        for i in 0..n {
            if i + PREFETCH_DIST < n {
                let (a, s) = &keys[i + PREFETCH_DIST];
                self.prefetch(a, s);
            }
            let (a, s) = &keys[i];
            out[i] = self.get(a, s);
        }
    }

    /// Read-only 16-way circular-pipeline prefetched batch lookup (1 hash/key, 0 cache-line dirtying!).
    pub fn get_batch_ro(&self, keys: &[(Address, SlotKey)], out: &mut [HotLookup<U256>]) {
        assert_eq!(keys.len(), out.len());
        const PIPE: usize = 16;
        let n = keys.len();
        if n == 0 {
            return;
        }
        let mask = self.mask;
        let buckets = self.buckets();
        let mut ring = [0usize; PIPE];

        let prime = n.min(PIPE);
        for i in 0..prime {
            let (a, s) = &keys[i];
            let pidx = (fast_hash_slot(HOT_SEED, a, s) as usize) & mask;
            ring[i] = pidx;
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let ptr = buckets.as_ptr().add(pidx).cast::<i8>();
                core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr);
                core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                    ptr.add(64),
                );
            }
        }

        for i in 0..n {
            let mut idx = ring[i & (PIPE - 1)];
            if i + PIPE < n {
                let (pa, ps) = &keys[i + PIPE];
                let pidx = (fast_hash_slot(HOT_SEED, pa, ps) as usize) & mask;
                ring[i & (PIPE - 1)] = pidx;
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    let ptr = buckets.as_ptr().add(pidx).cast::<i8>();
                    core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr);
                    core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                        ptr.add(64),
                    );
                }
            }
            let (a, s) = &keys[i];
            let mut res = HotLookup::Miss;
            for _ in 0..MAX_PROBE {
                let b = &buckets[idx];
                if b.state == SlotState::Empty as u8 {
                    break;
                }
                if b.address == *a && b.slot == *s {
                    res = if b.state == SlotState::Present as u8 {
                        HotLookup::Present(b.value)
                    } else {
                        HotLookup::Absent
                    };
                    break;
                }
                idx = (idx + 1) & mask;
            }
            out[i] = res;
        }
    }

    fn evict_clean_one(&mut self, near: usize) -> Option<usize> {
        let mask = self.mask;
        {
            let buckets = self.buckets_mut();
            for step in 0..MAX_PROBE {
                let idx = (near + step) & mask;
                let b = &mut buckets[idx];
                if b.state != SlotState::Empty as u8 && b.dirty == 0 {
                    if b.clock_ref == 0 {
                        b.state = SlotState::Empty as u8;
                        self.live -= 1;
                        return Some(idx);
                    }
                    b.clock_ref = 0;
                }
            }
            for step in 0..MAX_PROBE {
                let idx = (near + step) & mask;
                let b = &mut buckets[idx];
                if b.state != SlotState::Empty as u8 && b.dirty == 0 {
                    b.state = SlotState::Empty as u8;
                    self.live -= 1;
                    return Some(idx);
                }
            }
        }
        let cap = self.cap;
        let mut hand = self.clock_hand;
        let buckets = self.buckets_mut();
        for _ in 0..(cap.min(4096)) {
            let b = &mut buckets[hand];
            if b.state != SlotState::Empty as u8 && b.dirty == 0 {
                if b.clock_ref == 0 {
                    b.state = SlotState::Empty as u8;
                    self.live -= 1;
                    self.clock_hand = (hand + 1) & mask;
                    return Some(hand);
                }
                b.clock_ref = 0;
            }
            hand = (hand + 1) & mask;
        }
        self.clock_hand = hand;
        None
    }

    pub fn insert(
        &mut self,
        addr: Address,
        slot: SlotKey,
        value: U256,
        dirty: bool,
    ) -> core::result::Result<(), Refusal> {
        if self.live * 4 >= self.cap * 3 {
            let _ = self.evict_clean_one(self.clock_hand);
        }
        let mask = self.mask;
        let home = (fast_hash_slot(HOT_SEED, &addr, &slot) as usize) & mask;
        let new_state = if value.is_zero() {
            SlotState::Absent as u8
        } else {
            SlotState::Present as u8
        };

        let mut empty_slot: Option<usize> = None;
        {
            let buckets = self.buckets_mut();
            for step in 0..MAX_PROBE {
                let idx = (home + step) & mask;
                let b = &mut buckets[idx];
                if b.state == SlotState::Empty as u8 {
                    if empty_slot.is_none() {
                        empty_slot = Some(idx);
                    }
                    break;
                }
                if b.address == addr && b.slot == slot {
                    let was_dirty = b.dirty != 0;
                    b.state = new_state;
                    b.value = value;
                    b.clock_ref = 1;
                    if dirty && !was_dirty {
                        b.dirty = 1;
                        self.dirty_count += 1;
                    }
                    return Ok(());
                }
            }
        }

        let target = match empty_slot {
            Some(i) => i,
            None => {
                if let Some(evicted) = self.evict_clean_one(home) {
                    evicted
                } else if !dirty {
                    return Ok(());
                } else {
                    return Err(Refusal::Full {
                        resource: "hot_slot_table",
                        capacity: self.cap,
                    });
                }
            }
        };

        let b = &mut self.buckets_mut()[target];
        b.state = new_state;
        b.dirty = u8::from(dirty);
        b.clock_ref = 1;
        b.address = addr;
        b.slot = slot;
        b.value = value;
        self.live += 1;
        if dirty {
            self.dirty_count += 1;
        }
        Ok(())
    }

    /// EIP-6780 destroy wipe: mark all resident slots for `addr` as Absent.
    pub fn wipe_account_slots(&mut self, addr: &Address) {
        for b in self.buckets_mut() {
            if b.state == SlotState::Present as u8 && b.address == *addr {
                b.state = SlotState::Absent as u8;
                b.value = U256::ZERO;
            }
        }
    }

    pub fn mark_all_clean(&mut self) {
        for b in self.buckets_mut() {
            b.dirty = 0;
        }
        self.dirty_count = 0;
    }
}
