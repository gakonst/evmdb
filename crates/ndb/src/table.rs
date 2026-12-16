use tempodb_primitives::{AlignedBuf, Epoch, H256, Refusal, SlotKey, U256, fast_hash64};

const EMPTY: u8 = 0;
const OCCUPIED: u8 = 1;
const TOMBSTONE: u8 = 2;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct NonceEntry {
    pub state: u8,
    pub _pad: [u8; 7],
    pub epoch: Epoch,
    pub slot: SlotKey,
    pub hashed_slot: H256,
    pub value: U256,
}

pub struct NonceTable {
    buf: AlignedBuf,
    cap: usize,
    mask: usize,
    live: usize,
    tombstones: usize,
    pub canary_leave_tombstone: bool,
    pub canary_break_shift_chain: bool,
}

impl core::fmt::Debug for NonceTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NonceTable")
            .field("cap", &self.cap)
            .field("live", &self.live)
            .field("tombstones", &self.tombstones)
            .finish()
    }
}

impl NonceTable {
    pub fn with_capacity_pow2(cap: usize) -> Self {
        assert!(cap >= 64 && cap.is_power_of_two());
        let bytes = cap * core::mem::size_of::<NonceEntry>();
        let Ok(buf) = AlignedBuf::new_zeroed(bytes, 4096) else {
            unreachable!("NonceTable startup allocation failed");
        };
        Self {
            buf,
            cap,
            mask: cap - 1,
            live: 0,
            tombstones: 0,
            canary_leave_tombstone: false,
            canary_break_shift_chain: false,
        }
    }

    #[inline]
    fn slots(&self) -> &[NonceEntry] {
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().cast::<NonceEntry>(), self.cap) }
    }

    #[inline]
    fn slots_mut(&mut self) -> &mut [NonceEntry] {
        unsafe {
            core::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<NonceEntry>(), self.cap)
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

    #[inline]
    pub fn tombstones(&self) -> usize {
        self.tombstones
    }

    pub fn clear(&mut self) {
        self.buf.as_mut_slice().fill(0);
        self.live = 0;
        self.tombstones = 0;
    }

    #[inline]
    fn home_bucket(&self, hashed_slot: &H256) -> usize {
        (fast_hash64(0x243f_6a88_85a3_08d3, hashed_slot.as_bytes()) as usize) & self.mask
    }

    #[inline]
    fn probe_dist(&self, home: usize, pos: usize) -> usize {
        pos.wrapping_sub(home) & self.mask
    }

    pub fn get(&self, hashed_slot: &H256) -> Option<&NonceEntry> {
        let mut idx = self.home_bucket(hashed_slot);
        let slots = self.slots();
        for _ in 0..self.cap {
            let e = &slots[idx];
            if e.state == EMPTY {
                return None;
            }
            if e.state == OCCUPIED && e.hashed_slot == *hashed_slot {
                return Some(e);
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }

    pub fn upsert(
        &mut self,
        slot: SlotKey,
        hashed_slot: H256,
        value: U256,
        epoch: Epoch,
    ) -> core::result::Result<(), Refusal> {
        if value.is_zero() {
            let _ = self.delete_backward_shift(&hashed_slot);
            return Ok(());
        }
        let max_load = (self.cap * 3) / 4;
        let home = self.home_bucket(&hashed_slot);
        let mask = self.mask;
        let cap = self.cap;

        let mut idx = home;
        let mut first_tomb: Option<usize> = None;
        for _ in 0..cap {
            let st = self.slots()[idx].state;
            if st == EMPTY {
                if self.live >= max_load {
                    return Err(Refusal::Full {
                        resource: "ndb_nonce_table",
                        capacity: max_load,
                    });
                }
                let target = first_tomb.unwrap_or(idx);
                if first_tomb.is_some() {
                    self.tombstones -= 1;
                }
                let e = &mut self.slots_mut()[target];
                e.state = OCCUPIED;
                e.epoch = epoch;
                e.slot = slot;
                e.hashed_slot = hashed_slot;
                e.value = value;
                self.live += 1;
                return Ok(());
            }
            if st == TOMBSTONE && first_tomb.is_none() {
                first_tomb = Some(idx);
            }
            if st == OCCUPIED && self.slots()[idx].hashed_slot == hashed_slot {
                let e = &mut self.slots_mut()[idx];
                e.value = value;
                e.epoch = epoch;
                return Ok(());
            }
            idx = (idx + 1) & mask;
        }
        Err(Refusal::Full {
            resource: "ndb_nonce_table",
            capacity: max_load,
        })
    }

    pub fn delete_backward_shift(&mut self, hashed_slot: &H256) -> Option<NonceEntry> {
        let mask = self.mask;
        let cap = self.cap;
        let mut hole = self.home_bucket(hashed_slot);
        let mut found = false;

        for _ in 0..cap {
            let st = self.slots()[hole].state;
            if st == EMPTY {
                return None;
            }
            if st == OCCUPIED && self.slots()[hole].hashed_slot == *hashed_slot {
                found = true;
                break;
            }
            hole = (hole + 1) & mask;
        }
        if !found {
            return None;
        }

        let removed = self.slots()[hole];
        self.live -= 1;

        if self.canary_leave_tombstone {
            self.slots_mut()[hole].state = TOMBSTONE;
            self.tombstones += 1;
            return Some(removed);
        }

        self.slots_mut()[hole].state = EMPTY;
        if self.canary_break_shift_chain {
            return Some(removed);
        }

        let mut cur = (hole + 1) & mask;
        for _ in 0..cap {
            let entry = self.slots()[cur];
            if entry.state == EMPTY {
                break;
            }
            if entry.state == OCCUPIED {
                let home = self.home_bucket(&entry.hashed_slot);
                let dist_to_hole = self.probe_dist(home, hole);
                let dist_to_cur = self.probe_dist(home, cur);
                if dist_to_hole < dist_to_cur {
                    self.slots_mut()[hole] = entry;
                    self.slots_mut()[cur].state = EMPTY;
                    hole = cur;
                }
            }
            cur = (cur + 1) & mask;
        }
        Some(removed)
    }

    pub fn iter_occupied(&self) -> impl Iterator<Item = &NonceEntry> {
        self.slots().iter().filter(|e| e.state == OCCUPIED)
    }

    pub fn check_invariants(&self) {
        assert_eq!(self.tombstones, 0, "NonceTable must never hold tombstones");
        let mut count = 0usize;
        for e in self.slots() {
            assert_ne!(e.state, TOMBSTONE, "tombstone leaked into NonceTable");
            if e.state == OCCUPIED {
                count += 1;
                let found = self.get(&e.hashed_slot);
                assert!(
                    found.is_some(),
                    "backward-shift chain broken: occupied key unreachable"
                );
            }
        }
        assert_eq!(count, self.live);
    }
}
