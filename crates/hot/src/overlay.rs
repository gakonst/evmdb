use tempodb_primitives::{Account, Address, Refusal, SlotKey, StaticVec, U256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingAccount {
    pub address: Address,
    pub account: Option<Account>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingSlot {
    pub address: Address,
    pub slot: SlotKey,
    pub value: U256,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingNdbSlot {
    pub slot: SlotKey,
    pub value: U256,
}

/// Static-allocated uncommitted block overlay supporting O(1) rollback on abort/reorg.
#[derive(Debug)]
pub struct BlockOverlay {
    accounts: StaticVec<PendingAccount>,
    slots: StaticVec<PendingSlot>,
    destroys: StaticVec<Address>,
    ndb_slots: StaticVec<PendingNdbSlot>,
}

impl BlockOverlay {
    pub fn with_capacity(
        max_accounts: usize,
        max_slots: usize,
        max_destroys: usize,
        max_ndb_slots: usize,
    ) -> Self {
        Self {
            accounts: StaticVec::with_capacity(max_accounts, "overlay_accounts"),
            slots: StaticVec::with_capacity(max_slots, "overlay_slots"),
            destroys: StaticVec::with_capacity(max_destroys, "overlay_destroys"),
            ndb_slots: StaticVec::with_capacity(max_ndb_slots, "overlay_ndb_slots"),
        }
    }

    pub fn clear(&mut self) {
        self.accounts.clear();
        self.slots.clear();
        self.destroys.clear();
        self.ndb_slots.clear();
    }

    pub fn put_account(
        &mut self,
        address: Address,
        account: Option<Account>,
    ) -> core::result::Result<(), Refusal> {
        for p in self.accounts.as_mut_slice() {
            if p.address == address {
                p.account = account;
                return Ok(());
            }
        }
        self.accounts.push(PendingAccount { address, account })
    }

    pub fn put_slot(
        &mut self,
        address: Address,
        slot: SlotKey,
        value: U256,
    ) -> core::result::Result<(), Refusal> {
        for p in self.slots.as_mut_slice() {
            if p.address == address && p.slot == slot {
                p.value = value;
                return Ok(());
            }
        }
        self.slots.push(PendingSlot {
            address,
            slot,
            value,
        })
    }

    pub fn destroy_account(&mut self, address: Address) -> core::result::Result<(), Refusal> {
        // Clear any pending slot writes for this account in this block.
        for p in self.slots.as_mut_slice() {
            if p.address == address {
                p.value = U256::ZERO;
            }
        }
        if !self.destroys.as_slice().contains(&address) {
            self.destroys.push(address)?;
        }
        self.put_account(address, None)
    }

    pub fn put_ndb_slot(
        &mut self,
        slot: SlotKey,
        value: U256,
    ) -> core::result::Result<(), Refusal> {
        for p in self.ndb_slots.as_mut_slice() {
            if p.slot == slot {
                p.value = value;
                return Ok(());
            }
        }
        self.ndb_slots.push(PendingNdbSlot { slot, value })
    }

    pub fn get_account(&self, address: &Address) -> Option<Option<Account>> {
        for p in self.accounts.as_slice().iter().rev() {
            if p.address == *address {
                return Some(p.account);
            }
        }
        None
    }

    pub fn get_slot(&self, address: &Address, slot: &SlotKey) -> Option<U256> {
        for p in self.slots.as_slice().iter().rev() {
            if p.address == *address && p.slot == *slot {
                return Some(p.value);
            }
        }
        if self.destroys.as_slice().contains(address) {
            return Some(U256::ZERO);
        }
        None
    }

    pub fn get_ndb_slot(&self, slot: &SlotKey) -> Option<U256> {
        for p in self.ndb_slots.as_slice().iter().rev() {
            if p.slot == *slot {
                return Some(p.value);
            }
        }
        None
    }

    pub fn is_destroyed(&self, address: &Address) -> bool {
        self.destroys.as_slice().contains(address)
    }

    pub fn accounts(&self) -> &[PendingAccount] {
        self.accounts.as_slice()
    }

    pub fn slots(&self) -> &[PendingSlot] {
        self.slots.as_slice()
    }

    pub fn destroys(&self) -> &[Address] {
        self.destroys.as_slice()
    }

    pub fn ndb_slots(&self) -> &[PendingNdbSlot] {
        self.ndb_slots.as_slice()
    }
}
