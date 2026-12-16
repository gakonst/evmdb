#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod overlay;
pub mod table;

pub use overlay::{BlockOverlay, PendingAccount, PendingNdbSlot, PendingSlot};
pub use table::{HotAccountTable, HotLookup, HotSlotTable};

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_primitives::{Account, Address, U256};

    #[test]
    fn hot_tables_mlp_batch_negative_cache_and_clock_eviction() {
        let mut accs = HotAccountTable::with_capacity_pow2(128);
        let a1 = Address::from_u64(1);
        let a2 = Address::from_u64(2);
        let a3 = Address::from_u64(3);

        assert_eq!(accs.get(&a1), HotLookup::Miss);
        accs.insert(
            a1,
            Some(Account {
                nonce: 5,
                ..Account::EMPTY
            }),
            false,
        )
        .unwrap();
        accs.insert(a2, None, false).unwrap();
        assert_eq!(
            accs.get(&a1),
            HotLookup::Present(Account {
                nonce: 5,
                ..Account::EMPTY
            })
        );
        assert_eq!(accs.get(&a2), HotLookup::Absent);
        assert_eq!(accs.get(&a3), HotLookup::Miss);

        // Force CLOCK eviction over 128-slot table with clean entries.
        for i in 10u64..300 {
            accs.insert(
                Address::from_u64(i),
                Some(Account {
                    nonce: i,
                    ..Account::EMPTY
                }),
                false,
            )
            .unwrap();
        }
        assert!(accs.len() <= accs.capacity());

        // Slot batch MLP lookup.
        let mut slots = HotSlotTable::with_capacity_pow2(256);
        let mut keys = Vec::new();
        for i in 0u64..64 {
            let k = (Address::from_u64(i & 7), U256::from_u64(i));
            slots
                .insert(k.0, k.1, U256::from_u64(i + 1), false)
                .unwrap();
            keys.push(k);
        }
        let mut out = vec![HotLookup::Miss; 64];
        slots.get_batch(&keys, &mut out);
        for (i, r) in out.iter().enumerate() {
            assert_eq!(*r, HotLookup::Present(U256::from_u64(i as u64 + 1)));
        }
    }
}
