#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod delta_ring;
pub mod mirrored;
pub mod record;

pub use delta_ring::{DeltaEntry, DeltaEntryKind, DeltaLayer, DeltaValue, DestroyMark};
pub use mirrored::{MirroredWal, RecoveryStats};
pub use record::{
    AccountWrite, BlockDelta, DeltaTag, DestroyWrite, NdbSlotWrite, SlotWrite, WAL_FLAG_WRAP,
    WAL_HEADER_LEN, WAL_MAGIC, WalHeader, align_up_sector, decode_wal_record, encode_wal_record,
    encode_wrap_record,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_io::{FaultConfig, FileId, SimIo};
    use tempodb_primitives::{Account, Address, U256, keccak256};

    #[test]
    fn mirrored_wal_roundtrip_wrap_and_single_half_healing() {
        let mut sim = SimIo::new(42, 4, 65536, FaultConfig::default()).expect("sim");
        sim.create_file(FileId::WAL, 256 * 1024).expect("file");

        let mut wal = MirroredWal::new(FileId::WAL, 256 * 1024, 1, 0);
        let mut delta = BlockDelta::with_capacity(16, 16, 4, 4);

        for b in 1u64..=30 {
            delta.clear();
            delta.block_num = b;
            delta.state_root = keccak256(&b.to_le_bytes());
            let addr = Address::from_u64(b);
            delta
                .accounts
                .push(AccountWrite {
                    address: addr,
                    hashed_addr: keccak256(addr.as_bytes()),
                    account: Some(Account {
                        nonce: b,
                        balance: U256::from_u64(b * 100),
                        ..Account::EMPTY
                    }),
                })
                .unwrap();
            wal.append(&mut sim, 0, &delta, true).expect("append");
        }

        sim.corrupt_bit(FileId::WAL, 40, 2).expect("corrupt");
        sim.corrupt_bit(FileId::WAL, 128 * 1024 + 4096 + 40, 5)
            .expect("corrupt");

        let mut wal2 = MirroredWal::new(FileId::WAL, 256 * 1024, 1, 0);
        let mut scratch = BlockDelta::with_capacity(16, 16, 4, 4);
        let mut seen = Vec::new();
        let stats = wal2
            .recover(&mut sim, 0, 1, 1, 0, &mut scratch, |hdr, _off, d| {
                seen.push((hdr.seq, d.block_num, d.state_root));
                Ok(())
            })
            .expect("recover");

        assert_eq!(stats.records_replayed, 30);
        assert_eq!(stats.healed_primary, 1);
        assert_eq!(stats.healed_mirror, 1);
        assert_eq!(seen.len(), 30);
        assert_eq!(seen[0].1, 1);
        assert_eq!(seen[29].1, 30);
    }

    #[test]
    fn mirrored_wal_stops_cleanly_on_unsynced_crash_tail() {
        let mut sim = SimIo::new(
            7,
            4,
            65536,
            FaultConfig {
                drop_unsynced_bps: 10_000,
                ..FaultConfig::default()
            },
        )
        .expect("sim");
        sim.create_file(FileId::WAL, 64 * 1024).expect("file");
        let mut wal = MirroredWal::new(FileId::WAL, 64 * 1024, 1, 0);
        let mut delta = BlockDelta::with_capacity(8, 8, 2, 2);

        for b in 1u64..=3 {
            delta.clear();
            delta.block_num = b;
            delta.state_root = keccak256(&b.to_le_bytes());
            wal.append(&mut sim, 0, &delta, true).expect("synced");
        }
        delta.clear();
        delta.block_num = 4;
        delta.state_root = keccak256(b"unsynced");
        wal.append(&mut sim, 0, &delta, false).expect("unsynced");
        sim.power_loss_reboot();

        let mut wal2 = MirroredWal::new(FileId::WAL, 64 * 1024, 1, 0);
        let mut scratch = BlockDelta::with_capacity(8, 8, 2, 2);
        let mut replayed = 0u64;
        let stats = wal2
            .recover(&mut sim, 0, 1, 1, 0, &mut scratch, |_h, _off, d| {
                replayed = d.block_num;
                Ok(())
            })
            .expect("recover");
        assert_eq!(stats.records_replayed, 3);
        assert_eq!(replayed, 3);
    }
}
