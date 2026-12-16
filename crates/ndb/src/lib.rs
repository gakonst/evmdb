#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod machine;
pub mod sharded;
pub mod table;

pub use machine::{NDB_CK_MAGIC, NonceDb, NonceDbCanaries, NonceDbState};
pub use sharded::{
    BlockNonceStats, DEFAULT_EPOCH_BUCKETS, ExpiringNonceTx, NDB_SHARDS, NonceCheckOutcome,
    SHARDED_SNAPSHOT_MAGIC, SHARDED_SNAPSHOT_VERSION, ShardedNonceCanaries, ShardedNonceConfig,
    ShardedNonceDb, T11_RING_PTR_SLOT, T11RingEntry, shard_of_hash, t11_ring_slot_key,
    t11_seen_slot_key,
};
pub use table::{NonceEntry, NonceTable};

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_io::{FaultConfig, FileId, SimIo};
    use tempodb_primitives::{U256, keccak256};
    use tempodb_r3::RefStateOracle;
    use tempodb_wal::NdbSlotWrite;

    #[test]
    fn ndb_backward_shift_reap_zero_tombstones_and_exact_root() {
        let mut sim = SimIo::new(9, 4, 65536, FaultConfig::default()).unwrap();
        sim.create_file(FileId::NDB_WAL, 256 * 1024).unwrap();
        sim.create_file(FileId::NDB_CK0, 64 * 1024).unwrap();
        sim.create_file(FileId::NDB_CK1, 64 * 1024).unwrap();

        let mut ndb = NonceDb::new(256, 256, 256 * 1024, 5, 4);
        let mut oracle = RefStateOracle::new();

        for b in 1u64..=20 {
            let slot = U256::from_u64(b);
            let val = U256::from_u64(b * 10);
            let w = NdbSlotWrite {
                slot,
                hashed_slot: keccak256(slot.as_be_bytes()),
                value: val,
            };
            oracle.put_ndb_slot(slot, val);
            if b > 5 {
                oracle.put_ndb_slot(U256::from_u64(b - 5), U256::ZERO);
            }
            let got = ndb.apply_block(&mut sim, 0, 1, b, &[w]).unwrap();
            assert_eq!(got, oracle.ndb_root(), "ndb root mismatch at block {b}");
            ndb.check_invariants();
        }
        assert_eq!(ndb.live_count(), 5);
        assert_eq!(ndb.total_reaped, 15);
        assert_eq!(ndb.total_checkpoints, 5);

        let mut ndb2 = NonceDb::new(256, 256, 256 * 1024, 5, 4);
        let rec_root = ndb2.recover(&mut sim, 0, 1, 1, 0).unwrap();
        assert_eq!(rec_root, oracle.ndb_root());
        ndb2.check_invariants();
    }
}
