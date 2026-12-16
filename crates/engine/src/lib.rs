#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod compaction;
pub mod config;
pub mod db;
pub mod read_pipeline;
pub mod sharded;
pub mod v2;

pub use compaction::{CompactionMachine, CompactionState, CompactionStats};
pub use config::{Canary, Config};
pub use db::TempoDb;
pub use read_pipeline::{ReadPipeline, ReadPipelineState, ReadStats};
#[cfg(target_os = "linux")]
pub use sharded::run_sharded_nvme_cold_benchmark;
pub use sharded::{ShardedColdConfig, ShardedColdReport};
pub use v2::{ShardedBlockReport, ShardedDbConfig, ShardedTempoDb, ShardedTxSpec};

#[cfg(test)]
mod tests {
    use super::*;
    use tempodb_io::{FaultConfig, FileId, SimIo};
    use tempodb_primitives::{Account, Address, PAGE_SIZE, U256};
    use tempodb_r3::RefStateOracle;

    fn make_sim_io(cfg: &Config, seed: u64) -> SimIo {
        let mut sim = SimIo::new(seed, 16, 65536, FaultConfig::default()).unwrap();
        sim.create_file(FileId::DATA, (cfg.max_data_pages as usize) * PAGE_SIZE)
            .unwrap();
        sim.create_file(FileId::WAL, cfg.wal_total_bytes as usize)
            .unwrap();
        sim.create_file(FileId::NDB_WAL, cfg.ndb_wal_total_bytes as usize)
            .unwrap();
        sim.create_file(FileId::NDB_CK0, 64 * 1024).unwrap();
        sim.create_file(FileId::NDB_CK1, 64 * 1024).unwrap();
        sim
    }

    #[test]
    fn engine_e2e_oracle_compaction_eip6780_and_crash_recovery() {
        let cfg = Config::sim_default();
        let sim = make_sim_io(&cfg, 77);
        let mut db = TempoDb::create(cfg, sim).unwrap();
        let mut oracle = RefStateOracle::new();

        for b in 1u64..=16 {
            db.begin_block().unwrap();
            let a1 = Address::from_u64((b % 6) + 1);
            let acc = Account {
                nonce: b,
                balance: U256::from_u64(b * 1000),
                ..Account::EMPTY
            };
            db.put_account(a1, Some(acc)).unwrap();
            oracle.put_account(a1, Some(acc));

            let s1 = U256::from_u64(b % 4);
            let v1 = U256::from_u64(b * 7 + 1);
            db.put_slot(a1, s1, v1).unwrap();
            oracle.put_slot(a1, s1, v1);

            if b == 10 {
                let victim = Address::from_u64(2);
                db.destroy_account(victim).unwrap();
                oracle.destroy_account(victim);
            }

            let root = db.commit_block().unwrap();
            assert_eq!(
                root,
                oracle.state_root(),
                "state root mismatch at block {b}"
            );
            db.check_invariants();
        }

        // Verify cold reads after clearing HotTables!
        db.hot_accounts.clear();
        db.hot_slots.clear();
        for a in 1u64..=6 {
            let addr = Address::from_u64(a);
            assert_eq!(db.get_account(&addr).unwrap(), oracle.get_account(&addr));
            for s in 0u64..4 {
                let sk = U256::from_u64(s);
                assert_eq!(
                    db.get_slot(&addr, &sk).unwrap(),
                    oracle.get_slot(&addr, &sk)
                );
            }
        }

        // Simulate abrupt power loss & recover from DATA + WAL!
        let mut sim_after = db.io;
        sim_after.power_loss_reboot();
        let mut db2 = TempoDb::open_and_recover(cfg, sim_after).unwrap();
        assert_eq!(db2.block_num(), 16);
        assert_eq!(db2.state_root(), oracle.state_root());
        for a in 1u64..=6 {
            let addr = Address::from_u64(a);
            assert_eq!(db2.get_account(&addr).unwrap(), oracle.get_account(&addr));
            for s in 0u64..4 {
                let sk = U256::from_u64(s);
                assert_eq!(
                    db2.get_slot(&addr, &sk).unwrap(),
                    oracle.get_slot(&addr, &sk)
                );
            }
        }
    }
}
