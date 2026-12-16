use tempodb_engine::{Canary, Config, TempoDb};
use tempodb_io::{FaultConfig, FileId, SimIo};
use tempodb_primitives::{
    Account, Address, AllocGuard, Error, H256, PAGE_SIZE, Prng, Result, U256, keccak256,
};
use tempodb_r3::RefStateOracle;
use tempodb_wal::{BlockDelta, DeltaEntryKind, DeltaLayer};

#[derive(Debug, Clone)]
pub struct SeedReport {
    pub seed: u64,
    pub blocks_committed: u64,
    pub crashes_recovered: u64,
    pub final_root: H256,
    pub final_ndb_root: H256,
    pub durable_digest: H256,
    pub hot_path_allocs: u64,
}

#[derive(Debug, Clone)]
pub struct ScaleReport {
    pub work_per_op_1x: f64,
    pub work_per_op_8x: f64,
    pub work_per_op_64x: f64,
    pub growth_64x: f64,
}

pub fn make_sim_io(cfg: &Config, seed: u64, faults: FaultConfig) -> Result<SimIo> {
    let mut sim = SimIo::new(seed, 24, 65536, faults)?;
    sim.create_file(FileId::DATA, (cfg.max_data_pages as usize) * PAGE_SIZE)?;
    sim.create_file(FileId::WAL, cfg.wal_total_bytes as usize)?;
    sim.create_file(FileId::NDB_WAL, cfg.ndb_wal_total_bytes as usize)?;
    sim.create_file(FileId::NDB_CK0, 64 * 1024)?;
    sim.create_file(FileId::NDB_CK1, 64 * 1024)?;
    Ok(sim)
}

pub fn run_seed(
    seed: u64,
    blocks: u64,
    canary: Canary,
    inject_crashes: bool,
    check_zero_alloc: bool,
) -> Result<SeedReport> {
    let mut cfg = Config::sim_default();
    cfg.canary = canary;

    let faults = FaultConfig {
        reorder_bps: 2500,
        torn_sector_bps: 2500,
        drop_unsynced_bps: 8000,
        read_bitflip_bps: 0,
        eio_bps: 0,
    };
    let sim = make_sim_io(&cfg, seed, faults)?;
    let mut db = TempoDb::create(cfg, sim)?;
    let mut oracle = RefStateOracle::new();
    let mut rng = Prng::from_seed(seed ^ 0xA5A5_5A5A_1234_5678);

    let num_addrs = 14u64;
    let num_slots = 8u64;
    let mut crashes_recovered = 0u64;
    let mut hot_path_allocs = 0u64;

    for b in 1..=blocks {
        if rng.next_u64().is_multiple_of(7) {
            db.begin_block()?;
            let a = Address::from_u64((rng.next_u64() % num_addrs) + 1);
            db.put_account(
                a,
                Some(Account {
                    nonce: 99999,
                    balance: U256::from_u64(77777),
                    ..Account::EMPTY
                }),
            )?;
            db.put_slot(a, U256::from_u64(0), U256::from_u64(123456))?;
            db.rollback_block();
        }

        db.begin_block()?;
        let ops_in_block = 3 + (rng.next_u64() % 6);
        for _ in 0..ops_in_block {
            let roll = rng.next_u64() % 100;
            let addr = Address::from_u64((rng.next_u64() % num_addrs) + 1);
            if roll < 35 {
                let acc = Account {
                    nonce: b,
                    balance: U256::from_u64((rng.next_u64() % 100_000) + 1),
                    ..Account::EMPTY
                };
                db.put_account(addr, Some(acc))?;
                oracle.put_account(addr, Some(acc));
            } else if roll < 75 {
                if oracle.get_account(&addr).is_none() {
                    let acc = Account {
                        nonce: 1,
                        balance: U256::from_u64(10),
                        ..Account::EMPTY
                    };
                    db.put_account(addr, Some(acc))?;
                    oracle.put_account(addr, Some(acc));
                }
                let sk = U256::from_u64(rng.next_u64() % num_slots);
                let val = if rng.next_u64().is_multiple_of(5) {
                    U256::ZERO
                } else {
                    U256::from_u64((rng.next_u64() % 50_000) + 1)
                };
                db.put_slot(addr, sk, val)?;
                oracle.put_slot(addr, sk, val);
            } else if roll < 85 {
                db.destroy_account(addr)?;
                oracle.destroy_account(addr);
            } else {
                let sk = U256::from_u64(b * 10 + (rng.next_u64() % 4));
                let val = U256::from_u64((rng.next_u64() % 1000) + 1);
                db.put_ndb_slot(sk, val)?;
                oracle.put_ndb_slot(sk, val);
            }
        }

        if cfg.ndb_retention_epochs > 0 && b > cfg.ndb_retention_epochs {
            let cutoff = b - cfg.ndb_retention_epochs;
            for sub in 0u64..4 {
                let old_sk = U256::from_u64(cutoff * 10 + sub);
                oracle.put_ndb_slot(old_sk, U256::ZERO);
            }
        }

        // Strict zero-alloc check around entire commit_block (r3 + ndb + mirrored WAL + paced compaction + SB flip + CLOCK evict)!
        let guard = if check_zero_alloc && b >= 2 {
            Some(AllocGuard::enter("steady_state_commit_block"))
        } else {
            None
        };
        let root = db.commit_block()?;

        if let Some(g) = guard {
            let d = g.delta();
            let delta_a = d.allocs + d.reallocs;
            hot_path_allocs += delta_a;
            if delta_a != 0 {
                return Err(Error::Corrupt(
                    "steady-state hot-path heap allocation detected",
                ));
            }
        }

        let exp_root = oracle.state_root();
        if root != exp_root {
            return Err(Error::RootMismatch {
                expected: exp_root.0,
                actual: root.0,
            });
        }
        let exp_ndb = oracle.ndb_root();
        if db.ndb_root() != exp_ndb {
            return Err(Error::RootMismatch {
                expected: exp_ndb.0,
                actual: db.ndb_root().0,
            });
        }
        db.check_invariants();

        if b % 4 == 0 || b == blocks {
            db.hot_accounts.clear();
            db.hot_slots.clear();
            for a_id in 1..=num_addrs {
                let addr = Address::from_u64(a_id);
                let got_acc = db.get_account(&addr)?;
                let exp_acc = oracle.get_account(&addr);
                if got_acc != exp_acc {
                    return Err(Error::Corrupt("cold account read mismatch vs oracle"));
                }
                let mut keys = [(Address::ZERO, U256::ZERO); 8];
                let mut out = [U256::ZERO; 8];
                for (s, slot_k) in keys.iter_mut().enumerate() {
                    *slot_k = (addr, U256::from_u64(s as u64));
                }
                db.get_slots_batch(&keys, &mut out)?;
                for s in 0..8usize {
                    let exp_v = oracle.get_slot(&addr, &keys[s].1);
                    if out[s] != exp_v {
                        return Err(Error::Corrupt("cold slot batch read mismatch vs oracle"));
                    }
                }
            }
        }

        if inject_crashes && (b == blocks / 2 || (b % 9 == 0 && b < blocks)) {
            let mut sim_disk = db.io;
            sim_disk.power_loss_reboot();
            db = match TempoDb::open_and_recover(cfg, sim_disk) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("RECOVERY FAIL at block={b}: {e}");
                    return Err(e);
                }
            };
            crashes_recovered += 1;
            if db.block_num() != b {
                return Err(Error::Corrupt(
                    "recovered block_num mismatch after synced commit",
                ));
            }
            if db.state_root() != exp_root {
                return Err(Error::RootMismatch {
                    expected: exp_root.0,
                    actual: db.state_root().0,
                });
            }
            db.check_invariants();
        }
    }

    let durable_digest = db.io.durable_digest();
    Ok(SeedReport {
        seed,
        blocks_committed: db.block_num(),
        crashes_recovered,
        final_root: db.state_root(),
        final_ndb_root: db.ndb_root(),
        durable_digest,
        hot_path_allocs,
    })
}

pub fn verify_determinism(seed: u64, blocks: u64) -> Result<()> {
    let r1 = run_seed(seed, blocks, Canary::None, true, false)?;
    let r2 = run_seed(seed, blocks, Canary::None, true, false)?;
    if r1.final_root != r2.final_root
        || r1.final_ndb_root != r2.final_ndb_root
        || r1.durable_digest != r2.durable_digest
    {
        return Err(Error::Corrupt(
            "non-deterministic simulation output detected",
        ));
    }
    Ok(())
}

pub fn run_scale_check(canary: Canary) -> Result<ScaleReport> {
    let measure = |scale: usize| -> f64 {
        let cap = (scale * 128).max(128);
        let mut dl = DeltaLayer::new(16, cap, 32);
        dl.canary_quadratic_scan = canary == Canary::QuadraticScan;
        let mut bd = BlockDelta::with_capacity(64, 64, 4, 4);
        let entries = scale * 64;
        for i in 0..entries {
            bd.clear();
            bd.block_num = (i as u64 / 32) + 1;
            let addr = Address::from_u64(i as u64 + 1);
            let _ = bd.accounts.push(tempodb_wal::AccountWrite {
                address: addr,
                hashed_addr: keccak256(addr.as_bytes()),
                account: Some(Account {
                    nonce: i as u64,
                    ..Account::EMPTY
                }),
            });
            let _ = dl.ingest_block(&bd);
        }
        dl.work_iters = 0;
        let probes = 256usize;
        for i in 0..probes {
            let k = keccak256(&((i % entries) as u64 + 1).to_le_bytes());
            let _ = dl.lookup(DeltaEntryKind::Account, &H256::ZERO, &k);
        }
        (dl.work_iters as f64) / (probes as f64)
    };

    let w1 = measure(1);
    let w8 = measure(8);
    let w64 = measure(64);
    let growth = w64 / w1.max(0.001);
    let rep = ScaleReport {
        work_per_op_1x: w1,
        work_per_op_8x: w8,
        work_per_op_64x: w64,
        growth_64x: growth,
    };
    if growth > 2.0 {
        return Err(Error::Corrupt(
            "scale-cost bound exceeded: work/op grew > 2.0x at 64x scale",
        ));
    }
    Ok(rep)
}
