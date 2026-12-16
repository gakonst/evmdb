use tempodb_engine::{Canary, Config, ShardedDbConfig, ShardedTempoDb, ShardedTxSpec, TempoDb};
use tempodb_io::{FaultConfig, FileId, SimIo};
use tempodb_mvcc::{MvWrite, StateKey};
use tempodb_primitives::{
    Account, Address, AllocGuard, EXPIRY_IMMORTAL, Error, ForkPolicy, H256, PAGE_SIZE, Prng,
    Result, U256, keccak256,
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

#[derive(Debug, Clone)]
pub struct V2DstReport {
    pub seeds_run: u64,
    pub rungs_tested: u64,
    pub total_blocks: u64,
    pub total_txs_accepted: u64,
    pub total_nonces_rejected: u64,
    pub total_aborts: u64,
    pub total_delta_folds: u64,
    pub total_rogue_materializations: u64,
    pub total_l1_flushes: u64,
    pub total_l1_expired_dropped: u64,
    pub total_l2_merges: u64,
    pub total_crashes_recovered: u64,
    pub fork_switches_verified: u64,
    pub hot_path_allocs: u64,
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

pub fn make_v2_sim_io(cfg: &ShardedDbConfig, seed: u64, faults: FaultConfig) -> Result<SimIo> {
    let mut sim = SimIo::new(seed, 8, 256 * 1024, faults)?;
    sim.create_file(FileId::DATA, 1024 * 1024)?;
    sim.create_file(FileId::WAL, cfg.wal_bytes as usize)?;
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

const V2_TXS_PER_BLOCK: usize = 20;

fn v2_tx_hash(seed: u64, rung_idx: u64, block_num: u64, idx: u32) -> H256 {
    let mut buf = [0u8; 28];
    buf[0..8].copy_from_slice(&seed.to_le_bytes());
    buf[8..16].copy_from_slice(&rung_idx.to_le_bytes());
    buf[16..24].copy_from_slice(&block_num.to_le_bytes());
    buf[24..28].copy_from_slice(&idx.to_le_bytes());
    keccak256(&buf)
}

struct BlockExpectations {
    prefix_fee_delta: u64,
    total_fee_delta: u64,
    vault_delta: u64,
    hot_delta: u64,
    expected_accepted: u32,
    expected_rejected: u32,
    tx0_hash: H256,
    tx0_valid_before: u64,
}

#[allow(clippy::too_many_arguments)]
fn fill_adversarial_v2_block(
    out: &mut [ShardedTxSpec; V2_TXS_PER_BLOCK],
    rng: &mut Prng,
    seed: u64,
    rung_idx: u64,
    block_num: u64,
    timestamp: u64,
    current_epoch: u32,
    prev_live_tx: Option<(H256, u64)>,
    vault_addr: Address,
    vault_sel: u32,
    fee_key: StateKey,
    audit_key: StateKey,
    hot_addr: Address,
) -> BlockExpectations {
    let valid_before = timestamp + 6;
    let vault_slot = StateKey::Slot(vault_addr, U256::from_u64(7));
    let hot_slot = StateKey::Slot(hot_addr, U256::from_u64(9));
    let mut prefix_fee_delta = 0u64;
    let mut total_fee_delta = 0u64;
    let mut vault_delta = 0u64;
    let mut hot_delta = 0u64;

    // 0..6: Disjoint parallel transfers + commutative FeeManager DeltaAdd + TIP-5 expiring slots.
    for i in 0u32..6 {
        let h = v2_tx_hash(seed, rung_idx, block_num, i);
        let mut spec = ShardedTxSpec::empty(i, h, valid_before);
        spec.target = Address::from_u64(100 + u64::from(i));
        spec.selector = 0xA905_9CBB;
        let expiry = match i {
            0 => current_epoch,
            1 => current_epoch + 10,
            _ => EXPIRY_IMMORTAL,
        };
        let slot_val = (rng.next_u64() % 50_000) + 1;
        spec.writes[0] = (
            StateKey::Slot(
                Address::from_u64(100 + u64::from(i)),
                U256::from_u64(block_num * 10 + u64::from(i)),
            ),
            MvWrite::Value(U256::from_u64(slot_val)),
            expiry,
        );
        let fee_d = (rng.next_u64() % 20) + 5;
        spec.writes[1] = (
            fee_key,
            MvWrite::DeltaAdd(i128::from(fee_d)),
            EXPIRY_IMMORTAL,
        );
        spec.write_len = 2;
        prefix_fee_delta += fee_d;
        total_fee_delta += fee_d;
        out[i as usize] = spec;
    }

    // 6: Rogue mid-block FeeManager SLOAD reader (Day-0 materializes prefix vs TIP-2 deferred base).
    {
        let mut rogue =
            ShardedTxSpec::empty(6, v2_tx_hash(seed, rung_idx, block_num, 6), valid_before);
        rogue.target = Address::from_u64(999);
        rogue.selector = 0xDEAD_BEEF;
        rogue.reads[0] = fee_key;
        rogue.read_len = 1;
        rogue.writes[0] = (audit_key, MvWrite::Value(U256::ZERO), EXPIRY_IMMORTAL);
        rogue.write_len = 1;
        rogue.is_rogue_fee_reader = true;
        out[6] = rogue;
    }

    // 7..11: Pinned UserVault hot-domain sequential RMW chain (0 aborts on pinned lane).
    for k in 0u32..4 {
        let idx = 7 + k;
        let step = (rng.next_u64() % 7) + 1;
        let mut spec = ShardedTxSpec::empty(
            idx,
            v2_tx_hash(seed, rung_idx, block_num, idx),
            valid_before,
        );
        spec.target = vault_addr;
        spec.selector = vault_sel;
        spec.reads[0] = vault_slot;
        spec.read_len = 1;
        spec.writes[0] = (
            vault_slot,
            MvWrite::Value(U256::from_u64(step)),
            EXPIRY_IMMORTAL,
        );
        spec.write_len = 1;
        vault_delta += step;
        out[idx as usize] = spec;
    }

    // 11..15: Unpinned contended Block-STM RMW chain (forces conflicts/aborts on T=4 / T=16!).
    for k in 0u32..4 {
        let idx = 11 + k;
        let step = (rng.next_u64() % 9) + 1;
        let mut spec = ShardedTxSpec::empty(
            idx,
            v2_tx_hash(seed, rung_idx, block_num, idx),
            valid_before,
        );
        spec.target = hot_addr;
        spec.selector = 0x1234_0000 + k;
        spec.reads[0] = hot_slot;
        spec.read_len = 1;
        spec.writes[0] = (
            hot_slot,
            MvWrite::Value(U256::from_u64(step)),
            EXPIRY_IMMORTAL,
        );
        spec.write_len = 1;
        hot_delta += step;
        out[idx as usize] = spec;
    }

    // 15..17: Post-rogue FeeManager DeltaAdd writes.
    for k in 0u32..2 {
        let idx = 15 + k;
        let fee_d = (rng.next_u64() % 15) + 5;
        let mut spec = ShardedTxSpec::empty(
            idx,
            v2_tx_hash(seed, rung_idx, block_num, idx),
            valid_before,
        );
        spec.target = Address::from_u64(200 + u64::from(k));
        spec.selector = 0xA905_9CBB;
        spec.writes[0] = (
            fee_key,
            MvWrite::DeltaAdd(i128::from(fee_d)),
            EXPIRY_IMMORTAL,
        );
        spec.write_len = 1;
        total_fee_delta += fee_d;
        out[idx as usize] = spec;
    }

    // 17: Adversarial same-block replay (exact duplicate of tx 0 -> must be rejected).
    let tx0_hash = out[0].tx_hash;
    {
        let mut replay = ShardedTxSpec::empty(17, tx0_hash, valid_before);
        replay.writes[0] = (fee_key, MvWrite::DeltaAdd(999), EXPIRY_IMMORTAL);
        replay.write_len = 1;
        out[17] = replay;
    }

    // 18: Adversarial expired nonce (valid_before <= timestamp -> must be rejected).
    {
        let mut expired =
            ShardedTxSpec::empty(18, v2_tx_hash(seed, rung_idx, block_num, 18), timestamp);
        expired.writes[0] = (fee_key, MvWrite::DeltaAdd(888), EXPIRY_IMMORTAL);
        expired.write_len = 1;
        out[18] = expired;
    }

    // 19: Cross-block replay (if previous block's tx 0 is still live) or extra expired nonce.
    {
        let (h19, vb19) = if let Some((ph, pvb)) = prev_live_tx {
            if pvb > timestamp {
                (ph, pvb)
            } else {
                (v2_tx_hash(seed, rung_idx, block_num, 19), timestamp - 1)
            }
        } else {
            (v2_tx_hash(seed, rung_idx, block_num, 19), timestamp - 1)
        };
        let mut bad = ShardedTxSpec::empty(19, h19, vb19);
        bad.writes[0] = (fee_key, MvWrite::DeltaAdd(777), EXPIRY_IMMORTAL);
        bad.write_len = 1;
        out[19] = bad;
    }

    BlockExpectations {
        prefix_fee_delta,
        total_fee_delta,
        vault_delta,
        hot_delta,
        expected_accepted: 17,
        expected_rejected: 3,
        tx0_hash,
        tx0_valid_before: valid_before,
    }
}

/// Deterministic simulation testing of ShardedTempoDb<SimIo> across all 5 ForkPolicy rungs
/// (Rung 0..=4), verifying T=1 == T=4/16 bit-exact state/header roots, adversarial public-mix
/// workloads, TIP-5 expiry sweeps, crash recovery, runtime zero-migration fork switches
/// (Rung 0 -> Rung 4), and 0 hot-path heap allocations.
pub fn run_v2_rungs_dst(seeds: u64, blocks: u64) -> Result<V2DstReport> {
    let vault_addr = Address::from_u64(777);
    let vault_sel = 0xCAFE_BABEu32;
    let fee_addr = Address::from_u64(42);
    let fee_slot = U256::from_u64(0);
    let audit_slot = U256::from_u64(1);
    let fee_key = StateKey::Slot(fee_addr, fee_slot);
    let audit_key = StateKey::Slot(fee_addr, audit_slot);
    let hot_addr = Address::from_u64(555);
    let hot_slot = U256::from_u64(9);

    let mut report = V2DstReport {
        seeds_run: seeds,
        rungs_tested: ForkPolicy::ALL_RUNGS.len() as u64,
        total_blocks: 0,
        total_txs_accepted: 0,
        total_nonces_rejected: 0,
        total_aborts: 0,
        total_delta_folds: 0,
        total_rogue_materializations: 0,
        total_l1_flushes: 0,
        total_l1_expired_dropped: 0,
        total_l2_merges: 0,
        total_crashes_recovered: 0,
        fork_switches_verified: 0,
        hot_path_allocs: 0,
    };

    let faults = FaultConfig {
        reorder_bps: 2000,
        torn_sector_bps: 2000,
        drop_unsynced_bps: 8000,
        read_bitflip_bps: 0,
        eio_bps: 0,
    };

    let mut txs_buf = [ShardedTxSpec::empty(0, H256::ZERO, 0); V2_TXS_PER_BLOCK];

    for seed in 1..=seeds {
        let par_threads = if seed == 1 { 16 } else { 4 };

        for (rung_idx, &(_rung_name, policy)) in ForkPolicy::ALL_RUNGS.iter().enumerate() {
            let mut cfg1 = ShardedDbConfig::sim_default(policy);
            cfg1.threads = 1;
            cfg1.ndb_capacity = 64;
            cfg1.l1_flush_threshold = 16;
            cfg1.l2_merge_ratio = 2;

            let mut cfg_par = cfg1;
            cfg_par.threads = par_threads;

            let io_seed = seed.wrapping_mul(31).wrapping_add(rung_idx as u64 + 1);
            let mut db1 = ShardedTempoDb::new(cfg1, make_v2_sim_io(&cfg1, io_seed, faults)?)?;
            let mut db_par = ShardedTempoDb::new(
                cfg_par,
                make_v2_sim_io(&cfg_par, io_seed, FaultConfig::default())?,
            )?;
            let _ = db1.mv_scheduler.register_hot_domain(vault_addr, vault_sel);
            let _ = db_par
                .mv_scheduler
                .register_hot_domain(vault_addr, vault_sel);

            let mut rng =
                Prng::from_seed(seed ^ (rung_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut prev_state_root = db1.state_root();
            let mut prev_live_tx: Option<(H256, u64)> = None;
            let mut expected_fee = 0u64;
            let mut expected_vault = 0u64;
            let mut expected_hot = 0u64;

            for b in 1..=blocks {
                let ts = 1_000 + b * 4;
                let epoch = b as u32;
                let exp = fill_adversarial_v2_block(
                    &mut txs_buf,
                    &mut rng,
                    seed,
                    rung_idx as u64,
                    b,
                    ts,
                    epoch,
                    prev_live_tx,
                    vault_addr,
                    vault_sel,
                    fee_key,
                    audit_key,
                    hot_addr,
                );

                // Strict 0-alloc check on T=1 steady-state hot path (b >= 2).
                let guard = if b >= 2 {
                    Some(AllocGuard::enter("v2_steady_state_execute_and_commit"))
                } else {
                    None
                };
                let r1 = db1.execute_and_commit_block(b, ts, epoch, &txs_buf)?;
                if let Some(g) = guard {
                    let d = g.delta();
                    let delta_a = d.allocs + d.reallocs;
                    report.hot_path_allocs += delta_a;
                    if delta_a != 0 {
                        return Err(Error::Corrupt(
                            "v2 steady-state hot-path heap allocation detected",
                        ));
                    }
                }

                let r_par = db_par.execute_and_commit_block(b, ts, epoch, &txs_buf)?;

                // Bit-exact T=1 == T=4/16 state_root & header_root!
                if r1.state_root != r_par.state_root {
                    return Err(Error::RootMismatch {
                        expected: r1.state_root.0,
                        actual: r_par.state_root.0,
                    });
                }
                if r1.header_root != r_par.header_root {
                    return Err(Error::RootMismatch {
                        expected: r1.header_root.0,
                        actual: r_par.header_root.0,
                    });
                }
                if r1.accepted_txs != exp.expected_accepted
                    || r_par.accepted_txs != exp.expected_accepted
                    || r1.rejected_nonces != exp.expected_rejected
                    || r_par.rejected_nonces != exp.expected_rejected
                {
                    return Err(Error::Corrupt(
                        "v2 nonce accept/reject count mismatch against adversarial expectations",
                    ));
                }

                // TIP-3a delayed root check vs synchronous root check.
                let expected_header = if policy.delayed_root {
                    prev_state_root
                } else {
                    r1.state_root
                };
                if r1.header_root != expected_header {
                    return Err(Error::RootMismatch {
                        expected: expected_header.0,
                        actual: r1.header_root.0,
                    });
                }

                // Day-0 rogue SLOAD prefix materialization vs TIP-2 deferred fees check.
                let got_audit1 = db1.get_slot(&fee_addr, &audit_slot).unwrap_or(U256::ZERO);
                let got_audit_par = db_par
                    .get_slot(&fee_addr, &audit_slot)
                    .unwrap_or(U256::ZERO);
                let expected_audit = if policy.deferred_fees {
                    if r1.rogue_materializations != 0 || r_par.rogue_materializations != 0 {
                        return Err(Error::Corrupt(
                            "TIP-2 deferred_fees must not trigger rogue SLOAD materialization",
                        ));
                    }
                    U256::from_u64(expected_fee)
                } else {
                    if r1.rogue_materializations == 0 || r_par.rogue_materializations == 0 {
                        return Err(Error::Corrupt(
                            "Day-0 must materialize prefix DeltaAdd on rogue mid-block SLOAD",
                        ));
                    }
                    U256::from_u64(expected_fee + exp.prefix_fee_delta)
                };
                if got_audit1 != expected_audit || got_audit_par != expected_audit {
                    return Err(Error::Corrupt(
                        "rogue FeeManager SLOAD audit value mismatch vs Day-0/TIP-2 oracle",
                    ));
                }

                expected_fee += exp.total_fee_delta;
                expected_vault += exp.vault_delta;
                expected_hot += exp.hot_delta;

                if db1.get_slot(&fee_addr, &fee_slot) != Some(U256::from_u64(expected_fee))
                    || db_par.get_slot(&fee_addr, &fee_slot) != Some(U256::from_u64(expected_fee))
                {
                    return Err(Error::Corrupt("v2 FeeManager DeltaAdd balance mismatch"));
                }
                if db1.get_slot(&vault_addr, &U256::from_u64(7))
                    != Some(U256::from_u64(expected_vault))
                    || db_par.get_slot(&vault_addr, &U256::from_u64(7))
                        != Some(U256::from_u64(expected_vault))
                {
                    return Err(Error::Corrupt("v2 pinned UserVault balance mismatch"));
                }
                if db1.get_slot(&hot_addr, &hot_slot) != Some(U256::from_u64(expected_hot))
                    || db_par.get_slot(&hot_addr, &hot_slot) != Some(U256::from_u64(expected_hot))
                {
                    return Err(Error::Corrupt("v2 contended Block-STM slot mismatch"));
                }

                // TIP-5 expiry verification when an L1 flush occurred on an expiry-enabled rung.
                if policy.state_expiry {
                    let exp_slot = U256::from_u64(b * 10);
                    if r1.l1_flushes > 0
                        && db1.get_slot(&Address::from_u64(100), &exp_slot).is_some()
                    {
                        return Err(Error::Corrupt(
                            "TIP-5 expired slot survived L1 expiry sweep on T=1",
                        ));
                    }
                    if r_par.l1_flushes > 0
                        && db_par
                            .get_slot(&Address::from_u64(100), &exp_slot)
                            .is_some()
                    {
                        return Err(Error::Corrupt(
                            "TIP-5 expired slot survived L1 expiry sweep on T=par",
                        ));
                    }
                }

                db1.check_invariants();
                db_par.check_invariants();

                prev_state_root = r1.state_root;
                prev_live_tx = Some((exp.tx0_hash, exp.tx0_valid_before));

                report.total_blocks += 1;
                report.total_txs_accepted += u64::from(r1.accepted_txs);
                report.total_nonces_rejected += u64::from(r1.rejected_nonces);
                report.total_aborts += r_par.aborts;
                report.total_delta_folds += r1.delta_folds;
                report.total_rogue_materializations += r1.rogue_materializations;
                report.total_l1_flushes += r1.l1_flushes;
                report.total_l1_expired_dropped += r1.l1_expired_dropped;
                report.total_l2_merges += r1.l2_merges;

                // Mid-run crash & recovery drill on db1!
                if b == (blocks / 2).max(1) {
                    let _ = db1.checkpoint_ndb_snapshot()?;
                    let mut sim_disk = db1.io;
                    sim_disk.power_loss_reboot();
                    db1 = ShardedTempoDb::open_and_recover(cfg1, sim_disk)?;
                    let _ = db1.mv_scheduler.register_hot_domain(vault_addr, vault_sel);
                    report.total_crashes_recovered += 1;

                    if db1.last_block_num() != b {
                        return Err(Error::Corrupt(
                            "v2 recovered block_num mismatch after crash",
                        ));
                    }
                    if db1.state_root() != r1.state_root {
                        return Err(Error::RootMismatch {
                            expected: r1.state_root.0,
                            actual: db1.state_root().0,
                        });
                    }
                    if db1.get_slot(&fee_addr, &fee_slot) != Some(U256::from_u64(expected_fee)) {
                        return Err(Error::Corrupt(
                            "v2 recovered FeeManager slot mismatch after crash",
                        ));
                    }
                    db1.check_invariants();
                }
            }
        }

        // Runtime zero-migration fork switch drill (Rung 0 -> Rung 1 -> Rung 2 -> Rung 3 -> Rung 4)
        // verified bit-exact between T=1 and T=4!
        let mut sw_cfg1 = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
        sw_cfg1.threads = 1;
        sw_cfg1.ndb_capacity = 64;
        sw_cfg1.l1_flush_threshold = 16;
        sw_cfg1.l2_merge_ratio = 2;
        let mut sw_cfg4 = sw_cfg1;
        sw_cfg4.threads = 4;

        let mut sw1 = ShardedTempoDb::new(
            sw_cfg1,
            make_v2_sim_io(&sw_cfg1, seed.wrapping_add(777), FaultConfig::default())?,
        )?;
        let mut sw4 = ShardedTempoDb::new(
            sw_cfg4,
            make_v2_sim_io(&sw_cfg4, seed.wrapping_add(777), FaultConfig::default())?,
        )?;
        let _ = sw1.mv_scheduler.register_hot_domain(vault_addr, vault_sel);
        let _ = sw4.mv_scheduler.register_hot_domain(vault_addr, vault_sel);

        let mut sw_rng = Prng::from_seed(seed ^ 0xDEAD_BEEF_CAFE_BABEu64);
        let mut sw_expected_fee = 0u64;
        let mut sw_expected_vault = 0u64;
        let mut sw_prev_live: Option<(H256, u64)> = None;

        for (step, &(_name, policy)) in ForkPolicy::ALL_RUNGS.iter().enumerate() {
            if step > 0 {
                sw1.set_fork_policy(policy)?;
                sw4.set_fork_policy(policy)?;
                report.fork_switches_verified += 1;
            }
            let b = (step as u64) + 1;
            let ts = 5_000 + b * 4;
            let exp = fill_adversarial_v2_block(
                &mut txs_buf,
                &mut sw_rng,
                seed.wrapping_add(9000),
                step as u64,
                b,
                ts,
                b as u32,
                sw_prev_live,
                vault_addr,
                vault_sel,
                fee_key,
                audit_key,
                hot_addr,
            );
            let prev_root = sw1.state_root();
            let r1 = sw1.execute_and_commit_block(b, ts, b as u32, &txs_buf)?;
            let r4 = sw4.execute_and_commit_block(b, ts, b as u32, &txs_buf)?;

            if r1.state_root != r4.state_root || r1.header_root != r4.header_root {
                return Err(Error::RootMismatch {
                    expected: r1.state_root.0,
                    actual: r4.state_root.0,
                });
            }
            let expected_hdr = if policy.delayed_root {
                prev_root
            } else {
                r1.state_root
            };
            if r1.header_root != expected_hdr {
                return Err(Error::RootMismatch {
                    expected: expected_hdr.0,
                    actual: r1.header_root.0,
                });
            }

            sw_expected_fee += exp.total_fee_delta;
            sw_expected_vault += exp.vault_delta;
            sw_prev_live = Some((exp.tx0_hash, exp.tx0_valid_before));

            if sw1.get_slot(&fee_addr, &fee_slot) != Some(U256::from_u64(sw_expected_fee))
                || sw1.get_slot(&vault_addr, &U256::from_u64(7))
                    != Some(U256::from_u64(sw_expected_vault))
            {
                return Err(Error::Corrupt(
                    "v2 runtime zero-migration fork switch lost accumulated state",
                ));
            }
            sw1.check_invariants();
            sw4.check_invariants();
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v2_rungs_dst_bit_exact_all_5_rungs_and_fork_switch() {
        let _guard = crate::ALLOC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let rep = run_v2_rungs_dst(2, 6).expect("v2 rungs DST must pass");
        assert_eq!(rep.seeds_run, 2);
        assert_eq!(rep.rungs_tested, 5);
        assert_eq!(rep.total_blocks, 2 * 5 * 6);
        assert_eq!(rep.total_crashes_recovered, 2 * 5);
        assert_eq!(rep.fork_switches_verified, 2 * 4);
        assert!(rep.total_l1_flushes > 0);
        assert!(rep.total_l1_expired_dropped > 0);
        assert!(rep.total_l2_merges > 0);
        assert!(rep.total_nonces_rejected > 0);
        assert!(rep.total_rogue_materializations > 0);
        assert!(rep.total_delta_folds > 0);
    }
}
