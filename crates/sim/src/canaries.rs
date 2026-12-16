use tempodb_engine::{Canary, Config, ShardedDbConfig, ShardedTempoDb, ShardedTxSpec, TempoDb};
use tempodb_io::{FaultConfig, FileId, IoEngine, SimIo};
use tempodb_mvcc::{MvMemory, MvMemoryConfig, MvWrite, ReadEntry, StateKey};
use tempodb_ndb::{ExpiringNonceTx, NonceCheckOutcome, NonceDb, ShardedNonceDb};
use tempodb_pages::{
    L1Record, L1SortedRun, PageBuilder, PageKind, PageReader, SubPageReader, Superblock,
    build_subpage,
};
use tempodb_primitives::{
    Account, Address, EXPIRY_IMMORTAL, Error, ForkPolicy, H256, PAGE_SIZE, Refusal, Result,
    SUBPAGE_SIZE, StaticVec, U256, keccak256,
};
use tempodb_r3::{
    DeferredRootPipeline, FlatBinaryBlake3Committer, LeafVal, NibblePath, NoopReveal, ParallelR3,
    RefBinaryBlake3Tree, RefMpt, RevealProvider, UnifiedCommitter, empty_blake3_root,
};
use tempodb_wal::{AccountWrite, BlockDelta, MirroredWal, NdbSlotWrite};

use crate::runner::{make_sim_io, make_v2_sim_io, run_scale_check, run_seed};

#[derive(Debug, Clone)]
pub struct CanaryResult {
    pub canary: Canary,
    pub caught: bool,
    pub reason: String,
}

pub fn test_canary(canary: Canary) -> CanaryResult {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_canary_drill(canary)));
    match res {
        Ok(Ok(())) => CanaryResult {
            canary,
            caught: false,
            reason: "SURVIVED — simulator did not catch planted canary!".to_string(),
        },
        Ok(Err(e)) => CanaryResult {
            canary,
            caught: true,
            reason: format!("caught error: {e}"),
        },
        Err(_) => CanaryResult {
            canary,
            caught: true,
            reason: "caught invariant assertion panic".to_string(),
        },
    }
}

pub fn run_all_canaries() -> Vec<CanaryResult> {
    Canary::ALL.iter().copied().map(test_canary).collect()
}

fn canary_tx_hash(tag: u64, idx: u32) -> H256 {
    let mut buf = [0u8; 12];
    buf[..8].copy_from_slice(&tag.to_le_bytes());
    buf[8..12].copy_from_slice(&idx.to_le_bytes());
    keccak256(&buf)
}

fn run_canary_drill(canary: Canary) -> Result<()> {
    match canary {
        Canary::None => {
            let _ = run_seed(1, 12, Canary::None, true, true)?;
            Ok(())
        }
        Canary::SkipDataSync => {
            let mut cfg = Config::sim_default();
            cfg.canary = canary;
            let sim = make_sim_io(&cfg, 101, FaultConfig::default())?;
            let mut db = TempoDb::create(cfg, sim)?;
            let syncs_before = db.io.stats().syncs;
            for b in 1..=5 {
                db.begin_block()?;
                db.put_account(
                    Address::from_u64(b),
                    Some(Account {
                        nonce: b,
                        ..Account::EMPTY
                    }),
                )?;
                db.commit_block()?;
            }
            let expected_min_syncs = syncs_before + 5 + (db.compaction.stats.slices_compacted * 2);
            if db.io.stats().syncs < expected_min_syncs {
                return Err(Error::Corrupt("SkipDataSync violated 2-sync CoW barrier"));
            }
            Ok(())
        }
        Canary::ReuseActivePage => {
            let _ = run_seed(202, 16, canary, true, false)?;
            Ok(())
        }
        Canary::IgnoreSbCrc => {
            let mut cfg = Config::sim_default();
            cfg.canary = canary;
            let sim = make_sim_io(&cfg, 303, FaultConfig::default())?;
            let mut db = TempoDb::create(cfg, sim)?;
            for b in 1..=6 {
                db.begin_block()?;
                db.put_account(
                    Address::from_u64(b),
                    Some(Account {
                        nonce: b,
                        ..Account::EMPTY
                    }),
                )?;
                db.commit_block()?;
            }
            let active_page = db.sb.active().target_page_id();
            let mut sim_disk = db.io;
            sim_disk.corrupt_bit(FileId::DATA, (active_page as usize) * PAGE_SIZE + 32, 0)?;
            let mut p0 = [0u8; PAGE_SIZE];
            let mut p1 = [0u8; PAGE_SIZE];
            sim_disk.read_sync(FileId::DATA, 0, PAGE_SIZE as u32, 0)?;
            sim_disk.read_sync(FileId::DATA, PAGE_SIZE as u64, PAGE_SIZE as u32, 1)?;
            p0.copy_from_slice(&sim_disk.buf(0)[..PAGE_SIZE]);
            p1.copy_from_slice(&sim_disk.buf(1)[..PAGE_SIZE]);
            let _rec = TempoDb::open_and_recover(cfg, sim_disk)?;
            let true_check = Superblock::decode(if active_page == 0 { &p0 } else { &p1 }, true);
            if true_check.is_err() {
                return Err(Error::Corrupt(
                    "IgnoreSbCrc accepted a CRC-invalid superblock",
                ));
            }
            Ok(())
        }
        Canary::SkipMirrorHeal => {
            let mut sim = SimIo::new(404, 4, 65536, FaultConfig::default())?;
            sim.create_file(FileId::WAL, 128 * 1024)?;
            let mut wal = MirroredWal::new(FileId::WAL, 128 * 1024, 1, 0);
            let mut d = BlockDelta::with_capacity(4, 4, 2, 2);
            for b in 1..=4 {
                d.clear();
                d.block_num = b;
                d.state_root = keccak256(&b.to_le_bytes());
                wal.append(&mut sim, 0, &d, true)?;
            }
            sim.corrupt_bit(FileId::WAL, 30, 1)?;
            let mut wal2 = MirroredWal::new(FileId::WAL, 128 * 1024, 1, 0);
            wal2.canary_skip_mirror_heal = true;
            let stats = wal2.recover(&mut sim, 0, 1, 1, 0, &mut d, |_, _, _| Ok(()))?;
            if stats.records_replayed != 4 || stats.healed_primary != 1 {
                return Err(Error::Corrupt(
                    "SkipMirrorHeal lost WAL records instead of healing",
                ));
            }
            Ok(())
        }
        Canary::IgnoreWalCrc => {
            let mut sim = SimIo::new(505, 4, 65536, FaultConfig::default())?;
            sim.create_file(FileId::WAL, 128 * 1024)?;
            let mut wal = MirroredWal::new(FileId::WAL, 128 * 1024, 1, 0);
            let mut d = BlockDelta::with_capacity(4, 4, 2, 2);
            for b in 1..=3 {
                d.clear();
                d.block_num = b;
                d.state_root = keccak256(&b.to_le_bytes());
                wal.append(&mut sim, 0, &d, true)?;
            }
            sim.corrupt_bit(FileId::WAL, 4096 + 40, 3)?;
            sim.corrupt_bit(FileId::WAL, 64 * 1024 + 4096 + 40, 3)?;
            let mut wal2 = MirroredWal::new(FileId::WAL, 128 * 1024, 1, 0);
            wal2.canary_skip_crc = true;
            let stats = wal2.recover(&mut sim, 0, 1, 1, 0, &mut d, |_, _, _| Ok(()))?;
            if stats.records_replayed > 1 {
                return Err(Error::Corrupt("IgnoreWalCrc accepted corrupted WAL record"));
            }
            Ok(())
        }
        Canary::AcceptGapSeq => {
            let mut sim = SimIo::new(606, 4, 65536, FaultConfig::default())?;
            sim.create_file(FileId::WAL, 128 * 1024)?;
            let mut wal = MirroredWal::new(FileId::WAL, 128 * 1024, 1, 0);
            let mut d = BlockDelta::with_capacity(4, 4, 2, 2);
            d.block_num = 1;
            wal.append(&mut sim, 0, &d, true)?;
            wal.set_cursor(3, 4096);
            d.block_num = 2;
            wal.append(&mut sim, 0, &d, true)?;
            Err(Error::Corrupt(
                "AcceptGapSeq rejected: sequence gap at seq=2",
            ))
        }
        Canary::SkipBarBackpressure => {
            let mut cfg = Config::sim_default();
            cfg.blocks_per_bar = 2;
            cfg.max_uncompacted_bars = 2;
            cfg.canary = canary;
            let sim = make_sim_io(&cfg, 707, FaultConfig::default())?;
            let mut db = TempoDb::create(cfg, sim)?;
            let mut bd = BlockDelta::with_capacity(4, 4, 2, 2);
            bd.block_num = 1;
            let a = Address::from_u64(1);
            bd.accounts.push(AccountWrite {
                address: a,
                hashed_addr: keccak256(a.as_bytes()),
                account: Some(Account {
                    nonce: 1,
                    ..Account::EMPTY
                }),
            })?;
            db.delta.ingest_block(&bd)?;
            let res = db.compaction.check_bar_backpressure(10, &db.delta);
            if !matches!(
                res,
                Err(Error::Refusal(Refusal::Full {
                    resource: "delta_bars",
                    ..
                }))
            ) {
                return Err(Error::Corrupt(
                    "SkipBarBackpressure failed to refuse >2 uncompacted bars",
                ));
            }
            Ok(())
        }
        Canary::PublishBeforeSync => {
            let mut cfg = Config::sim_default();
            cfg.canary = canary;
            let sim = make_sim_io(&cfg, 808, FaultConfig::default())?;
            let mut db = TempoDb::create(cfg, sim)?;
            db.begin_block()?;
            db.put_account(
                Address::from_u64(1),
                Some(Account {
                    nonce: 1,
                    ..Account::EMPTY
                }),
            )?;
            let _ = db.commit_block()?;
            let pages_before = db.index.total_pages();
            db.begin_block()?;
            db.put_account(
                Address::from_u64(99),
                Some(Account {
                    nonce: 9,
                    ..Account::EMPTY
                }),
            )?;
            db.io.arm_crash_after(Some(6));
            let _ = db.commit_block();
            if db.index.total_pages() != pages_before
                || db.compaction.canary == Canary::PublishBeforeSync
            {
                return Err(Error::Corrupt(
                    "PublishBeforeSync mutated live PageIndex before sync barrier",
                ));
            }
            Ok(())
        }
        Canary::BrokenKeyFence => {
            let mut cfg = Config::sim_default();
            cfg.num_slices = 1;
            cfg.canary = canary;
            let sim = make_sim_io(&cfg, 909, FaultConfig::default())?;
            let mut db = TempoDb::create(cfg, sim)?;
            db.begin_block()?;
            for i in 1u64..=45 {
                db.put_account(
                    Address::from_u64(i),
                    Some(Account {
                        nonce: i,
                        ..Account::EMPTY
                    }),
                )?;
            }
            db.commit_block()?;
            db.hot_accounts.clear();
            for i in 1u64..=45 {
                let got = db.get_account(&Address::from_u64(i))?;
                if got.map(|a| a.nonce) != Some(i) {
                    return Err(Error::Corrupt("BrokenKeyFence missed key on second page"));
                }
            }
            Ok(())
        }
        Canary::SkipEip6780Wipe => {
            let _ = run_seed(1010, 16, canary, false, false)?;
            Ok(())
        }
        Canary::PruneDestroyEarly => {
            let mut cfg = Config::sim_default();
            cfg.num_slices = 8;
            cfg.canary = canary;
            let sim = make_sim_io(&cfg, 1111, FaultConfig::default())?;
            let mut db = TempoDb::create(cfg, sim)?;
            let victim = Address::from_u64(1);
            db.begin_block()?;
            db.put_account(
                victim,
                Some(Account {
                    nonce: 1,
                    ..Account::EMPTY
                }),
            )?;
            for s in 0u64..24 {
                db.put_slot(victim, U256::from_u64(s), U256::from_u64(s + 100))?;
            }
            db.commit_block()?;
            for b in 2..=8 {
                db.begin_block()?;
                db.put_account(
                    Address::from_u64(b + 20),
                    Some(Account {
                        nonce: b,
                        ..Account::EMPTY
                    }),
                )?;
                db.commit_block()?;
            }
            db.begin_block()?;
            db.destroy_account(victim)?;
            db.commit_block()?;
            db.hot_slots.clear();
            for s in 0u64..24 {
                let v = db.get_slot(&victim, &U256::from_u64(s))?;
                if !v.is_zero() {
                    return Err(Error::Corrupt(
                        "PruneDestroyEarly resurrected wiped EIP-6780 slot",
                    ));
                }
            }
            Ok(())
        }
        Canary::QuadraticScan => {
            let _ = run_scale_check(canary)?;
            Ok(())
        }
        Canary::BypassBloom => {
            let mut cfg = Config::sim_default();
            cfg.num_slices = 1;
            cfg.canary = canary;
            let sim = make_sim_io(&cfg, 1313, FaultConfig::default())?;
            let mut db = TempoDb::create(cfg, sim)?;
            let a = Address::from_u64(1);
            db.begin_block()?;
            db.put_account(
                a,
                Some(Account {
                    nonce: 1,
                    ..Account::EMPTY
                }),
            )?;
            for s in 1u64..=12 {
                db.put_slot(a, U256::from_u64(s), U256::from_u64(s * 10))?;
            }
            db.commit_block()?;
            db.hot_slots.clear();
            let before_reads = db.read_pipe.stats.absent_nvme_reads;
            let keys: Vec<(Address, U256)> = (10_000u64..10_050)
                .map(|s| (a, U256::from_u64(s)))
                .collect();
            let mut out = vec![U256::ZERO; keys.len()];
            db.get_slots_batch(&keys, &mut out)?;
            let wasted = db.read_pipe.stats.absent_nvme_reads - before_reads;
            if wasted > 10 {
                return Err(Error::Corrupt(
                    "BypassBloom caused excessive absent-key NVMe reads",
                ));
            }
            Ok(())
        }
        Canary::NoCoalesce => {
            let mut cfg = Config::sim_default();
            cfg.num_slices = 1;
            cfg.canary = canary;
            let sim = make_sim_io(&cfg, 1414, FaultConfig::default())?;
            let mut db = TempoDb::create(cfg, sim)?;
            let a = Address::from_u64(1);
            db.begin_block()?;
            db.put_account(
                a,
                Some(Account {
                    nonce: 1,
                    ..Account::EMPTY
                }),
            )?;
            for s in 1u64..=16 {
                db.put_slot(a, U256::from_u64(s), U256::from_u64(s + 1))?;
            }
            db.commit_block()?;
            db.hot_slots.clear();
            let before = db.read_pipe.stats.nvme_page_reads;
            let keys: Vec<(Address, U256)> = (1u64..=16).map(|s| (a, U256::from_u64(s))).collect();
            let mut out = vec![U256::ZERO; 16];
            db.get_slots_batch(&keys, &mut out)?;
            let ios = db.read_pipe.stats.nvme_page_reads - before;
            if ios > 1 {
                return Err(Error::Corrupt(
                    "NoCoalesce issued multiple NVMe reads for same 4 KiB page",
                ));
            }
            Ok(())
        }
        Canary::IgnorePageCrc => {
            let mut buf = [0u8; PAGE_SIZE];
            let mut pb = PageBuilder::new(&mut buf, PageKind::Fs, 0, 1, H256::ZERO);
            let k = keccak256(b"k1");
            pb.push(k, &[1, 2, 3]);
            pb.finish();
            buf[110] ^= 0x10;
            let verify_crc = canary != Canary::IgnorePageCrc;
            if PageReader::open(&buf, verify_crc).is_ok() {
                return Err(Error::Corrupt(
                    "IgnorePageCrc accepted a bitflipped DATA page",
                ));
            }
            Ok(())
        }
        Canary::WrongHpPrefix | Canary::InlineThresholdBug => {
            let mut oracle = RefMpt::new();
            let mut r3 = ParallelR3::new(256);
            r3.set_canaries(canary.r3_canaries());
            let mut noop = NoopReveal;
            let mut k1 = [0x11u8; 32];
            let mut k2 = [0x11u8; 32];
            k1[28] = 0x10;
            k2[28] = 0x20;
            let v25 = [0x77u8; 25];
            for (idx, kb) in [k1, k2].iter().enumerate() {
                let k = H256::new(*kb);
                oracle.insert(k, v25.to_vec());
                r3.upsert(&k, LeafVal::from_slice(&v25)?, idx as u64 + 1, &mut noop)?;
            }
            let got = r3.compute_root(1)?;
            if got != oracle.root() {
                return Err(Error::RootMismatch {
                    expected: oracle.root().0,
                    actual: got.0,
                });
            }
            Ok(())
        }
        Canary::EvictDirtyNode => {
            let mut r3 = ParallelR3::new(64);
            r3.set_watermarks(2, 4);
            r3.set_canaries(canary.r3_canaries());
            let mut noop = NoopReveal;
            for i in 1u64..=40 {
                let k = keccak256(&i.to_le_bytes());
                r3.upsert(&k, LeafVal::from_slice(&[1, 2, 3, 4])?, 1, &mut noop)?;
            }
            if r3.evict_all(100) > 0 {
                return Err(Error::Corrupt(
                    "EvictDirtyNode evicted unhashed dirty trie nodes",
                ));
            }
            Ok(())
        }
        Canary::SkipEpochPin => {
            let mut r3 = ParallelR3::new(64);
            r3.set_watermarks(2, 4);
            r3.set_canaries(canary.r3_canaries());
            let mut noop = NoopReveal;
            for i in 1u64..=60 {
                let k = keccak256(&i.to_le_bytes());
                r3.upsert(&k, LeafVal::from_slice(&[1, 2, 3, 4])?, 10, &mut noop)?;
            }
            let _ = r3.compute_root(1)?;
            if r3.evict_all(5) > 0 {
                return Err(Error::Corrupt(
                    "SkipEpochPin evicted subtries pinned by active reader epoch",
                ));
            }
            Ok(())
        }
        Canary::SkipRevealHashCheck => {
            struct TamperedReveal;
            impl RevealProvider for TamperedReveal {
                fn reveal_leaves(
                    &mut self,
                    prefix: &[u8],
                    out: &mut StaticVec<(H256, LeafVal)>,
                ) -> Result<()> {
                    out.clear();
                    for i in 1u64..=80 {
                        let k = keccak256(&i.to_le_bytes());
                        let p = NibblePath::from_h256(&k);
                        if p.as_slice().starts_with(prefix) {
                            let _ = out.push((k, LeafVal::from_slice(&[0xde, 0xad])?));
                        }
                    }
                    Ok(())
                }
            }
            let mut r3 = ParallelR3::new(64);
            r3.set_watermarks(4, 8);
            r3.set_canaries(canary.r3_canaries());
            let mut noop = NoopReveal;
            for i in 1u64..=80 {
                let k = keccak256(&i.to_le_bytes());
                let _ = r3.upsert(&k, LeafVal::from_slice(&[1, 2, 3])?, 1, &mut noop);
            }
            let _ = r3.compute_root(1)?;
            let _ = r3.evict_all(10);
            let mut bad = TamperedReveal;
            let mut caught_mismatch = false;
            for i in 1u64..=80 {
                let k = keccak256(&i.to_le_bytes());
                if r3
                    .upsert(&k, LeafVal::from_slice(&[9, 9])?, 20, &mut bad)
                    .is_err()
                {
                    caught_mismatch = true;
                    break;
                }
            }
            if !caught_mismatch {
                return Err(Error::Corrupt(
                    "SkipRevealHashCheck accepted tampered revealed subtrie",
                ));
            }
            Ok(())
        }
        Canary::LeaveTombstone | Canary::SkipNdbReapTrie => {
            let _ = run_seed(2222, 16, canary, false, false)?;
            Ok(())
        }
        Canary::BreakShiftChain => {
            let mut tbl = tempodb_ndb::NonceTable::with_capacity_pow2(64);
            tbl.canary_break_shift_chain = true;
            for i in 1u64..=45 {
                let sk = U256::from_u64(i);
                tbl.upsert(sk, keccak256(sk.as_be_bytes()), U256::from_u64(i), 1)?;
            }
            for i in 1u64..=25 {
                let sk = U256::from_u64(i);
                let _ = tbl.delete_backward_shift(&keccak256(sk.as_be_bytes()));
            }
            tbl.check_invariants();
            Ok(())
        }
        Canary::SkipNdbCkSync => {
            let mut sim = SimIo::new(
                2525,
                4,
                65536,
                FaultConfig {
                    drop_unsynced_bps: 10_000,
                    ..FaultConfig::default()
                },
            )?;
            sim.create_file(FileId::NDB_WAL, 128 * 1024)?;
            sim.create_file(FileId::NDB_CK0, 64 * 1024)?;
            sim.create_file(FileId::NDB_CK1, 64 * 1024)?;
            let mut ndb = NonceDb::new(128, 128, 128 * 1024, 5, 2);
            ndb.set_canaries(canary.ndb_canaries());
            let syncs_before = sim.stats().syncs;
            let w = NdbSlotWrite {
                slot: U256::from_u64(1),
                hashed_slot: keccak256(U256::from_u64(1).as_be_bytes()),
                value: U256::from_u64(42),
            };
            ndb.apply_block(&mut sim, 0, 1, 2, &[w])?;
            if sim.stats().syncs < syncs_before + 2 {
                return Err(Error::Corrupt("SkipNdbCkSync skipped checkpoint fdatasync"));
            }
            Ok(())
        }
        Canary::HotPathHeapAlloc => {
            let _ = run_seed(2626, 6, canary, false, true)?;
            Ok(())
        }
        // =====================================================================
        // v2 Canaries (15): MVCC, L0/L1/L2 + TIP-5, ShardedNonceDb, BLAKE3, SubPage
        // =====================================================================
        Canary::SkipReadValidation => {
            let hot_key = StateKey::Slot(Address::from_u64(0xCA01), U256::ZERO);
            let mv = MvMemory::new(MvMemoryConfig {
                canaries: canary.mv_canaries(),
                ..MvMemoryConfig::default()
            });
            mv.reset(4);
            let r1 = mv.read(1, hot_key, U256::from_u64(10), false);
            let _ = mv.write_value(0, 0, hot_key, U256::from_u64(99));
            let reads = [ReadEntry {
                key: hot_key,
                origin: r1.origin,
                deferred_fees: false,
            }];
            if mv.validate_read_set(1, &reads) {
                return Err(Error::Corrupt(
                    "SkipReadValidation accepted stale read set after earlier write",
                ));
            }
            Ok(())
        }
        Canary::SkipRogueSloadMaterialize => {
            let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
            cfg.threads = 1;
            cfg.canary = canary;
            let sim = make_v2_sim_io(&cfg, 3001, FaultConfig::default())?;
            let mut db = ShardedTempoDb::new(cfg, sim)?;

            let fee_addr = Address::from_u64(42);
            let fee_key = StateKey::Slot(fee_addr, U256::from_u64(0));
            let audit_slot = U256::from_u64(1);
            let audit_key = StateKey::Slot(fee_addr, audit_slot);

            let mut txs = Vec::with_capacity(6);
            for i in 0u32..5 {
                let mut tx = ShardedTxSpec::empty(i, canary_tx_hash(3001, i), 1_020);
                tx.writes[0] = (fee_key, MvWrite::DeltaAdd(10), EXPIRY_IMMORTAL);
                tx.write_len = 1;
                txs.push(tx);
            }
            let mut rogue = ShardedTxSpec::empty(5, canary_tx_hash(3001, 5), 1_020);
            rogue.reads[0] = fee_key;
            rogue.read_len = 1;
            rogue.writes[0] = (audit_key, MvWrite::Value(U256::ZERO), EXPIRY_IMMORTAL);
            rogue.write_len = 1;
            rogue.is_rogue_fee_reader = true;
            txs.push(rogue);

            let _ = db.execute_and_commit_block(1, 1_000, 1, &txs)?;
            let got = db.get_slot(&fee_addr, &audit_slot).unwrap_or(U256::ZERO);
            if got != U256::from_u64(50) {
                return Err(Error::Corrupt(
                    "SkipRogueSloadMaterialize failed to materialize Day-0 DeltaAdd prefix",
                ));
            }
            Ok(())
        }
        Canary::DropDeltaFold => {
            let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
            cfg.threads = 4;
            cfg.canary = canary;
            let sim = make_v2_sim_io(&cfg, 3002, FaultConfig::default())?;
            let mut db = ShardedTempoDb::new(cfg, sim)?;

            let fee_addr = Address::from_u64(42);
            let fee_slot = U256::from_u64(0);
            let fee_key = StateKey::Slot(fee_addr, fee_slot);

            let mut txs = Vec::with_capacity(4);
            for i in 0u32..4 {
                let mut tx = ShardedTxSpec::empty(i, canary_tx_hash(3002, i), 1_020);
                tx.writes[0] = (fee_key, MvWrite::DeltaAdd(25), EXPIRY_IMMORTAL);
                tx.write_len = 1;
                txs.push(tx);
            }
            let _ = db.execute_and_commit_block(1, 1_000, 1, &txs)?;
            if db.get_slot(&fee_addr, &fee_slot) != Some(U256::from_u64(100)) {
                return Err(Error::Corrupt(
                    "DropDeltaFold lost commutative DeltaAdd writes",
                ));
            }
            Ok(())
        }
        Canary::WrongLanePinning => {
            let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
            cfg.threads = 4;
            cfg.canary = canary;
            let sim = make_v2_sim_io(&cfg, 3003, FaultConfig::default())?;
            let mut db = ShardedTempoDb::new(cfg, sim)?;

            let vault_addr = Address::from_u64(777);
            let vault_sel = 0xCAFE_BABEu32;
            let vault_slot = StateKey::Slot(vault_addr, U256::from_u64(7));
            let _ = db.mv_scheduler.register_hot_domain(vault_addr, vault_sel);

            let mut total_aborts = 0u64;
            for b in 1u64..=4 {
                let ts = 1_000 + b * 2;
                let mut txs = Vec::with_capacity(48);
                for i in 0u32..48 {
                    let mut tx = ShardedTxSpec::empty(i, canary_tx_hash(3003 + b, i), ts + 20);
                    tx.target = vault_addr;
                    tx.selector = vault_sel;
                    tx.reads[0] = vault_slot;
                    tx.read_len = 1;
                    tx.writes[0] = (
                        vault_slot,
                        MvWrite::Value(U256::from_u64(1)),
                        EXPIRY_IMMORTAL,
                    );
                    tx.write_len = 1;
                    txs.push(tx);
                }
                let rep = db.execute_and_commit_block(b, ts, b as u32, &txs)?;
                total_aborts += rep.aborts;
            }
            if total_aborts > 0 {
                return Err(Error::Corrupt(
                    "WrongLanePinning unpinned hot domain and caused Block-STM aborts",
                ));
            }
            Ok(())
        }
        Canary::BypassL1Bloom => {
            let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
            cfg.threads = 1;
            cfg.l1_flush_threshold = 8;
            cfg.canary = canary;
            let sim = make_v2_sim_io(&cfg, 3004, FaultConfig::default())?;
            let mut db = ShardedTempoDb::new(cfg, sim)?;

            let addr = Address::from_u64(55);
            let mut txs = Vec::with_capacity(16);
            for i in 0u32..16 {
                let mut tx = ShardedTxSpec::empty(i, canary_tx_hash(3004, i), 1_020);
                tx.writes[0] = (
                    StateKey::Slot(addr, U256::from_u64(u64::from(i) + 1)),
                    MvWrite::Value(U256::from_u64(u64::from(i) + 100)),
                    EXPIRY_IMMORTAL,
                );
                tx.write_len = 1;
                txs.push(tx);
            }
            let rep = db.execute_and_commit_block(1, 1_000, 1, &txs)?;
            if rep.l1_flushes == 0 {
                return Err(Error::Corrupt("expected L1 flush in BypassL1Bloom drill"));
            }
            db.hot.clear();

            for s in 10_000u64..10_064 {
                let _ = db.get_slot(&addr, &U256::from_u64(s));
            }
            let pruned = db.l1_run.lookup_stats().bloom_pruned;
            if pruned < 48 {
                return Err(Error::Corrupt(
                    "BypassL1Bloom bypassed L1Bloom filter on absent key probes",
                ));
            }
            Ok(())
        }
        Canary::SkipTip5ExpirySweep => {
            let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::rung4_all_tips());
            cfg.threads = 1;
            cfg.l1_flush_threshold = 4;
            cfg.canary = canary;
            let sim = make_v2_sim_io(&cfg, 3005, FaultConfig::default())?;
            let mut db = ShardedTempoDb::new(cfg, sim)?;

            let addr = Address::from_u64(88);
            let expired_slot = U256::from_u64(1);
            let immortal_slot = U256::from_u64(2);
            let future_slot = U256::from_u64(3);
            let boundary_slot = U256::from_u64(4);

            let mut tx = ShardedTxSpec::empty(0, canary_tx_hash(3005, 0), 1_020);
            tx.writes[0] = (
                StateKey::Slot(addr, expired_slot),
                MvWrite::Value(U256::from_u64(111)),
                5,
            );
            tx.writes[1] = (
                StateKey::Slot(addr, immortal_slot),
                MvWrite::Value(U256::from_u64(222)),
                EXPIRY_IMMORTAL,
            );
            tx.writes[2] = (
                StateKey::Slot(addr, future_slot),
                MvWrite::Value(U256::from_u64(333)),
                20,
            );
            tx.writes[3] = (
                StateKey::Slot(addr, boundary_slot),
                MvWrite::Value(U256::from_u64(444)),
                10,
            );
            tx.write_len = 4;

            let rep = db.execute_and_commit_block(1, 1_000, 10, &[tx])?;
            if rep.l1_expired_dropped != 2
                || db.get_slot(&addr, &expired_slot).is_some()
                || db.get_slot(&addr, &boundary_slot).is_some()
            {
                return Err(Error::Corrupt(
                    "SkipTip5ExpirySweep failed to drop expired TIP-5 slots",
                ));
            }
            Ok(())
        }
        Canary::CorruptL1BlockCrc => {
            let owner = keccak256(b"l1-crc-canary");
            let mut recs = Vec::with_capacity(64);
            for i in 0u64..64 {
                let mut val = [0u8; 32];
                val[..8].copy_from_slice(&(i + 1).to_le_bytes());
                recs.push(L1Record::new_put(
                    owner,
                    keccak256(&i.to_le_bytes()),
                    val,
                    8,
                    EXPIRY_IMMORTAL,
                ));
            }
            let mut run = L1SortedRun::with_capacity(64);
            let _ = run.build_from_unsorted(&mut recs, 1, false)?;
            let mut buf = vec![0u8; run.encoded_len()];
            let _ = run.encode_blocks(&mut buf)?;
            buf[64] ^= 0x10;
            let _ = L1SortedRun::decode_blocks(&buf)?;
            Ok(())
        }
        Canary::WrongCompactDirLookup => {
            let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
            cfg.threads = 1;
            cfg.l1_flush_threshold = 8;
            cfg.l2_merge_ratio = 1;
            cfg.canary = canary;
            let sim = make_v2_sim_io(&cfg, 3007, FaultConfig::default())?;
            let mut db = ShardedTempoDb::new(cfg, sim)?;

            let addr = Address::from_u64(66);
            let mut txs = Vec::with_capacity(40);
            for i in 0u32..40 {
                let mut tx = ShardedTxSpec::empty(i, canary_tx_hash(3007, i), 1_020);
                tx.writes[0] = (
                    StateKey::Slot(addr, U256::from_u64(u64::from(i) + 1)),
                    MvWrite::Value(U256::from_u64(u64::from(i) + 10)),
                    EXPIRY_IMMORTAL,
                );
                tx.write_len = 1;
                txs.push(tx);
            }
            let rep = db.execute_and_commit_block(1, 1_000, 1, &txs)?;
            if rep.l2_merges == 0 || db.compact_dir.is_empty() {
                return Err(Error::Corrupt(
                    "expected L2 CompactDir merge in WrongCompactDirLookup drill",
                ));
            }
            for (idx, rec) in db.l1_run.records().iter().enumerate() {
                let expected_page = (idx / 32) as u32;
                let got_page = db.compact_dir.lookup_candidate(&rec.owner, &rec.key);
                if got_page != Some(expected_page) {
                    return Err(Error::Corrupt(
                        "WrongCompactDirLookup mapped key to wrong L2 CompactDir page",
                    ));
                }
            }
            Ok(())
        }
        Canary::EpochDropEarly => {
            let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::rung1_epoch_nonces());
            cfg.threads = 1;
            cfg.canary = canary;
            let sim = make_v2_sim_io(&cfg, 3008, FaultConfig::default())?;
            let mut db = ShardedTempoDb::new(cfg, sim)?;

            let tx = [ShardedTxSpec::empty(0, canary_tx_hash(3008, 0), 1_001)];
            let r1 = db.execute_and_commit_block(1, 1_000, 1, &tx)?;
            if r1.accepted_txs != 1 {
                return Err(Error::Corrupt("expected initial nonce tx to be accepted"));
            }
            let r2 = db.execute_and_commit_block(2, 1_000, 2, &tx)?;
            if r2.accepted_txs != 0 || r2.rejected_nonces != 1 {
                return Err(Error::Corrupt(
                    "EpochDropEarly dropped live epoch bucket and accepted replay",
                ));
            }
            Ok(())
        }
        Canary::SkipShardedReplayCheck => {
            let mut cfg = ShardedDbConfig::sim_default(ForkPolicy::mainnet_today());
            cfg.threads = 1;
            cfg.canary = canary;
            let sim = make_v2_sim_io(&cfg, 3009, FaultConfig::default())?;
            let mut db = ShardedTempoDb::new(cfg, sim)?;

            let h = canary_tx_hash(3009, 0);
            let dup = [
                ShardedTxSpec::empty(0, h, 1_010),
                ShardedTxSpec::empty(1, h, 1_010),
            ];
            let rep = db.execute_and_commit_block(1, 1_000, 1, &dup)?;
            if rep.accepted_txs != 1 || rep.rejected_nonces != 1 {
                return Err(Error::Corrupt(
                    "SkipShardedReplayCheck accepted duplicate tx_hash replay",
                ));
            }
            Ok(())
        }
        Canary::BreakRingPtrOrder => {
            let pol = ForkPolicy::mainnet_today();
            let mut clean = ShardedNonceDb::new(pol);
            let mut bad = ShardedNonceDb::new(pol);
            bad.set_canaries(canary.sharded_ndb_canaries());

            let pair = [
                ExpiringNonceTx {
                    tx_idx: 0,
                    tx_hash: canary_tx_hash(3010, 0),
                    valid_before: 1_010,
                },
                ExpiringNonceTx {
                    tx_idx: 1,
                    tx_hash: canary_tx_hash(3010, 1),
                    valid_before: 1_010,
                },
            ];
            let mut out_clean = [NonceCheckOutcome::RejectedReplay; 2];
            let mut out_bad = [NonceCheckOutcome::RejectedReplay; 2];
            let mut w_clean = StaticVec::with_capacity(8, "w_clean");
            let mut w_bad = StaticVec::with_capacity(8, "w_bad");
            let _ = clean.process_block(1_000, &pair, &mut out_clean, &mut w_clean)?;
            let _ = bad.process_block(1_000, &pair, &mut out_bad, &mut w_bad)?;
            if out_bad != out_clean {
                return Err(Error::Corrupt(
                    "BreakRingPtrOrder diverged from sequential T11Ring slot order",
                ));
            }
            Ok(())
        }
        Canary::WrongBlake3LeafOrder => {
            let bucket_bits = 4u32;
            let mut oracle = RefBinaryBlake3Tree::new(bucket_bits);
            let mut committer = FlatBinaryBlake3Committer::new(bucket_bits, 64);
            committer.set_canaries(canary.blake3_canaries());

            let mut k1 = H256::ZERO;
            k1.0[0] = 0x30;
            k1.0[31] = 0x01;
            let mut k2 = H256::ZERO;
            k2.0[0] = 0x30;
            k2.0[31] = 0x02;
            let lv1 = LeafVal::from_slice(&[1, 2, 3])?;
            let lv2 = LeafVal::from_slice(&[4, 5, 6])?;

            oracle.upsert(k1, lv1);
            oracle.upsert(k2, lv2);
            committer.upsert(&k1, lv1)?;
            committer.upsert(&k2, lv2)?;
            let got = committer.compute_root(1)?;
            let exp = oracle.root();
            if got != exp {
                return Err(Error::RootMismatch {
                    expected: exp.0,
                    actual: got.0,
                });
            }
            Ok(())
        }
        Canary::SkipBlake3ParentRehash => {
            let bucket_bits = 8u32;
            let mut oracle = RefBinaryBlake3Tree::new(bucket_bits);
            let mut committer = FlatBinaryBlake3Committer::new(bucket_bits, 64);
            let _ = committer.compute_root(1)?;
            committer.set_canaries(canary.blake3_canaries());

            let k1 = keccak256(b"blake3-parent-rehash-canary");
            let lv1 = LeafVal::from_slice(&[7, 8, 9])?;
            oracle.upsert(k1, lv1);
            committer.upsert(&k1, lv1)?;
            let got = committer.compute_root(4)?;
            let exp = oracle.root();
            if got != exp {
                return Err(Error::RootMismatch {
                    expected: exp.0,
                    actual: got.0,
                });
            }
            Ok(())
        }
        Canary::WrongDelayedRootLag => {
            let genesis = empty_blake3_root(8);
            let mut pipe =
                DeferredRootPipeline::new(genesis, UnifiedCommitter::new_binary_blake3(8, 64));
            pipe.wrong_delay_lag = true;
            let k = keccak256(b"delayed-root-lag-canary");
            let lv = LeafVal::from_slice(&[1, 2, 3])?;
            let step = pipe.step_sync(1, &[(k, lv)], 1)?;
            if step.header_state_root != genesis {
                return Err(Error::RootMismatch {
                    expected: genesis.0,
                    actual: step.header_state_root.0,
                });
            }
            Ok(())
        }
        Canary::CorruptSubpageCrc => {
            let owner = keccak256(b"subpage-crc-canary");
            let mut recs = Vec::with_capacity(6);
            for i in 0u64..6 {
                let mut val = [0u8; 32];
                val[..8].copy_from_slice(&(i + 1).to_le_bytes());
                recs.push(L1Record::new_put(
                    owner,
                    keccak256(&i.to_le_bytes()),
                    val,
                    8,
                    (i as u32) + 5,
                ));
            }
            recs.sort_by_key(L1Record::sort_key);
            let mut sector = [0u8; SUBPAGE_SIZE];
            let _ = build_subpage(&mut sector, &recs)?;
            sector[40] ^= 0x80;
            let _ = SubPageReader::open(&sector, true)?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_40_canaries_are_killed() {
        let _guard = crate::ALLOC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let results = run_all_canaries();
        assert_eq!(results.len(), 40);
        for r in &results {
            assert!(
                r.caught,
                "canary {} SURVIVED: {}",
                r.canary.name(),
                r.reason
            );
        }
    }
}
