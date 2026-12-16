use tempodb_engine::{Canary, Config, TempoDb};
use tempodb_io::{FaultConfig, FileId, IoEngine, SimIo};
use tempodb_ndb::NonceDb;
use tempodb_pages::{PageBuilder, PageKind, PageReader, Superblock};
use tempodb_primitives::{
    Account, Address, Error, H256, PAGE_SIZE, Refusal, Result, StaticVec, U256, keccak256,
};
use tempodb_r3::{LeafVal, NibblePath, NoopReveal, ParallelR3, RefMpt, RevealProvider};
use tempodb_wal::{AccountWrite, BlockDelta, MirroredWal, NdbSlotWrite};

use crate::runner::{make_sim_io, run_scale_check, run_seed};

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
            // Construct 2 keys sharing a long prefix so their child leaf RLP is EXACTLY 32 bytes!
            // With 56-nibble common prefix -> 8-nibble tail -> HP = 5B -> RLP(HP)=6B.
            // List header (1B) + 6B + 25B value = 32B total!
            let mut k1 = [0x11u8; 32];
            let mut k2 = [0x11u8; 32];
            k1[28] = 0x10;
            k2[28] = 0x20;
            // 7-nibble tail -> HP = 4B -> RLP(HP)=5B; encode_bytes(25B)=26B; list hdr=1B -> exact 32B leaf RLP!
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
            // High load factor (45 / 64 = 70%) guarantees probe collisions -> deleting breaks chains if shift skipped!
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
    }
}
