//! The engine stays on the coordinator. Only the read pool's workers
//! issue requests on their own independent rings.
use crate::{Answer, BenchBackend, Config, Query, Result, workload::Block};
use archive_bench::{BenchIo, Mode, TxReader, add_reads, probe, sector_pool};
use archive_engine::{
    AccountChangeEntry, Address, B256, BlockData, EngineConfig, HybridArchiveEngine,
    StorageChangeEntry, TxRecord,
};
use archive_io::{IoEngine, IoStats, PreadIo, UringIo};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    path::Path,
    time::{Duration, Instant},
};

pub fn run(cfg: &Config) -> Result<()> {
    let mode = probe(cfg.dir.parent().ok_or("need a fresh data path")?)?;
    if cfg.rings > 1 && !(mode.uring && mode.direct) {
        return Err("--rings > 1 requires io_uring and O_DIRECT".into());
    }
    match mode {
        Mode {
            uring: true,
            direct: true,
        } => crate::run::<Archive<UringIo, true>>(cfg),
        Mode {
            uring: false,
            direct: true,
        } => crate::run::<Archive<PreadIo, true>>(cfg),
        Mode {
            uring: true,
            direct: false,
        } => crate::run::<Archive<UringIo, false>>(cfg),
        Mode {
            uring: false,
            direct: false,
        } => crate::run::<Archive<PreadIo, false>>(cfg),
    }
}

fn config(cfg: &Config) -> EngineConfig {
    let mut c = EngineConfig {
        tx_epoch_capacity: cfg.tx_epoch_cap,
        ..Default::default()
    };
    c.static_cfg.blocks_per_epoch = cfg.blocks_per_epoch;
    c
}

fn block(b: &Block) -> Result<BlockData> {
    Ok(BlockData {
        block_number: b.number,
        header_bytes: b.header.clone(),
        // The generator does not supply a separate header hash. Use its
        // deterministic random header prefix for the engine's opaque tag.
        header_hash: B256(b.header[..32].try_into()?),
        txs: b
            .txs
            .iter()
            .map(|t| TxRecord {
                hash: B256(t.hash),
                sender: Address(t.sender),
                tx_bytes: t.body.clone(),
                receipt_bytes: t.receipt.clone(),
            })
            .collect(),
        account_changes: b
            .accounts
            .iter()
            .map(|r| {
                Ok(AccountChangeEntry {
                    address: Address(r[..20].try_into()?),
                    value: r[20..].to_vec(),
                })
            })
            .collect::<Result<_>>()?,
        storage_changes: b
            .storage
            .iter()
            .map(|r| {
                Ok(StorageChangeEntry {
                    address: Address(r[..20].try_into()?),
                    slot: B256(r[20..52].try_into()?),
                    value: r[52..].to_vec(),
                })
            })
            .collect::<Result<_>>()?,
        ..Default::default()
    })
}

struct Archive<I: IoEngine, const DIRECT: bool> {
    engine: RefCell<HybridArchiveEngine<I>>,
    pool: Option<RefCell<TxReader>>,
}

fn change_answer(q: Query, value: Option<Vec<u8>>) -> Result<Answer> {
    let mut row = match q {
        Query::AccountChange(a, _) => a.to_vec(),
        Query::StorageChange(s, _) => s.to_vec(),
        _ => return Err("expected a changeset query".into()),
    };
    row.extend(value.ok_or("changeset not found")?);
    Ok(Answer::Change(row))
}

impl<I: IoEngine, const DIRECT: bool> Archive<I, DIRECT> {
    fn io_stats(&self) -> IoStats {
        let mut s = self.engine.borrow().io().stats();
        if let Some(reader) = &self.pool {
            add_reads(&mut s, reader.borrow().stats());
        }
        s
    }
}

fn stats<I: IoEngine>(db: &HybridArchiveEngine<I>, s: IoStats) -> Value {
    let summary = db.stats_summary();
    json!({"reads":s.reads,"read_bytes":s.read_bytes,"writes":s.writes,"write_bytes":s.write_bytes,
           "syncs":s.syncs,"batches":s.batches,"l0_entries":summary.l0_entries,
           "locator_ram_bytes":summary.locator_ram_bytes})
}

impl<I: BenchIo, const DIRECT: bool> BenchBackend for Archive<I, DIRECT> {
    type Writer = HybridArchiveEngine<I>;
    const NAME: &'static str = "evmdb-archive";
    fn mode(cfg: &Config) -> Value {
        json!({"io_uring": I::URING, "o_direct":DIRECT, "rings": if I::URING { cfg.rings } else { 0 },
               "batch":"native index/full-tx and 4 KiB changeset sub-blocks",
               "history_epoch_capacity": config(cfg).acct_history_cfg.epoch_capacity})
    }
    fn writer_stats(db: &Self::Writer) -> Value {
        stats(db, db.io().stats())
    }
    fn reader_stats(&self) -> Value {
        stats(&self.engine.borrow(), self.io_stats())
    }
    const DIRECT_COLD: bool = DIRECT;
    fn read_counts(&self) -> Option<(u64, u64, u64)> {
        let s = self.io_stats();
        Some((s.reads, s.read_bytes, s.batches))
    }
    fn reset_read_counts(&self) {
        self.engine.borrow_mut().io_mut().reset_stats();
        if let Some(reader) = &self.pool {
            reader.borrow_mut().reset_stats();
        }
    }
    fn create(dir: &Path, cfg: &Config) -> Result<Self::Writer> {
        Ok(HybridArchiveEngine::open(I::at(dir, DIRECT)?, config(cfg))?)
    }
    fn commit(db: &mut Self::Writer, blocks: &[Block]) -> Result<()> {
        db.commit_blocks(&blocks.iter().map(block).collect::<Result<Vec<_>>>()?)?;
        Ok(())
    }
    fn open(dir: &Path, cfg: &Config, recover: bool) -> Result<Self> {
        let mut engine = Self::create(dir, cfg)?;
        if !engine.manifest().has_blocks || engine.manifest().static_tip_block != cfg.num_blocks - 1
        {
            return Err("archive tip mismatch".into());
        }
        if !recover {
            if engine.stats_summary().l0_entries != 0 {
                return Err("cold reader recovered an unsealed index".into());
            }
            engine.io_mut().reset_stats();
        }
        Ok(Self {
            engine: RefCell::new(engine),
            pool: None,
        })
    }
    fn prepare_batch(&mut self, q: Query, cfg: &Config) -> Result<()> {
        // Part of cold open, before the second eviction and outside timers.
        // Only hash batches need workers; keep the same pool for every wave.
        if cfg.rings > 1 && matches!(q, Query::TxNumber(_) | Query::FullTx(_)) {
            let pool = sector_pool(&cfg.dir, cfg.rings)?;
            self.pool = Some(RefCell::new(TxReader::new(
                pool,
                self.engine.get_mut().tx_index(),
            )?));
        }
        Ok(())
    }
    fn checkpoint(&self) -> Result<()> {
        let mut engine = self.engine.borrow_mut();
        engine.flush_all_indices()?;
        if engine.stats_summary().l0_entries != 0 {
            return Err("unsealed checkpoint".into());
        }
        Ok(())
    }
    fn lookup(&self, q: Query) -> Result<Answer> {
        // A one-element gather uses the same index and full-tx path at QD1.
        let mut db = self.engine.borrow_mut();
        let tip = db.manifest().static_tip_block;
        Ok(match q {
            Query::TxNumber(h) => {
                Answer::Number(db.get_tx_number_by_hash(B256(h))?.ok_or("missing tx")?)
            }
            Query::FullTx(h) => {
                let (_, tx, receipt) = db
                    .get_full_tx_by_hash_batch(&[B256(h)])?
                    .pop()
                    .flatten()
                    .ok_or("missing full tx")?;
                Answer::Full(tx, receipt)
            }
            Query::AccountHistory(a, n) => {
                Answer::History(db.lookup_account_history(Address(a), n, None, tip)?)
            }
            Query::StorageHistory(s, n) => Answer::History(db.lookup_storage_history(
                Address(s[..20].try_into()?),
                B256(s[20..].try_into()?),
                n,
                None,
                tip,
            )?),
            Query::AccountChange(a, n) => {
                change_answer(q, db.get_account_changeset(n, Address(a))?)?
            }
            Query::StorageChange(s, n) => change_answer(
                q,
                db.get_storage_changeset(
                    n,
                    Address(s[..20].try_into()?),
                    B256(s[20..].try_into()?),
                )?,
            )?,
        })
    }
    fn batch(&self, queries: &[Query]) -> Result<(Duration, Vec<Answer>)> {
        let mut db = self.engine.borrow_mut();
        let start = Instant::now();
        let first = queries.first().ok_or("empty batch")?;
        if queries
            .iter()
            .any(|q| std::mem::discriminant(q) != std::mem::discriminant(first))
        {
            return Err("expected homogeneous batch".into());
        }
        let tip = db.manifest().static_tip_block;
        let answers = match first {
            Query::TxNumber(_) | Query::FullTx(_) => {
                let keys: Vec<_> = queries
                    .iter()
                    .filter_map(|q| match *q {
                        Query::TxNumber(h) | Query::FullTx(h) => Some(B256(h)),
                        _ => None,
                    })
                    .collect();
                if matches!(first, Query::TxNumber(_)) {
                    let numbers = match &self.pool {
                        Some(reader) => reader.borrow_mut().lookup(db.tx_index(), &keys)?,
                        None => db.get_tx_numbers_by_hash_batch(&keys)?,
                    };
                    numbers
                        .into_iter()
                        .map(|v| Ok(Answer::Number(v.ok_or("missing tx")?)))
                        .collect::<Result<_>>()?
                } else if let Some(reader) = &self.pool {
                    let ids = reader
                        .borrow_mut()
                        .lookup(db.tx_index(), &keys)?
                        .into_iter()
                        .collect::<Option<Vec<_>>>()
                        .ok_or("missing tx")?;
                    let txs = db.get_transactions_batch(&ids)?;
                    let receipts = db.get_receipts_batch(&ids)?;
                    txs.into_iter()
                        .zip(receipts)
                        .map(|(tx, receipt)| {
                            Ok(Answer::Full(
                                tx.ok_or("missing tx")?,
                                receipt.ok_or("missing receipt")?,
                            ))
                        })
                        .collect::<Result<_>>()?
                } else {
                    db.get_full_tx_by_hash_batch(&keys)?
                        .into_iter()
                        .map(|v| {
                            let (_, tx, receipt) = v.ok_or("missing full tx")?;
                            Ok(Answer::Full(tx, receipt))
                        })
                        .collect::<Result<_>>()?
                }
            }
            Query::AccountHistory(..) => {
                let keys: Vec<_> = queries
                    .iter()
                    .filter_map(|q| match *q {
                        Query::AccountHistory(a, n) => Some((a, n, None, tip)),
                        _ => None,
                    })
                    .collect();
                db.lookup_account_history_batch(&keys)?
                    .into_iter()
                    .map(Answer::History)
                    .collect()
            }
            Query::StorageHistory(..) => {
                let keys: Vec<_> = queries
                    .iter()
                    .filter_map(|q| match *q {
                        Query::StorageHistory(s, n) => Some((s, n, None, tip)),
                        _ => None,
                    })
                    .collect();
                db.lookup_storage_history_batch(&keys)?
                    .into_iter()
                    .map(Answer::History)
                    .collect()
            }
            Query::AccountChange(..) | Query::StorageChange(..) => {
                let values = if matches!(first, Query::AccountChange(..)) {
                    let keys: Vec<_> = queries
                        .iter()
                        .filter_map(|q| match *q {
                            Query::AccountChange(a, n) => Some((n, Address(a))),
                            _ => None,
                        })
                        .collect();
                    db.get_account_changesets_batch(&keys)?
                } else {
                    let keys = queries
                        .iter()
                        .map(|q| {
                            let Query::StorageChange(s, n) = *q else {
                                return Err("expected storage change".into());
                            };
                            Ok((n, Address(s[..20].try_into()?), B256(s[20..].try_into()?)))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    db.get_storage_changesets_batch(&keys)?
                };
                queries
                    .iter()
                    .copied()
                    .zip(values)
                    .map(|(q, value)| change_answer(q, value))
                    .collect::<Result<_>>()?
            }
        };
        Ok((start.elapsed(), answers))
    }
}
