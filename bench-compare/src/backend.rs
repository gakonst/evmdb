use crate::{
    Config, Result,
    nippy::{NippyWriter, RethNippyBaseline},
    rocks::{ACCOUNT, RethRocksBaseline, STORAGE},
    workload::{Address, Block, Hash, Slot},
};
use archive_primitives::{HistoryInfo, SegmentKind::*};
use std::{
    path::Path,
    sync::Barrier,
    thread,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy)]
pub enum Query {
    TxNumber(Hash),
    FullTx(Hash),
    AccountHistory(Address, u64),
    StorageHistory(Slot, u64),
    AccountChange(Address, u64),
    StorageChange(Slot, u64),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    Number(u64),
    Full(Vec<u8>, Vec<u8>),
    History(HistoryInfo),
    Change(Vec<u8>),
}

/// Both arms consume the identical sorted rows, commit boundary, read probes
/// and correctness oracle. The writer is never shared across threads.
pub trait BenchBackend: Sized {
    type Writer;
    const NAME: &'static str;
    fn create(dir: &Path, cfg: &Config) -> Result<Self::Writer>;
    fn commit(writer: &mut Self::Writer, blocks: &[Block]) -> Result<()>;
    /// Recovery validates the durable tip; later opens serve only lookup probes.
    fn open(dir: &Path, cfg: &Config, recover: bool) -> Result<Self>;
    /// Materialize mutable data before cold reads, outside the recovery timer.
    fn checkpoint(&self) -> Result<()>;
    fn lookup(&self, q: Query) -> Result<Answer>;

    // Only the synchronous Reth implementation shares readers across threads.
    // SINGLE_ISSUER rings must remain !Send and !Sync.
    fn prepare_batch(&mut self, _: Query, _: &Config) -> Result<()> {
        Ok(())
    }
    fn batch(&self, queries: &[Query]) -> Result<(Duration, Vec<Answer>)>;
    fn mode(_: &Config) -> serde_json::Value {
        serde_json::json!({"io_uring":false,"o_direct":false})
    }
    fn writer_stats(_: &Self::Writer) -> serde_json::Value {
        serde_json::Value::Null
    }
    fn reader_stats(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
    /// True only when O_DIRECT bypasses page cache and the reader holds no data cache.
    const DIRECT_COLD: bool = false;
    fn read_counts(&self) -> Option<(u64, u64, u64)> {
        None
    }
    fn reset_read_counts(&self) {}
}

pub struct Reth {
    rocks: RethRocksBaseline,
    nippy: RethNippyBaseline,
    tip: u64,
}

impl BenchBackend for Reth {
    type Writer = (RethRocksBaseline, NippyWriter);
    const NAME: &'static str = "RethRocksBaseline + RethNippyBaseline";

    fn create(dir: &Path, _: &Config) -> Result<Self::Writer> {
        Ok((
            RethRocksBaseline::open(dir, true, false)?,
            NippyWriter::create(dir)?,
        ))
    }
    fn commit((rocks, nippy): &mut Self::Writer, blocks: &[Block]) -> Result<()> {
        nippy.commit(blocks)?;
        rocks.commit(blocks)
    }
    fn open(dir: &Path, cfg: &Config, recover: bool) -> Result<Self> {
        let rocks = RethRocksBaseline::open(dir, false, !recover)?;
        let nippy = RethNippyBaseline::open(dir)?;
        if recover {
            nippy.validate(
                cfg.num_blocks as usize,
                cfg.num_blocks as usize * cfg.txs_per_block,
            )?;
        }
        Ok(Self {
            rocks,
            nippy,
            tip: cfg.num_blocks - 1,
        })
    }
    fn checkpoint(&self) -> Result<()> {
        self.rocks.checkpoint()
    }

    fn lookup(&self, q: Query) -> Result<Answer> {
        Ok(match q {
            Query::TxNumber(hash) => Answer::Number(self.rocks.number(&hash)?),
            Query::FullTx(hash) => {
                let i = self.rocks.number(&hash)?;
                Answer::Full(
                    self.nippy.read(Transactions, i)?,
                    self.nippy.read(Receipts, i)?,
                )
            }
            Query::AccountHistory(a, n) => {
                Answer::History(self.rocks.history(ACCOUNT, &a, n, None, self.tip)?)
            }
            Query::StorageHistory(s, n) => {
                Answer::History(self.rocks.history(STORAGE, &s, n, None, self.tip)?)
            }
            Query::AccountChange(a, n) => {
                Answer::Change(self.nippy.change(AccountChangeSets, n, &a)?)
            }
            Query::StorageChange(s, n) => {
                Answer::Change(self.nippy.change(StorageChangeSets, n, &s)?)
            }
        })
    }
    fn batch(&self, queries: &[Query]) -> Result<(Duration, Vec<Answer>)> {
        let ready = Barrier::new(queries.len() + 1);
        let go = Barrier::new(queries.len() + 1);
        thread::scope(|scope| {
            let mut workers = Vec::new();
            for q in queries {
                workers.push(scope.spawn(|| {
                    let query = *q;
                    ready.wait();
                    go.wait();
                    let answer = self.lookup(query);
                    (Instant::now(), answer)
                }));
            }
            ready.wait();
            let start = Instant::now();
            go.wait();
            let mut end = start;
            let mut results = Vec::with_capacity(queries.len());
            for worker in workers {
                let (done, value) = worker.join().map_err(|_| "lookup worker panicked")?;
                end = end.max(done);
                results.push(value?);
            }
            Ok((end - start, results))
        })
    }
}
