//! Reth storage.v2 RocksDB subset. See README for the pinned source revision.
use archive_primitives::HistoryInfo;
use roaring::RoaringTreemap;
use rocksdb::{
    BlockBasedOptions, Cache, ColumnFamily, ColumnFamilyDescriptor, CompactionPri, DB,
    DBCompressionType, Options, WaitForCompactOptions, WriteBatch, WriteBufferManager,
    WriteOptions,
};
use std::path::Path;

use crate::{
    Result,
    workload::{Block, Hash},
};

const TX: &str = "TransactionHashNumbers";
pub const ACCOUNT: &str = "AccountsHistory";
pub const STORAGE: &str = "StoragesHistory";
const NUM_OF_INDICES_IN_SHARD: usize = 2_000;

pub struct RethRocksBaseline(DB);

fn options(cache: &Cache, history: bool) -> Options {
    let mut table = BlockBasedOptions::default();
    table.set_block_size(16 << 10);
    table.set_cache_index_and_filter_blocks(true);
    table.set_pin_l0_filter_and_index_blocks_in_cache(true);
    table.set_block_cache(cache);
    // As upstream, don't configure any bloom filter.
    let mut opts = Options::default();
    opts.set_block_based_table_factory(&table);
    opts.set_level_compaction_dynamic_level_bytes(true);
    if history {
        opts.set_compression_type(DBCompressionType::Lz4);
        opts.set_bottommost_compression_type(DBCompressionType::Zstd);
        opts.set_bottommost_zstd_max_train_bytes(0, true);
        opts.set_write_buffer_size(128 << 20);
    } else {
        opts.set_compression_type(DBCompressionType::None);
        opts.set_bottommost_compression_type(DBCompressionType::None);
    }
    opts
}

fn shard_key(prefix: &[u8], end: u64) -> Vec<u8> {
    let mut key = Vec::with_capacity(prefix.len() + 8);
    key.extend_from_slice(prefix);
    key.extend_from_slice(&end.to_be_bytes());
    key
}

impl RethRocksBaseline {
    pub fn open(dir: &Path, create: bool, readonly: bool) -> Result<Self> {
        let cache = Cache::new_lru_cache(128 << 20);
        let mut opts = options(&cache, true);
        opts.create_if_missing(create);
        opts.create_missing_column_families(create);
        opts.set_max_background_jobs(6);
        opts.set_bytes_per_sync(1 << 20);
        opts.set_write_buffer_manager(&WriteBufferManager::new_write_buffer_manager(4 << 30, true));
        opts.set_compaction_pri(CompactionPri::MinOverlappingRatio);
        // SAFETY: sysconf takes a numeric selector and has no pointer arguments.
        let limit = unsafe { libc::sysconf(libc::_SC_OPEN_MAX) };
        opts.set_max_open_files(if limit >= 128 * 1024 { -1 } else { 512 });
        opts.set_wal_ttl_seconds(0);
        opts.set_wal_size_limit_mb(0);
        let cfs = [TX, ACCOUNT, STORAGE]
            .map(|cf| ColumnFamilyDescriptor::new(cf, options(&cache, cf != TX)));
        let path = dir.join("rocks");
        Ok(Self(if readonly {
            DB::open_cf_descriptors_read_only(&opts, path, cfs, false)?
        } else {
            DB::open_cf_descriptors(&opts, path, cfs)?
        }))
    }

    fn cf(&self, name: &str) -> &ColumnFamily {
        self.0
            .cf_handle(name)
            .expect("opened required column family")
    }

    pub fn commit(&self, blocks: &[Block]) -> Result<()> {
        let mut batch = WriteBatch::default();
        let tx = self.cf(TX);
        for b in blocks {
            for (idx, t) in b.txs.iter().enumerate() {
                // reth-codecs Compress<u64> is fixed-width SCALE, not key encoding.
                batch.put_cf(tx, t.hash, (b.first_tx + idx as u64).to_le_bytes());
            }
        }
        let mut buf = Vec::with_capacity(4096);
        for (name, width) in [(ACCOUNT, 20), (STORAGE, 52)] {
            let cf = self.cf(name);
            // A WriteBatch does not see its own writes. Group postings before
            // reading a mutable tail so repeated hot keys cannot lose updates.
            let mut postings = std::collections::BTreeMap::<&[u8], Vec<u64>>::new();
            for b in blocks {
                let rows = if name == ACCOUNT {
                    &b.accounts
                } else {
                    &b.storage
                };
                for row in rows {
                    if blocks.len() == 1 {
                        self.append(&mut batch, cf, &row[..width], &[b.number], &mut buf)?;
                    } else {
                        postings.entry(&row[..width]).or_default().push(b.number);
                    }
                }
            }
            for (key, numbers) in postings {
                self.append(&mut batch, cf, key, &numbers, &mut buf)?;
            }
        }
        let mut opts = WriteOptions::default();
        opts.set_sync(true);
        self.0.write_opt(batch, &opts)?;
        Ok(())
    }

    fn append(
        &self,
        batch: &mut WriteBatch,
        cf: &ColumnFamily,
        prefix: &[u8],
        blocks: &[u64],
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        let last = shard_key(prefix, u64::MAX);
        let mut chunk = match self.0.get_cf(cf, &last)? {
            Some(bytes) => RoaringTreemap::deserialize_from(bytes.as_slice())?,
            None => RoaringTreemap::new(),
        };
        chunk
            .append(blocks.iter().copied())
            .map_err(|_| "history is not strictly increasing")?;
        while chunk.len() > NUM_OF_INDICES_IN_SHARD as u64 {
            let mut all = chunk.iter();
            let sealed =
                RoaringTreemap::from_sorted_iter(all.by_ref().take(NUM_OF_INDICES_IN_SHARD))
                    .map_err(|_| "invalid sealed history shard")?;
            buf.clear();
            sealed.serialize_into(&mut *buf)?;
            batch.put_cf(
                cf,
                shard_key(prefix, sealed.max().ok_or("empty sealed shard")?),
                &*buf,
            );
            chunk = RoaringTreemap::from_sorted_iter(all).map_err(|_| "invalid tail shard")?;
        }
        buf.clear();
        chunk.serialize_into(&mut *buf)?;
        batch.put_cf(cf, last, &*buf);
        Ok(())
    }

    pub fn number(&self, hash: &Hash) -> Result<u64> {
        let bytes = self
            .0
            .get_cf(self.cf(TX), hash)?
            .ok_or("missing transaction hash")?;
        Ok(u64::from_le_bytes(bytes.as_slice().try_into()?))
    }

    pub fn history(
        &self,
        name: &str,
        prefix: &[u8],
        block: u64,
        lowest: Option<u64>,
        visible_tip: u64,
    ) -> Result<HistoryInfo> {
        let fallback = if lowest.is_some() {
            HistoryInfo::MaybeInPlainState
        } else {
            HistoryInfo::NotYetWritten
        };
        let matches = |k: &[u8]| k.len() == prefix.len() + 8 && k.starts_with(prefix);
        let mut iter = self.0.raw_iterator_cf(self.cf(name));
        iter.seek(shard_key(prefix, block));
        iter.status()?;
        if !iter.key().is_some_and(matches) {
            return Ok(fallback);
        }
        let chunk = RoaringTreemap::deserialize_from(iter.value().ok_or("missing shard value")?)?;
        let mut rank = chunk.rank(block);
        if rank.checked_sub(1).and_then(|r| chunk.select(r)) == Some(block) {
            rank -= 1;
        }
        let found = chunk.select(rank).filter(|n| *n <= visible_tip);
        let mut before = false;
        if rank == 0 && found != Some(block) {
            iter.prev();
            iter.status()?;
            before = !iter.key().is_some_and(matches);
            if before && found.is_none() {
                return Ok(fallback);
            }
        }
        Ok(HistoryInfo::from_lookup(found, before, lowest))
    }

    pub fn checkpoint(&self) -> Result<()> {
        for name in [TX, ACCOUNT, STORAGE] {
            self.0.flush_cf(self.cf(name))?;
        }
        self.0.wait_for_compact(&WaitForCompactOptions::default())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use HistoryInfo::*;

    #[test]
    fn reth_shard_boundaries_and_pruning() -> Result<()> {
        let path = crate::test_dir("shards")?;
        let db = RethRocksBaseline::open(&path, true, false)?;
        for (cf, width) in [(ACCOUNT, 20), (STORAGE, 52)] {
            let key = vec![2; width];
            let lookup = |n, low, tip| db.history(cf, &key, n, low, tip);
            assert_eq!(lookup(1, None, 100)?, NotYetWritten);
            assert_eq!(lookup(1, Some(0), 100)?, MaybeInPlainState);
            let sealed = RoaringTreemap::from_sorted_iter((1..=2000).map(|i| 2 * i)).unwrap();
            let mut buf = Vec::new();
            sealed.serialize_into(&mut buf)?;
            let handle = db.cf(cf);
            db.0.put_cf(handle, shard_key(&key, u64::MAX), &buf)?;
            let mut batch = WriteBatch::default();
            db.append(&mut batch, handle, &key, &[4004], &mut buf)?;
            db.0.write(batch)?;
            let bytes = db.0.get_cf(handle, shard_key(&key, 4000))?.unwrap();
            assert_eq!(RoaringTreemap::deserialize_from(bytes.as_slice())?, sealed);
            assert_eq!(lookup(1, None, 5000)?, NotYetWritten);
            assert_eq!(lookup(1, Some(0), 5000)?, InChangeset(2));
            assert_eq!(lookup(2, None, 5000)?, InChangeset(2));
            assert_eq!(lookup(3999, None, 5000)?, InChangeset(4000));
            assert_eq!(lookup(4000, None, 5000)?, InChangeset(4000));
            assert_eq!(lookup(4001, None, 5000)?, InChangeset(4004));
            assert_eq!(lookup(4001, None, 4000)?, InPlainState);
            assert_eq!(lookup(4004, None, 5000)?, InChangeset(4004));
            assert_eq!(lookup(4005, None, 5000)?, InPlainState);
            assert_eq!(lookup(1, Some(0), 1)?, MaybeInPlainState);
            // A single commit can finish more than one shard. Its last
            // posting must not overwrite previous inserts in the same batch.
            let numbers: Vec<_> = (4005..=8005).collect();
            let mut batch = WriteBatch::default();
            db.append(&mut batch, handle, &key, &numbers, &mut buf)?;
            db.0.write(batch)?;
            for n in [4004, 4005, 6003, 6004, 8003, 8004, 8005] {
                assert_eq!(lookup(n, None, 8005)?, InChangeset(n));
            }
        }
        drop(db);
        std::fs::remove_dir_all(path)?;
        Ok(())
    }
}
