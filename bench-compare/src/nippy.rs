//! Single-column NippyJar-equivalent segments, one range per benchmark run.
use crate::{Result, workload::Block};
use archive_primitives::SegmentKind::{self, *};
use memmap2::Mmap;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

const KINDS: [SegmentKind; 6] = [
    Headers,
    Transactions,
    Receipts,
    TransactionSenders,
    AccountChangeSets,
    StorageChangeSets,
];
const MAX_ROW: usize = 1024;

fn files<T>(dir: &Path, f: impl Fn(&Path, SegmentKind) -> Result<T>) -> Result<[T; 6]> {
    KINDS
        .into_iter()
        .map(|k| f(dir, k))
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| "segment count".into())
}

struct Writer {
    data: BufWriter<File>,
    off: BufWriter<File>,
    changes: Option<File>,
    rows: u64,
    end: u64,
    scratch: Vec<u8>,
}

impl Writer {
    fn create(dir: &Path, kind: SegmentKind) -> Result<Self> {
        let path = dir.join(kind.as_str());
        let new = |ext| File::create_new(path.with_extension(ext));
        let mut off = BufWriter::new(new("off")?);
        off.write_all(&[8])?;
        off.write_all(&0u64.to_le_bytes())?;
        Ok(Self {
            data: BufWriter::new(new("dat")?),
            off,
            changes: kind.is_change_based().then(|| new("csoff")).transpose()?,
            rows: 0,
            end: 0,
            scratch: vec![0; lz4_flex::block::get_maximum_output_size(MAX_ROW)],
        })
    }

    fn append(&mut self, raw: &[u8]) -> Result<()> {
        if raw.len() > MAX_ROW {
            return Err("oversize static row".into());
        }
        let n = lz4_flex::compress_into(raw, &mut self.scratch)?;
        self.data.write_all(&self.scratch[..n])?;
        self.end += n as u64;
        self.off.write_all(&self.end.to_le_bytes())?;
        self.rows += 1;
        Ok(())
    }

    fn changes(&mut self, rows: &[Vec<u8>]) -> Result<()> {
        let mut record = [0; 16];
        record[..8].copy_from_slice(&self.rows.to_le_bytes());
        record[8..].copy_from_slice(&(rows.len() as u64).to_le_bytes());
        for row in rows {
            self.append(row)?;
        }
        self.changes
            .as_mut()
            .ok_or("missing changeset file")?
            .write_all(&record)?;
        Ok(())
    }

    fn sync(&mut self) -> Result<()> {
        self.data.flush()?;
        self.off.flush()?;
        self.data.get_ref().sync_all()?;
        self.off.get_ref().sync_all()?;
        if let Some(file) = &self.changes {
            file.sync_all()?;
        }
        Ok(())
    }
}

pub struct NippyWriter([Writer; 6]);

impl NippyWriter {
    pub fn create(dir: &Path) -> Result<Self> {
        let segments = files(dir, Writer::create)?;
        File::open(dir)?.sync_all()?;
        Ok(Self(segments))
    }

    pub fn commit(&mut self, blocks: &[Block]) -> Result<()> {
        for b in blocks {
            let [header, tx, receipt, sender, accounts, storage] = &mut self.0;
            header.append(&b.header)?;
            for t in &b.txs {
                tx.append(&t.body)?;
                receipt.append(&t.receipt)?;
                sender.append(&t.sender)?;
            }
            accounts.changes(&b.accounts)?;
            storage.changes(&b.storage)?;
        }
        for segment in &mut self.0 {
            segment.sync()?;
        }
        Ok(())
    }
}

struct Reader {
    data: Mmap,
    off: Mmap,
    changes: Option<Mmap>,
}

fn word(bytes: &[u8], index: usize) -> Result<usize> {
    let begin = index.checked_mul(8).ok_or("offset overflow")?;
    let n = bytes
        .get(begin..)
        .and_then(|s| s.first_chunk::<8>())
        .ok_or("truncated offset")?;
    Ok(usize::try_from(u64::from_le_bytes(*n))?)
}

impl Reader {
    fn open(dir: &Path, kind: SegmentKind) -> Result<Self> {
        let map = |ext| {
            let f = File::open(dir.join(kind.as_str()).with_extension(ext))?;
            // SAFETY: the benchmark owns a fresh directory. Writer process has
            // terminated; files remain immutable for the entire reader lifetime.
            unsafe { Mmap::map(&f) }
        };
        Ok(Self {
            data: map("dat")?,
            off: map("off")?,
            changes: kind.is_change_based().then(|| map("csoff")).transpose()?,
        })
    }

    fn len(&self) -> Result<usize> {
        if self.off.len() < 9 || self.off[0] != 8 || !(self.off.len() - 1).is_multiple_of(8) {
            return Err("malformed offset file".into());
        }
        let rows = (self.off.len() - 9) / 8;
        if word(&self.off[1..], 0)? != 0 || word(&self.off[1..], rows)? != self.data.len() {
            return Err("data/offset length mismatch".into());
        }
        Ok(rows)
    }

    fn row(&self, index: usize, scratch: &mut [u8; MAX_ROW]) -> Result<usize> {
        let off = &self.off[1..];
        let start = word(off, index)?;
        let end = word(off, index.checked_add(1).ok_or("row index overflow")?)?;
        let raw = self.data.get(start..end).ok_or("invalid data offset")?;
        Ok(lz4_flex::decompress_into(raw, scratch)?)
    }

    fn range(&self, block: usize) -> Result<std::ops::Range<usize>> {
        let sidecar = self.changes.as_ref().ok_or("not a changeset")?;
        let i = block.checked_mul(2).ok_or("invalid block index")?;
        let start = word(sidecar, i)?;
        let count = word(sidecar, i + 1)?;
        Ok(start..start.checked_add(count).ok_or("invalid sidecar range")?)
    }
}

pub struct RethNippyBaseline([Reader; 6]);
impl RethNippyBaseline {
    pub fn open(dir: &Path) -> Result<Self> {
        Ok(Self(files(dir, Reader::open)?))
    }

    pub fn validate(&self, blocks: usize, txs: usize) -> Result<()> {
        for (kind, segment) in KINDS.iter().zip(&self.0) {
            let rows = segment.len()?;
            if let Some(changes) = &segment.changes {
                if changes.len() != blocks * 16 || segment.range(blocks - 1)?.end != rows {
                    return Err("changeset length mismatch".into());
                }
            } else if rows != if kind.is_tx_based() { txs } else { blocks } {
                return Err("unexpected static row count".into());
            }
        }
        Ok(())
    }

    pub fn read(&self, kind: SegmentKind, index: u64) -> Result<Vec<u8>> {
        let mut buf = [0; MAX_ROW];
        let n = self.0[kind as usize].row(index.try_into()?, &mut buf)?;
        Ok(buf[..n].to_vec())
    }

    pub fn change(&self, kind: SegmentKind, block: u64, key: &[u8]) -> Result<Vec<u8>> {
        let seg = &self.0[kind as usize];
        let mut range = seg.range(block.try_into()?)?;
        let mut buf = [0; MAX_ROW];
        while !range.is_empty() {
            let i = range.start + range.len() / 2;
            let n = seg.row(i, &mut buf)?;
            let prefix = buf[..n].get(..key.len()).ok_or("truncated change row")?;
            match prefix.cmp(key) {
                std::cmp::Ordering::Equal => return Ok(buf[..n].to_vec()),
                std::cmp::Ordering::Less => range.start = i + 1,
                std::cmp::Ordering::Greater => range.end = i,
            }
        }
        Err("changeset key not found".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, workload::Generator};

    #[test]
    fn reopen_all_segments_and_validate_sidecar() -> Result<()> {
        let path = crate::test_dir("segments")?;
        let cfg = Config {
            num_blocks: 3,
            txs_per_block: 9,
            ..Config::default()
        };
        let generator = Generator::new(&cfg);
        let mut writer = NippyWriter::create(&path)?;
        for n in 0..cfg.num_blocks {
            writer.commit(&[generator.block(n)])?;
        }
        drop(writer);
        let db = RethNippyBaseline::open(&path)?;
        db.validate(3, 27)?;
        for n in 0..cfg.num_blocks {
            let block = generator.block(n);
            assert_eq!(db.read(Headers, n)?, block.header);
            for (i, t) in block.txs.iter().enumerate() {
                let row = block.first_tx + i as u64;
                assert_eq!(db.read(Transactions, row)?, t.body);
                assert_eq!(db.read(Receipts, row)?, t.receipt);
                assert_eq!(db.read(TransactionSenders, row)?, t.sender);
            }
            for row in &block.accounts {
                assert_eq!(&db.change(AccountChangeSets, n, &row[..20])?, row);
            }
            for row in &block.storage {
                assert_eq!(&db.change(StorageChangeSets, n, &row[..52])?, row);
            }
            assert!(db.change(StorageChangeSets, n, &[0; 52]).is_err());
        }
        assert!(db.read(Transactions, 27).is_err());
        drop(db);
        File::options()
            .write(true)
            .open(path.join("storage-change-sets.csoff"))?
            .set_len(47)?;
        let db = RethNippyBaseline::open(&path)?;
        assert!(db.validate(3, 27).is_err());
        drop(db);
        std::fs::remove_dir_all(path)?;
        Ok(())
    }
}
