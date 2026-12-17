//! Keep attempted keys even if a batch never published: checking only keys
//! still present in the oracle cannot detect stale locators or leaked tails.
use crate::{Engine, RefArchiveOracle, SimResult};
use archive_engine::{Address, B256, BlockData};
use archive_primitives::SegmentKind;
use std::collections::BTreeSet;
use std::fmt::Debug;

#[derive(Default)]
pub(crate) struct Probes {
    high_block: u64,
    high_tx: u64,
    tx: BTreeSet<B256>,
    bal: BTreeSet<B256>,
    accounts: BTreeSet<Address>,
    storage: BTreeSet<(Address, B256)>,
    account_changes: BTreeSet<(u64, Address)>,
    storage_changes: BTreeSet<(u64, Address, B256)>,
}

fn check<T: Debug + PartialEq>(what: &str, key: impl Debug, got: T, want: T) -> SimResult<()> {
    if got != want {
        return Err(format!("{what} at {key:?}: got {got:?}, expected {want:?}").into());
    }
    Ok(())
}

pub(crate) fn metadata(e: &Engine, r: &RefArchiveOracle) -> SimResult<()> {
    let m = e.manifest();
    check(
        "tip",
        m.generation,
        m.has_blocks.then_some(m.static_tip_block),
        r.tip(),
    )?;
    check(
        "last tx",
        m.generation,
        m.static_tip_tx,
        r.next_tx.saturating_sub(1),
    )?;
    check(
        "checkpoint",
        m.generation,
        m.has_evmdb_checkpoint.then_some(m.evmdb_checkpoint_block),
        r.checkpoint,
    )?;
    check(
        "evmdb replay",
        m.generation,
        e.evmdb_replay_range(),
        r.replay_range(),
    )?;
    for kind in SegmentKind::ALL {
        let w = m.segments[kind as usize];
        let size = if kind.is_tx_based() {
            r.txs.len()
        } else if kind == SegmentKind::BlockAccessLists {
            r.blocks.values().filter(|b| b.bal_bytes.is_some()).count()
        } else {
            r.blocks.len()
        };
        check("static rows", kind, w.committed_rows, size as u64)?;
        check(
            "prune floor",
            kind,
            w.pruned_below_block,
            r.floors.static_below_block.unwrap_or(0),
        )?;
    }
    check(
        "header hash rows",
        m.generation,
        m.header_hashes.committed_rows,
        r.blocks.len() as u64,
    )
}

impl Probes {
    pub fn observe(&mut self, mut next: u64, blocks: &[BlockData]) {
        for b in blocks {
            let n = b.block_number;
            self.high_block = self.high_block.max(n);
            self.bal.extend(b.bal_hash);
            self.tx.extend(b.txs.iter().map(|tx| tx.hash));
            next += b.txs.len() as u64;
            for a in &b.account_changes {
                self.accounts.insert(a.address);
                self.account_changes.insert((n, a.address));
            }
            for s in &b.storage_changes {
                self.storage.insert((s.address, s.slot));
                self.storage_changes.insert((n, s.address, s.slot));
            }
        }
        self.high_tx = self.high_tx.max(next);
    }

    pub fn verify(&self, e: &mut Engine, r: &RefArchiveOracle) -> SimResult<()> {
        metadata(e, r)?;
        // Reverse order, explicit misses and duplicate ordinals exercise the
        // completion-to-request mapping, including across multiple QD waves.
        let blocks: Vec<_> = (0..=self.high_block + 1)
            .rev()
            .chain([self.high_block])
            .collect();
        let ids: Vec<_> = (0..=self.high_tx).rev().chain([0]).collect();
        let hashes: Vec<_> = self
            .tx
            .iter()
            .copied()
            .chain([B256::default()])
            .chain(self.tx.first().copied())
            .collect();
        macro_rules! column {
            ($keys:expr,$point:ident,$batch:ident,$expected:expr) => {{
                let rows = e.$batch($keys)?;
                check(stringify!($batch), "length", rows.len(), $keys.len())?;
                for (&key, got) in $keys.iter().zip(rows) {
                    let want = ($expected)(key);
                    check(stringify!($batch), key, got.as_ref(), want.as_ref())?;
                    check(stringify!($point), key, e.$point(key)?, want)?;
                }
            }};
        }
        column!(&blocks, get_header, get_headers_batch, |n| r
            .blocks
            .get(&n)
            .map(|b| b.header_bytes.clone()));
        column!(&blocks, get_header_hash, get_header_hashes_batch, |n| r
            .blocks
            .get(&n)
            .map(|b| b.header_hash));
        column!(&ids, get_transaction, get_transactions_batch, |n| r
            .txs
            .get(&n)
            .map(|t| t.tx_bytes.clone()));
        column!(&ids, get_receipt, get_receipts_batch, |n| r
            .txs
            .get(&n)
            .map(|t| t.receipt_bytes.clone()));
        column!(&ids, get_sender, get_senders_batch, |n| r
            .txs
            .get(&n)
            .map(|t| t.sender));
        column!(
            &hashes,
            get_tx_number_by_hash,
            get_tx_numbers_by_hash_batch,
            |h| r.tx_numbers.get(&h).copied()
        );
        let full = e.get_full_tx_by_hash_batch(&hashes)?;
        check("full tx count", (), full.len(), hashes.len())?;
        for (h, got) in hashes.iter().zip(full) {
            let want = r.tx_numbers.get(h).and_then(|&id| {
                r.txs
                    .get(&id)
                    .map(|t| (id, t.tx_bytes.clone(), t.receipt_bytes.clone()))
            });
            check("full tx", h, got, want)?;
        }
        for h in self.bal.iter().copied().chain([B256::default()]) {
            check(
                "BAL index",
                h,
                e.get_bal_block_by_hash(h)?,
                r.bal_blocks.get(&h).copied(),
            )?;
        }
        for &n in &blocks {
            let b = r.blocks.get(&n);
            check(
                "BAL",
                n,
                e.get_bal_by_block(n)?.as_ref(),
                b.and_then(|b| b.bal_bytes.as_ref()),
            )?;
            check(
                "account changes",
                n,
                e.get_block_account_changesets(n)?.as_ref(),
                b.map(|b| &b.account_changes),
            )?;
            check(
                "storage changes",
                n,
                e.get_block_storage_changesets(n)?.as_ref(),
                b.map(|b| &b.storage_changes),
            )?;
        }
        let accounts: Vec<_> = self.account_changes.iter().rev().copied().collect();
        let rows = e.get_account_changesets_batch(&accounts)?;
        check("account batch length", (), rows.len(), accounts.len())?;
        for ((n, a), row) in accounts.into_iter().zip(rows) {
            let want = r
                .blocks
                .get(&n)
                .and_then(|b| b.account_changes.iter().find(|c| c.address == a))
                .map(|c| &c.value);
            check("account change batch", (n, a), row.as_ref(), want)?;
            check(
                "account change",
                (n, a),
                e.get_account_changeset(n, a)?.as_ref(),
                want,
            )?;
        }
        let storage: Vec<_> = self.storage_changes.iter().rev().copied().collect();
        let rows = e.get_storage_changesets_batch(&storage)?;
        check("storage batch length", (), rows.len(), storage.len())?;
        for ((n, a, s), row) in storage.into_iter().zip(rows) {
            let want = r.blocks.get(&n).and_then(|b| {
                b.storage_changes
                    .iter()
                    .find(|c| (c.address, c.slot) == (a, s))
                    .map(|c| &c.value)
            });
            check("storage change batch", (n, a, s), row.as_ref(), want)?;
            check(
                "storage change",
                (n, a, s),
                e.get_storage_changeset(n, a, s)?.as_ref(),
                want,
            )?;
        }
        // Replay sealed envelopes before the checkpoint too, including
        // those for which the hash index has already been pruned.
        if let (Some(c), Some(first)) = (r.checkpoint, r.blocks.keys().next().copied())
            && first <= c
        {
            let prefix = e.read_replay_blocks(first..=c)?;
            check(
                "checkpoint prefix length",
                c,
                prefix.len() as u64,
                c - first + 1,
            )?;
            for (n, got) in (first..=c).zip(prefix) {
                check("checkpoint prefix", n, Some(&got), r.blocks.get(&n))?;
            }
        }
        if let Some(range) = r.replay_range() {
            let replay = e.read_replay_blocks(range.clone())?;
            check("replay length", &range, replay.len(), range.clone().count())?;
            for (n, got) in range.zip(replay) {
                check("replayed block", n, Some(&got), r.blocks.get(&n))?;
            }
        }
        self.history(e, r)
    }

    fn history(&self, e: &mut Engine, r: &RefArchiveOracle) -> SimResult<()> {
        let tip = r.tip().unwrap_or(0);
        let floor = r.floors.history_below_block;
        let older = tip.saturating_sub(1);
        // Sweep each key across the whole attempted chain, not just writes.
        // Also test snapshots hiding the last write, an unknown predecessor,
        // and queries above the snapshot. The oracle never calls the index.
        let windows = (0..=self.high_block + 1).map(|q| (q, floor, tip)).chain([
            (0, None, tip),
            // Do not let snapshot filtering hide leaked, rolled-back postings.
            (tip + 1, None, self.high_block),
            (0, floor, self.high_block),
            (0, Some(floor.unwrap_or(0)), tip),
            (older, floor, older),
            (tip, None, older),
            (0, floor, tip / 2),
            (tip / 2, Some(floor.unwrap_or(0)), tip / 2),
        ]);
        let mut aq = Vec::new();
        let mut sq = Vec::new();
        let mut accounts = Vec::new();
        let mut storage = Vec::new();
        for a in self.accounts.iter().copied().chain([Address::default()]) {
            for (q, f, t) in windows.clone() {
                let want = r.account_history(a, q, f, t);
                let query = (a.0, q, f, t);
                check(
                    "account history",
                    query,
                    e.lookup_account_history(a, q, f, t)?,
                    want,
                )?;
                aq.push(query);
                accounts.push(want);
            }
        }
        for (a, s) in self
            .storage
            .iter()
            .copied()
            .chain([(Address::default(), B256::default())])
        {
            let mut k = [0; 52];
            k[..20].copy_from_slice(&a.0);
            k[20..].copy_from_slice(&s.0);
            for (q, f, t) in windows.clone() {
                let want = r.storage_history(a, s, q, f, t);
                let query = (k, q, f, t);
                check(
                    "storage history",
                    query,
                    e.lookup_storage_history(a, s, q, f, t)?,
                    want,
                )?;
                sq.push(query);
                storage.push(want);
            }
        }
        check(
            "account history batch",
            tip,
            e.lookup_account_history_batch(&aq)?,
            accounts,
        )?;
        check(
            "storage history batch",
            tip,
            e.lookup_storage_history_batch(&sq)?,
            storage,
        )
    }
}
