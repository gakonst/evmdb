use archive_engine::{Address, B256, BlockData, HistoryInfo, PrunePlan, TxRecord};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::RangeInclusive;

type History<K> = BTreeMap<K, BTreeSet<u64>>;

/// Static columns are grouped by their natural keys. No archive encoding,
/// locators, iterators, epoch boundaries or replay logic enter the model.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct RefArchiveOracle {
    pub(crate) blocks: BTreeMap<u64, BlockData>,
    pub(crate) txs: BTreeMap<u64, TxRecord>,
    pub(crate) first_tx: BTreeMap<u64, u64>,
    pub(crate) tx_numbers: BTreeMap<B256, u64>,
    pub(crate) bal_blocks: BTreeMap<B256, u64>,
    accounts: History<Address>,
    storage: History<(Address, B256)>,
    pub(crate) floors: PrunePlan,
    pub(crate) checkpoint: Option<u64>,
    pub(crate) next_tx: u64,
}

fn trim<K: Ord>(history: &mut History<K>, keep: impl Fn(u64) -> bool) {
    history.retain(|_, writes| {
        writes.retain(|&n| keep(n));
        !writes.is_empty()
    });
}

impl RefArchiveOracle {
    pub fn tip(&self) -> Option<u64> {
        self.blocks.last_key_value().map(|(&n, _)| n)
    }

    pub fn tx_count(&self) -> u64 {
        self.next_tx
    }

    /// Apply a valid canonical batch starting at genesis or the next height.
    pub fn commit_blocks(&mut self, blocks: &[BlockData]) {
        for b in blocks {
            let n = b.block_number;
            assert_eq!(n, self.tip().map_or(0, |v| v + 1));
            self.first_tx.insert(n, self.next_tx);
            for tx in &b.txs {
                self.txs.insert(self.next_tx, tx.clone());
                self.tx_numbers.insert(tx.hash, self.next_tx);
                self.next_tx += 1;
            }
            if let Some(hash) = b.bal_hash {
                self.bal_blocks.insert(hash, n);
            }
            for a in &b.account_changes {
                self.accounts.entry(a.address).or_default().insert(n);
            }
            for s in &b.storage_changes {
                self.storage
                    .entry((s.address, s.slot))
                    .or_default()
                    .insert(n);
            }
            let mut canonical = b.clone();
            canonical.account_changes.sort_by_key(|a| a.address);
            canonical
                .storage_changes
                .sort_by_key(|s| (s.address, s.slot));
            self.blocks.insert(n, canonical);
        }
    }

    pub fn set_evmdb_checkpoint(&mut self, n: u64) {
        assert!(self.tip().is_some_and(|tip| n <= tip));
        assert!(n + 1 >= self.floors.static_below_block.unwrap_or(0));
        self.checkpoint = Some(n);
    }

    pub fn replay_range(&self) -> Option<RangeInclusive<u64>> {
        let end = self.tip()?;
        let start = self.checkpoint.map_or(0, |n| n + 1);
        (start <= end).then_some(start..=end)
    }

    pub fn unwind_to(&mut self, keep: u64) {
        self.next_tx = self.first_tx[&keep] + self.blocks[&keep].txs.len() as u64;
        self.blocks.retain(|&n, _| n <= keep);
        self.first_tx.retain(|&n, _| n <= keep);
        self.txs.retain(|&n, _| n < self.next_tx);
        self.tx_numbers.retain(|_, n| *n < self.next_tx);
        self.bal_blocks.retain(|_, n| *n <= keep);
        trim(&mut self.accounts, |n| n <= keep);
        trim(&mut self.storage, |n| n <= keep);
        self.checkpoint = self.checkpoint.map(|n| n.min(keep));
    }

    pub fn prune_to(&mut self, plan: PrunePlan) {
        if let Some(f) = plan.static_below_block
            && Some(f) > self.floors.static_below_block
        {
            let first = self.first_tx[&f];
            self.txs.retain(|&n, _| n >= first);
            self.blocks.retain(|&n, _| n >= f);
            self.first_tx.retain(|&n, _| n >= f);
            self.bal_blocks.retain(|_, n| *n >= f);
            self.floors.static_below_block = Some(f);
        }
        if let Some(f) = plan.tx_index_below_tx {
            self.tx_numbers.retain(|_, n| *n >= f);
            self.floors.tx_index_below_tx = self.floors.tx_index_below_tx.max(Some(f));
        }
        if let Some(f) = plan.history_below_block {
            trim(&mut self.accounts, |n| n >= f);
            trim(&mut self.storage, |n| n >= f);
            self.floors.history_below_block = self.floors.history_below_block.max(Some(f));
        }
    }

    /// The floor signals that a predecessor may be hidden. Actual removal
    /// happens in prune_to, not when a reader supplies its availability hint.
    pub fn history_info(
        writes: Option<&BTreeSet<u64>>,
        block: u64,
        lowest_available: Option<u64>,
        visible_tip: u64,
    ) -> HistoryInfo {
        use HistoryInfo::*;
        let Some(set) = writes.filter(|s| s.first().is_some_and(|&n| n <= visible_tip)) else {
            return if lowest_available.is_some() {
                MaybeInPlainState
            } else {
                NotYetWritten
            };
        };
        if lowest_available.is_none() && set.first().is_some_and(|&n| block < n) {
            return NotYetWritten;
        }
        match set.range(block..).next() {
            Some(&n) if n <= visible_tip => InChangeset(n),
            _ => InPlainState,
        }
    }

    pub fn account_history(
        &self,
        key: Address,
        block: u64,
        lowest: Option<u64>,
        tip: u64,
    ) -> HistoryInfo {
        Self::history_info(self.accounts.get(&key), block, lowest, tip)
    }

    pub fn storage_history(
        &self,
        address: Address,
        slot: B256,
        block: u64,
        lowest: Option<u64>,
        tip: u64,
    ) -> HistoryInfo {
        Self::history_info(self.storage.get(&(address, slot)), block, lowest, tip)
    }

    /// FNV-1a over length-framed, little-endian fields in canonical key order.
    /// Include independent index and floor state (it can outlive static rows).
    pub fn digest(&self) -> u64 {
        let mut h = Digest(0xcbf29ce484222325);
        h.num(self.next_tx);
        for v in [
            self.checkpoint,
            self.floors.static_below_block,
            self.floors.tx_index_below_tx,
            self.floors.history_below_block,
        ] {
            h.num(u64::from(v.is_some()));
            h.num(v.unwrap_or_default());
        }
        h.len(self.blocks.len());
        for (&n, b) in &self.blocks {
            h.num(n);
            h.num(self.first_tx[&n]);
            h.bytes(&b.header_bytes);
            h.bytes(&b.header_hash.0);
            h.num(u64::from(b.bal_bytes.is_some()));
            if let Some(bytes) = &b.bal_bytes {
                h.bytes(bytes);
            }
            h.num(u64::from(b.bal_hash.is_some()));
            if let Some(hash) = b.bal_hash {
                h.bytes(&hash.0);
            }
            h.len(b.txs.len());
            h.len(b.account_changes.len());
            for a in &b.account_changes {
                h.bytes(&a.address.0);
                h.bytes(&a.value);
            }
            h.len(b.storage_changes.len());
            for s in &b.storage_changes {
                h.bytes(&s.address.0);
                h.bytes(&s.slot.0);
                h.bytes(&s.value);
            }
        }
        h.len(self.txs.len());
        for (&n, tx) in &self.txs {
            h.num(n);
            h.bytes(&tx.hash.0);
            h.bytes(&tx.sender.0);
            h.bytes(&tx.tx_bytes);
            h.bytes(&tx.receipt_bytes);
        }
        for map in [&self.tx_numbers, &self.bal_blocks] {
            h.len(map.len());
            for (k, &v) in map {
                h.bytes(&k.0);
                h.num(v);
            }
        }
        h.len(self.accounts.len());
        for (a, w) in &self.accounts {
            h.bytes(&a.0);
            h.writes(w);
        }
        h.len(self.storage.len());
        for ((a, s), w) in &self.storage {
            h.bytes(&a.0);
            h.bytes(&s.0);
            h.writes(w);
        }
        h.0
    }
}

struct Digest(u64);
impl Digest {
    fn num(&mut self, n: u64) {
        self.feed(&n.to_le_bytes());
    }
    fn len(&mut self, n: usize) {
        self.num(n as u64);
    }
    fn bytes(&mut self, b: &[u8]) {
        self.len(b.len());
        self.feed(b);
    }
    fn writes(&mut self, set: &BTreeSet<u64>) {
        self.len(set.len());
        for &n in set {
            self.num(n);
        }
    }
    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
}
