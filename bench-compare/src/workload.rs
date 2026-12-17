//! A deterministic block can be regenerated independently, so neither arm needs
//! an in-memory copy of the dataset (or a side index just for choosing queries).
use archive_primitives::{HistoryInfo, Prng};
use std::collections::BTreeSet;

use crate::{Answer, Config, Query};

pub type Hash = [u8; 32];
pub type Address = [u8; 20];
pub type Slot = [u8; 52]; // address || storage key

pub struct Tx {
    pub hash: Hash,
    pub sender: Address,
    pub body: Vec<u8>,
    pub receipt: Vec<u8>,
}

pub struct Block {
    pub number: u64,
    pub first_tx: u64,
    pub header: Vec<u8>,
    pub txs: Vec<Tx>,
    // Key followed by the pre-state value; one sorted row per changed key.
    pub accounts: Vec<Vec<u8>>,
    pub storage: Vec<Vec<u8>>,
}

impl Block {
    /// Common logical input: uncompressed segment rows plus one hash -> number
    /// and one (key, block) posting per unique change. Never count RMW rewrites.
    pub fn logical_bytes(&self) -> u64 {
        let tx_bytes: usize = self
            .txs
            .iter()
            .map(|t| 40 + 20 + t.body.len() + t.receipt.len())
            .sum();
        let accounts: usize = self.accounts.iter().map(|r| r.len() + 28).sum();
        let storage: usize = self.storage.iter().map(|r| r.len() + 60).sum();
        (self.header.len() + tx_bytes + accounts + storage) as u64
    }
}

pub struct Generator<'a> {
    cfg: &'a Config,
    cdf: Vec<f64>,
}

fn random<const N: usize>(rng: &mut Prng) -> [u8; N] {
    let mut b = [0; N];
    rng.fill_bytes(&mut b);
    b
}

impl<'a> Generator<'a> {
    pub fn new(cfg: &'a Config) -> Self {
        let mut sum = 0.;
        let cdf = (1..=cfg.hot_accounts)
            .map(|i| {
                sum += 1. / (i as f64).powf(1.1);
                sum
            })
            .collect();
        Self { cfg, cdf }
    }

    fn account(&self, rng: &mut Prng, hot: bool) -> Address {
        let id = if hot || self.cfg.cold_accounts == 0 {
            let x =
                (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) * self.cdf.last().unwrap();
            self.cdf
                .partition_point(|s| *s <= x)
                .min(self.cdf.len() - 1) as u64
        } else {
            self.cfg.hot_accounts + rng.next_range(self.cfg.cold_accounts)
        };
        random(&mut Prng::from_seed(self.cfg.seed ^ id ^ 0xade4_5e55))
    }

    pub fn block(&self, number: u64) -> Block {
        let mut rng = Prng::from_seed(self.cfg.seed ^ number.wrapping_mul(0x9e3779b97f4a7c15));
        let mut header = vec![0; 544];
        rng.fill_bytes(&mut header[..256]);
        header[256..264].copy_from_slice(&number.to_be_bytes());
        let mut txs = Vec::with_capacity(self.cfg.txs_per_block);
        let mut accounts = BTreeSet::new();
        let mut slots = BTreeSet::new();
        for _ in 0..self.cfg.txs_per_block {
            let token = self.account(&mut rng, true);
            let relayed = rng.gen_bool_bps(3000);
            let sender = self.account(&mut rng, relayed);
            accounts.extend([sender, token]);

            // Synthetic signed transfer: variable calldata, padded address and
            // amount, high-entropy signature; receipt has a sparse bloom and log.
            let mut body = vec![0; 168 + 32 * rng.next_range(5) as usize];
            rng.fill_bytes(&mut body);
            body[0] = 2;
            body[12..32].copy_from_slice(&token);
            body[32..36].copy_from_slice(&[0xa9, 0x05, 0x9c, 0xbb]);
            body[36..48].fill(0);
            body[48..68].copy_from_slice(&sender);
            body[68..92].fill(0);
            let mut receipt = vec![0; 388];
            receipt[0] = 1;
            for _ in 0..12 {
                receipt[1 + rng.next_range(256) as usize] |= 1 << rng.next_range(8);
            }
            receipt[257..277].copy_from_slice(&token);
            receipt[289..309].copy_from_slice(&sender);
            rng.fill_bytes(&mut receipt[324..356]);
            receipt[380..].copy_from_slice(&body[92..100]);
            for s in 0..self.cfg.slots_per_tx {
                let mut slot = [0; 52];
                slot[..20].copy_from_slice(&token);
                // Mix contract-wide counters, stable per-sender mapping keys
                // and sporadic touches to previously unseen balances.
                if s == 0 && rng.gen_bool_bps(2000) {
                    slot[51] = 1;
                } else if rng.gen_bool_bps(8000) {
                    let id = u64::from_le_bytes(sender[..8].try_into().unwrap());
                    Prng::from_seed(id ^ s).fill_bytes(&mut slot[20..]);
                } else {
                    rng.fill_bytes(&mut slot[20..]);
                }
                slots.insert(slot);
            }
            txs.push(Tx {
                hash: random(&mut rng),
                sender,
                body,
                receipt,
            });
        }
        let accounts = accounts
            .into_iter()
            .map(|a| {
                let mut row = a.to_vec();
                row.extend_from_slice(&random::<24>(&mut rng));
                row
            })
            .collect();
        let storage = slots
            .into_iter()
            .map(|k| {
                let mut row = k.to_vec();
                row.extend_from_slice(&[0; 16]);
                row.extend_from_slice(&random::<16>(&mut rng));
                row
            })
            .collect();
        Block {
            number,
            first_tx: number * self.cfg.txs_per_block as u64,
            header,
            txs,
            accounts,
            storage,
        }
    }

    pub fn probes(&self) -> Vec<Vec<(Query, Answer)>> {
        let mut rng = Prng::from_seed(self.cfg.seed ^ 0xa5a5_5a5a);
        let mut groups = vec![Vec::new(); 6];
        for _ in 0..self.cfg.reads.next_multiple_of(crate::QD) {
            let n = rng.next_range(self.cfg.num_blocks);
            let b = self.block(n);
            let i = rng.next_range(b.txs.len() as u64) as usize;
            let t = &b.txs[i];
            let a = &b.accounts[rng.next_range(b.accounts.len() as u64) as usize];
            let s = &b.storage[rng.next_range(b.storage.len() as u64) as usize];
            let addr = a[..20].try_into().unwrap();
            let slot = s[..52].try_into().unwrap();
            groups[0].push((
                Query::TxNumber(t.hash),
                Answer::Number(b.first_tx + i as u64),
            ));
            groups[1].push((
                Query::FullTx(t.hash),
                Answer::Full(t.body.clone(), t.receipt.clone()),
            ));
            let hit = Answer::History(HistoryInfo::InChangeset(n));
            groups[2].push((Query::AccountHistory(addr, n), hit.clone()));
            groups[3].push((Query::StorageHistory(slot, n), hit));
            groups[4].push((Query::AccountChange(addr, n), Answer::Change(a.clone())));
            groups[5].push((Query::StorageChange(slot, n), Answer::Change(s.clone())));
        }
        groups
    }
}
