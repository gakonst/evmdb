use crate::verify::{Probes, metadata};
use crate::{Engine, RefArchiveOracle, SimResult};
use archive_engine::{
    AccountChangeEntry, Address, B256, BlockData, EngineConfig, PrunePlan, StorageChangeEntry,
    TxRecord,
};
use archive_io::{FaultConfig, IoEngine, IoStats, SimIo};
use archive_primitives::{Prng, Result, fast_hash64};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy)]
pub struct SimConfig {
    /// Target canonical length. Forked and interrupted batches are additional.
    pub blocks: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self { blocks: 24 }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedReport {
    pub seed: u64,
    pub digest: u64,
    pub tip: u64,
    pub tx_count: u64,
    pub io_stats: IoStats,
    pub mid_op_crashes: u64,
    pub post_op_crashes: u64,
    pub unwinds: u64,
    pub prunes: u64,
    pub flushes: u64,
}

#[derive(Default)]
struct Counts {
    interrupted: u64,
    acknowledged: u64,
    unwinds: u64,
    prunes: u64,
    flushes: u64,
}

/// Integral Zipf weights for ranks 1..=6, plus a cold tail disjoint
/// from the hot set. Account/slot draws use independent random words.
fn rank(rng: &mut Prng) -> u64 {
    match rng.next_range(175) {
        0..60 => 1,
        60..90 => 2,
        90..110 => 3,
        110..125 => 4,
        125..137 => 5,
        137..147 => 6,
        _ => 7 + rng.next_range(1_000_000),
    }
}
fn address(rng: &mut Prng) -> Address {
    let mut a = Address::default();
    a.0[..8].copy_from_slice(&rank(rng).to_le_bytes());
    a
}
fn hash(rng: &mut Prng) -> B256 {
    let mut h = B256::default();
    rng.fill_bytes(&mut h.0);
    h
}
// Model a canonical envelope: its key can be recomputed after the L0
// recovery copy is gone, even when the hash index has itself been pruned.
fn tx_hash(bytes: &[u8]) -> B256 {
    hash(&mut Prng::from_seed(fast_hash64(bytes)))
}
fn payload(rng: &mut Prng, size: usize) -> Vec<u8> {
    let mut bytes = vec![0; size];
    let random = if rng.gen_bool_bps(4000) {
        size.min(16)
    } else {
        size
    };
    rng.fill_bytes(&mut bytes[..random]);
    bytes
}
pub(crate) fn block(rng: &mut Prng, n: u64) -> BlockData {
    let count = match n % 11 {
        0 => 3,
        1 => 2,
        3 => 0,
        _ => rng.next_range(6),
    };
    let mut b = BlockData {
        block_number: n,
        header_bytes: payload(rng, 312),
        header_hash: hash(rng),
        ..Default::default()
    };
    if rng.gen_bool_bps(8000) {
        b.bal_bytes = Some(payload(rng, count as usize * 13));
        b.bal_hash = Some(hash(rng));
    }
    let mut accounts = BTreeSet::new();
    let mut storage = BTreeSet::new();
    for _ in 0..count {
        let sender = address(rng);
        let size = 90 + rng.next_range(230) as usize;
        let tx_bytes = payload(rng, size);
        b.txs.push(TxRecord {
            hash: tx_hash(&tx_bytes),
            sender,
            tx_bytes,
            receipt_bytes: payload(rng, 87),
        });
        accounts.insert(sender);
        if rng.gen_bool_bps(8200) {
            let mut slot = B256::default();
            slot.0[..8].copy_from_slice(&rank(rng).to_le_bytes());
            storage.insert((sender, slot));
        }
    }
    for address in accounts {
        b.account_changes.push(AccountChangeEntry {
            address,
            value: payload(rng, 60),
        });
    }
    for (address, slot) in storage {
        b.storage_changes.push(StorageChangeEntry {
            address,
            slot,
            value: payload(rng, 32),
        });
    }
    b
}

#[derive(Clone, Copy)]
enum Op<'a> {
    Commit(&'a [BlockData]),
    Checkpoint(u64),
    Flush,
    Unwind(u64),
    Prune(PrunePlan),
}
impl Op<'_> {
    fn name(self) -> &'static str {
        match self {
            Self::Commit(_) => "commit",
            Self::Checkpoint(_) => "checkpoint",
            Self::Flush => "flush",
            Self::Unwind(_) => "unwind",
            Self::Prune(_) => "prune",
        }
    }
    fn execute(self, e: &mut Engine) -> Result<()> {
        match self {
            Self::Commit(b) => e.commit_blocks(b),
            Self::Checkpoint(c) => e.set_evmdb_checkpoint(c),
            Self::Flush => e.flush_all_indices(),
            Self::Unwind(n) => e.unwind_to(n),
            Self::Prune(p) => e.prune_to(p),
        }
    }
    fn publish(self, r: &mut RefArchiveOracle, counts: &mut Counts) {
        match self {
            Self::Commit(b) => r.commit_blocks(b),
            Self::Checkpoint(c) => r.set_evmdb_checkpoint(c),
            Self::Flush => counts.flushes += 1,
            Self::Unwind(n) => {
                r.unwind_to(n);
                counts.unwinds += 1;
            }
            Self::Prune(p) => {
                r.prune_to(p);
                counts.prunes += 1;
            }
        }
    }
}

struct World {
    engine: Engine,
    cfg: EngineConfig,
    oracle: RefArchiveOracle,
    probes: Probes,
    cuts: Prng,
    counts: Counts,
}

impl World {
    fn step(self, op: Op<'_>) -> SimResult<Self> {
        let generation = self.engine.manifest().generation;
        self.attempt(op)
            .map_err(|e| format!("{} after generation {generation}: {e}", op.name()).into())
    }

    fn attempt(mut self, op: Op<'_>) -> SimResult<Self> {
        let prior = *self.engine.manifest();
        let before = prior.generation;
        if let Op::Commit(b) = op {
            self.probes.observe(self.oracle.next_tx, b);
        }
        // Cut the initial multi-block commit in the static write path. Later
        // cuts also reach sync, publication, retirement and non-append writes.
        let cut = if before == 0 {
            Some(1 + self.cuts.next_range(12))
        } else if self.cuts.gen_bool_bps(1900) {
            let width = match op {
                Op::Checkpoint(_) => 5,
                Op::Flush => 18,
                Op::Commit(_) => 44,
                Op::Prune(_) | Op::Unwind(_) => 65,
            };
            Some(self.cuts.next_range(width))
        } else {
            None
        };
        self.engine.io_mut().set_crash_after_ops(cut);
        let result = op.execute(&mut self.engine);
        let crashed = self.engine.io().is_crashed();
        if !crashed {
            result?;
        }
        self.engine.io_mut().set_crash_after_ops(None);
        let rebooted = cut.is_some() || self.cuts.gen_bool_bps(1100);
        if rebooted {
            self = self.reboot(crashed)?;
            let recovered = self.engine.manifest().generation;
            // Generation, not tip, distinguishes a checkpoint, prune or
            // flush. Accept old only if the operation was NOT acknowledged.
            if recovered == before && result.is_err() {
                if *self.engine.manifest() != prior {
                    return Err("rollback changed fields of the old manifest".into());
                }
                self.probes.verify(&mut self.engine, &self.oracle)?;
                // One bounded, fault-free retry of exactly the same input.
                op.execute(&mut self.engine)?;
            } else if recovered != before + 1 {
                return Err(format!(
                    "non-atomic recovery: result={result:?}, generation {before} -> {recovered}"
                )
                .into());
            }
        }
        if self.engine.manifest().generation != before + 1 {
            return Err("operation did not publish exactly one generation".into());
        }
        op.publish(&mut self.oracle, &mut self.counts);
        metadata(&self.engine, &self.oracle)?;
        if matches!(op, Op::Flush | Op::Prune(_) | Op::Unwind(_))
            && self.engine.stats_summary().l0_entries != 0
        {
            return Err("unsealed index suffix after forced seal".into());
        }
        if rebooted || matches!(op, Op::Unwind(_) | Op::Prune(_)) {
            self.probes.verify(&mut self.engine, &self.oracle)?;
        }
        Ok(self)
    }

    fn reboot(mut self, interrupted: bool) -> SimResult<Self> {
        let acknowledged = *self.engine.manifest();
        let mut io = self.engine.into_io();
        io.crash_and_reboot(self.cuts.next_u64());
        self.engine = Engine::open(io, self.cfg)?;
        if !interrupted && *self.engine.manifest() != acknowledged {
            return Err("power loss changed an acknowledged manifest".into());
        }
        if interrupted {
            self.counts.interrupted += 1;
        } else {
            self.counts.acknowledged += 1;
        }
        Ok(self)
    }

    fn extend(mut self, rng: &mut Prng, target: u64) -> SimResult<Self> {
        let mut next = self.oracle.tip().map_or(0, |n| n + 1);
        while next < target {
            let width = if next == 0 {
                2 + rng.next_range(2)
            } else {
                1 + rng.next_range(4)
            };
            let end = target.min(next + width);
            let batch: Vec<_> = (next..end).map(|n| block(rng, n)).collect();
            self = self.step(Op::Commit(&batch))?;
            next = end;
            if next >= 5 && rng.gen_bool_bps(1500) {
                self = self.step(Op::Flush)?;
            }
            if next >= 4 && rng.gen_bool_bps(2200) {
                let lag = 1 + rng.next_range(3);
                let c = (next - 1 - lag).max(
                    self.oracle
                        .floors
                        .static_below_block
                        .unwrap_or(0)
                        .saturating_sub(1),
                );
                self = self.step(Op::Checkpoint(c))?;
            }
        }
        Ok(self)
    }
}

pub fn run_seed(seed: u64, cfg: SimConfig) -> SimResult<SeedReport> {
    if cfg.blocks == 0 || cfg.blocks > u64::MAX - 4 {
        return Err("invalid block count".into());
    }
    let mut rng = Prng::from_seed(seed ^ 0x8123_cafe_6294_babe);
    let mut engine_cfg = EngineConfig::small_epochs();
    engine_cfg.replay_tx_hash = Some(tx_hash);
    engine_cfg.tx_epoch_capacity = 7 + rng.next_range(10) as usize;
    engine_cfg.stor_history_cfg.max_blocks = 3;
    let io = SimIo::new(
        seed,
        32,
        4096,
        FaultConfig {
            reorder_bps: 10_000,
            torn_sector_bps: 10_000,
            drop_unsynced_bps: 2200,
            ..Default::default()
        },
    )?;
    let mut world = World {
        engine: Engine::open(io, engine_cfg)?,
        cfg: engine_cfg,
        oracle: RefArchiveOracle::default(),
        probes: Probes::default(),
        cuts: Prng::from_seed(seed ^ 0xd1ce_4555_0213_7660),
        counts: Counts::default(),
    };
    let target = cfg.blocks;
    if target >= 3 {
        // Both first blocks have txs, fewer than even the smallest epoch.
        world = world.extend(&mut rng, 2)?;
        if world.engine.stats_summary().l0_entries == 0 {
            return Err("expected an unsealed prefix before shallow reorg".into());
        }
        world = world.step(Op::Unwind(0))?;
    }
    if target >= 10 {
        let end = 9 + rng.next_range(2);
        world = world.extend(&mut rng, end)?.step(Op::Flush)?;
        world = world
            .step(Op::Checkpoint(end - 2))?
            .step(Op::Unwind(2 + rng.next_range(2)))?;
    }
    if target >= 14 {
        world = world.extend(&mut rng, 13)?.step(Op::Checkpoint(10))?;
        let floor = 4 + rng.next_range(5);
        // Cut the indexes independently of the static boundary, including
        // cases where a retained hash no longer has a readable static row.
        let tx_cut = world.oracle.first_tx[&(3 + rng.next_range(7))];
        world = world.step(Op::Prune(PrunePlan {
            static_below_block: Some(floor),
            tx_index_below_tx: Some(tx_cut),
            history_below_block: Some(3 + rng.next_range(7)),
        }))?;
    }
    world = world.extend(&mut rng, target)?;
    // Mandatory post-ack power loss, even on very short campaigns.
    world = world.reboot(false)?;
    world.probes.verify(&mut world.engine, &world.oracle)?;
    let tip = world.oracle.tip().ok_or("empty final archive")?;
    if tip != target - 1 {
        return Err("wrong final height".into());
    }
    Ok(SeedReport {
        seed,
        digest: world.oracle.digest(),
        tip,
        tx_count: world.oracle.tx_count(),
        io_stats: world.engine.io().stats(),
        mid_op_crashes: world.counts.interrupted,
        post_op_crashes: world.counts.acknowledged,
        unwinds: world.counts.unwinds,
        prunes: world.counts.prunes,
        flushes: world.counts.flushes,
    })
}

pub fn verify_determinism(seed: u64, cfg: SimConfig) -> SimResult<SeedReport> {
    let first = run_seed(seed, cfg)?;
    let second = run_seed(seed, cfg)?;
    if first != second {
        return Err(format!("non-deterministic reports: {first:?} vs {second:?}").into());
    }
    Ok(first)
}
