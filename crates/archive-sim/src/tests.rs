use super::*;
#[test]
fn seed_matrix() -> SimResult<()> {
    for seed in 0..8 {
        let report = verify_determinism(seed, SimConfig::default())
            .map_err(|e| format!("seed {seed}: {e}"))?;
        assert!(report.mid_op_crashes > 0 && report.post_op_crashes > 0);
        assert_eq!((report.tip, report.unwinds, report.prunes), (23, 2, 1));
    }
    Ok(())
}

use archive_engine::{HistoryInfo::*, PrunePlan};
use archive_primitives::Prng;
use std::collections::BTreeSet;

#[test]
fn every_canary_has_a_distinct_witness() {
    let results = run_all_canaries();
    assert_eq!(results.len(), 18);
    let mut names = BTreeSet::new();
    for result in results {
        assert!(names.insert(result.name));
        assert!(result.caught && !result.reason.is_empty(), "{result:?}");
    }
}

#[test]
fn history_boundaries_and_snapshot_visibility() {
    let writes = BTreeSet::from([4, 12, 20]);
    let query = |q, lowest, tip| RefArchiveOracle::history_info(Some(&writes), q, lowest, tip);
    assert_eq!(query(0, None, 20), NotYetWritten);
    assert_eq!(query(0, Some(3), 20), InChangeset(4));
    assert_eq!(query(4, None, 4), InChangeset(4));
    assert_eq!(query(5, None, 11), InPlainState);
    assert_eq!(query(5, None, 12), InChangeset(12));
    assert_eq!(query(21, None, 20), InPlainState);
    assert_eq!(query(4, Some(3), 3), MaybeInPlainState);
    assert_eq!(query(4, None, 3), NotYetWritten);
    assert_eq!(
        RefArchiveOracle::history_info(None, 0, Some(0), 0),
        MaybeInPlainState
    );
}

#[test]
fn independent_prune_floors_and_fork_reuse() {
    let mut rng = Prng::from_seed(16);
    let blocks: Vec<_> = (0..5).map(|n| runner::block(&mut rng, n)).collect();
    let mut r = RefArchiveOracle::default();
    r.commit_blocks(&blocks);
    let old = blocks[0].txs[2].hash;
    let dropped = blocks[1].txs[0].hash;
    r.set_evmdb_checkpoint(3);
    r.prune_to(PrunePlan {
        static_below_block: Some(1),
        history_below_block: Some(1),
        tx_index_below_tx: Some(2),
    });
    assert_eq!(r.tx_numbers.get(&old), Some(&2));
    assert!(!r.txs.contains_key(&2));
    assert!(!r.tx_numbers.contains_key(&blocks[0].txs[0].hash));
    assert_eq!(r.replay_range(), Some(4..=4));
    r.unwind_to(1);
    assert_eq!(r.replay_range(), None);
    assert_eq!(r.checkpoint, Some(1));
    assert_eq!(r.tx_numbers.get(&dropped), Some(&3));
    assert_eq!(r.tx_count(), 5);
    let replacement = runner::block(&mut rng, 2);
    r.commit_blocks(std::slice::from_ref(&replacement));
    assert_eq!(r.first_tx[&2], 5);
    assert_eq!(r.replay_range(), Some(2..=2));
    for tx in &blocks[2].txs {
        assert!(!r.tx_numbers.contains_key(&tx.hash));
    }
}

#[test]
fn digest_covers_payloads_floors_and_checkpoint() {
    let block = runner::block(&mut Prng::from_seed(0), 0);
    let mut r = RefArchiveOracle::default();
    r.commit_blocks(std::slice::from_ref(&block));
    let mut variants = BTreeSet::from([r.digest()]);
    let mut changed = block;
    changed.txs[0].receipt_bytes[0] ^= 1;
    let mut fork = RefArchiveOracle::default();
    fork.commit_blocks(&[changed]);
    variants.insert(fork.digest());
    r.set_evmdb_checkpoint(0);
    variants.insert(r.digest());
    r.prune_to(PrunePlan {
        history_below_block: Some(0),
        ..Default::default()
    });
    variants.insert(r.digest());
    assert_eq!(variants.len(), 4);
}

#[test]
fn short_and_long_campaigns() -> SimResult<()> {
    assert!(run_seed(0, SimConfig { blocks: 0 }).is_err());
    for blocks in [1, 2, 3, 9, 10, 13, 14, 48] {
        let r = run_seed(u64::MAX, SimConfig { blocks })?;
        assert_eq!(r.tip, blocks - 1);
        assert!(r.io_stats.reads > 0 && r.io_stats.writes > 0 && r.io_stats.syncs > 0);
    }
    Ok(())
}
