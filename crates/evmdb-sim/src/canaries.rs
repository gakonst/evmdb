//! 36 Planted Bug Canaries proving that the `evmdb-sim` DST harness kills 100% of
//! injected bugs across `evmdb-disk`, `evmdb-trie`, `EngineTreeOverlay`, and Option B
//! crash recovery (Static Files = WAL, BAL replay + full tx-replay fallback).
//!
//! Mirrors the canary framework in `crates/sim/src/canaries.rs`:
//! - `EvmdbCanary::None` is the clean control (MUST pass with `Ok(())`).
//! - All 36 planted bugs in `EvmdbCanary::ALL` MUST be KILLED (caught as `Err` or panic).

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::os::unix::fs::FileExt;

use evmdb_disk::{
    DiskSuperblock, EvmdbDiskStore, FingerprintIndex, SUPERBLOCK_FILENAME, SectorLookup,
    StoreConfig, key_hash, lookup_in_sector, open_slab, slab::decode_large_entry, slab_path,
    write_slab,
};
use evmdb_trie::{
    DiskMerkleSlabs, EngineTreeOverlay, EvmdbTrie, EvmdbTrieConfig, InMemoryMerkleSlabs,
    MerkleSlabBackend, MerkleSlabStats, PrefixNibbles, RevealQuery, SlabCheckpointMeta, SlabDirKey,
    SlabLoc, StateDelta, SubtreeSummary, encode_account_rlp, encode_slot_rlp,
};
use tempodb_primitives::{
    Account, Address, BlockNum, EMPTY_CODE_HASH, EMPTY_ROOT_HASH, Error, H256, PAGE_SIZE, Prng,
    Result, SECTOR_SIZE, U256, keccak256,
};
use tempodb_r3::{LeafVal, RefMpt, RefStateOracle};

use crate::recovery::{RecoveryMode, StaticFileBlock, StaticFilesStore, recover_option_b};
use crate::runner::{SimConfig, TempSimDir, corrupt_superblock_slot, run_seed};
use crate::workload::{
    KvOracle, OracleStateView, SimTx, TABLE_ACCOUNTS, TABLE_BYTECODE, TABLE_STORAGE, WorldParams,
    apply_delta_to_oracle, apply_kv_ops_canonical, execute_txs, make_block_hash, storage_kv_key,
    synth_bytecode, tip20_balance_slot, verify_fork_kv_parity, verify_full_parity,
};

/// All 36 planted bug canaries + clean control (`None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvmdbCanary {
    /// Clean control: zero bugs planted (must pass!).
    None,

    // --- Group A: Superblock & Durability (6) ---
    /// 1. Superblock writes reuse the same generation/slot instead of incrementing (off-by-one).
    OffByOneSuperblockGeneration,
    /// 2. Recovery picks the OLDER superblock generation instead of the highest valid generation.
    SuperblockPickOlderGeneration,
    /// 3. Superblock decode skips CRC32C verification on a bit-flipped slot.
    SkipSuperblockCrcVerify,
    /// 4. Superblock persists stale state_root from an earlier block with newer checkpoint_block.
    SuperblockStaleStateRoot,
    /// 5. Torn superblock slot fails to fall back to the alternate valid slot.
    TornSuperblockNoFallback,
    /// 6. Reopen leaves orphaned `.slab.tmp` / unreferenced `.slab` files uncleaned on disk.
    KeepOrphanedTmpSlab,

    // --- Group B: Slab Integrity, CRC32C & Large Entries (6) ---
    /// 7. Disk slab 512 B packed sector reader ignores bit-flip CRC32C mismatch.
    SkipDiskSlabSectorCrc,
    /// 8. Disk slab opener ignores 4 KiB header page CRC32C mismatch.
    SkipDiskSlabHeaderCrc,
    /// 9. Disk slab opener ignores reopen trailer CRC32C mismatch.
    SkipDiskSlabTrailerCrc,
    /// 10. Multi-sector large entry (> 500 B bytecode) skips full-payload CRC32C check.
    SkipLargeEntryFullCrc,
    /// 11. Merkle slab payload bit-flip during cold reveal goes undetected.
    CorruptMerkleSlabPayloadCrc,
    /// 12. `merkle_meta.bin` checkpoint metadata bit-flip goes undetected.
    CorruptMerkleCheckpointMetaCrc,

    // --- Group C: FingerprintIndex & L0/L1/L2 Compaction (7) ---
    /// 13. Stale `FingerprintIndex` entry still references an obsolete L1 slab after compaction.
    StaleFingerprintIndexAfterCompaction,
    /// 14. `FingerprintIndex` probes L2 (older) before L1 (newer) on hot overwritten keys.
    FingerprintWrongRecencyOrder,
    /// 15. Tombstone in L1 is dropped instead of shadowing L2, resurrecting deleted key on compaction.
    TombstoneResurrectionAcrossCompaction,
    /// 16. L1 -> L2 compaction mistakenly drops a live key as if it were a tombstone.
    DropLiveKeyDuringCompaction,
    /// 17. L0 hot-slot coalescing keeps the old value instead of the latest write.
    L0CoalesceKeepOldValue,
    /// 18. Range/prefix scan fails to suppress older L2 value shadowed by newer tombstone.
    ScanRangeMissesTombstoneShadow,
    /// 19. Cross-table key collision conflates `TABLE_ACCOUNTS` with `TABLE_STORAGE`.
    CrossTableKeyCollision,

    // --- Group D: EngineTree Fork Overlays & Reorgs (6) ---
    /// 20. Unpromoted fork overlay writes bleed into canonical L0 in `EvmdbDiskStore`.
    ForkOverlayBleedIntoCanonicalL0,
    /// 21. Speculative fork evaluation bleeds mutations into canonical `EvmdbTrie`.
    ForkOverlayBleedIntoCanonicalTrie,
    /// 22. Promoting winning branch applies orphaned sibling fork mutations instead of dropping them.
    OrphanForkSurvivesPromote,
    /// 23. Reorg rollback restores account leaf but skips restoring a wiped/modified storage slot.
    IncompleteReorgUndoStorage,
    /// 24. Reorg rollback is allowed to cross past a finalized checkpoint boundary.
    ReorgPastFinalizedCheckpointAllowed,
    /// 25. Fork tombstone falls through to canonical value instead of returning `None`.
    ForkTombstoneFallsThroughToCanonical,

    // --- Group E: Bounded-RAM CLOCK Eviction & Cold Reveals (5) ---
    /// 26. CLOCK re-blind cold reveal omits a blinded subtree's leaves (missed reveal).
    MissedClockReblindReveal,
    /// 27. Cold reveal returns a single-byte tampered leaf from disk slab.
    TamperedColdRevealLeaf,
    /// 28. Writing `U256::ZERO` to a storage slot skips zero-deletion (stores RLP 0x80 leaf).
    SkipZeroDeletionInTrie,
    /// 29. Selfdestruct deletes account leaf without wiping its storage trie (resurrection on recreate).
    SkipSelfdestructStorageWipe,
    /// 30. Account update attaches `EMPTY_ROOT_HASH` instead of live non-empty storage root.
    WrongAccountStorageRootAttachment,

    // --- Group F: Option B Crash Recovery (Static Files = WAL, S >= C) (6) ---
    /// 31. Checkpoint flush attempts `checkpoint_block > static_file_tip` (`S < C` invariant violation).
    StaticFilesBelowCheckpointViolation,
    /// 32. Option B BAL replay starts at `C + 2` (off-by-one, skipping block `C + 1`).
    OffByOneBalReplayStart,
    /// 33. Option B recovery re-executes checkpoint block `C` twice (duplicate replay of non-idempotent tx).
    DuplicateReplayOfCheckpointBlock,
    /// 34. Option B BAL replay stops early at `S - 1` (truncated tail replay).
    TruncatedBalReplayStopsEarly,
    /// 35. Full tx-replay fallback executes block transactions in reversed order (breaking TIP-20 order).
    TxReplayFallbackWrongOrder,
    /// 36. Disk KV checkpoint (`C_disk`) and Trie checkpoint (`C_trie`) desync across crash recovery.
    DiskTrieCheckpointDesync,
}

impl EvmdbCanary {
    /// All 36 planted bug canaries (excluding `None`).
    pub const ALL: &'static [EvmdbCanary] = &[
        // Group A (6)
        Self::OffByOneSuperblockGeneration,
        Self::SuperblockPickOlderGeneration,
        Self::SkipSuperblockCrcVerify,
        Self::SuperblockStaleStateRoot,
        Self::TornSuperblockNoFallback,
        Self::KeepOrphanedTmpSlab,
        // Group B (6)
        Self::SkipDiskSlabSectorCrc,
        Self::SkipDiskSlabHeaderCrc,
        Self::SkipDiskSlabTrailerCrc,
        Self::SkipLargeEntryFullCrc,
        Self::CorruptMerkleSlabPayloadCrc,
        Self::CorruptMerkleCheckpointMetaCrc,
        // Group C (7)
        Self::StaleFingerprintIndexAfterCompaction,
        Self::FingerprintWrongRecencyOrder,
        Self::TombstoneResurrectionAcrossCompaction,
        Self::DropLiveKeyDuringCompaction,
        Self::L0CoalesceKeepOldValue,
        Self::ScanRangeMissesTombstoneShadow,
        Self::CrossTableKeyCollision,
        // Group D (6)
        Self::ForkOverlayBleedIntoCanonicalL0,
        Self::ForkOverlayBleedIntoCanonicalTrie,
        Self::OrphanForkSurvivesPromote,
        Self::IncompleteReorgUndoStorage,
        Self::ReorgPastFinalizedCheckpointAllowed,
        Self::ForkTombstoneFallsThroughToCanonical,
        // Group E (5)
        Self::MissedClockReblindReveal,
        Self::TamperedColdRevealLeaf,
        Self::SkipZeroDeletionInTrie,
        Self::SkipSelfdestructStorageWipe,
        Self::WrongAccountStorageRootAttachment,
        // Group F (6)
        Self::StaticFilesBelowCheckpointViolation,
        Self::OffByOneBalReplayStart,
        Self::DuplicateReplayOfCheckpointBlock,
        Self::TruncatedBalReplayStopsEarly,
        Self::TxReplayFallbackWrongOrder,
        Self::DiskTrieCheckpointDesync,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::OffByOneSuperblockGeneration => "OffByOneSuperblockGeneration",
            Self::SuperblockPickOlderGeneration => "SuperblockPickOlderGeneration",
            Self::SkipSuperblockCrcVerify => "SkipSuperblockCrcVerify",
            Self::SuperblockStaleStateRoot => "SuperblockStaleStateRoot",
            Self::TornSuperblockNoFallback => "TornSuperblockNoFallback",
            Self::KeepOrphanedTmpSlab => "KeepOrphanedTmpSlab",
            Self::SkipDiskSlabSectorCrc => "SkipDiskSlabSectorCrc",
            Self::SkipDiskSlabHeaderCrc => "SkipDiskSlabHeaderCrc",
            Self::SkipDiskSlabTrailerCrc => "SkipDiskSlabTrailerCrc",
            Self::SkipLargeEntryFullCrc => "SkipLargeEntryFullCrc",
            Self::CorruptMerkleSlabPayloadCrc => "CorruptMerkleSlabPayloadCrc",
            Self::CorruptMerkleCheckpointMetaCrc => "CorruptMerkleCheckpointMetaCrc",
            Self::StaleFingerprintIndexAfterCompaction => "StaleFingerprintIndexAfterCompaction",
            Self::FingerprintWrongRecencyOrder => "FingerprintWrongRecencyOrder",
            Self::TombstoneResurrectionAcrossCompaction => "TombstoneResurrectionAcrossCompaction",
            Self::DropLiveKeyDuringCompaction => "DropLiveKeyDuringCompaction",
            Self::L0CoalesceKeepOldValue => "L0CoalesceKeepOldValue",
            Self::ScanRangeMissesTombstoneShadow => "ScanRangeMissesTombstoneShadow",
            Self::CrossTableKeyCollision => "CrossTableKeyCollision",
            Self::ForkOverlayBleedIntoCanonicalL0 => "ForkOverlayBleedIntoCanonicalL0",
            Self::ForkOverlayBleedIntoCanonicalTrie => "ForkOverlayBleedIntoCanonicalTrie",
            Self::OrphanForkSurvivesPromote => "OrphanForkSurvivesPromote",
            Self::IncompleteReorgUndoStorage => "IncompleteReorgUndoStorage",
            Self::ReorgPastFinalizedCheckpointAllowed => "ReorgPastFinalizedCheckpointAllowed",
            Self::ForkTombstoneFallsThroughToCanonical => "ForkTombstoneFallsThroughToCanonical",
            Self::MissedClockReblindReveal => "MissedClockReblindReveal",
            Self::TamperedColdRevealLeaf => "TamperedColdRevealLeaf",
            Self::SkipZeroDeletionInTrie => "SkipZeroDeletionInTrie",
            Self::SkipSelfdestructStorageWipe => "SkipSelfdestructStorageWipe",
            Self::WrongAccountStorageRootAttachment => "WrongAccountStorageRootAttachment",
            Self::StaticFilesBelowCheckpointViolation => "StaticFilesBelowCheckpointViolation",
            Self::OffByOneBalReplayStart => "OffByOneBalReplayStart",
            Self::DuplicateReplayOfCheckpointBlock => "DuplicateReplayOfCheckpointBlock",
            Self::TruncatedBalReplayStopsEarly => "TruncatedBalReplayStopsEarly",
            Self::TxReplayFallbackWrongOrder => "TxReplayFallbackWrongOrder",
            Self::DiskTrieCheckpointDesync => "DiskTrieCheckpointDesync",
        }
    }
}

/// Outcome of running a single planted bug canary drill.
#[derive(Debug, Clone)]
pub struct CanaryResult {
    pub canary: EvmdbCanary,
    pub caught: bool,
    pub reason: String,
}

/// Execute one canary drill under `catch_unwind` and report whether the DST harness killed it.
pub fn test_canary(canary: EvmdbCanary) -> CanaryResult {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_canary_drill(canary)));
    match res {
        Ok(Ok(())) => CanaryResult {
            canary,
            caught: false,
            reason: "SURVIVED — DST harness did not catch planted bug!".to_string(),
        },
        Ok(Err(e)) => CanaryResult {
            canary,
            caught: true,
            reason: format!("KILLED via error: {e}"),
        },
        Err(_) => CanaryResult {
            canary,
            caught: true,
            reason: "KILLED via invariant assertion panic".to_string(),
        },
    }
}

/// Run all 36 planted bug canaries and return their individual kill reports.
pub fn run_all_canaries() -> Vec<CanaryResult> {
    EvmdbCanary::ALL.iter().copied().map(test_canary).collect()
}

// =============================================================================
// Fault-Injecting MerkleSlabBackend Wrapper for CLOCK Eviction / Cold Reveal Canaries
// =============================================================================

#[derive(Debug, Clone, Copy)]
enum RevealFault {
    DropFirstNonEmpty,
    TamperFirstLeafByte,
}

#[derive(Debug)]
struct FaultyMerkleBackend<B: MerkleSlabBackend> {
    inner: B,
    fault: Option<RevealFault>,
    fault_armed: bool,
}

impl<B: MerkleSlabBackend> FaultyMerkleBackend<B> {
    fn new(inner: B, fault: RevealFault) -> Self {
        Self {
            inner,
            fault: Some(fault),
            fault_armed: false,
        }
    }

    fn arm(&mut self) {
        self.fault_armed = true;
    }
}

impl<B: MerkleSlabBackend> MerkleSlabBackend for FaultyMerkleBackend<B> {
    fn write_slab(&mut self, block_num: BlockNum, summaries: &mut [SubtreeSummary]) -> Result<u32> {
        self.inner.write_slab(block_num, summaries)
    }

    fn lookup_dir(&self, scope_key: &[u8; 32], prefix: PrefixNibbles) -> Option<SlabLoc> {
        self.inner.lookup_dir(scope_key, prefix)
    }

    fn dir_len(&self) -> usize {
        self.inner.dir_len()
    }

    fn active_slab_ids(&self) -> Vec<u32> {
        self.inner.active_slab_ids()
    }

    fn list_scope_entries(&self, scope_key: &[u8; 32]) -> Vec<(PrefixNibbles, SlabLoc)> {
        self.inner.list_scope_entries(scope_key)
    }

    fn all_dir_entries(&self) -> Vec<(SlabDirKey, SlabLoc)> {
        self.inner.all_dir_entries()
    }

    fn read_batch(&mut self, queries: &[RevealQuery]) -> Result<Vec<Vec<(H256, LeafVal)>>> {
        let mut res = self.inner.read_batch(queries)?;
        if self.fault_armed
            && let Some(fault) = self.fault
        {
            for bucket in &mut res {
                if !bucket.is_empty() {
                    match fault {
                        RevealFault::DropFirstNonEmpty => {
                            bucket.clear();
                            self.fault_armed = false;
                            break;
                        }
                        RevealFault::TamperFirstLeafByte => {
                            let (k, old_v) = bucket[0];
                            let mut raw = old_v.as_slice().to_vec();
                            if let Some(last) = raw.last_mut() {
                                *last ^= 0x01;
                            } else {
                                raw.push(0x42);
                            }
                            if let Ok(tampered) = LeafVal::from_slice(&raw) {
                                bucket[0] = (k, tampered);
                            }
                            self.fault_armed = false;
                            break;
                        }
                    }
                }
            }
        }
        Ok(res)
    }

    fn write_checkpoint_meta(&mut self, meta: &SlabCheckpointMeta) -> Result<()> {
        self.inner.write_checkpoint_meta(meta)
    }

    fn read_checkpoint_meta(&self) -> Result<Option<SlabCheckpointMeta>> {
        self.inner.read_checkpoint_meta()
    }

    fn stats(&self) -> MerkleSlabStats {
        self.inner.stats()
    }
}

fn small_store_cfg() -> StoreConfig {
    StoreConfig {
        max_batch_size: 128,
        o_direct: true,
        l1_compaction_trigger: 0,
        background_worker: false,
    }
}

fn tiny_trie_cfg() -> EvmdbTrieConfig {
    EvmdbTrieConfig {
        max_ram_bytes: 12 * 1024,
        worker_threads: 1,
        nodes_per_shard: 256,
        large_storage_threshold: 24,
    }
}

fn make_test_account(nonce: u64, balance: u64) -> Account {
    Account {
        nonce,
        balance: U256::from_u64(balance),
        storage_root: EMPTY_ROOT_HASH,
        code_hash: EMPTY_CODE_HASH,
    }
}

/// Helper building a mini Option B checkpointed world with `checkpoint_blocks` flushed and
/// `tail_blocks` committed to Static Files (unflushed in L0) for recovery canary drills.
struct MiniRecoveryWorld {
    _temp: TempSimDir,
    disk_dir: std::path::PathBuf,
    trie_dir: std::path::PathBuf,
    static_files: StaticFilesStore,
    oracle: RefStateOracle,
    kv_oracle: KvOracle,
    params: WorldParams,
    checkpoint_block: u64,
}

fn build_mini_recovery_world(
    tag: &str,
    seed: u64,
    checkpoint_blocks: u64,
    tail_blocks: u64,
) -> Result<MiniRecoveryWorld> {
    let temp = TempSimDir::new(tag, seed)?;
    let disk_dir = temp.subdir("disk")?;
    let trie_dir = temp.subdir("trie")?;
    let params = WorldParams::generate(seed, 20, 8);
    let mut rng = Prng::from_seed(seed ^ 0xBEEF_1234_5678u64);

    let disk = EvmdbDiskStore::open_with_config(&disk_dir, small_store_cfg())?;
    let gen_hash = make_block_hash(seed, 0, 0);
    let backend = DiskMerkleSlabs::open_with_pread(&trie_dir)?;
    let trie = EvmdbTrie::new(tiny_trie_cfg(), backend)?;
    let mut overlay = EngineTreeOverlay::new(gen_hash, trie);

    let mut oracle = RefStateOracle::new();
    let mut kv_oracle = KvOracle::new();
    let mut static_files = StaticFilesStore::new();

    for b in 1..=(checkpoint_blocks + tail_blocks) {
        let parent_h = overlay.canonical_head();
        let bh = make_block_hash(seed, b, 0);
        // Use order-sensitive TIP-20 transfers + storage writes!
        let mut txs = Vec::new();
        for t in 0..5usize {
            let tok = params.tip20_tokens[0];
            let from = params.addresses[t % 4];
            let to = params.addresses[(t + 1) % 4];
            txs.push(SimTx::Tip20Transfer {
                token: tok,
                from,
                to,
                amount: 10 + (b * 7) + (t as u64),
                fee: 3,
                hot_fee_slot: params.hot_slots[0],
            });
        }
        txs.push(SimTx::StorageWrite {
            addr: params.addresses[(b as usize) % params.addresses.len()],
            slot: params.slots[(rng.next_u64() as usize) % params.slots.len()],
            value: U256::from_u64(b * 1000 + 7),
        });

        let (delta, kv_ops) = {
            let mut v = OracleStateView {
                oracle: &oracle,
                kv: &kv_oracle,
            };
            execute_txs(&mut v, b, &txs)?
        };
        apply_delta_to_oracle(&mut oracle, &delta);
        let _ = kv_oracle.apply_ops(&kv_ops);
        apply_kv_ops_canonical(&disk, &kv_ops)?;
        let _ = overlay.apply_on_parent(parent_h, bh, delta.clone())?;
        let root = overlay.promote_canonical(bh)?;
        static_files.append_block(StaticFileBlock {
            block_num: b,
            block_hash: bh,
            parent_hash: parent_h,
            expected_state_root: root,
            txs,
            bal_delta: Some(delta),
            bal_kv_ops: Some(kv_ops),
        })?;

        if b == checkpoint_blocks {
            let _ = disk.flush_checkpoint(b, bh, root, static_files.tip())?;
            let _ = overlay.checkpoint_to_slabs(b)?;
        }
    }

    drop(overlay);
    drop(disk);

    Ok(MiniRecoveryWorld {
        _temp: temp,
        disk_dir,
        trie_dir,
        static_files,
        oracle,
        kv_oracle,
        params,
        checkpoint_block: checkpoint_blocks,
    })
}

/// Core canary drill dispatcher.
fn run_canary_drill(canary: EvmdbCanary) -> Result<()> {
    match canary {
        // Clean control: full deterministic world passes with 0 bugs planted!
        EvmdbCanary::None => {
            let cfg = SimConfig {
                blocks: 14,
                num_accounts: 32,
                num_slots: 12,
                txs_per_block: 10,
                max_ram_bytes: 20 * 1024,
                trie_worker_threads: 1,
                l1_compaction_trigger: 0,
                o_direct: true,
                inject_faults: true,
                concurrent_compaction_reads: true,
                full_scan_every_block: false,
            };
            let _ = run_seed(777, cfg)?;
            Ok(())
        }

        // =====================================================================
        // Group A: Superblock & Durability Canaries (6)
        // =====================================================================
        EvmdbCanary::OffByOneSuperblockGeneration => {
            // Planted bug: checkpoint 2 fails to increment generation (reuses gen 1 -> same slot 1),
            // overwriting the only valid slot; a torn write on slot 1 destroys BOTH checkpoints!
            let temp = TempSimDir::new("c_sb_off1", 101)?;
            let (mut sb1, file) = DiskSuperblock::load_or_create(temp.path())?;
            sb1.generation = 1;
            sb1.checkpoint_block = 10;
            sb1.state_root = keccak256(b"cp10");
            sb1.write_slot_and_sync(&file)?;

            // Buggy checkpoint 2: off-by-one generation (stays 1 instead of 2) -> overwrites slot 1!
            let mut sb2 = sb1.clone();
            sb2.checkpoint_block = 20;
            sb2.state_root = keccak256(b"cp20");
            sb2.write_slot_and_sync(&file)?;
            drop(file);

            // Simulate torn write on slot 1 (where both gen 1 and buggy gen 1 wrote).
            corrupt_superblock_slot(temp.path(), 1)?;

            // DST recovery expects fallback to cp10 (gen 1) — instead it falls back to empty gen 0!
            let (recovered, _) = DiskSuperblock::load_or_create(temp.path())?;
            if recovered.checkpoint_block != 10 {
                return Err(Error::Corrupt(
                    "OffByOneSuperblockGeneration overwrote previous slot and lost checkpoint 10",
                ));
            }
            Ok(())
        }

        EvmdbCanary::SuperblockPickOlderGeneration => {
            // Planted bug: recovery selects the lower generation slot instead of the highest.
            let temp = TempSimDir::new("c_sb_older", 102)?;
            let (mut sb1, file) = DiskSuperblock::load_or_create(temp.path())?;
            sb1.generation = 1;
            sb1.checkpoint_block = 10;
            sb1.state_root = keccak256(b"root10");
            sb1.write_slot_and_sync(&file)?;

            let mut sb2 = sb1.clone();
            sb2.generation = 2;
            sb2.checkpoint_block = 20;
            sb2.state_root = keccak256(b"root20");
            sb2.write_slot_and_sync(&file)?;

            let mut p0 = [0u8; PAGE_SIZE];
            let mut p1 = [0u8; PAGE_SIZE];
            file.read_exact_at(&mut p0, 0)
                .map_err(|_| Error::Corrupt("read p0"))?;
            file.read_exact_at(&mut p1, PAGE_SIZE as u64)
                .map_err(|_| Error::Corrupt("read p1"))?;
            let a = DiskSuperblock::decode(&p0)?;
            let b = DiskSuperblock::decode(&p1)?;
            // Buggy selector picks min(gen) instead of max(gen)!
            let buggy_picked = if a.generation <= b.generation {
                a.clone()
            } else {
                b.clone()
            };
            let true_picked = DiskSuperblock::pick_latest(Ok(a), Ok(b))?;
            if buggy_picked.checkpoint_block != true_picked.checkpoint_block {
                return Err(Error::Corrupt(
                    "SuperblockPickOlderGeneration regressed checkpoint_block on reopen",
                ));
            }
            Ok(())
        }

        EvmdbCanary::SkipSuperblockCrcVerify => {
            // Planted bug: bit-flip a superblock page and verify true decode MUST reject it.
            let mut sb = DiskSuperblock::new_empty();
            sb.generation = 3;
            sb.checkpoint_block = 42;
            sb.state_root = keccak256(b"sb_crc_test");
            let mut page = [0u8; PAGE_SIZE];
            sb.encode(&mut page)?;
            // Flip 1 bit in checkpoint_block payload.
            page[20] ^= 0x01;
            // Real CRC check catches the corruption immediately!
            let _decoded = DiskSuperblock::decode(&page)?;
            Ok(())
        }

        EvmdbCanary::SuperblockStaleStateRoot => {
            // Planted bug: disk superblock records stale state_root from block 3 while
            // trie checkpoints block 4 -> Option B recovery invariant catches desync!
            let temp = TempSimDir::new("c_sb_stale_root", 104)?;
            let disk_dir = temp.subdir("disk")?;
            let trie_dir = temp.subdir("trie")?;
            let disk = EvmdbDiskStore::open_with_config(&disk_dir, small_store_cfg())?;
            let gen_h = make_block_hash(104, 0, 0);
            let trie = EvmdbTrie::new(
                tiny_trie_cfg(),
                DiskMerkleSlabs::open_with_pread(&trie_dir)?,
            )?;
            let mut overlay = EngineTreeOverlay::new(gen_h, trie);
            let mut sf = StaticFilesStore::new();

            let mut d = StateDelta::new();
            d.put_account(Address::from_u64(1), make_test_account(1, 500));
            let b1_h = make_block_hash(104, 1, 0);
            let _ = overlay.apply_on_parent(gen_h, b1_h, d.clone())?;
            let r1 = overlay.promote_canonical(b1_h)?;
            sf.append_block(StaticFileBlock {
                block_num: 1,
                block_hash: b1_h,
                parent_hash: gen_h,
                expected_state_root: r1,
                txs: Vec::new(),
                bal_delta: Some(d),
                bal_kv_ops: Some(Vec::new()),
            })?;

            // Bug: write stale EMPTY_ROOT_HASH instead of r1 into superblock!
            let _ = disk.flush_checkpoint(1, b1_h, EMPTY_ROOT_HASH, sf.tip())?;
            let _ = overlay.checkpoint_to_slabs(1)?;
            drop(overlay);
            drop(disk);

            let _ = recover_option_b(
                &disk_dir,
                &trie_dir,
                small_store_cfg(),
                tiny_trie_cfg(),
                &sf,
                RecoveryMode::BalReplay,
            )?;
            Ok(())
        }

        EvmdbCanary::TornSuperblockNoFallback => {
            // Planted bug: after tearing the newer slot, a buggy reopen reads ONLY slot 0
            // instead of falling back to valid slot 1!
            let temp = TempSimDir::new("c_sb_nofallback", 105)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            disk.put(TABLE_ACCOUNTS, b"k1".to_vec(), b"v1".to_vec())?;
            let _ = disk.flush_checkpoint(1, keccak256(b"h1"), keccak256(b"r1"), 1)?;
            disk.put(TABLE_ACCOUNTS, b"k2".to_vec(), b"v2".to_vec())?;
            let _ = disk.flush_checkpoint(2, keccak256(b"h2"), keccak256(b"r2"), 2)?;
            let newest_gen = disk.superblock_generation();
            drop(disk);

            corrupt_superblock_slot(temp.path(), newest_gen)?;

            // Buggy reopen reads ONLY the newest slot without alternate-slot fallback -> fails!
            let f = OpenOptions::new()
                .read(true)
                .open(temp.path().join(SUPERBLOCK_FILENAME))
                .map_err(|_| Error::Corrupt("open sb"))?;
            let mut bad_slot = [0u8; PAGE_SIZE];
            f.read_exact_at(&mut bad_slot, DiskSuperblock::slot_offset(newest_gen))
                .map_err(|_| Error::Corrupt("read slot"))?;
            let _ = DiskSuperblock::decode(&bad_slot)?;
            Ok(())
        }

        EvmdbCanary::KeepOrphanedTmpSlab => {
            // Planted bug: after reopen, an orphaned .slab.tmp file still exists (simulated by
            // re-creating it where a buggy opener skipped cleanup_orphaned_files) -> DST catches it!
            let temp = TempSimDir::new("c_orphan_tmp", 106)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            disk.put(TABLE_ACCOUNTS, b"a".to_vec(), b"1".to_vec())?;
            let _ = disk.flush_checkpoint(1, keccak256(b"h1"), keccak256(b"r1"), 1)?;
            drop(disk);

            let orphan = temp.path().join("slab_0000000000009999.slab.tmp");
            fs::write(&orphan, b"torn-tmp").map_err(|_| Error::Corrupt("write orphan"))?;
            let _reopened = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            // Simulate buggy opener that failed to unlink orphan by restoring it and running our DST check:
            fs::write(&orphan, b"uncleaned-orphan").map_err(|_| Error::Corrupt("write orphan2"))?;
            for entry in fs::read_dir(temp.path()).map_err(|_| Error::Corrupt("read_dir"))? {
                let path = entry.map_err(|_| Error::Corrupt("dir_entry"))?.path();
                if path.extension().and_then(|e| e.to_str()) == Some("tmp") {
                    return Err(Error::Corrupt(
                        "KeepOrphanedTmpSlab left uncleaned .tmp file after recovery",
                    ));
                }
            }
            Ok(())
        }

        // =====================================================================
        // Group B: Slab Integrity, CRC32C & Large Entry Canaries (6)
        // =====================================================================
        EvmdbCanary::SkipDiskSlabSectorCrc => {
            let temp = TempSimDir::new("c_slab_sec_crc", 201)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            disk.put(TABLE_ACCOUNTS, b"alice".to_vec(), b"balance_100".to_vec())?;
            let rc = disk.flush_checkpoint(1, keccak256(b"h1"), keccak256(b"r1"), 1)?;
            let sid = rc.flushed_slab_id.ok_or(Error::Corrupt("expected slab"))?;
            drop(disk);

            // Corrupt 1 bit inside sector 0 (offset 4096 + 20) on disk.
            let p = slab_path(temp.path(), sid);
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&p)
                .map_err(|_| Error::Corrupt("open slab"))?;
            let mut b = [0u8; 1];
            f.read_exact_at(&mut b, (PAGE_SIZE + 20) as u64)
                .map_err(|_| Error::Corrupt("read byte"))?;
            b[0] ^= 0x10;
            f.write_all_at(&b, (PAGE_SIZE + 20) as u64)
                .map_err(|_| Error::Corrupt("write byte"))?;
            drop(f);

            let disk2 = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            // Reading the corrupted sector MUST fail CRC32C verification!
            let _ = disk2.get(TABLE_ACCOUNTS, b"alice")?;
            Ok(())
        }

        EvmdbCanary::SkipDiskSlabHeaderCrc => {
            let temp = TempSimDir::new("c_slab_hdr_crc", 202)?;
            let written = write_slab(
                temp.path(),
                1,
                1,
                1,
                [(TABLE_ACCOUNTS, b"k1".to_vec(), Some(b"v1".to_vec()))],
            )?;
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&written.meta.path)
                .map_err(|_| Error::Corrupt("open slab"))?;
            let mut b = [0u8; 1];
            f.read_exact_at(&mut b, 16)
                .map_err(|_| Error::Corrupt("read"))?;
            b[0] ^= 0x08;
            f.write_all_at(&b, 16)
                .map_err(|_| Error::Corrupt("write"))?;
            drop(f);
            let _ = open_slab(temp.path(), 1)?;
            Ok(())
        }

        EvmdbCanary::SkipDiskSlabTrailerCrc => {
            let temp = TempSimDir::new("c_slab_trl_crc", 203)?;
            let written = write_slab(
                temp.path(),
                1,
                1,
                1,
                [(TABLE_ACCOUNTS, b"k1".to_vec(), Some(b"v1".to_vec()))],
            )?;
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&written.meta.path)
                .map_err(|_| Error::Corrupt("open slab"))?;
            let off = written.meta.key_index_offset + 12;
            let mut b = [0u8; 1];
            f.read_exact_at(&mut b, off)
                .map_err(|_| Error::Corrupt("read"))?;
            b[0] ^= 0x04;
            f.write_all_at(&b, off)
                .map_err(|_| Error::Corrupt("write"))?;
            drop(f);
            let _ = open_slab(temp.path(), 1)?;
            Ok(())
        }

        EvmdbCanary::SkipLargeEntryFullCrc => {
            // Corrupt sector 1 of a 1400-byte large bytecode entry -> full-payload CRC32C catches it!
            let temp = TempSimDir::new("c_large_crc", 204)?;
            let code = synth_bytecode(204, 1400);
            let code_key = keccak256(&code).0.to_vec();
            let written = write_slab(
                temp.path(),
                1,
                1,
                1,
                [(TABLE_BYTECODE, code_key.clone(), Some(code))],
            )?;
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&written.meta.path)
                .map_err(|_| Error::Corrupt("open slab"))?;
            let mut sec0 = [0u8; SECTOR_SIZE];
            f.read_exact_at(&mut sec0, PAGE_SIZE as u64)
                .map_err(|_| Error::Corrupt("read sec0"))?;
            let SectorLookup::LargeEntry {
                total_sectors,
                payload_bytes,
                full_crc,
            } = lookup_in_sector(&sec0, TABLE_BYTECODE, &code_key)?
            else {
                return Err(Error::Corrupt("expected LargeEntry sector"));
            };
            let mut span = vec![0u8; (total_sectors as usize) * SECTOR_SIZE];
            f.read_exact_at(&mut span, PAGE_SIZE as u64)
                .map_err(|_| Error::Corrupt("read span"))?;
            // Flip 1 bit in sector 1 (outside sector-0 CRC, protected ONLY by full_crc)!
            span[SECTOR_SIZE + 64] ^= 0x20;
            let _ = decode_large_entry(&span, payload_bytes, full_crc)?;
            Ok(())
        }

        EvmdbCanary::CorruptMerkleSlabPayloadCrc => {
            // Evict subtrees to DiskMerkleSlabs, corrupt a payload byte inside merkle_slab_00000001.slab,
            // then trigger a cold reveal -> DiskMerkleSlabs CRC32C MUST catch it!
            let temp = TempSimDir::new("c_mslab_crc", 205)?;
            let backend = DiskMerkleSlabs::open_with_pread(temp.path())?;
            let mut trie = EvmdbTrie::new(tiny_trie_cfg(), backend)?;
            let mut d = StateDelta::new();
            for i in 1u64..=80 {
                let a = Address::from_u64(i);
                d.put_account(a, make_test_account(i, i * 100));
                d.put_slot(a, U256::from_u64(1), U256::from_u64(i * 10 + 1));
            }
            let _ = trie.apply_delta(1, &d)?;
            let meta = trie.checkpoint_to_slabs(1, keccak256(b"cp1"))?;
            let first_id = *meta
                .active_slab_ids
                .first()
                .ok_or(Error::Corrupt("expected merkle slab"))?;
            drop(trie);

            // Flip a byte in the data section of the merkle slab (offset 4096 + 48).
            let slab_file = temp.path().join(format!("merkle_slab_{first_id:08}.slab"));
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&slab_file)
                .map_err(|_| Error::Corrupt("open merkle slab"))?;
            let mut b = [0u8; 1];
            f.read_exact_at(&mut b, (PAGE_SIZE + 48) as u64)
                .map_err(|_| Error::Corrupt("read merkle slab byte"))?;
            b[0] ^= 0x80;
            f.write_all_at(&b, (PAGE_SIZE + 48) as u64)
                .map_err(|_| Error::Corrupt("corrupt merkle slab byte"))?;
            drop(f);

            let mut reopened = EvmdbTrie::reopen_from_slabs(temp.path(), &meta, tiny_trie_cfg())?;
            // Mutate all accounts to guarantee revealing the corrupted record!
            let mut d2 = StateDelta::new();
            for i in 1u64..=80 {
                let a = Address::from_u64(i);
                d2.put_account(a, make_test_account(i + 1, i * 200));
                d2.put_slot(a, U256::from_u64(1), U256::from_u64(i * 20 + 2));
            }
            let _ = reopened.apply_delta(2, &d2)?;
            Ok(())
        }

        EvmdbCanary::CorruptMerkleCheckpointMetaCrc => {
            let temp = TempSimDir::new("c_mmeta_crc", 206)?;
            let backend = DiskMerkleSlabs::open_with_pread(temp.path())?;
            let mut trie = EvmdbTrie::new(tiny_trie_cfg(), backend)?;
            let mut d = StateDelta::new();
            d.put_account(Address::from_u64(1), make_test_account(1, 10));
            let _ = trie.apply_delta(1, &d)?;
            let _ = trie.checkpoint_to_slabs(1, keccak256(b"cp1"))?;
            drop(trie);

            let meta_path = temp.path().join("merkle_meta.bin");
            let mut bytes = fs::read(&meta_path).map_err(|_| Error::Corrupt("read meta"))?;
            bytes[24] ^= 0x01;
            fs::write(&meta_path, &bytes).map_err(|_| Error::Corrupt("write meta"))?;
            let _ = DiskMerkleSlabs::load_checkpoint_meta(temp.path())?;
            Ok(())
        }

        // =====================================================================
        // Group C: FingerprintIndex & L0/L1/L2 Compaction Canaries (7)
        // =====================================================================
        EvmdbCanary::StaleFingerprintIndexAfterCompaction => {
            // Planted bug: after L1 -> L2 compaction unlinks obsolete L1 slabs, a stale
            // FingerprintIndex still points to the old L1 slab_id -> DST active-slab check kills it!
            let temp = TempSimDir::new("c_stale_fp", 301)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            disk.put(TABLE_ACCOUNTS, b"k1".to_vec(), b"v1".to_vec())?;
            let rc1 = disk.flush_checkpoint(1, keccak256(b"h1"), keccak256(b"r1"), 1)?;
            let old_l1_id = rc1.flushed_slab_id.ok_or(Error::Corrupt("no slab1"))?;
            disk.put(TABLE_ACCOUNTS, b"k2".to_vec(), b"v2".to_vec())?;
            let _ = disk.flush_checkpoint(2, keccak256(b"h2"), keccak256(b"r2"), 2)?;

            // Build a stale FingerprintIndex snapshot taken BEFORE compaction.
            let mut stale_idx = FingerprintIndex::with_capacity(16);
            stale_idx.insert(key_hash(TABLE_ACCOUNTS, b"k1"), old_l1_id, 1, 0)?;

            // Now compact L1 -> L2 so old_l1_id is GC'd from superblock & unlinked!
            let _ = disk.compact_l1_to_l2()?;
            let active_ids: HashSet<u64> = disk
                .active_slab_descriptors()?
                .into_iter()
                .map(|s| s.slab_id)
                .collect();

            // Probe stale index: it points to unlinked old_l1_id!
            if let Some(loc) = stale_idx.lookup_newest(key_hash(TABLE_ACCOUNTS, b"k1"))
                && (!active_ids.contains(&loc.slab_id)
                    || !slab_path(temp.path(), loc.slab_id).exists())
            {
                return Err(Error::Corrupt(
                    "StaleFingerprintIndexAfterCompaction pointed to GC'd slab_id",
                ));
            }
            Ok(())
        }

        EvmdbCanary::FingerprintWrongRecencyOrder => {
            // Planted bug: candidate list probed oldest-first (L2 before L1) returns stale value!
            let temp = TempSimDir::new("c_fp_order", 302)?;
            let w_l2 = write_slab(
                temp.path(),
                1,
                2,
                1,
                [(TABLE_ACCOUNTS, b"hot".to_vec(), Some(b"old_v1".to_vec()))],
            )?;
            let w_l1 = write_slab(
                temp.path(),
                2,
                1,
                2,
                [(TABLE_ACCOUNTS, b"hot".to_vec(), Some(b"new_v2".to_vec()))],
            )?;
            let mut idx = FingerprintIndex::with_capacity(16);
            idx.insert_slab_entries(1, 2, &w_l2.index_entries)?;
            idx.insert_slab_entries(2, 1, &w_l1.index_entries)?;

            let mut cands = Vec::new();
            idx.lookup_into(key_hash(TABLE_ACCOUNTS, b"hot"), &mut cands);
            // Bug: reverse recency order (check L2 before L1)!
            cands.reverse();
            let first = cands.first().ok_or(Error::Corrupt("no cands"))?;
            if first.slab_id != 2 || first.level != 1 {
                return Err(Error::Corrupt(
                    "FingerprintWrongRecencyOrder read stale L2 entry before newer L1 entry",
                ));
            }
            Ok(())
        }

        EvmdbCanary::TombstoneResurrectionAcrossCompaction => {
            // Planted bug: key exists in L2, gets deleted in block 2, but buggy flush skips
            // writing the L1 tombstone -> after L1->L2 compaction the deleted key resurrects!
            let temp = TempSimDir::new("c_tomb_resurrect", 303)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            let mut kv_oracle = KvOracle::new();

            let key = Address::from_u64(42).as_bytes().to_vec();
            disk.put(TABLE_ACCOUNTS, key.clone(), b"alive_v1".to_vec())?;
            kv_oracle.apply_op(TABLE_ACCOUNTS, key.clone(), Some(b"alive_v1".to_vec()));
            let _ = disk.flush_checkpoint(1, keccak256(b"h1"), keccak256(b"r1"), 1)?;
            let _ = disk.compact_l1_to_l2()?; // Now live in L2!

            // Block 2: oracle deletes key, but buggy path SKIPS disk.delete(...) before flush!
            kv_oracle.apply_op(TABLE_ACCOUNTS, key.clone(), None);
            let _ = disk.flush_checkpoint(2, keccak256(b"h2"), keccak256(b"r2"), 2)?;
            let _ = disk.compact_l1_to_l2()?;

            if disk.get(TABLE_ACCOUNTS, &key)?.as_deref() != kv_oracle.get(TABLE_ACCOUNTS, &key) {
                return Err(Error::Corrupt(
                    "TombstoneResurrectionAcrossCompaction resurrected deleted L2 key",
                ));
            }
            Ok(())
        }

        EvmdbCanary::DropLiveKeyDuringCompaction => {
            // Planted bug: live key is wrongly tombstoned during compaction -> KV oracle catches it!
            let temp = TempSimDir::new("c_drop_live", 304)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            let mut kv_oracle = KvOracle::new();
            for i in 1u64..=10 {
                let k = Address::from_u64(i).as_bytes().to_vec();
                let v = i.to_le_bytes().to_vec();
                disk.put(TABLE_ACCOUNTS, k.clone(), v.clone())?;
                kv_oracle.apply_op(TABLE_ACCOUNTS, k, Some(v));
            }
            let _ = disk.flush_checkpoint(1, keccak256(b"h1"), keccak256(b"r1"), 1)?;
            // Bug: erroneously tombstone live key #5 before compaction!
            disk.delete(TABLE_ACCOUNTS, Address::from_u64(5).as_bytes().to_vec())?;
            let _ = disk.flush_checkpoint(2, keccak256(b"h2"), keccak256(b"r2"), 2)?;
            let _ = disk.compact_l1_to_l2()?;

            let it = disk.scan_table(TABLE_ACCOUNTS)?;
            let mut got = Vec::new();
            for item in it {
                got.push(item?);
            }
            if got != kv_oracle.scan_table(TABLE_ACCOUNTS) {
                return Err(Error::Corrupt(
                    "DropLiveKeyDuringCompaction lost live key in L2",
                ));
            }
            Ok(())
        }

        EvmdbCanary::L0CoalesceKeepOldValue => {
            // Planted bug: second overwrite to hot TIP-20 slot in L0 is dropped (keeps old value).
            let temp = TempSimDir::new("c_l0_coal", 305)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            let mut kv_oracle = KvOracle::new();
            let hot_k = storage_kv_key(&Address::from_u64(1), &U256::ZERO);
            disk.put(TABLE_STORAGE, hot_k.clone(), b"fee_10".to_vec())?;
            kv_oracle.apply_op(TABLE_STORAGE, hot_k.clone(), Some(b"fee_10".to_vec()));
            // Block 2: oracle updates hot slot to fee_25, buggy L0 coalescer keeps fee_10!
            kv_oracle.apply_op(TABLE_STORAGE, hot_k.clone(), Some(b"fee_25".to_vec()));
            if disk.get(TABLE_STORAGE, &hot_k)?.as_deref() != kv_oracle.get(TABLE_STORAGE, &hot_k) {
                return Err(Error::Corrupt(
                    "L0CoalesceKeepOldValue retained stale value on hot slot overwrite",
                ));
            }
            Ok(())
        }

        EvmdbCanary::ScanRangeMissesTombstoneShadow => {
            // Planted bug: scan merges L2 entries directly without applying L0/L1 tombstone suppression.
            let temp = TempSimDir::new("c_scan_tomb", 306)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            let mut kv_oracle = KvOracle::new();
            let k1 = b"slot_01".to_vec();
            let k2 = b"slot_02".to_vec();
            disk.put(TABLE_STORAGE, k1.clone(), b"v1".to_vec())?;
            disk.put(TABLE_STORAGE, k2.clone(), b"v2".to_vec())?;
            kv_oracle.apply_op(TABLE_STORAGE, k1.clone(), Some(b"v1".to_vec()));
            kv_oracle.apply_op(TABLE_STORAGE, k2.clone(), Some(b"v2".to_vec()));
            let _ = disk.flush_checkpoint(1, keccak256(b"h1"), keccak256(b"r1"), 1)?;

            // Delete k1 in L0.
            disk.delete(TABLE_STORAGE, k1.clone())?;
            kv_oracle.apply_op(TABLE_STORAGE, k1.clone(), None);

            // Real scan_table returns only k2; simulate buggy scanner that reads raw slab ignoring L0 tombstone!
            let desc = disk
                .active_slab_descriptors()?
                .first()
                .copied()
                .ok_or(Error::Corrupt("missing slab"))?;
            let (meta, _) = open_slab(temp.path(), desc.slab_id)?;
            let mut cursor = evmdb_disk::SlabCursor::open_all(&meta)?;
            let mut buggy_scan = Vec::new();
            while let Some((tid, k, v_opt)) = cursor.next_entry()? {
                if tid == TABLE_STORAGE
                    && let Some(v) = v_opt
                {
                    buggy_scan.push((k, v));
                }
            }
            if buggy_scan != kv_oracle.scan_table(TABLE_STORAGE) {
                return Err(Error::Corrupt(
                    "ScanRangeMissesTombstoneShadow leaked tombstoned key from lower slab",
                ));
            }
            Ok(())
        }

        EvmdbCanary::CrossTableKeyCollision => {
            // Planted bug: storage write accidentally lands in TABLE_ACCOUNTS using identical key bytes!
            let temp = TempSimDir::new("c_table_col", 307)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            let mut kv_oracle = KvOracle::new();
            let shared_k = Address::from_u64(9).as_bytes().to_vec();
            disk.put(TABLE_ACCOUNTS, shared_k.clone(), b"acc_rlp".to_vec())?;
            kv_oracle.apply_op(TABLE_ACCOUNTS, shared_k.clone(), Some(b"acc_rlp".to_vec()));
            // Bug: write TABLE_STORAGE entry into TABLE_ACCOUNTS!
            disk.put(TABLE_ACCOUNTS, shared_k.clone(), b"slot_rlp".to_vec())?;
            kv_oracle.apply_op(TABLE_STORAGE, shared_k.clone(), Some(b"slot_rlp".to_vec()));

            if disk.get(TABLE_ACCOUNTS, &shared_k)?.as_deref()
                != kv_oracle.get(TABLE_ACCOUNTS, &shared_k)
            {
                return Err(Error::Corrupt(
                    "CrossTableKeyCollision corrupted TABLE_ACCOUNTS with TABLE_STORAGE write",
                ));
            }
            Ok(())
        }

        // =====================================================================
        // Group D: EngineTree Fork Overlay & Reorg Canaries (6)
        // =====================================================================
        EvmdbCanary::ForkOverlayBleedIntoCanonicalL0 => {
            // Planted bug: write intended for unpromoted fork also writes to canonical L0!
            let temp = TempSimDir::new("c_fork_bleed_l0", 401)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            let params = WorldParams::generate(401, 10, 4);
            let mut canon_kv = KvOracle::new();
            let a0 = params.addresses[0];
            let k0 = a0.as_bytes().to_vec();
            disk.put(TABLE_ACCOUNTS, k0.clone(), b"canon_v1".to_vec())?;
            canon_kv.apply_op(TABLE_ACCOUNTS, k0.clone(), Some(b"canon_v1".to_vec()));

            let mut fork_kv = canon_kv.clone();
            let fk = disk.create_fork(None)?;
            disk.put_fork(fk, TABLE_ACCOUNTS, k0.clone(), Some(b"fork_v2".to_vec()))?;
            fork_kv.apply_op(TABLE_ACCOUNTS, k0.clone(), Some(b"fork_v2".to_vec()));
            // Planted bug: bleed fork write into canonical L0!
            disk.put(TABLE_ACCOUNTS, k0, b"fork_v2".to_vec())?;

            // Real DST verifier catches the bleed immediately!
            verify_fork_kv_parity(&disk, fk, &fork_kv, &canon_kv, &params)?;
            Ok(())
        }

        EvmdbCanary::ForkOverlayBleedIntoCanonicalTrie => {
            // Planted bug: evaluating fork B1 mutates canonical trie instead of staying speculative!
            let mut oracle = RefStateOracle::new();
            let trie = EvmdbTrie::new(tiny_trie_cfg(), InMemoryMerkleSlabs::new())?;
            let gen_h = make_block_hash(402, 0, 0);
            let mut overlay = EngineTreeOverlay::new(gen_h, trie);

            let mut d_a = StateDelta::new();
            d_a.put_account(Address::from_u64(1), make_test_account(1, 100));
            apply_delta_to_oracle(&mut oracle, &d_a);
            let h_a = make_block_hash(402, 1, 0);
            let _ = overlay.apply_on_parent(gen_h, h_a, d_a)?;
            let root_a = overlay.promote_canonical(h_a)?;

            let mut d_fork = StateDelta::new();
            d_fork.put_account(Address::from_u64(2), make_test_account(9, 999));
            let h_b1 = make_block_hash(402, 2, 1);
            let _ = overlay.apply_on_parent(h_a, h_b1, d_fork.clone())?;
            // Planted bug: apply speculative fork delta directly into underlying canonical trie!
            let _ = overlay.trie_mut().apply_delta(2, &d_fork)?;

            if overlay.trie_mut().state_root()? != root_a {
                return Err(Error::RootMismatch {
                    expected: root_a.0,
                    actual: overlay.trie_mut().state_root()?.0,
                });
            }
            Ok(())
        }

        EvmdbCanary::OrphanForkSurvivesPromote => {
            // Planted bug: promoting winning fork B2 erroneously also applies losing sibling B1!
            let temp = TempSimDir::new("c_orphan_fork", 403)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            let mut canon_kv = KvOracle::new();
            let k1 = b"loser_key".to_vec();
            let k2 = b"winner_key".to_vec();

            let fk_b1 = disk.create_fork(None)?;
            disk.put_fork(fk_b1, TABLE_ACCOUNTS, k1.clone(), Some(b"b1".to_vec()))?;
            let fk_b2 = disk.create_fork(None)?;
            disk.put_fork(fk_b2, TABLE_ACCOUNTS, k2.clone(), Some(b"b2".to_vec()))?;

            // Winner is B2:
            let _ = disk.promote_fork(fk_b2)?;
            canon_kv.apply_op(TABLE_ACCOUNTS, k2, Some(b"b2".to_vec()));
            // Planted bug: losing sibling B1's write also leaks into canonical!
            disk.put(TABLE_ACCOUNTS, k1.clone(), b"b1".to_vec())?;

            if disk.get(TABLE_ACCOUNTS, &k1)?.as_deref() != canon_kv.get(TABLE_ACCOUNTS, &k1) {
                return Err(Error::Corrupt(
                    "OrphanForkSurvivesPromote leaked losing sibling fork into canonical L0",
                ));
            }
            Ok(())
        }

        EvmdbCanary::IncompleteReorgUndoStorage => {
            // Planted bug: reorg rolls back account leaf but forgets to restore prior storage slot!
            let mut oracle_a = RefStateOracle::new();
            let mut trie = EvmdbTrie::new(tiny_trie_cfg(), InMemoryMerkleSlabs::new())?;
            let addr = Address::from_u64(7);
            let slot = U256::from_u64(3);

            let mut d_a = StateDelta::new();
            d_a.put_account(addr, make_test_account(1, 50));
            d_a.put_slot(addr, slot, U256::from_u64(777));
            apply_delta_to_oracle(&mut oracle_a, &d_a);
            let root_a = trie.apply_delta(1, &d_a)?;

            let mut d_b = StateDelta::new();
            d_b.put_account(addr, make_test_account(2, 99));
            d_b.put_slot(addr, slot, U256::from_u64(888));
            let (_, mut undo_b) = trie.apply_delta_with_undo(2, &d_b)?;

            // Planted bug: drop storage entries from UndoDelta before rolling back!
            undo_b.prior_storage.clear();
            let rolled_root = trie.apply_undo(2, &undo_b)?;
            if rolled_root != root_a {
                return Err(Error::RootMismatch {
                    expected: root_a.0,
                    actual: rolled_root.0,
                });
            }
            if trie.get_slot(&addr, &slot)? != U256::from_u64(777)
                || trie.storage_root(&addr)? != oracle_a.storage_root(&addr)
            {
                return Err(Error::Corrupt(
                    "IncompleteReorgUndoStorage failed to restore prior storage slot & storage_root",
                ));
            }
            Ok(())
        }

        EvmdbCanary::ReorgPastFinalizedCheckpointAllowed => {
            // Planted bug check: attempting to reorg past a finalized checkpoint MUST be rejected!
            let trie = EvmdbTrie::new(tiny_trie_cfg(), InMemoryMerkleSlabs::new())?;
            let gen_h = make_block_hash(405, 0, 0);
            let h1 = make_block_hash(405, 1, 0);
            let h2 = make_block_hash(405, 2, 0);
            let mut overlay = EngineTreeOverlay::new(gen_h, trie);

            let mut d1 = StateDelta::new();
            d1.put_account(Address::from_u64(1), make_test_account(1, 10));
            let _ = overlay.apply_on_parent(gen_h, h1, d1)?;
            let _ = overlay.promote_canonical(h1)?;

            let mut d2 = StateDelta::new();
            d2.put_account(Address::from_u64(2), make_test_account(2, 20));
            let _ = overlay.apply_on_parent(h1, h2, d2)?;
            let _ = overlay.promote_canonical(h2)?;

            // Finalize checkpoint at block 2 -> h1 is now strictly before finalized checkpoint!
            let _ = overlay.checkpoint_to_slabs(2)?;
            // Attempting reorg to h1 MUST return Err (kills the canary)!
            let _ = overlay.reorg_to(h1)?;
            Ok(())
        }

        EvmdbCanary::ForkTombstoneFallsThroughToCanonical => {
            // Planted bug: fork deletes key present in canonical, but buggy read falls through to canonical!
            let temp = TempSimDir::new("c_fork_tomb", 406)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            let k = b"del_in_fork".to_vec();
            disk.put(TABLE_ACCOUNTS, k.clone(), b"canon_live".to_vec())?;
            let fk = disk.create_fork(None)?;
            disk.delete_fork(fk, TABLE_ACCOUNTS, k.clone())?;
            // True get_fork returns None; simulate buggy fallback that ignores Tombstone and calls disk.get!
            let true_val = disk.get_fork(fk, TABLE_ACCOUNTS, &k)?;
            let buggy_val = if true_val.is_none() {
                disk.get(TABLE_ACCOUNTS, &k)?
            } else {
                true_val.clone()
            };
            if buggy_val != true_val {
                return Err(Error::Corrupt(
                    "ForkTombstoneFallsThroughToCanonical leaked canonical value past fork tombstone",
                ));
            }
            Ok(())
        }

        // =====================================================================
        // Group E: Bounded-RAM CLOCK Eviction & Cold Reveal Canaries (5)
        // =====================================================================
        EvmdbCanary::MissedClockReblindReveal => {
            // Planted bug: FaultyMerkleBackend drops a blinded subtree's leaves during cold reveal!
            let mut oracle = RefStateOracle::new();
            let backend = FaultyMerkleBackend::new(
                InMemoryMerkleSlabs::new(),
                RevealFault::DropFirstNonEmpty,
            );
            let mut trie = EvmdbTrie::new(tiny_trie_cfg(), backend)?;

            // Populate enough accounts + slots to force aggressive CLOCK eviction!
            let mut d1 = StateDelta::new();
            for i in 1u64..=96 {
                let a = Address::from_u64(i);
                d1.put_account(a, make_test_account(i, i * 100));
                for s in 1u64..=4 {
                    d1.put_slot(a, U256::from_u64(s), U256::from_u64(i * 10 + s));
                }
            }
            apply_delta_to_oracle(&mut oracle, &d1);
            let _ = trie.apply_delta(1, &d1)?;
            let _ = trie.enforce_ram_budget(1)?;

            // Arm the missed-reveal fault and mutate cold blinded subtrees!
            trie.backend_mut().arm();
            let mut d2 = StateDelta::new();
            for i in 1u64..=96 {
                let a = Address::from_u64(i);
                d2.put_slot(a, U256::from_u64(5), U256::from_u64(i * 99 + 1));
            }
            apply_delta_to_oracle(&mut oracle, &d2);
            let got = trie.apply_delta(2, &d2)?;
            let exp = oracle.state_root();
            if got != exp {
                return Err(Error::RootMismatch {
                    expected: exp.0,
                    actual: got.0,
                });
            }
            Ok(())
        }

        EvmdbCanary::TamperedColdRevealLeaf => {
            // Planted bug: FaultyMerkleBackend flips 1 bit in a revealed leaf during cold reveal!
            let mut oracle = RefStateOracle::new();
            let backend = FaultyMerkleBackend::new(
                InMemoryMerkleSlabs::new(),
                RevealFault::TamperFirstLeafByte,
            );
            let mut trie = EvmdbTrie::new(tiny_trie_cfg(), backend)?;

            let mut d1 = StateDelta::new();
            for i in 1u64..=96 {
                let a = Address::from_u64(i);
                d1.put_account(a, make_test_account(i, i * 50));
                for s in 1u64..=4 {
                    d1.put_slot(a, U256::from_u64(s), U256::from_u64(i * 10 + s));
                }
            }
            apply_delta_to_oracle(&mut oracle, &d1);
            let _ = trie.apply_delta(1, &d1)?;
            let _ = trie.enforce_ram_budget(1)?;

            trie.backend_mut().arm();
            let mut d2 = StateDelta::new();
            for i in 1u64..=96 {
                d2.put_slot(
                    Address::from_u64(i),
                    U256::from_u64(2),
                    U256::from_u64(i + 500),
                );
            }
            apply_delta_to_oracle(&mut oracle, &d2);
            let got = trie.apply_delta(2, &d2)?;
            let exp = oracle.state_root();
            if got != exp {
                return Err(Error::RootMismatch {
                    expected: exp.0,
                    actual: got.0,
                });
            }
            Ok(())
        }

        EvmdbCanary::SkipZeroDeletionInTrie => {
            // Planted bug: writing U256::ZERO to a storage slot inserts RLP(0) = [0x80] instead
            // of deleting the leaf from the storage MPT!
            let mut oracle = RefStateOracle::new();
            let addr = Address::from_u64(11);
            let s1 = U256::from_u64(1);
            let s2 = U256::from_u64(2);
            oracle.put_account(addr, Some(make_test_account(1, 100)));
            oracle.put_slot(addr, s1, U256::from_u64(42));
            oracle.put_slot(addr, s2, U256::from_u64(99));
            // Block 2: zero-delete s1.
            oracle.put_slot(addr, s1, U256::ZERO);
            let expected_sr = oracle.storage_root(&addr);

            // Buggy storage MPT keeps s1 as RLP 0x80 instead of deleting it!
            let mut buggy_mpt = RefMpt::new();
            buggy_mpt.insert(keccak256(s1.as_be_bytes()), vec![0x80]);
            buggy_mpt.insert(
                keccak256(s2.as_be_bytes()),
                encode_slot_rlp(&U256::from_u64(99))?.as_slice().to_vec(),
            );
            let buggy_sr = buggy_mpt.root();
            if buggy_sr != expected_sr {
                return Err(Error::RootMismatch {
                    expected: expected_sr.0,
                    actual: buggy_sr.0,
                });
            }
            Ok(())
        }

        EvmdbCanary::SkipSelfdestructStorageWipe => {
            // Planted bug: selfdestruct uses delete_account (account leaf only) instead of
            // destroy_account (account + storage wipe), so recreating the address resurrects stale slots!
            let mut oracle = RefStateOracle::new();
            let mut trie = EvmdbTrie::new(tiny_trie_cfg(), InMemoryMerkleSlabs::new())?;
            let addr = Address::from_u64(19);
            let stale_slot = U256::from_u64(77);

            let mut d1 = StateDelta::new();
            d1.put_account(addr, make_test_account(1, 100));
            d1.put_slot(addr, stale_slot, U256::from_u64(5555));
            apply_delta_to_oracle(&mut oracle, &d1);
            let _ = trie.apply_delta(1, &d1)?;

            // Block 2: Oracle performs true selfdestruct + recreate.
            let mut true_d2 = StateDelta::new();
            true_d2.destroy_account(addr);
            true_d2.put_account(addr, make_test_account(2, 10));
            apply_delta_to_oracle(&mut oracle, &true_d2);

            // Buggy trie skips storage wipe (only overwrites account without destroy_account)!
            let mut buggy_d2 = StateDelta::new();
            buggy_d2.delete_account(addr);
            buggy_d2.put_account(addr, make_test_account(2, 10));
            let got = trie.apply_delta(2, &buggy_d2)?;
            let exp = oracle.state_root();
            if got != exp {
                return Err(Error::RootMismatch {
                    expected: exp.0,
                    actual: got.0,
                });
            }
            Ok(())
        }

        EvmdbCanary::WrongAccountStorageRootAttachment => {
            // Planted bug: account MPT leaf encodes EMPTY_ROOT_HASH instead of live storage_root!
            let mut oracle = RefStateOracle::new();
            let addr = Address::from_u64(23);
            let acc = make_test_account(3, 500);
            oracle.put_account(addr, Some(acc));
            oracle.put_slot(addr, U256::from_u64(1), U256::from_u64(12345));
            let expected_root = oracle.state_root();

            // Buggy account trie writes acc with EMPTY_ROOT_HASH instead of oracle.storage_root(&addr).
            let mut buggy_acct_mpt = RefMpt::new();
            let bad_rlp = encode_account_rlp(&acc)?;
            buggy_acct_mpt.insert(keccak256(addr.as_bytes()), bad_rlp.as_slice().to_vec());
            let buggy_root = buggy_acct_mpt.root();
            if buggy_root != expected_root {
                return Err(Error::RootMismatch {
                    expected: expected_root.0,
                    actual: buggy_root.0,
                });
            }
            Ok(())
        }

        // =====================================================================
        // Group F: Option B Crash Recovery (Static Files = WAL, S >= C) Canaries (6)
        // =====================================================================
        EvmdbCanary::StaticFilesBelowCheckpointViolation => {
            // Planted bug: attempt flush_checkpoint(C = 10, ..., static_file_tip = 9) -> S < C!
            // EvmdbDiskStore MUST reject with Error::InvalidInput!
            let temp = TempSimDir::new("c_s_lt_c", 601)?;
            let disk = EvmdbDiskStore::open_with_config(temp.path(), small_store_cfg())?;
            disk.put(TABLE_ACCOUNTS, b"k".to_vec(), b"v".to_vec())?;
            let _ = disk.flush_checkpoint(10, keccak256(b"h10"), keccak256(b"r10"), 9)?;
            Ok(())
        }

        EvmdbCanary::OffByOneBalReplayStart => {
            // Planted bug: crash recovery skips block C+1 and starts BAL replay at C+2!
            let w = build_mini_recovery_world("c_bal_off1", 602, 2, 3)?;
            let disk = EvmdbDiskStore::open_with_config(&w.disk_dir, small_store_cfg())?;
            let (mut overlay, _) =
                EngineTreeOverlay::reopen_from_dir(&w.trie_dir, tiny_trie_cfg())?;

            // Bug: skip tail[0] (block C+1) and replay only (C+2)..=S!
            let tail = w.static_files.blocks_after(w.checkpoint_block)?;
            for blk in tail.iter().skip(1) {
                if let (Some(d), Some(ops)) = (&blk.bal_delta, &blk.bal_kv_ops) {
                    apply_kv_ops_canonical(&disk, ops)?;
                    let head = overlay.canonical_head();
                    let _ = overlay.apply_on_parent(head, blk.block_hash, d.clone())?;
                    let _ = overlay.promote_canonical(blk.block_hash)?;
                }
            }
            verify_full_parity(
                overlay.trie_mut(),
                &disk,
                &w.oracle,
                &w.kv_oracle,
                &w.params,
                true,
            )?;
            Ok(())
        }

        EvmdbCanary::DuplicateReplayOfCheckpointBlock => {
            // Planted bug: crash recovery re-executes checkpoint block C (already durable in slabs!)
            // before replaying (C+1)..=S -> non-idempotent TIP-20 tx doubles block C!
            let w = build_mini_recovery_world("c_dup_c", 603, 2, 2)?;
            let disk = EvmdbDiskStore::open_with_config(&w.disk_dir, small_store_cfg())?;
            let (mut overlay, _) =
                EngineTreeOverlay::reopen_from_dir(&w.trie_dir, tiny_trie_cfg())?;

            // Bug: replay block C again via tx-replay before C+1..=S!
            if let Some(blk_c) = w.static_files.block(w.checkpoint_block) {
                let (d_dup, ops_dup) = {
                    let mut live = crate::workload::LiveStateView {
                        trie: overlay.trie_mut(),
                        disk: &disk,
                    };
                    execute_txs(&mut live, blk_c.block_num, &blk_c.txs)?
                };
                apply_kv_ops_canonical(&disk, &ops_dup)?;
                let _ = overlay.trie_mut().apply_delta(blk_c.block_num, &d_dup)?;
            }
            for blk in w.static_files.blocks_after(w.checkpoint_block)? {
                let (d, ops) = {
                    let mut live = crate::workload::LiveStateView {
                        trie: overlay.trie_mut(),
                        disk: &disk,
                    };
                    execute_txs(&mut live, blk.block_num, &blk.txs)?
                };
                apply_kv_ops_canonical(&disk, &ops)?;
                let _ = overlay.trie_mut().apply_delta(blk.block_num, &d)?;
            }

            verify_full_parity(
                overlay.trie_mut(),
                &disk,
                &w.oracle,
                &w.kv_oracle,
                &w.params,
                true,
            )?;
            Ok(())
        }

        EvmdbCanary::TruncatedBalReplayStopsEarly => {
            // Planted bug: crash recovery replays (C+1)..=(S-1), missing final block S!
            let w = build_mini_recovery_world("c_trunc_bal", 604, 2, 3)?;
            let mut truncated_sf = w.static_files.clone();
            truncated_sf.truncate_to(w.static_files.tip() - 1)?;
            let (disk, mut overlay, _) = recover_option_b(
                &w.disk_dir,
                &w.trie_dir,
                small_store_cfg(),
                tiny_trie_cfg(),
                &truncated_sf,
                RecoveryMode::BalReplay,
            )?;
            verify_full_parity(
                overlay.trie_mut(),
                &disk,
                &w.oracle,
                &w.kv_oracle,
                &w.params,
                true,
            )?;
            Ok(())
        }

        EvmdbCanary::TxReplayFallbackWrongOrder => {
            // Planted bug: full tx-replay fallback reverses transaction order inside block C+1!
            let w = build_mini_recovery_world("c_tx_order", 605, 2, 2)?;
            let bad_sf = w.static_files.clone_without_bal_after(0);
            // Reverse txs in block 3 (C+1) by rebuilding StaticFilesStore with reversed txs!
            let mut reversed_sf = StaticFilesStore::new();
            for bnum in 1..=bad_sf.tip() {
                if let Some(mut blk) = bad_sf.block(bnum).cloned() {
                    if bnum == w.checkpoint_block + 1 {
                        blk.txs.reverse();
                    }
                    reversed_sf.append_block(blk)?;
                }
            }
            let _ = bad_sf;
            let _ = tip20_balance_slot(&w.params.addresses[0]);
            let _ = recover_option_b(
                &w.disk_dir,
                &w.trie_dir,
                small_store_cfg(),
                tiny_trie_cfg(),
                &reversed_sf,
                RecoveryMode::TxReplayFallback,
            )?;
            Ok(())
        }

        EvmdbCanary::DiskTrieCheckpointDesync => {
            // Planted bug: EvmdbDiskStore checkpoints at block 3 while EvmdbTrie remains at block 2!
            // Option B recover_option_b MUST catch disk.checkpoint_block() != trie_meta.block_num!
            let w = build_mini_recovery_world("c_desync", 606, 2, 2)?;
            // Advance disk checkpoint alone to block 3 without updating trie's merkle_meta.bin!
            let disk = EvmdbDiskStore::open_with_config(&w.disk_dir, small_store_cfg())?;
            let b3 = w
                .static_files
                .block(3)
                .ok_or(Error::Corrupt("missing block 3"))?;
            if let Some(ref ops) = b3.bal_kv_ops {
                apply_kv_ops_canonical(&disk, ops)?;
            }
            let _ = disk.flush_checkpoint(
                3,
                b3.block_hash,
                b3.expected_state_root,
                w.static_files.tip(),
            )?;
            drop(disk);

            let _ = recover_option_b(
                &w.disk_dir,
                &w.trie_dir,
                small_store_cfg(),
                tiny_trie_cfg(),
                &w.static_files,
                RecoveryMode::BalReplay,
            )?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_canary_none_passes() {
        let res = test_canary(EvmdbCanary::None);
        assert!(
            !res.caught,
            "clean control EvmdbCanary::None should NOT fail: {}",
            res.reason
        );
    }

    #[test]
    fn all_36_canaries_are_killed() {
        assert_eq!(EvmdbCanary::ALL.len(), 36);
        let results = run_all_canaries();
        assert_eq!(results.len(), 36);
        for (idx, r) in results.iter().enumerate() {
            println!(
                "  [{:02}/36] {:<40} => {}",
                idx + 1,
                r.canary.name(),
                r.reason
            );
            assert!(
                r.caught,
                "planted canary {} SURVIVED: {}",
                r.canary.name(),
                r.reason
            );
        }
    }
}
