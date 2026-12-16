use tempodb_mvcc::MvCanaries;
use tempodb_ndb::{NonceDbCanaries, ShardedNonceCanaries};
use tempodb_pages::SuperblockCanaries;
use tempodb_primitives::{BlockNum, Epoch, Error, ForkPolicy, PageId, Result};
use tempodb_r3::{Blake3Canaries, R3Canaries};

/// Planted fault canaries proving every state-machine invariant is actively enforced by DST.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Canary {
    None,
    // 1. SuperblockMachine
    SkipDataSync,
    ReuseActivePage,
    IgnoreSbCrc,
    // 2. WalMachine
    SkipMirrorHeal,
    IgnoreWalCrc,
    AcceptGapSeq,
    // 3. CompactionMachine & DeltaLayer
    SkipBarBackpressure,
    PublishBeforeSync,
    BrokenKeyFence,
    SkipEip6780Wipe,
    PruneDestroyEarly,
    QuadraticScan,
    // 4. ReadPipelineMachine
    BypassBloom,
    NoCoalesce,
    IgnorePageCrc,
    // 5. R3TrieMachine
    WrongHpPrefix,
    InlineThresholdBug,
    EvictDirtyNode,
    SkipEpochPin,
    SkipRevealHashCheck,
    // 6. NonceDbMachine
    LeaveTombstone,
    BreakShiftChain,
    SkipNdbReapTrie,
    SkipNdbCkSync,
    // 7. Static allocation invariant
    HotPathHeapAlloc,
    // 8. v2 MvMemory / Block-STM / TIP-2 / TIP-4
    SkipReadValidation,
    SkipRogueSloadMaterialize,
    DropDeltaFold,
    WrongLanePinning,
    // 9. v2 3-Tier L0/L1/L2 + TIP-5 Expiry + CompactDir
    BypassL1Bloom,
    SkipTip5ExpirySweep,
    CorruptL1BlockCrc,
    WrongCompactDirLookup,
    // 10. v2 ShardedNonceDb (T11Ring 2-phase & TIP-1 EpochDrop)
    EpochDropEarly,
    SkipShardedReplayCheck,
    BreakRingPtrOrder,
    // 11. v2 UnifiedCommitter (TIP-3a DelayedRoot & TIP-3b FlatBinaryBlake3)
    WrongBlake3LeafOrder,
    SkipBlake3ParentRehash,
    WrongDelayedRootLag,
    // 12. v2 512 B Sub-Page / Passthrough
    CorruptSubpageCrc,
}

impl Canary {
    /// All 25 v1 planted fault canaries.
    pub const V1_ALL: &'static [Canary] = &[
        Canary::SkipDataSync,
        Canary::ReuseActivePage,
        Canary::IgnoreSbCrc,
        Canary::SkipMirrorHeal,
        Canary::IgnoreWalCrc,
        Canary::AcceptGapSeq,
        Canary::SkipBarBackpressure,
        Canary::PublishBeforeSync,
        Canary::BrokenKeyFence,
        Canary::SkipEip6780Wipe,
        Canary::PruneDestroyEarly,
        Canary::QuadraticScan,
        Canary::BypassBloom,
        Canary::NoCoalesce,
        Canary::IgnorePageCrc,
        Canary::WrongHpPrefix,
        Canary::InlineThresholdBug,
        Canary::EvictDirtyNode,
        Canary::SkipEpochPin,
        Canary::SkipRevealHashCheck,
        Canary::LeaveTombstone,
        Canary::BreakShiftChain,
        Canary::SkipNdbReapTrie,
        Canary::SkipNdbCkSync,
        Canary::HotPathHeapAlloc,
    ];

    /// All 40 planted fault canaries (25 v1 + 15 v2).
    pub const ALL: &'static [Canary] = &[
        Canary::SkipDataSync,
        Canary::ReuseActivePage,
        Canary::IgnoreSbCrc,
        Canary::SkipMirrorHeal,
        Canary::IgnoreWalCrc,
        Canary::AcceptGapSeq,
        Canary::SkipBarBackpressure,
        Canary::PublishBeforeSync,
        Canary::BrokenKeyFence,
        Canary::SkipEip6780Wipe,
        Canary::PruneDestroyEarly,
        Canary::QuadraticScan,
        Canary::BypassBloom,
        Canary::NoCoalesce,
        Canary::IgnorePageCrc,
        Canary::WrongHpPrefix,
        Canary::InlineThresholdBug,
        Canary::EvictDirtyNode,
        Canary::SkipEpochPin,
        Canary::SkipRevealHashCheck,
        Canary::LeaveTombstone,
        Canary::BreakShiftChain,
        Canary::SkipNdbReapTrie,
        Canary::SkipNdbCkSync,
        Canary::HotPathHeapAlloc,
        // v2 canaries
        Canary::SkipReadValidation,
        Canary::SkipRogueSloadMaterialize,
        Canary::DropDeltaFold,
        Canary::WrongLanePinning,
        Canary::BypassL1Bloom,
        Canary::SkipTip5ExpirySweep,
        Canary::CorruptL1BlockCrc,
        Canary::WrongCompactDirLookup,
        Canary::EpochDropEarly,
        Canary::SkipShardedReplayCheck,
        Canary::BreakRingPtrOrder,
        Canary::WrongBlake3LeafOrder,
        Canary::SkipBlake3ParentRehash,
        Canary::WrongDelayedRootLag,
        Canary::CorruptSubpageCrc,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SkipDataSync => "skip-data-sync",
            Self::ReuseActivePage => "reuse-active-page",
            Self::IgnoreSbCrc => "ignore-sb-crc",
            Self::SkipMirrorHeal => "skip-mirror-heal",
            Self::IgnoreWalCrc => "ignore-wal-crc",
            Self::AcceptGapSeq => "accept-gap-seq",
            Self::SkipBarBackpressure => "skip-bar-backpressure",
            Self::PublishBeforeSync => "publish-before-sync",
            Self::BrokenKeyFence => "broken-key-fence",
            Self::SkipEip6780Wipe => "skip-eip6780-wipe",
            Self::PruneDestroyEarly => "prune-destroy-early",
            Self::QuadraticScan => "quadratic-scan",
            Self::BypassBloom => "bypass-bloom",
            Self::NoCoalesce => "no-coalesce",
            Self::IgnorePageCrc => "ignore-page-crc",
            Self::WrongHpPrefix => "wrong-hp-prefix",
            Self::InlineThresholdBug => "inline-threshold-bug",
            Self::EvictDirtyNode => "evict-dirty-node",
            Self::SkipEpochPin => "skip-epoch-pin",
            Self::SkipRevealHashCheck => "skip-reveal-hash-check",
            Self::LeaveTombstone => "leave-tombstone",
            Self::BreakShiftChain => "break-shift-chain",
            Self::SkipNdbReapTrie => "skip-ndb-reap-trie",
            Self::SkipNdbCkSync => "skip-ndb-ck-sync",
            Self::HotPathHeapAlloc => "hot-path-heap-alloc",
            Self::SkipReadValidation => "skip-read-validation",
            Self::SkipRogueSloadMaterialize => "skip-rogue-sload-materialize",
            Self::DropDeltaFold => "drop-delta-fold",
            Self::WrongLanePinning => "wrong-lane-pinning",
            Self::BypassL1Bloom => "bypass-l1-bloom",
            Self::SkipTip5ExpirySweep => "skip-tip5-expiry-sweep",
            Self::CorruptL1BlockCrc => "corrupt-l1-block-crc",
            Self::WrongCompactDirLookup => "wrong-compact-dir-lookup",
            Self::EpochDropEarly => "epoch-drop-early",
            Self::SkipShardedReplayCheck => "skip-sharded-replay-check",
            Self::BreakRingPtrOrder => "break-ring-ptr-order",
            Self::WrongBlake3LeafOrder => "wrong-blake3-leaf-order",
            Self::SkipBlake3ParentRehash => "skip-blake3-parent-rehash",
            Self::WrongDelayedRootLag => "wrong-delayed-root-lag",
            Self::CorruptSubpageCrc => "corrupt-subpage-crc",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        if s == "none" {
            return Some(Self::None);
        }
        Self::ALL.iter().copied().find(|c| c.name() == s)
    }

    pub fn superblock_canaries(self) -> SuperblockCanaries {
        SuperblockCanaries {
            skip_data_sync: self == Self::SkipDataSync,
            reuse_active_page: self == Self::ReuseActivePage,
            ignore_sb_crc: self == Self::IgnoreSbCrc,
        }
    }

    pub fn r3_canaries(self) -> R3Canaries {
        R3Canaries {
            wrong_hp_prefix: self == Self::WrongHpPrefix,
            inline_threshold_bug: self == Self::InlineThresholdBug,
            evict_dirty_node: self == Self::EvictDirtyNode,
            skip_epoch_pin: self == Self::SkipEpochPin,
            skip_reveal_hash_check: self == Self::SkipRevealHashCheck,
        }
    }

    pub fn ndb_canaries(self) -> NonceDbCanaries {
        NonceDbCanaries {
            leave_tombstone: self == Self::LeaveTombstone,
            break_shift_chain: self == Self::BreakShiftChain,
            skip_ndb_reap_trie: self == Self::SkipNdbReapTrie,
            skip_ndb_ck_sync: self == Self::SkipNdbCkSync,
        }
    }

    pub fn mv_canaries(self) -> MvCanaries {
        MvCanaries {
            skip_read_validation: self == Self::SkipReadValidation,
            skip_rogue_sload_materialize: self == Self::SkipRogueSloadMaterialize,
            drop_delta_fold: self == Self::DropDeltaFold,
        }
    }

    pub fn sharded_ndb_canaries(self) -> ShardedNonceCanaries {
        ShardedNonceCanaries {
            epoch_drop_early: self == Self::EpochDropEarly,
            skip_replay_check: self == Self::SkipShardedReplayCheck,
            break_ring_ptr_order: self == Self::BreakRingPtrOrder,
        }
    }

    pub fn blake3_canaries(self) -> Blake3Canaries {
        Blake3Canaries {
            wrong_leaf_order: self == Self::WrongBlake3LeafOrder,
            skip_parent_rehash: self == Self::SkipBlake3ParentRehash,
        }
    }
}

/// Startup resource budget for a `TempoDb` instance (100% static allocation after open).
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub num_slices: u16,
    pub blocks_per_bar: BlockNum,
    pub max_uncompacted_bars: BlockNum,
    pub max_data_pages: PageId,
    pub max_pages_per_slice: usize,
    pub wal_total_bytes: u64,
    pub ndb_wal_total_bytes: u64,
    pub hot_accounts_cap: usize,
    pub hot_slots_cap: usize,
    pub delta_entries_cap: usize,
    pub delta_destroys_cap: usize,
    pub max_block_accounts: usize,
    pub max_block_slots: usize,
    pub max_block_destroys: usize,
    pub max_block_ndb_slots: usize,
    pub r3_nodes_per_shard: usize,
    pub r3_low_watermark: u32,
    pub r3_high_watermark: u32,
    pub r3_threads: usize,
    pub max_storage_tries: usize,
    pub storage_trie_nodes: usize,
    pub ndb_table_cap: usize,
    pub ndb_trie_nodes_per_shard: usize,
    pub ndb_retention_epochs: Epoch,
    pub ndb_checkpoint_interval: u64,
    pub max_prefetch_batch: usize,
    pub max_slice_merge_entries: usize,
    pub fork_policy: ForkPolicy,
    pub canary: Canary,
}

impl Config {
    /// Compact config tuned for fast, aggressive DST (forces frequent compaction, eviction & wrap).
    pub fn sim_default() -> Self {
        Self {
            num_slices: 8,
            blocks_per_bar: 4,
            max_uncompacted_bars: 2,
            max_data_pages: 512,
            max_pages_per_slice: 64,
            wal_total_bytes: 512 * 1024,
            ndb_wal_total_bytes: 256 * 1024,
            hot_accounts_cap: 256,
            hot_slots_cap: 512,
            delta_entries_cap: 2048,
            delta_destroys_cap: 128,
            max_block_accounts: 64,
            max_block_slots: 128,
            max_block_destroys: 16,
            max_block_ndb_slots: 32,
            r3_nodes_per_shard: 256,
            r3_low_watermark: 96,
            r3_high_watermark: 160,
            r3_threads: 1,
            max_storage_tries: 128,
            storage_trie_nodes: 256,
            ndb_table_cap: 256,
            ndb_trie_nodes_per_shard: 128,
            ndb_retention_epochs: 6,
            ndb_checkpoint_interval: 5,
            max_prefetch_batch: 64,
            max_slice_merge_entries: 1024,
            fork_policy: ForkPolicy::mainnet_today(),
            canary: Canary::None,
        }
    }

    /// Production/benchmark config sized for real NVMe hardware runs.
    pub fn bench_default() -> Self {
        Self {
            num_slices: 32,
            blocks_per_bar: 8,
            max_uncompacted_bars: 2,
            max_data_pages: 32768, // 128 MiB DATA file
            max_pages_per_slice: 1024,
            wal_total_bytes: 16 * 1024 * 1024,
            ndb_wal_total_bytes: 4 * 1024 * 1024,
            hot_accounts_cap: 65536,
            hot_slots_cap: 131072,
            delta_entries_cap: 65536,
            delta_destroys_cap: 1024,
            max_block_accounts: 4096,
            max_block_slots: 8192,
            max_block_destroys: 256,
            max_block_ndb_slots: 1024,
            r3_nodes_per_shard: 16384,
            r3_low_watermark: 8192,
            r3_high_watermark: 12288,
            r3_threads: 1,
            max_storage_tries: 4096,
            storage_trie_nodes: 1024,
            ndb_table_cap: 16384,
            ndb_trie_nodes_per_shard: 2048,
            ndb_retention_epochs: 64,
            ndb_checkpoint_interval: 32,
            max_prefetch_batch: 1024,
            max_slice_merge_entries: 16384,
            fork_policy: ForkPolicy::mainnet_today(),
            canary: Canary::None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_slices == 0 || !self.num_slices.is_power_of_two() || self.num_slices > 64 {
            return Err(Error::InvalidConfig(
                "num_slices must be power of two in 1..=64",
            ));
        }
        if self.blocks_per_bar == 0 || self.max_uncompacted_bars == 0 {
            return Err(Error::InvalidConfig("bar pacing must be > 0"));
        }
        if self.max_data_pages < 8 {
            return Err(Error::InvalidConfig("max_data_pages too small"));
        }
        if !self.hot_accounts_cap.is_power_of_two() || !self.hot_slots_cap.is_power_of_two() {
            return Err(Error::InvalidConfig(
                "hot table capacities must be powers of two",
            ));
        }
        if !self.ndb_table_cap.is_power_of_two() {
            return Err(Error::InvalidConfig("ndb_table_cap must be power of two"));
        }
        Ok(())
    }
}
