//! Differential drills: an unrelated setup, I/O or decode error fails the
//! drill. Only the specific predicted mutant behavior counts as detection.
use crate::{Engine, RefArchiveOracle, SimResult, runner::block};
use archive_engine::{
    Address, B256, BlockData, EngineConfig, EngineFaults, Error, HistoryInfo, StaticFaults,
    StorageChangeEntry,
};
use archive_index::{HistoryIndex, TxHashIndex, TxIndexMode};
use archive_io::{FaultConfig, SimIo};
use archive_manifest::{MANIFEST_FILE, Manifest, ManifestFaults, ManifestStore, SLOT_SIZE};
use archive_primitives::{Prng, SECTOR_SIZE, ans, lz4, posting};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanaryResult {
    pub name: &'static str,
    pub caught: bool,
    pub reason: String,
}

type Drill = fn() -> SimResult<&'static str>;

pub const CANARY_COUNT: usize = 18;

pub fn run_all_canaries() -> Vec<CanaryResult> {
    let drills: [(&str, Drill); CANARY_COUNT] = [
        ("manifest_skip_crc_check", manifest_crc),
        ("manifest_pick_older_slot", older),
        ("manifest_skip_manifest_sync", manifest_sync),
        ("static_skip_frame_crc", frame_crc),
        ("index_skip_bucket_crc", bucket_crc),
        ("index_stale_locator_on_unwind", stale_locator),
        ("index_wrong_before_first_write", before_first),
        ("engine_skip_data_sync_before_manifest", data_sync),
        ("engine_skip_index_replay_on_recovery", replay),
        ("invalid_evmdb_checkpoint_ahead_of_tip", checkpoint),
        ("posting_corrupt_bytes_detection", bad_posting),
        ("lz4_corrupt_stream_detection", bad_lz4),
        ("pthash_corrupt_trailer", pthash_corrupt_trailer),
        ("binary_fuse_corrupt_trailer", binary_fuse_corrupt_trailer),
        ("elias_fano_corrupt_posting", elias_fano_corrupt_posting),
        (
            "subblock_changeset_corrupt_frame",
            subblock_changeset_corrupt_frame,
        ),
        ("ans_corrupt_stream_detection", ans_corrupt_stream_detection),
        (
            "tx_compact_tag_corrupt_detection",
            tx_compact_tag_corrupt_detection,
        ),
    ];
    drills
        .into_iter()
        .map(|(name, run)| {
            let result = run();
            CanaryResult {
                name,
                caught: result.is_ok(),
                reason: match result {
                    Ok(why) => why.to_owned(),
                    Err(e) => e.to_string(),
                },
            }
        })
        .collect()
}

fn disk() -> SimResult<SimIo> {
    Ok(SimIo::new(
        781,
        8,
        4096,
        FaultConfig {
            drop_unsynced_bps: 10_000,
            reorder_bps: 10_000,
            ..Default::default()
        },
    )?)
}

fn slots(skip_manifest_sync: bool) -> SimResult<(SimIo, ManifestStore)> {
    let mut io = disk()?;
    let store = ManifestStore::open_or_create(&mut io)?;
    let mut m = Manifest {
        has_blocks: true,
        static_tip_block: 7,
        ..Default::default()
    };
    store.commit(
        &mut io,
        &mut m,
        ManifestFaults {
            skip_manifest_sync,
            ..Default::default()
        },
    )?;
    Ok((io, store))
}

fn manifest_crc() -> SimResult<&'static str> {
    let (mut io, s) = slots(false)?;
    // Slot 1, S field: structurally valid, but no longer authenticated.
    io.corrupt_sector(MANIFEST_FILE, SLOT_SIZE / SECTOR_SIZE, 64, 1)?;
    let normal = s.load_latest(&mut io, Default::default())?;
    let bad = s.load_latest(
        &mut io,
        ManifestFaults {
            skip_crc_check: true,
            ..Default::default()
        },
    )?;
    if (normal.generation, bad.generation, bad.static_tip_block) != (0, 1, 6) {
        return Err("CRC control/mutant did not diverge on the damaged slot".into());
    }
    Ok("CRC bypass selected a corrupt generation with tip 6 instead of rolling back")
}
fn older() -> SimResult<&'static str> {
    let (mut io, s) = slots(false)?;
    let normal = s.load_latest(&mut io, Default::default())?;
    let bad = s.load_latest(
        &mut io,
        ManifestFaults {
            pick_older_slot: true,
            ..Default::default()
        },
    )?;
    if (normal.generation, bad.generation) != (1, 0) {
        return Err("older-slot mutant did not lose generation 1".into());
    }
    Ok("selected generation 0 despite a valid generation 1")
}
fn manifest_sync() -> SimResult<&'static str> {
    for skip in [false, true] {
        let (mut io, s) = slots(skip)?;
        if s.load_latest(&mut io, Default::default())?.generation != 1 {
            return Err("slot not visible before reboot".into());
        }
        s.close(&mut io)?;
        io.crash_and_reboot(17);
        let reopened = ManifestStore::open_or_create(&mut io)?;
        if reopened
            .load_latest(&mut io, Default::default())?
            .generation
            != u64::from(!skip)
        {
            return Err("expected only the unsynced acknowledgment to disappear".into());
        }
    }
    Ok("acknowledged generation 1 vanished on reboot without manifest sync")
}

fn frame_crc() -> SimResult<&'static str> {
    for skip_frame_crc in [false, true] {
        let mut e = Engine::open_with_faults(
            disk()?,
            EngineConfig::small_epochs(),
            EngineFaults {
                static_faults: StaticFaults { skip_frame_crc },
                ..Default::default()
            },
        )?;
        let b = block(&mut Prng::from_seed(91), 0);
        let mut damaged = b.header_hash;
        damaged.0[0] ^= 1;
        e.commit_blocks(&[b])?;
        // Fixed frame: the first header hash starts after the 32-byte header.
        e.io_mut()
            .corrupt_sector("static-header-hashes-0.dat", 0, 32, 1)?;
        match (skip_frame_crc, e.get_header_hash(0)) {
            (false, Err(Error::ChecksumMismatch { .. })) => (),
            (true, Ok(Some(hash))) if hash == damaged => (),
            other => return Err(format!("unexpected frame CRC result: {other:?}").into()),
        }
    }
    Ok("frame CRC bypass returned a one-bit-corrupted header hash")
}

fn bucket_crc() -> SimResult<&'static str> {
    let mut io = disk()?;
    let mut index = TxHashIndex::with_mode("tx", 1, TxIndexMode::CompactTag64);
    let key = B256([11; 32]);
    index.insert(&mut io, key, 7)?;
    // TXB3 compact sector: header (28), tag (8), then LE u24 delta.
    if index.get(&mut io, &key)? != Some(7) {
        return Err("compact bucket control lookup failed".into());
    }
    io.corrupt_sector("tx-1.idx", 1, 36, 1)?;
    if !matches!(
        index.get(&mut io, &key),
        Err(Error::ChecksumMismatch { .. })
    ) {
        return Err("healthy index did not flag a bucket checksum mismatch".into());
    }
    index.faults.skip_bucket_crc = true;
    if index.get(&mut io, &key)? != Some(8) {
        return Err("bucket mutant did not return flipped ordinal".into());
    }
    Ok("bucket CRC bypass silently changed transaction ordinal 7 to 8")
}

fn stale_locator() -> SimResult<&'static str> {
    for stale in [false, true] {
        let mut io = disk()?;
        let key = B256([42; 32]);
        let mut index = TxHashIndex::new("tx", 1);
        index.insert(&mut io, key, 7)?;
        index.faults.stale_locator_on_unwind = stale;
        index.unwind_above_value(&mut io, 6)?;
        match (stale, index.get(&mut io, &key)) {
            (false, Ok(None)) | (true, Err(Error::Corrupt("stale transaction locator"))) => (),
            other => return Err(format!("unexpected post-unwind lookup: {other:?}").into()),
        }
    }
    Ok("unwound hash still points at a retired epoch instead of missing")
}

fn before_first() -> SimResult<&'static str> {
    let mut io = disk()?;
    let mut index = HistoryIndex::<20>::new("acct", 8);
    let k = [7; 20];
    index.insert(&mut io, k, 20)?;
    let want = RefArchiveOracle::history_info(Some(&BTreeSet::from([20])), 19, None, 20);
    if index.lookup_history(&mut io, &k, 19, None, 20)? != want
        || want != HistoryInfo::NotYetWritten
    {
        return Err("healthy history failed before-first-write control".into());
    }
    index.faults.wrong_before_first_write = true;
    if index.lookup_history(&mut io, &k, 19, None, 20)? != HistoryInfo::InChangeset(20) {
        return Err("before-first mutant did not expose the future write".into());
    }
    Ok("block 19 returned InChangeset(20) instead of NotYetWritten")
}

fn data_sync() -> SimResult<&'static str> {
    let cfg = EngineConfig::small_epochs();
    for skip_data_sync_before_manifest in [false, true] {
        let mut e = Engine::open_with_faults(
            disk()?,
            cfg,
            EngineFaults {
                skip_data_sync_before_manifest,
                ..Default::default()
            },
        )?;
        e.commit_blocks(&[block(&mut Prng::from_seed(81), 0)])?;
        let mut io = e.into_io();
        io.crash_and_reboot(321);
        let missing = io.durable_bytes("index-catalog-1.bin").is_none();
        match (
            skip_data_sync_before_manifest,
            missing,
            Engine::open(io, cfg),
        ) {
            (false, false, Ok(e)) if e.manifest().generation == 1 => (),
            (true, true, Err(Error::Corrupt("invalid archive index catalog"))) => (),
            _ => return Err("expected only the mutant to publish a missing catalog".into()),
        }
    }
    Ok("durable manifest references an unsynced, lost index catalog")
}

fn replay() -> SimResult<&'static str> {
    let cfg = EngineConfig::small_epochs();
    let b = block(&mut Prng::from_seed(93), 0);
    let mut e = Engine::open(disk()?, cfg)?;
    e.commit_blocks(std::slice::from_ref(&b))?;
    for skip_index_replay_on_recovery in [false, true] {
        let mut io = e.into_io();
        io.crash_and_reboot(2);
        e = Engine::open_with_faults(
            io,
            cfg,
            EngineFaults {
                skip_index_replay_on_recovery,
                ..Default::default()
            },
        )?;
        if e.get_transaction(0)?.as_ref() != Some(&b.txs[0].tx_bytes)
            || e.get_tx_number_by_hash(b.txs[0].hash)?
                != (!skip_index_replay_on_recovery).then_some(0)
        {
            return Err("expected only the skipped replay to lose the unsealed lookup".into());
        }
    }
    Ok("transaction 0 survived reboot but its L0 hash lookup disappeared")
}

fn checkpoint() -> SimResult<&'static str> {
    let mut e = Engine::open(disk()?, EngineConfig::small_epochs())?;
    e.commit_blocks(&[block(&mut Prng::from_seed(27), 0)])?;
    e.set_evmdb_checkpoint(0)?;
    let before = *e.manifest();
    let invalid = Manifest {
        evmdb_checkpoint_block: 1,
        ..before
    };
    if !matches!(e.set_evmdb_checkpoint(1), Err(Error::InvalidInput(_)))
        || *e.manifest() != before
        || !matches!(
            invalid.validate(),
            Err(Error::Corrupt("evmdb checkpoint ahead of static tip"))
        )
    {
        return Err("checkpoint beyond the static tip was not rejected cleanly".into());
    }
    Ok("engine and manifest rejected C=1 above S=0 without publishing")
}

fn bad_posting() -> SimResult<&'static str> {
    let mut bytes = Vec::new();
    let mut decoded = Vec::new();
    let blocks = [3, 5, 12, 97];
    posting::encode_postings(&blocks, &mut bytes);
    posting::decode_postings(&bytes, &mut decoded)?;
    // Inline tag, count minus one, single-byte first block, then width.
    if decoded != blocks || !bytes.starts_with(&[3, 3, 3, 7]) {
        return Err("unexpected inline posting control".into());
    }
    bytes[3] = 65;
    if !matches!(
        posting::decode_postings(&bytes, &mut decoded),
        Err(Error::Corrupt("invalid posting chunk"))
    ) {
        return Err("impossible 65-bit posting width was accepted".into());
    }
    Ok("posting decoder rejected a 65-bit delta width")
}

fn bad_lz4() -> SimResult<&'static str> {
    let input = [9; 128];
    let mut bytes = Vec::new();
    let mut decoded = Vec::new();
    lz4::compress(&input, &mut bytes)?;
    lz4::decompress(&bytes, input.len(), &mut decoded)?;
    if decoded != input || bytes[0] >> 4 != 1 {
        return Err("unexpected LZ4 control stream".into());
    }
    bytes[2..4].fill(0); // After the first literal, invalidate the match distance.
    if !matches!(
        lz4::decompress(&bytes, input.len(), &mut decoded),
        Err(Error::Corrupt("invalid LZ4 offset"))
    ) {
        return Err("zero-distance match did not trigger offset validation".into());
    }
    Ok("LZ4 decoder rejected a zero-distance match")
}

fn field(bytes: &[u8], offset: usize) -> SimResult<u32> {
    Ok(u32::from_le_bytes(
        bytes
            .get(offset..offset + 4)
            .ok_or("short epoch header")?
            .try_into()?,
    ))
}

fn pthash_corrupt_trailer() -> SimResult<&'static str> {
    let mut io = disk()?;
    let mut index = TxHashIndex::new("tx", 64);
    for i in 0..64 {
        index.insert(&mut io, B256([i; 32]), u64::from(i))?;
    }
    index.open_and_recover(&mut io, &[1], 1)?;
    let bytes = io
        .durable_bytes("tx-1.idx")
        .ok_or("missing transaction epoch")?;
    // TXE3 ends in a single sector-padded pair: BF16 followed by PTH1.
    let fuse = field(bytes, 32)? as usize;
    let mphf = field(bytes, 36)? as usize;
    let crc = field(bytes, 40)?;
    let trailer = bytes
        .len()
        .checked_sub((fuse + mphf).next_multiple_of(SECTOR_SIZE))
        .ok_or("short TXE3 trailer")?;
    let start = trailer + fuse;
    if !bytes.starts_with(b"TXE3") || !bytes[start..].starts_with(b"PTH1") || mphf <= 24 {
        return Err("expected a sealed TXE3 epoch with pilot bytes".into());
    }
    // Skip magic, count, first partition length and seed; flip a pilot.
    let pilot = start + 20;
    io.corrupt_sector("tx-1.idx", pilot / SECTOR_SIZE, pilot % SECTOR_SIZE, 1)?;
    match index.open_and_recover(&mut io, &[1], 1) {
        Err(Error::ChecksumMismatch { expected, .. }) if expected == crc => {
            Ok("TXE3 recovery rejected a flipped PTHash pilot")
        }
        other => Err(format!("unexpected TXE3 recovery result: {other:?}").into()),
    }
}

fn binary_fuse_corrupt_trailer() -> SimResult<&'static str> {
    let mut io = disk()?;
    let mut index = HistoryIndex::<20>::new("acct", 64);
    // Small filters use an exact table. Require actual fuse cells instead.
    for i in 0..64 {
        index.insert(&mut io, [i; 20], 1)?;
    }
    index.flush_epoch(&mut io)?;
    index.open_and_recover(&mut io, &[1], 1)?;
    let bytes = io
        .durable_bytes("acct-1.idx")
        .ok_or("missing history epoch")?;
    let sector = field(bytes, 52)? as usize;
    let crc = field(bytes, 60)?;
    let filter = bytes
        .get(sector * SECTOR_SIZE..)
        .ok_or("missing HIS3 filter")?;
    if !bytes.starts_with(b"HIS3") || !filter.starts_with(b"BF16") || field(filter, 4)? == 0 {
        return Err("expected a sealed HIS3 epoch with BinaryFuse16 cells".into());
    }
    // Skip BF16 magic, segment length and seed; flip the first cell.
    io.corrupt_sector("acct-1.idx", sector, 16, 1)?;
    match index.open_and_recover(&mut io, &[1], 1) {
        Err(Error::ChecksumMismatch { expected, .. }) if expected == crc => {
            Ok("HIS3 recovery rejected a flipped BinaryFuse16 cell")
        }
        other => Err(format!("unexpected HIS3 recovery result: {other:?}").into()),
    }
}

fn elias_fano_corrupt_posting() -> SimResult<&'static str> {
    // A large gap in each group makes fixed-width delta frames expensive.
    let blocks: Vec<_> = (0..1024).map(|i| i + (i / 16) * 1024).collect();
    let mut bytes = Vec::new();
    let mut decoded = Vec::new();
    posting::encode_postings(&blocks, &mut bytes);
    posting::decode_postings(&bytes, &mut decoded)?;
    if decoded != blocks || bytes.first() != Some(&5) {
        return Err("expected a valid Elias-Fano posting".into());
    }
    // Tag, count, min, max, then the low-bit width. The declared split
    // must match the bitvector bounds derived from the count and span.
    bytes[21] = 65;
    match posting::decode_postings(&bytes, &mut decoded) {
        Err(Error::Corrupt("invalid Elias-Fano postings")) => {
            Ok("Elias-Fano decoder rejected an impossible low-bit split")
        }
        other => Err(format!("unexpected Elias-Fano decode result: {other:?}").into()),
    }
}

fn subblock_changeset_corrupt_frame() -> SimResult<&'static str> {
    let mut cfg = EngineConfig::default();
    cfg.static_cfg.compression = false;
    let mut e = Engine::open(disk()?, cfg)?;
    let address = Address([7; 20]);
    let storage_changes = (0..64)
        .map(|i| StorageChangeEntry {
            address,
            slot: B256([i; 32]),
            value: vec![i; 32],
        })
        .collect();
    e.commit_blocks(&[BlockData {
        storage_changes,
        ..Default::default()
    }])?;
    // FRM3 continuations are packed without sector padding. The first
    // frame's count identifies the first slot in ordinal 1 for this fixture.
    let file = "static-storage-change-sets-0.dat";
    let bytes = e.io().durable_bytes(file).ok_or("missing storage frames")?;
    if !bytes.starts_with(b"FRM3") {
        return Err("missing first FRM3 storage frame".into());
    }
    let second = bytes
        .windows(8)
        .position(|w| &w[..4] == b"FRM3" && w[5] == bytes[5] && w[6..8] == [1, 0])
        .ok_or("missing FRM3 storage continuation")?;
    let first_slot = u8::try_from(field(bytes, 16)?)?;
    let slot = B256([first_slot; 32]);
    let flip = second + 32 + 52;
    if first_slot == 0 || bytes.get(flip) != Some(&first_slot) {
        return Err("unexpected storage continuation payload".into());
    }
    let queries = [(0, address, B256::default()), (0, address, slot)];
    let first = Some(vec![0; 32]);
    let target = Some(vec![first_slot; 32]);
    if e.get_storage_changeset(0, address, slot)? != target
        || e.get_storage_changesets_batch(&queries)? != [first.clone(), target]
    {
        return Err("storage subframe control reads failed".into());
    }
    e.io_mut()
        .corrupt_sector(file, flip / SECTOR_SIZE, flip % SECTOR_SIZE, 1)?;
    if e.get_storage_changeset(0, address, B256::default())? != first
        || !matches!(
            e.get_storage_changeset(0, address, slot),
            Err(Error::ChecksumMismatch { .. })
        )
        || !matches!(
            e.get_storage_changesets_batch(&queries),
            Err(Error::ChecksumMismatch { .. })
        )
    {
        return Err("expected point and batch CRC failure only on the damaged subframe".into());
    }
    Ok(
        "point and batch reads rejected a damaged storage continuation; its sibling remained readable",
    )
}

fn ans_corrupt_stream_detection() -> SimResult<&'static str> {
    // A batch of hex-encoded transaction hashes has a narrow alphabet
    // but few long matches. Require an authenticated entropy codec.
    let mut rng = Prng::from_seed(91);
    let input: Vec<_> = (0..128 * 64)
        .map(|_| b"0123456789abcdef"[rng.next_range(16) as usize])
        .collect();
    let mut encoded = Vec::new();
    let mut decoded = Vec::new();
    let (codec, size) = ans::compress_best(&input, &mut encoded)?;
    if !matches!(codec, ans::CODEC_RANS | ans::CODEC_SPLIT_LZ4_RANS)
        || ans::decompress_codec(codec, &encoded, input.len(), &mut decoded)? != input.len()
        || decoded != input
    {
        return Err("expected a valid adaptive rANS stream".into());
    }
    encoded[size / 2] ^= 1;
    match ans::decompress_codec(codec, &encoded, input.len(), &mut decoded) {
        Err(Error::Corrupt("rANS checksum mismatch")) => Ok("rANS rejected a flipped payload bit"),
        other => Err(format!("unexpected rANS decode result: {other:?}").into()),
    }
}

fn tx_compact_tag_corrupt_detection() -> SimResult<&'static str> {
    let mut io = disk()?;
    let mut index = TxHashIndex::with_mode("tx", 1, TxIndexMode::CompactTag64);
    let key = B256([19; 32]);
    index.insert(&mut io, key, 42)?;
    index.faults.skip_bucket_crc = true;
    if index.get(&mut io, &key)? != Some(42) {
        return Err("compact tag control lookup failed".into());
    }
    // Single-slot TXB3: flip the first byte of the 64-bit tag, leaving
    // both the MPHF route and the transaction number unchanged.
    io.corrupt_sector("tx-1.idx", 1, 28, 1)?;
    if index.get(&mut io, &key)?.is_some() || index.get_batch(&mut io, &[key])? != [None] {
        return Err("lookup accepted a mismatched compact tag".into());
    }
    Ok("point and batch rejected a mismatched TXE3 tag with bucket CRC bypassed")
}
