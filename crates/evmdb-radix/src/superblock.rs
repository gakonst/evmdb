//! Dual-slot CRC32C Superblock (Option B: `static_file_tip >= checkpoint_block`, zero state WAL).
//!
//! Layout: `superblock.rdx` is an 8192-byte file consisting of two 4096-byte slots.
//! Every atomic metadata flip increments `seq`, writes to slot `seq % 2`, and calls `fdatasync`.
//! On recovery, both slots are validated independently and the valid slot with higher `seq` wins.

use crate::record::PARTITIONS;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use tempodb_primitives::{
    BlockNum, EMPTY_ROOT_HASH, Error, H256, PAGE_SIZE, Result, crc32c, crc32c_update,
};

const SUPERBLOCK_MAGIC: [u8; 8] = *b"EVMDBRDX";
const SUPERBLOCK_VERSION: u32 = 2;
pub const SUPERBLOCK_FILE_SIZE: u64 = (PAGE_SIZE * 2) as u64;

/// Decoded contents of one 4096-byte dual-slot superblock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Superblock {
    pub seq: u64,
    pub checkpoint_block: BlockNum,
    pub static_file_tip: BlockNum,
    pub checkpoint_hash: H256,
    pub state_root: H256,
    pub total_accounts: u64,
    pub total_storage_slots: u64,
    pub bytecode_slab_len: u64,
    pub partition_gens: [u64; PARTITIONS],
}

impl Default for Superblock {
    fn default() -> Self {
        Self {
            seq: 0,
            checkpoint_block: 0,
            static_file_tip: 0,
            checkpoint_hash: H256::ZERO,
            state_root: EMPTY_ROOT_HASH,
            total_accounts: 0,
            total_storage_slots: 0,
            bytecode_slab_len: 0,
            partition_gens: [0u64; PARTITIONS],
        }
    }
}

impl Superblock {
    /// Enforce Option B durability invariant: `static_file_tip >= checkpoint_block`.
    #[inline]
    pub fn validate_invariants(&self) -> Result<()> {
        if self.static_file_tip < self.checkpoint_block {
            return Err(Error::InvalidInput(
                "Option B invariant violated: static_file_tip < checkpoint_block",
            ));
        }
        Ok(())
    }

    pub fn encode_slot(&self) -> Result<[u8; PAGE_SIZE]> {
        self.validate_invariants()?;
        let mut buf = [0u8; PAGE_SIZE];
        buf[0..8].copy_from_slice(&SUPERBLOCK_MAGIC);
        buf[8..12].copy_from_slice(&SUPERBLOCK_VERSION.to_le_bytes());
        // [12..16] = CRC32C
        buf[16..24].copy_from_slice(&self.seq.to_le_bytes());
        buf[24..32].copy_from_slice(&self.checkpoint_block.to_le_bytes());
        buf[32..40].copy_from_slice(&self.static_file_tip.to_le_bytes());
        buf[40..72].copy_from_slice(self.checkpoint_hash.as_bytes());
        buf[72..104].copy_from_slice(self.state_root.as_bytes());
        buf[104..112].copy_from_slice(&self.total_accounts.to_le_bytes());
        buf[112..120].copy_from_slice(&self.total_storage_slots.to_le_bytes());
        buf[120..128].copy_from_slice(&self.bytecode_slab_len.to_le_bytes());
        let mut off = 128usize;
        for &g in &self.partition_gens {
            buf[off..off + 8].copy_from_slice(&g.to_le_bytes());
            off += 8;
        }
        let mut crc = crc32c(&buf[0..12]);
        crc = crc32c_update(crc, &buf[16..PAGE_SIZE]);
        buf[12..16].copy_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    pub fn decode_slot(buf: &[u8; PAGE_SIZE]) -> Result<Self> {
        if buf[0..8] != SUPERBLOCK_MAGIC {
            return Err(Error::Corrupt("superblock bad magic"));
        }
        let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        if version != SUPERBLOCK_VERSION {
            return Err(Error::Corrupt("superblock unsupported version"));
        }
        let stored_crc = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let mut actual_crc = crc32c(&buf[0..12]);
        actual_crc = crc32c_update(actual_crc, &buf[16..PAGE_SIZE]);
        if actual_crc != stored_crc {
            return Err(Error::ChecksumMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }
        let read_u64 = |o: usize| {
            u64::from_le_bytes([
                buf[o],
                buf[o + 1],
                buf[o + 2],
                buf[o + 3],
                buf[o + 4],
                buf[o + 5],
                buf[o + 6],
                buf[o + 7],
            ])
        };
        let seq = read_u64(16);
        let checkpoint_block = read_u64(24);
        let static_file_tip = read_u64(32);
        let mut checkpoint_hash = [0u8; 32];
        checkpoint_hash.copy_from_slice(&buf[40..72]);
        let mut state_root = [0u8; 32];
        state_root.copy_from_slice(&buf[72..104]);
        let total_accounts = read_u64(104);
        let total_storage_slots = read_u64(112);
        let bytecode_slab_len = read_u64(120);
        let mut partition_gens = [0u64; PARTITIONS];
        let mut off = 128usize;
        for g in &mut partition_gens {
            *g = read_u64(off);
            off += 8;
        }
        let sb = Self {
            seq,
            checkpoint_block,
            static_file_tip,
            checkpoint_hash: H256(checkpoint_hash),
            state_root: H256(state_root),
            total_accounts,
            total_storage_slots,
            bytecode_slab_len,
            partition_gens,
        };
        sb.validate_invariants()
            .map_err(|_| Error::Corrupt("superblock violates Option B invariant"))?;
        Ok(sb)
    }
}

/// Manages atomic dual-slot superblock persistence on disk.
#[derive(Debug)]
pub struct SuperblockFile {
    path: PathBuf,
    file: File,
}

impl SuperblockFile {
    /// Open or initialize `superblock.rdx`. Returns `(handle, recovered_superblock)`.
    pub fn open(dir: &Path) -> Result<(Self, Superblock)> {
        let path = dir.join("superblock.rdx");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "SuperblockFile::open",
            })?;

        let len = file
            .metadata()
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "SuperblockFile::metadata",
            })?
            .len();

        let mut handle = Self { path, file };

        if len < SUPERBLOCK_FILE_SIZE {
            // Fresh store initialization: write initial superblock to both slots.
            let initial = Superblock::default();
            handle.write_slot_at(0, &initial)?;
            handle.write_slot_at(1, &initial)?;
            handle.sync()?;
            return Ok((handle, initial));
        }

        let mut s0 = [0u8; PAGE_SIZE];
        let mut s1 = [0u8; PAGE_SIZE];
        handle
            .file
            .read_exact_at(&mut s0, 0)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "SuperblockFile::read_slot0",
            })?;
        handle
            .file
            .read_exact_at(&mut s1, PAGE_SIZE as u64)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "SuperblockFile::read_slot1",
            })?;

        let r0 = Superblock::decode_slot(&s0);
        let r1 = Superblock::decode_slot(&s1);

        let recovered = match (r0, r1) {
            (Ok(a), Ok(b)) => {
                if b.seq > a.seq {
                    b
                } else {
                    a
                }
            }
            (Ok(a), Err(_)) => a,
            (Err(_), Ok(b)) => b,
            (Err(e), Err(_)) => return Err(e),
        };

        Ok((handle, recovered))
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn write_slot_at(&mut self, slot: usize, sb: &Superblock) -> Result<()> {
        let encoded = sb.encode_slot()?;
        let offset = (slot * PAGE_SIZE) as u64;
        self.file
            .write_all_at(&encoded, offset)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "SuperblockFile::write_slot",
            })
    }

    /// Atomically commit `sb` (caller increments `sb.seq`) to the alternating slot + `fdatasync`.
    pub fn commit(&mut self, sb: &mut Superblock) -> Result<()> {
        sb.validate_invariants()?;
        sb.seq = sb.seq.saturating_add(1);
        let slot = (sb.seq as usize) & 1;
        self.write_slot_at(slot, sb)?;
        self.sync()
    }

    pub fn sync(&self) -> Result<()> {
        self.file.sync_data().map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "SuperblockFile::sync_data",
        })
    }
}
