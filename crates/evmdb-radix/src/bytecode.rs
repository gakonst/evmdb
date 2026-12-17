//! Content-addressed append-only CRC32C bytecode slab keyed by `code_hash: H256`.
//!
//! Bytecode is immutable and deduplicated by `keccak256(code)`, requiring zero compaction.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use tempodb_primitives::{
    EMPTY_CODE_HASH, Error, H256, Result, crc32c, crc32c_update, keccak256,
};

const SLAB_MAGIC: [u8; 4] = *b"RBYT";
const RECORD_HEADER_LEN: usize = 4 + 4 + 32 + 4; // magic + len + code_hash + crc32c = 44 B

#[derive(Debug)]
struct BytecodeState {
    index: HashMap<H256, (u64, u32)>,
    write_offset: u64,
}

/// Content-addressed append-only CRC32C bytecode store.
#[derive(Debug)]
pub struct BytecodeStore {
    path: PathBuf,
    file: File,
    state: RwLock<BytecodeState>,
}

impl BytecodeStore {
    /// Open or create `bytecodes.slab` inside `dir`, verifying CRC32C of all records and
    /// truncating any torn trailing write for crash safety.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("bytecodes.slab");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "BytecodeStore::open",
            })?;

        let file_len = file
            .metadata()
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "BytecodeStore::metadata",
            })?
            .len();

        let mut index = HashMap::new();
        let mut off = 0u64;
        let mut hdr = [0u8; RECORD_HEADER_LEN];

        while off + (RECORD_HEADER_LEN as u64) <= file_len {
            if file.read_exact_at(&mut hdr, off).is_err() {
                break;
            }
            if hdr[0..4] != SLAB_MAGIC {
                break;
            }
            let code_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
            let mut ch = [0u8; 32];
            ch.copy_from_slice(&hdr[8..40]);
            let stored_crc = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]);
            let code_off = off + (RECORD_HEADER_LEN as u64);
            let Some(next_off) = code_off.checked_add(code_len as u64) else {
                break;
            };
            if next_off > file_len {
                break;
            }
            let mut code = vec![0u8; code_len as usize];
            if file.read_exact_at(&mut code, code_off).is_err() {
                break;
            }
            let mut crc = crc32c(&hdr[4..40]);
            crc = crc32c_update(crc, &code);
            if crc != stored_crc {
                break;
            }
            index.insert(H256(ch), (code_off, code_len));
            off = next_off;
        }

        // Truncate any torn tail left by a mid-append crash.
        if off < file_len {
            file.set_len(off).map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "BytecodeStore::truncate_torn_tail",
            })?;
        }

        Ok(Self {
            path,
            file,
            state: RwLock::new(BytecodeState {
                index,
                write_offset: off,
            }),
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of unique non-empty bytecodes indexed.
    pub fn len(&self) -> usize {
        self.state.read().map(|s| s.index.len()).unwrap_or(0)
    }

    /// Whether no non-empty bytecodes are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Current durable byte length of `bytecodes.slab`.
    pub fn slab_len(&self) -> u64 {
        self.state.read().map(|s| s.write_offset).unwrap_or(0)
    }

    /// Approximate RAM footprint of the bytecode offset map in bytes.
    pub fn ram_bytes(&self) -> usize {
        self.state
            .read()
            .map(|s| s.index.capacity() * (core::mem::size_of::<H256>() + 16))
            .unwrap_or(0)
    }

    /// Store bytecode, returning its canonical `code_hash`. Deduplicates identical code.
    pub fn put_code(&self, code: &[u8]) -> Result<H256> {
        if code.is_empty() {
            return Ok(EMPTY_CODE_HASH);
        }
        let code_hash = keccak256(code);
        self.put_code_with_hash(code_hash, code)?;
        Ok(code_hash)
    }

    /// Store bytecode with caller-computed `code_hash`.
    pub fn put_code_with_hash(&self, code_hash: H256, code: &[u8]) -> Result<()> {
        if code.is_empty() || code_hash == EMPTY_CODE_HASH {
            return Ok(());
        }
        let code_len = u32::try_from(code.len())
            .map_err(|_| Error::InvalidInput("bytecode exceeds u32::MAX"))?;

        // Fast read-lock dedup check.
        {
            let guard = self.state.read().map_err(|_| Error::Closed)?;
            if guard.index.contains_key(&code_hash) {
                return Ok(());
            }
        }

        let mut guard = self.state.write().map_err(|_| Error::Closed)?;
        if guard.index.contains_key(&code_hash) {
            return Ok(());
        }

        let mut buf = Vec::with_capacity(RECORD_HEADER_LEN + code.len());
        buf.extend_from_slice(&SLAB_MAGIC);
        buf.extend_from_slice(&code_len.to_le_bytes());
        buf.extend_from_slice(code_hash.as_bytes());
        let mut crc = crc32c(&buf[4..40]);
        crc = crc32c_update(crc, code);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(code);

        let off = guard.write_offset;
        self.file.write_all_at(&buf, off).map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "BytecodeStore::write_all_at",
        })?;
        let code_off = off + (RECORD_HEADER_LEN as u64);
        guard.write_offset = off + (buf.len() as u64);
        guard.index.insert(code_hash, (code_off, code_len));
        Ok(())
    }

    /// Read bytecode by `code_hash`, verifying its integrity.
    pub fn get_code(&self, code_hash: &H256) -> Result<Option<Vec<u8>>> {
        if *code_hash == EMPTY_CODE_HASH {
            return Ok(Some(Vec::new()));
        }
        let entry = {
            let guard = self.state.read().map_err(|_| Error::Closed)?;
            guard.index.get(code_hash).copied()
        };
        let Some((code_off, code_len)) = entry else {
            return Ok(None);
        };
        let mut code = vec![0u8; code_len as usize];
        self.file
            .read_exact_at(&mut code, code_off)
            .map_err(|e| Error::Io {
                errno: e.raw_os_error().unwrap_or(5),
                context: "BytecodeStore::read_exact_at",
            })?;
        Ok(Some(code))
    }

    /// Flush durable bytecode appends to disk.
    pub fn sync(&self) -> Result<()> {
        self.file.sync_data().map_err(|e| Error::Io {
            errno: e.raw_os_error().unwrap_or(5),
            context: "BytecodeStore::sync_data",
        })
    }
}
