use tempodb_primitives::checksum::mix64;
use tempodb_primitives::{AlignedBuf, Error, H256, Refusal, Result};

const CODE_CACHE_SEED: u64 = 0x243f_6a88_85a3_08d3;
const MAX_PROBE: usize = 64;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct CodeEntry {
    code_hash: H256,
    offset: u32,
    len: u32,
    occupied: u8,
    _pad: [u8; 7],
}

/// Explicitly unrolled 4-word hash for 32-byte H256 keys (zero loops).
#[inline]
fn hash_code_hash(h: &H256) -> u64 {
    let b = &h.0;
    let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
    mix64(mix64(CODE_CACHE_SEED ^ w0) ^ mix64(w1 ^ w2) ^ mix64(w3 ^ 0x517c_c1b7_2722_0a95))
}

/// Fixed-capacity preallocated contiguous byte arena + open-addressed H256 -> (offset, len) index
/// pinning active contract bytecodes in L2/L3 cache with O(1) zero-alloc lookups.
pub struct CodeCache {
    arena: AlignedBuf,
    arena_used: usize,
    index: AlignedBuf,
    cap: usize,
    mask: usize,
    max_entries: usize,
    live: usize,
}

impl core::fmt::Debug for CodeCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CodeCache")
            .field("cap", &self.cap)
            .field("live", &self.live)
            .field("arena_used", &self.arena_used)
            .field("arena_capacity", &self.arena.len())
            .finish()
    }
}

impl CodeCache {
    /// Allocate a fixed-capacity code cache with `index_cap_pow2` open-addressed slots
    /// (power of two >= 16) and a contiguous `arena_bytes` byte arena (1..=u32::MAX).
    pub fn with_capacity(index_cap_pow2: usize, arena_bytes: usize) -> Self {
        assert!(index_cap_pow2 >= 16 && index_cap_pow2.is_power_of_two());
        assert!(arena_bytes > 0 && arena_bytes <= u32::MAX as usize);
        let Some(index_bytes) = index_cap_pow2.checked_mul(core::mem::size_of::<CodeEntry>())
        else {
            unreachable!("CodeCache index byte size overflow");
        };
        let Ok(arena) = AlignedBuf::new_zeroed(arena_bytes, 4096) else {
            unreachable!("CodeCache arena startup allocation failed");
        };
        let Ok(index) = AlignedBuf::new_zeroed(index_bytes, 4096) else {
            unreachable!("CodeCache index startup allocation failed");
        };
        let max_entries = (index_cap_pow2 * 3) / 4;
        Self {
            arena,
            arena_used: 0,
            index,
            cap: index_cap_pow2,
            mask: index_cap_pow2 - 1,
            max_entries,
            live: 0,
        }
    }

    #[inline]
    fn entries(&self) -> &[CodeEntry] {
        // SAFETY: index AlignedBuf is 4096-byte aligned, zero-initialized, and sized for `cap` CodeEntry items.
        unsafe { core::slice::from_raw_parts(self.index.as_ptr().cast::<CodeEntry>(), self.cap) }
    }

    #[inline]
    fn entries_mut(&mut self) -> &mut [CodeEntry] {
        // SAFETY: Exclusive &mut self; index AlignedBuf is properly aligned and sized for `cap` CodeEntry items.
        unsafe {
            core::slice::from_raw_parts_mut(self.index.as_mut_ptr().cast::<CodeEntry>(), self.cap)
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn arena_used(&self) -> usize {
        self.arena_used
    }

    #[inline]
    pub fn arena_capacity(&self) -> usize {
        self.arena.len()
    }

    pub fn clear(&mut self) {
        self.index.as_mut_slice().fill(0);
        self.arena_used = 0;
        self.live = 0;
    }

    #[inline]
    pub fn contains(&self, code_hash: &H256) -> bool {
        self.get(code_hash).is_some()
    }

    /// O(1) zero-allocation bytecode lookup by `code_hash`.
    #[inline]
    pub fn get(&self, code_hash: &H256) -> Option<&[u8]> {
        let mask = self.mask;
        let mut idx = (hash_code_hash(code_hash) as usize) & mask;
        let entries = self.entries();
        let probe_limit = self.cap.min(MAX_PROBE);
        for _ in 0..probe_limit {
            let e = &entries[idx];
            if e.occupied == 0 {
                return None;
            }
            if e.code_hash == *code_hash {
                let start = e.offset as usize;
                let end = start + (e.len as usize);
                return Some(&self.arena.as_slice()[start..end]);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    /// Insert `bytecode` under `code_hash`. Idempotent if `code_hash` is already cached.
    /// Returns `Err(Error::Refusal(Refusal::Full { .. }))` if the index or byte arena is full.
    pub fn insert(&mut self, code_hash: H256, bytecode: &[u8]) -> Result<()> {
        let mask = self.mask;
        let home = (hash_code_hash(&code_hash) as usize) & mask;
        let probe_limit = self.cap.min(MAX_PROBE);

        let mut empty_slot: Option<usize> = None;
        {
            let entries = self.entries();
            for step in 0..probe_limit {
                let idx = (home + step) & mask;
                let e = &entries[idx];
                if e.occupied == 0 {
                    empty_slot = Some(idx);
                    break;
                }
                if e.code_hash == code_hash {
                    // Content-addressed bytecode already pinned.
                    return Ok(());
                }
            }
        }

        if self.live >= self.max_entries {
            return Err(Error::Refusal(Refusal::Full {
                resource: "code_cache_index",
                capacity: self.max_entries,
            }));
        }

        let Some(target) = empty_slot else {
            return Err(Error::Refusal(Refusal::Full {
                resource: "code_cache_index",
                capacity: self.cap,
            }));
        };

        let Some(new_end) = self.arena_used.checked_add(bytecode.len()) else {
            return Err(Error::Refusal(Refusal::Full {
                resource: "code_cache_arena",
                capacity: self.arena.len(),
            }));
        };
        if new_end > self.arena.len() || bytecode.len() > u32::MAX as usize {
            return Err(Error::Refusal(Refusal::Full {
                resource: "code_cache_arena",
                capacity: self.arena.len(),
            }));
        }

        let offset = self.arena_used as u32;
        let len = bytecode.len() as u32;
        if !bytecode.is_empty() {
            self.arena.as_mut_slice()[self.arena_used..new_end].copy_from_slice(bytecode);
        }
        self.arena_used = new_end;

        let e = &mut self.entries_mut()[target];
        e.code_hash = code_hash;
        e.offset = offset;
        e.len = len;
        e.occupied = 1;
        self.live += 1;
        Ok(())
    }
}
