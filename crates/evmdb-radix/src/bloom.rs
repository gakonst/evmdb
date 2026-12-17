//! Per-partition 10-bit Cache-Line Blocked Bloom Filter (64-byte blocks, k = 6, <1% FP rate).

use tempodb_primitives::{Error, H256, Result, checksum::mix64, crc32c};

const BLOOM_MAGIC: [u8; 4] = *b"RBLM";
const BLOOM_HEADER_LEN: usize = 20;
/// 64 bytes = 512 bits = 8 x u64 words per cache-line block.
const WORDS_PER_BLOCK: usize = 8;
const BITS_PER_BLOCK: usize = 512;
/// Target 10 bits per key (~0.95% false positive rate with k = 6 inside 512-bit blocks).
pub const BITS_PER_KEY: usize = 10;
const K_PROBES: usize = 6;

/// Cache-line blocked Bloom filter with 10 bits/key and k=6 probes in a single 64-byte block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockedBloomFilter {
    words: Box<[u64]>,
    num_blocks: usize,
    key_count: u64,
}

impl Default for BlockedBloomFilter {
    fn default() -> Self {
        Self::empty()
    }
}

impl BlockedBloomFilter {
    /// Construct an empty filter that rejects all queries with 0 bytes allocated.
    pub fn empty() -> Self {
        Self {
            words: Box::new([]),
            num_blocks: 0,
            key_count: 0,
        }
    }

    /// Allocate a fresh blocked Bloom filter sized for `expected_keys` at 10 bits/key.
    pub fn with_expected_keys(expected_keys: usize) -> Self {
        if expected_keys == 0 {
            return Self::empty();
        }
        let total_bits = expected_keys.saturating_mul(BITS_PER_KEY);
        let num_blocks = total_bits.div_ceil(BITS_PER_BLOCK).max(1);
        let words = vec![0u64; num_blocks * WORDS_PER_BLOCK].into_boxed_slice();
        Self {
            words,
            num_blocks,
            key_count: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_blocks == 0 || self.key_count == 0
    }

    #[inline]
    pub fn key_count(&self) -> u64 {
        self.key_count
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Exact RAM footprint in bytes of the backing bitset.
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.words.len() * core::mem::size_of::<u64>()
    }

    /// Derive two independent 64-bit hashes for an account key.
    #[inline]
    fn hash_account(hashed_addr: &H256) -> (u64, u64) {
        let b = &hashed_addr.0;
        let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
        let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
        let h1 = mix64(w0 ^ mix64(w2 ^ 0x9e37_79b9_7f4a_7c15));
        let h2 = mix64(w1 ^ mix64(w3 ^ 0x517c_c1b7_2722_0a95));
        (h1, h2)
    }

    /// Derive two independent 64-bit hashes for a storage `(hashed_addr, hashed_slot)` key.
    #[inline]
    fn hash_storage(hashed_addr: &H256, hashed_slot: &H256) -> (u64, u64) {
        let (a1, a2) = Self::hash_account(hashed_addr);
        let (s1, s2) = Self::hash_account(hashed_slot);
        let h1 = mix64(a1 ^ mix64(s1 ^ 0xd6e8_feb8_6659_fd93));
        let h2 = mix64(a2 ^ mix64(s2 ^ 0xa5a3_564e_27f8_862d));
        (h1, h2)
    }

    #[inline]
    fn insert_hashes(&mut self, h1: u64, h2: u64) {
        if self.num_blocks == 0 {
            return;
        }
        // Fast Lemire range reduction into [0, num_blocks).
        let block = (((h1 as u128) * (self.num_blocks as u128)) >> 64) as usize;
        let base = block * WORDS_PER_BLOCK;
        // 6 independent 9-bit bit positions (54 bits total) inside this 512-bit block.
        for i in 0..K_PROBES {
            let bit = ((h2 >> (i * 9)) & 511) as usize;
            self.words[base + (bit >> 6)] |= 1u64 << (bit & 63);
        }
        self.key_count = self.key_count.saturating_add(1);
    }

    #[inline]
    fn may_contain_hashes(&self, h1: u64, h2: u64) -> bool {
        if self.num_blocks == 0 || self.key_count == 0 {
            return false;
        }
        let block = (((h1 as u128) * (self.num_blocks as u128)) >> 64) as usize;
        let base = block * WORDS_PER_BLOCK;
        for i in 0..K_PROBES {
            let bit = ((h2 >> (i * 9)) & 511) as usize;
            if (self.words[base + (bit >> 6)] & (1u64 << (bit & 63))) == 0 {
                return false;
            }
        }
        true
    }

    /// Insert a hashed account key.
    #[inline]
    pub fn insert_account(&mut self, hashed_addr: &H256) {
        let (h1, h2) = Self::hash_account(hashed_addr);
        self.insert_hashes(h1, h2);
    }

    /// Probe whether a hashed account key may be present in L2.
    #[inline]
    pub fn may_contain_account(&self, hashed_addr: &H256) -> bool {
        let (h1, h2) = Self::hash_account(hashed_addr);
        self.may_contain_hashes(h1, h2)
    }

    /// Insert a hashed storage key `(hashed_addr, hashed_slot)`.
    #[inline]
    pub fn insert_storage(&mut self, hashed_addr: &H256, hashed_slot: &H256) {
        let (h1, h2) = Self::hash_storage(hashed_addr, hashed_slot);
        self.insert_hashes(h1, h2);
    }

    /// Probe whether a hashed storage key may be present in L2.
    #[inline]
    pub fn may_contain_storage(&self, hashed_addr: &H256, hashed_slot: &H256) -> bool {
        let (h1, h2) = Self::hash_storage(hashed_addr, hashed_slot);
        self.may_contain_hashes(h1, h2)
    }

    /// Serialize to a deterministic little-endian byte buffer with CRC32C checksum.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let payload_bytes = self.words.len() * 8;
        let start = out.len();
        out.reserve(BLOOM_HEADER_LEN + payload_bytes);
        out.extend_from_slice(&BLOOM_MAGIC);
        out.extend_from_slice(&(self.num_blocks as u32).to_le_bytes());
        out.extend_from_slice(&self.key_count.to_le_bytes());
        // Placeholder for CRC32C at start + 16..20.
        out.extend_from_slice(&0u32.to_le_bytes());
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let mut crc = crc32c(&out[start..start + 16]);
        crc = tempodb_primitives::crc32c_update(crc, &out[start + 20..]);
        out[start + 16..start + 20].copy_from_slice(&crc.to_le_bytes());
    }

    /// Deserialize and verify CRC32C from a byte slice.
    pub fn decode(data: &[u8]) -> Result<Self> {
        if data.len() < BLOOM_HEADER_LEN {
            return Err(Error::Corrupt("bloom filter truncated header"));
        }
        if data[0..4] != BLOOM_MAGIC {
            return Err(Error::Corrupt("bloom filter bad magic"));
        }
        let num_blocks = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let key_count = u64::from_le_bytes([
            data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
        ]);
        let stored_crc = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
        let word_count = num_blocks
            .checked_mul(WORDS_PER_BLOCK)
            .ok_or(Error::Corrupt("bloom filter size overflow"))?;
        let expected_len = BLOOM_HEADER_LEN
            .checked_add(
                word_count
                    .checked_mul(8)
                    .ok_or(Error::Corrupt("bloom filter byte overflow"))?,
            )
            .ok_or(Error::Corrupt("bloom filter total len overflow"))?;
        if data.len() != expected_len {
            return Err(Error::Corrupt("bloom filter length mismatch"));
        }

        let mut actual_crc = crc32c(&data[0..16]);
        actual_crc = tempodb_primitives::crc32c_update(actual_crc, &data[20..]);
        if actual_crc != stored_crc {
            return Err(Error::ChecksumMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }

        let mut words = Vec::with_capacity(word_count);
        let (chunks, _) = data[20..].as_chunks::<8>();
        for chunk in chunks {
            words.push(u64::from_le_bytes(*chunk));
        }
        Ok(Self {
            words: words.into_boxed_slice(),
            num_blocks,
            key_count,
        })
    }
}
