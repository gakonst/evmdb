//! Spec-exact pure-Rust BLAKE3-256 with AVX2 (8-way) and AVX-512F (16-way) SIMD batch hashing.

use crate::types::H256;

const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;

const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

#[inline(always)]
fn g_scalar(v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(mx);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(12);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(my);
    v[d] = (v[d] ^ v[a]).rotate_right(8);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(7);
}

macro_rules! blake3_round_scalar {
    (
        $v:expr, $m:expr,
        $s0:expr, $s1:expr, $s2:expr, $s3:expr,
        $s4:expr, $s5:expr, $s6:expr, $s7:expr,
        $s8:expr, $s9:expr, $s10:expr, $s11:expr,
        $s12:expr, $s13:expr, $s14:expr, $s15:expr
    ) => {
        g_scalar($v, 0, 4, 8, 12, $m[$s0], $m[$s1]);
        g_scalar($v, 1, 5, 9, 13, $m[$s2], $m[$s3]);
        g_scalar($v, 2, 6, 10, 14, $m[$s4], $m[$s5]);
        g_scalar($v, 3, 7, 11, 15, $m[$s6], $m[$s7]);
        g_scalar($v, 0, 5, 10, 15, $m[$s8], $m[$s9]);
        g_scalar($v, 1, 6, 11, 12, $m[$s10], $m[$s11]);
        g_scalar($v, 2, 7, 8, 13, $m[$s12], $m[$s13]);
        g_scalar($v, 3, 4, 9, 14, $m[$s14], $m[$s15]);
    };
}

/// Core BLAKE3 compression returning the first 8 words (chaining value / 32-byte digest).
#[inline(always)]
fn compress_cv(cv: &[u32; 8], m: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 8] {
    let mut v = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];

    // All 7 rounds explicitly unrolled with pre-permuted message schedules.
    blake3_round_scalar!(
        &mut v, m, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    );
    blake3_round_scalar!(
        &mut v, m, 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
    );
    blake3_round_scalar!(
        &mut v, m, 3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1
    );
    blake3_round_scalar!(
        &mut v, m, 10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6
    );
    blake3_round_scalar!(
        &mut v, m, 12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4
    );
    blake3_round_scalar!(
        &mut v, m, 9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7
    );
    blake3_round_scalar!(
        &mut v, m, 11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13
    );

    [
        v[0] ^ v[8],
        v[1] ^ v[9],
        v[2] ^ v[10],
        v[3] ^ v[11],
        v[4] ^ v[12],
        v[5] ^ v[13],
        v[6] ^ v[14],
        v[7] ^ v[15],
    ]
}

#[inline(always)]
fn read_u32_le(block: &[u8; BLOCK_LEN], offset: usize) -> u32 {
    u32::from_le_bytes([
        block[offset],
        block[offset + 1],
        block[offset + 2],
        block[offset + 3],
    ])
}

#[inline(always)]
fn words_from_block(block: &[u8; BLOCK_LEN]) -> [u32; 16] {
    [
        read_u32_le(block, 0),
        read_u32_le(block, 4),
        read_u32_le(block, 8),
        read_u32_le(block, 12),
        read_u32_le(block, 16),
        read_u32_le(block, 20),
        read_u32_le(block, 24),
        read_u32_le(block, 28),
        read_u32_le(block, 32),
        read_u32_le(block, 36),
        read_u32_le(block, 40),
        read_u32_le(block, 44),
        read_u32_le(block, 48),
        read_u32_le(block, 52),
        read_u32_le(block, 56),
        read_u32_le(block, 60),
    ]
}

#[inline(always)]
fn words_from_partial(slice: &[u8]) -> [u32; 16] {
    debug_assert!(slice.len() <= BLOCK_LEN);
    let mut block = [0u8; BLOCK_LEN];
    block[..slice.len()].copy_from_slice(slice);
    words_from_block(&block)
}

#[inline(always)]
fn h256_from_words(words: &[u32; 8]) -> H256 {
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&words[0].to_le_bytes());
    out[4..8].copy_from_slice(&words[1].to_le_bytes());
    out[8..12].copy_from_slice(&words[2].to_le_bytes());
    out[12..16].copy_from_slice(&words[3].to_le_bytes());
    out[16..20].copy_from_slice(&words[4].to_le_bytes());
    out[20..24].copy_from_slice(&words[5].to_le_bytes());
    out[24..28].copy_from_slice(&words[6].to_le_bytes());
    out[28..32].copy_from_slice(&words[7].to_le_bytes());
    H256(out)
}

#[inline(always)]
fn parent_cv(left: &[u32; 8], right: &[u32; 8], flags: u32) -> [u32; 8] {
    let block_words = [
        left[0], left[1], left[2], left[3], left[4], left[5], left[6], left[7], right[0], right[1],
        right[2], right[3], right[4], right[5], right[6], right[7],
    ];
    compress_cv(&IV, &block_words, 0, BLOCK_LEN as u32, PARENT | flags)
}

fn hash_chunk(chunk: &[u8], chunk_counter: u64, extra_final_flags: u32) -> [u32; 8] {
    debug_assert!(chunk.len() <= CHUNK_LEN);
    if chunk.len() <= BLOCK_LEN {
        let words = words_from_partial(chunk);
        return compress_cv(
            &IV,
            &words,
            chunk_counter,
            chunk.len() as u32,
            CHUNK_START | CHUNK_END | extra_final_flags,
        );
    }

    let mut cv = IV;
    let mut offset = 0usize;
    let mut block_idx = 0usize;

    while chunk.len() - offset > BLOCK_LEN {
        let mut block = [0u8; BLOCK_LEN];
        block.copy_from_slice(&chunk[offset..offset + BLOCK_LEN]);
        let words = words_from_block(&block);
        let flags = if block_idx == 0 { CHUNK_START } else { 0 };
        cv = compress_cv(&cv, &words, chunk_counter, BLOCK_LEN as u32, flags);
        offset += BLOCK_LEN;
        block_idx += 1;
    }

    let rem = &chunk[offset..];
    let words = words_from_partial(rem);
    compress_cv(
        &cv,
        &words,
        chunk_counter,
        rem.len() as u32,
        CHUNK_END | extra_final_flags,
    )
}

/// Streaming zero-allocation BLAKE3-256 hasher.
#[derive(Debug, Clone)]
pub struct Blake3Hasher {
    chunk_cv: [u32; 8],
    chunk_counter: u64,
    buf: [u8; BLOCK_LEN],
    buf_len: usize,
    blocks_compressed: u8,
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: usize,
}

impl Default for Blake3Hasher {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3Hasher {
    #[inline]
    pub const fn new() -> Self {
        Self {
            chunk_cv: IV,
            chunk_counter: 0,
            buf: [0u8; BLOCK_LEN],
            buf_len: 0,
            blocks_compressed: 0,
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
        }
    }

    #[inline]
    fn chunk_len(&self) -> usize {
        (self.blocks_compressed as usize) * BLOCK_LEN + self.buf_len
    }

    #[inline]
    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    fn push_cv(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while (total_chunks & 1) == 0 {
            self.cv_stack_len -= 1;
            let left = self.cv_stack[self.cv_stack_len];
            new_cv = parent_cv(&left, &new_cv, 0);
            total_chunks >>= 1;
        }
        self.cv_stack[self.cv_stack_len] = new_cv;
        self.cv_stack_len += 1;
    }

    fn finish_chunk_and_reset(&mut self) {
        let words = words_from_block(&self.buf);
        let flags = self.start_flag() | CHUNK_END;
        let cv = compress_cv(
            &self.chunk_cv,
            &words,
            self.chunk_counter,
            self.buf_len as u32,
            flags,
        );
        self.chunk_counter += 1;
        self.push_cv(cv, self.chunk_counter);
        self.chunk_cv = IV;
        self.buf_len = 0;
        self.blocks_compressed = 0;
    }

    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_len() == CHUNK_LEN {
                self.finish_chunk_and_reset();
            }

            if self.buf_len == BLOCK_LEN {
                let words = words_from_block(&self.buf);
                let flags = self.start_flag();
                self.chunk_cv = compress_cv(
                    &self.chunk_cv,
                    &words,
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    flags,
                );
                self.blocks_compressed += 1;
                self.buf_len = 0;
            }

            let want = BLOCK_LEN - self.buf_len;
            let take = want.min(input.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&input[..take]);
            self.buf_len += take;
            input = &input[take..];
        }
    }

    pub fn finalize(self) -> H256 {
        let words = words_from_partial(&self.buf[..self.buf_len]);
        let start = self.start_flag();
        if self.cv_stack_len == 0 {
            let root = compress_cv(
                &self.chunk_cv,
                &words,
                self.chunk_counter,
                self.buf_len as u32,
                start | CHUNK_END | ROOT,
            );
            return h256_from_words(&root);
        }

        let mut cv = compress_cv(
            &self.chunk_cv,
            &words,
            self.chunk_counter,
            self.buf_len as u32,
            start | CHUNK_END,
        );
        let mut stack_len = self.cv_stack_len;
        while stack_len > 1 {
            stack_len -= 1;
            cv = parent_cv(&self.cv_stack[stack_len], &cv, 0);
        }
        let root = parent_cv(&self.cv_stack[0], &cv, ROOT);
        h256_from_words(&root)
    }
}

/// Spec-exact BLAKE3-256 hash of an arbitrary byte slice.
#[inline]
pub fn blake3_256(input: &[u8]) -> H256 {
    if input.len() <= CHUNK_LEN {
        let words = hash_chunk(input, 0, ROOT);
        return h256_from_words(&words);
    }

    let mut cv_stack = [[0u32; 8]; 54];
    let mut cv_stack_len = 0usize;
    let mut chunk_counter = 0u64;
    let mut offset = 0usize;

    while input.len() - offset > CHUNK_LEN {
        let mut cv = hash_chunk(&input[offset..offset + CHUNK_LEN], chunk_counter, 0);
        chunk_counter += 1;
        let mut total_chunks = chunk_counter;
        while (total_chunks & 1) == 0 {
            cv_stack_len -= 1;
            cv = parent_cv(&cv_stack[cv_stack_len], &cv, 0);
            total_chunks >>= 1;
        }
        cv_stack[cv_stack_len] = cv;
        cv_stack_len += 1;
        offset += CHUNK_LEN;
    }

    let mut cv = hash_chunk(&input[offset..], chunk_counter, 0);
    while cv_stack_len > 1 {
        cv_stack_len -= 1;
        cv = parent_cv(&cv_stack[cv_stack_len], &cv, 0);
    }
    let root = parent_cv(&cv_stack[0], &cv, ROOT);
    h256_from_words(&root)
}

/// Standard 64-byte parent/node BLAKE3-256 hash of `left || right`.
#[inline]
pub fn blake3_hash_64(left: &H256, right: &H256) -> H256 {
    let mut block = [0u8; BLOCK_LEN];
    block[..32].copy_from_slice(&left.0);
    block[32..64].copy_from_slice(&right.0);
    blake3_hash_64_block(&block)
}

#[inline(always)]
fn blake3_hash_64_block(block: &[u8; BLOCK_LEN]) -> H256 {
    let words = words_from_block(block);
    let out = compress_cv(
        &IV,
        &words,
        0,
        BLOCK_LEN as u32,
        CHUNK_START | CHUNK_END | ROOT,
    );
    h256_from_words(&out)
}

/// Leaf hash `BLAKE3-256(key || value)` without heap allocation.
#[inline]
pub fn blake3_hash_leaf(key: &H256, value: &[u8]) -> H256 {
    if value.len() <= BLOCK_LEN - 32 {
        let mut block = [0u8; BLOCK_LEN];
        block[..32].copy_from_slice(&key.0);
        block[32..32 + value.len()].copy_from_slice(value);
        let words = words_from_block(&block);
        let out = compress_cv(
            &IV,
            &words,
            0,
            (32 + value.len()) as u32,
            CHUNK_START | CHUNK_END | ROOT,
        );
        return h256_from_words(&out);
    }
    let mut hasher = Blake3Hasher::new();
    hasher.update(&key.0);
    hasher.update(value);
    hasher.finalize()
}

/// 8-way SIMD BLAKE3-256 over 8 independent 64-byte blocks (AVX2 when available, scalar fallback).
pub fn blake3_hash_64_x8(inputs: &[[u8; 64]; 8]) -> [H256; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified at runtime.
            return unsafe { blake3_hash_64_x8_avx2(inputs) };
        }
    }
    blake3_hash_64_x8_scalar(inputs)
}

#[inline]
fn blake3_hash_64_x8_scalar(inputs: &[[u8; 64]; 8]) -> [H256; 8] {
    [
        blake3_hash_64_block(&inputs[0]),
        blake3_hash_64_block(&inputs[1]),
        blake3_hash_64_block(&inputs[2]),
        blake3_hash_64_block(&inputs[3]),
        blake3_hash_64_block(&inputs[4]),
        blake3_hash_64_block(&inputs[5]),
        blake3_hash_64_block(&inputs[6]),
        blake3_hash_64_block(&inputs[7]),
    ]
}

/// 16-way SIMD BLAKE3-256 over 16 independent 64-byte blocks (AVX-512F when available, else 2x x8).
pub fn blake3_hash_64_x16(inputs: &[[u8; 64]; 16]) -> [H256; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support verified at runtime.
            return unsafe { blake3_hash_64_x16_avx512(inputs) };
        }
    }
    let lo = blake3_hash_64_x8(&[
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
    ]);
    let hi = blake3_hash_64_x8(&[
        inputs[8], inputs[9], inputs[10], inputs[11], inputs[12], inputs[13], inputs[14],
        inputs[15],
    ]);
    [
        lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3], hi[4],
        hi[5], hi[6], hi[7],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blake3_hash_64_x8_avx2(inputs: &[[u8; 64]; 8]) -> [H256; 8] {
    use core::arch::x86_64::*;

    let rot16_mask = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9,
        14, 15, 12, 13,
    );
    let rot8_mask = _mm256_setr_epi8(
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12, 1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8,
        13, 14, 15, 12,
    );

    macro_rules! load_word_x8 {
        ($off:expr) => {{
            let ws = [
                read_u32_le(&inputs[0], $off),
                read_u32_le(&inputs[1], $off),
                read_u32_le(&inputs[2], $off),
                read_u32_le(&inputs[3], $off),
                read_u32_le(&inputs[4], $off),
                read_u32_le(&inputs[5], $off),
                read_u32_le(&inputs[6], $off),
                read_u32_le(&inputs[7], $off),
            ];
            // SAFETY: ws has 8 u32s (32 bytes).
            unsafe { _mm256_loadu_si256(ws.as_ptr().cast()) }
        }};
    }

    let m = [
        load_word_x8!(0),
        load_word_x8!(4),
        load_word_x8!(8),
        load_word_x8!(12),
        load_word_x8!(16),
        load_word_x8!(20),
        load_word_x8!(24),
        load_word_x8!(28),
        load_word_x8!(32),
        load_word_x8!(36),
        load_word_x8!(40),
        load_word_x8!(44),
        load_word_x8!(48),
        load_word_x8!(52),
        load_word_x8!(56),
        load_word_x8!(60),
    ];

    let mut v = [
        _mm256_set1_epi32(IV[0] as i32),
        _mm256_set1_epi32(IV[1] as i32),
        _mm256_set1_epi32(IV[2] as i32),
        _mm256_set1_epi32(IV[3] as i32),
        _mm256_set1_epi32(IV[4] as i32),
        _mm256_set1_epi32(IV[5] as i32),
        _mm256_set1_epi32(IV[6] as i32),
        _mm256_set1_epi32(IV[7] as i32),
        _mm256_set1_epi32(IV[0] as i32),
        _mm256_set1_epi32(IV[1] as i32),
        _mm256_set1_epi32(IV[2] as i32),
        _mm256_set1_epi32(IV[3] as i32),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_set1_epi32(BLOCK_LEN as i32),
        _mm256_set1_epi32((CHUNK_START | CHUNK_END | ROOT) as i32),
    ];

    macro_rules! g_avx2 {
        ($a:expr, $b:expr, $c:expr, $d:expr, $mx:expr, $my:expr) => {{
            v[$a] = _mm256_add_epi32(_mm256_add_epi32(v[$a], v[$b]), $mx);
            v[$d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[$d], v[$a]), rot16_mask);
            v[$c] = _mm256_add_epi32(v[$c], v[$d]);
            let t12 = _mm256_xor_si256(v[$b], v[$c]);
            v[$b] = _mm256_or_si256(_mm256_srli_epi32::<12>(t12), _mm256_slli_epi32::<20>(t12));
            v[$a] = _mm256_add_epi32(_mm256_add_epi32(v[$a], v[$b]), $my);
            v[$d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[$d], v[$a]), rot8_mask);
            v[$c] = _mm256_add_epi32(v[$c], v[$d]);
            let t7 = _mm256_xor_si256(v[$b], v[$c]);
            v[$b] = _mm256_or_si256(_mm256_srli_epi32::<7>(t7), _mm256_slli_epi32::<25>(t7));
        }};
    }

    macro_rules! round_avx2 {
        (
            $s0:expr, $s1:expr, $s2:expr, $s3:expr,
            $s4:expr, $s5:expr, $s6:expr, $s7:expr,
            $s8:expr, $s9:expr, $s10:expr, $s11:expr,
            $s12:expr, $s13:expr, $s14:expr, $s15:expr
        ) => {
            g_avx2!(0, 4, 8, 12, m[$s0], m[$s1]);
            g_avx2!(1, 5, 9, 13, m[$s2], m[$s3]);
            g_avx2!(2, 6, 10, 14, m[$s4], m[$s5]);
            g_avx2!(3, 7, 11, 15, m[$s6], m[$s7]);
            g_avx2!(0, 5, 10, 15, m[$s8], m[$s9]);
            g_avx2!(1, 6, 11, 12, m[$s10], m[$s11]);
            g_avx2!(2, 7, 8, 13, m[$s12], m[$s13]);
            g_avx2!(3, 4, 9, 14, m[$s14], m[$s15]);
        };
    }

    round_avx2!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    round_avx2!(2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
    round_avx2!(3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1);
    round_avx2!(10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6);
    round_avx2!(12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4);
    round_avx2!(9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7);
    round_avx2!(11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13);

    let mut out = [[0u8; 32]; 8];
    macro_rules! store_word_x8 {
        ($i:expr) => {{
            let x = _mm256_xor_si256(v[$i], v[$i + 8]);
            let mut tmp = [0u32; 8];
            // SAFETY: tmp has 8 u32s (32 bytes).
            unsafe { _mm256_storeu_si256(tmp.as_mut_ptr().cast(), x) };
            let off = $i * 4;
            out[0][off..off + 4].copy_from_slice(&tmp[0].to_le_bytes());
            out[1][off..off + 4].copy_from_slice(&tmp[1].to_le_bytes());
            out[2][off..off + 4].copy_from_slice(&tmp[2].to_le_bytes());
            out[3][off..off + 4].copy_from_slice(&tmp[3].to_le_bytes());
            out[4][off..off + 4].copy_from_slice(&tmp[4].to_le_bytes());
            out[5][off..off + 4].copy_from_slice(&tmp[5].to_le_bytes());
            out[6][off..off + 4].copy_from_slice(&tmp[6].to_le_bytes());
            out[7][off..off + 4].copy_from_slice(&tmp[7].to_le_bytes());
        }};
    }

    store_word_x8!(0);
    store_word_x8!(1);
    store_word_x8!(2);
    store_word_x8!(3);
    store_word_x8!(4);
    store_word_x8!(5);
    store_word_x8!(6);
    store_word_x8!(7);

    [
        H256(out[0]),
        H256(out[1]),
        H256(out[2]),
        H256(out[3]),
        H256(out[4]),
        H256(out[5]),
        H256(out[6]),
        H256(out[7]),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn blake3_hash_64_x16_avx512(inputs: &[[u8; 64]; 16]) -> [H256; 16] {
    use core::arch::x86_64::*;

    macro_rules! load_word_x16 {
        ($off:expr) => {{
            let ws = [
                read_u32_le(&inputs[0], $off),
                read_u32_le(&inputs[1], $off),
                read_u32_le(&inputs[2], $off),
                read_u32_le(&inputs[3], $off),
                read_u32_le(&inputs[4], $off),
                read_u32_le(&inputs[5], $off),
                read_u32_le(&inputs[6], $off),
                read_u32_le(&inputs[7], $off),
                read_u32_le(&inputs[8], $off),
                read_u32_le(&inputs[9], $off),
                read_u32_le(&inputs[10], $off),
                read_u32_le(&inputs[11], $off),
                read_u32_le(&inputs[12], $off),
                read_u32_le(&inputs[13], $off),
                read_u32_le(&inputs[14], $off),
                read_u32_le(&inputs[15], $off),
            ];
            // SAFETY: ws has 16 u32s (64 bytes).
            unsafe { _mm512_loadu_si512(ws.as_ptr().cast()) }
        }};
    }

    let m = [
        load_word_x16!(0),
        load_word_x16!(4),
        load_word_x16!(8),
        load_word_x16!(12),
        load_word_x16!(16),
        load_word_x16!(20),
        load_word_x16!(24),
        load_word_x16!(28),
        load_word_x16!(32),
        load_word_x16!(36),
        load_word_x16!(40),
        load_word_x16!(44),
        load_word_x16!(48),
        load_word_x16!(52),
        load_word_x16!(56),
        load_word_x16!(60),
    ];

    let mut v = [
        _mm512_set1_epi32(IV[0] as i32),
        _mm512_set1_epi32(IV[1] as i32),
        _mm512_set1_epi32(IV[2] as i32),
        _mm512_set1_epi32(IV[3] as i32),
        _mm512_set1_epi32(IV[4] as i32),
        _mm512_set1_epi32(IV[5] as i32),
        _mm512_set1_epi32(IV[6] as i32),
        _mm512_set1_epi32(IV[7] as i32),
        _mm512_set1_epi32(IV[0] as i32),
        _mm512_set1_epi32(IV[1] as i32),
        _mm512_set1_epi32(IV[2] as i32),
        _mm512_set1_epi32(IV[3] as i32),
        _mm512_setzero_si512(),
        _mm512_setzero_si512(),
        _mm512_set1_epi32(BLOCK_LEN as i32),
        _mm512_set1_epi32((CHUNK_START | CHUNK_END | ROOT) as i32),
    ];

    macro_rules! g_avx512 {
        ($a:expr, $b:expr, $c:expr, $d:expr, $mx:expr, $my:expr) => {{
            v[$a] = _mm512_add_epi32(_mm512_add_epi32(v[$a], v[$b]), $mx);
            v[$d] = _mm512_ror_epi32::<16>(_mm512_xor_si512(v[$d], v[$a]));
            v[$c] = _mm512_add_epi32(v[$c], v[$d]);
            v[$b] = _mm512_ror_epi32::<12>(_mm512_xor_si512(v[$b], v[$c]));
            v[$a] = _mm512_add_epi32(_mm512_add_epi32(v[$a], v[$b]), $my);
            v[$d] = _mm512_ror_epi32::<8>(_mm512_xor_si512(v[$d], v[$a]));
            v[$c] = _mm512_add_epi32(v[$c], v[$d]);
            v[$b] = _mm512_ror_epi32::<7>(_mm512_xor_si512(v[$b], v[$c]));
        }};
    }

    macro_rules! round_avx512 {
        (
            $s0:expr, $s1:expr, $s2:expr, $s3:expr,
            $s4:expr, $s5:expr, $s6:expr, $s7:expr,
            $s8:expr, $s9:expr, $s10:expr, $s11:expr,
            $s12:expr, $s13:expr, $s14:expr, $s15:expr
        ) => {
            g_avx512!(0, 4, 8, 12, m[$s0], m[$s1]);
            g_avx512!(1, 5, 9, 13, m[$s2], m[$s3]);
            g_avx512!(2, 6, 10, 14, m[$s4], m[$s5]);
            g_avx512!(3, 7, 11, 15, m[$s6], m[$s7]);
            g_avx512!(0, 5, 10, 15, m[$s8], m[$s9]);
            g_avx512!(1, 6, 11, 12, m[$s10], m[$s11]);
            g_avx512!(2, 7, 8, 13, m[$s12], m[$s13]);
            g_avx512!(3, 4, 9, 14, m[$s14], m[$s15]);
        };
    }

    round_avx512!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    round_avx512!(2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
    round_avx512!(3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1);
    round_avx512!(10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6);
    round_avx512!(12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4);
    round_avx512!(9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7);
    round_avx512!(11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13);

    let mut out = [[0u8; 32]; 16];
    macro_rules! store_word_x16 {
        ($i:expr) => {{
            let x = _mm512_xor_si512(v[$i], v[$i + 8]);
            let mut tmp = [0u32; 16];
            // SAFETY: tmp has 16 u32s (64 bytes).
            unsafe { _mm512_storeu_si512(tmp.as_mut_ptr().cast(), x) };
            let off = $i * 4;
            out[0][off..off + 4].copy_from_slice(&tmp[0].to_le_bytes());
            out[1][off..off + 4].copy_from_slice(&tmp[1].to_le_bytes());
            out[2][off..off + 4].copy_from_slice(&tmp[2].to_le_bytes());
            out[3][off..off + 4].copy_from_slice(&tmp[3].to_le_bytes());
            out[4][off..off + 4].copy_from_slice(&tmp[4].to_le_bytes());
            out[5][off..off + 4].copy_from_slice(&tmp[5].to_le_bytes());
            out[6][off..off + 4].copy_from_slice(&tmp[6].to_le_bytes());
            out[7][off..off + 4].copy_from_slice(&tmp[7].to_le_bytes());
            out[8][off..off + 4].copy_from_slice(&tmp[8].to_le_bytes());
            out[9][off..off + 4].copy_from_slice(&tmp[9].to_le_bytes());
            out[10][off..off + 4].copy_from_slice(&tmp[10].to_le_bytes());
            out[11][off..off + 4].copy_from_slice(&tmp[11].to_le_bytes());
            out[12][off..off + 4].copy_from_slice(&tmp[12].to_le_bytes());
            out[13][off..off + 4].copy_from_slice(&tmp[13].to_le_bytes());
            out[14][off..off + 4].copy_from_slice(&tmp[14].to_le_bytes());
            out[15][off..off + 4].copy_from_slice(&tmp[15].to_le_bytes());
        }};
    }

    store_word_x16!(0);
    store_word_x16!(1);
    store_word_x16!(2);
    store_word_x16!(3);
    store_word_x16!(4);
    store_word_x16!(5);
    store_word_x16!(6);
    store_word_x16!(7);

    [
        H256(out[0]),
        H256(out[1]),
        H256(out[2]),
        H256(out[3]),
        H256(out[4]),
        H256(out[5]),
        H256(out[6]),
        H256(out[7]),
        H256(out[8]),
        H256(out[9]),
        H256(out[10]),
        H256(out[11]),
        H256(out[12]),
        H256(out[13]),
        H256(out[14]),
        H256(out[15]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(h: &H256) -> String {
        let mut s = String::with_capacity(64);
        for b in h.0 {
            use core::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn official_input(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push((i % 251) as u8);
        }
        out
    }

    #[test]
    fn blake3_official_test_vectors() {
        // Official BLAKE3 test vectors (input[i] = i % 251):
        let cases: &[(usize, &str)] = &[
            (
                0,
                "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
            ),
            (
                1,
                "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
            ),
            (
                64,
                "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
            ),
            (
                65,
                "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
            ),
            (
                1024,
                "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            ),
            (
                1025,
                "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
            ),
        ];

        for &(len, expected) in cases {
            let input = official_input(len);
            let h = blake3_256(&input);
            assert_eq!(to_hex(&h), expected, "mismatch for official len={len}");

            // Streaming hasher must match one-shot bit-for-bit across odd chunkings.
            let mut hasher = Blake3Hasher::new();
            let mut pos = 0usize;
            let mut step = 1usize;
            while pos < input.len() {
                let end = (pos + step).min(input.len());
                hasher.update(&input[pos..end]);
                pos = end;
                step = (step * 7 + 3) % 131 + 1;
            }
            assert_eq!(hasher.finalize(), h, "streaming mismatch for len={len}");
        }
    }

    #[test]
    fn blake3_multi_chunk_streaming_matches_oneshot() {
        for len in [1024, 1025, 2047, 2048, 2049, 3072, 4096, 5123, 10240] {
            let input = official_input(len);
            let oneshot = blake3_256(&input);
            let mut hasher = Blake3Hasher::new();
            for chunk in input.chunks(97) {
                hasher.update(chunk);
            }
            assert_eq!(hasher.finalize(), oneshot, "len={len}");
        }
    }

    #[test]
    fn blake3_hash_64_and_leaf_match_blake3_256() {
        let mut left = [0u8; 32];
        let mut right = [0u8; 32];
        for i in 0..32 {
            left[i] = (i as u8).wrapping_mul(13).wrapping_add(7);
            right[i] = (i as u8).wrapping_mul(29).wrapping_add(3);
        }
        let l = H256(left);
        let r = H256(right);
        let mut cat = [0u8; 64];
        cat[..32].copy_from_slice(&left);
        cat[32..64].copy_from_slice(&right);
        assert_eq!(blake3_hash_64(&l, &r), blake3_256(&cat));

        for vlen in [0usize, 1, 31, 32, 33, 100, 1024, 2050] {
            let val = official_input(vlen);
            let mut full = Vec::with_capacity(32 + vlen);
            full.extend_from_slice(&left);
            full.extend_from_slice(&val);
            assert_eq!(blake3_hash_leaf(&l, &val), blake3_256(&full), "vlen={vlen}");
        }
    }

    #[test]
    fn blake3_simd_x8_and_x16_match_scalar_bit_exact() {
        let mut blocks16 = [[0u8; 64]; 16];
        for (lane, block) in blocks16.iter_mut().enumerate() {
            for (i, byte) in block.iter_mut().enumerate() {
                *byte = ((lane * 73 + i * 19 + 11) & 0xff) as u8;
            }
        }

        let mut expected = [H256::ZERO; 16];
        for i in 0..16 {
            expected[i] = blake3_256(&blocks16[i]);
        }

        let blocks8_lo: [[u8; 64]; 8] = [
            blocks16[0],
            blocks16[1],
            blocks16[2],
            blocks16[3],
            blocks16[4],
            blocks16[5],
            blocks16[6],
            blocks16[7],
        ];
        let blocks8_hi: [[u8; 64]; 8] = [
            blocks16[8],
            blocks16[9],
            blocks16[10],
            blocks16[11],
            blocks16[12],
            blocks16[13],
            blocks16[14],
            blocks16[15],
        ];

        let got_x8_lo = blake3_hash_64_x8(&blocks8_lo);
        let got_x8_hi = blake3_hash_64_x8(&blocks8_hi);
        let got_x16 = blake3_hash_64_x16(&blocks16);

        assert_eq!(got_x8_lo, expected[0..8]);
        assert_eq!(got_x8_hi, expected[8..16]);
        assert_eq!(got_x16, expected);
    }
}
