use crate::types::H256;

const RATE: usize = 136;

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const RHO: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

#[inline(always)]
fn keccak_f1600(a: &mut [u64; 25]) {
    for &rc in &RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            a[x] ^= d;
            a[x + 5] ^= d;
            a[x + 10] ^= d;
            a[x + 15] ^= d;
            a[x + 20] ^= d;
        }
        let mut current = a[1];
        for i in 0..24 {
            let j = PI[i];
            let tmp = a[j];
            a[j] = current.rotate_left(RHO[i]);
            current = tmp;
        }
        for y in (0..25).step_by(5) {
            let t0 = a[y];
            let t1 = a[y + 1];
            let t2 = a[y + 2];
            let t3 = a[y + 3];
            let t4 = a[y + 4];
            a[y] = t0 ^ ((!t1) & t2);
            a[y + 1] = t1 ^ ((!t2) & t3);
            a[y + 2] = t2 ^ ((!t3) & t4);
            a[y + 3] = t3 ^ ((!t4) & t0);
            a[y + 4] = t4 ^ ((!t0) & t1);
        }
        a[0] ^= rc;
    }
}

/// Streaming zero-allocation Keccak-256 hasher.
#[derive(Debug, Clone)]
pub struct KeccakHasher {
    state: [u64; 25],
    buf: [u8; RATE],
    pos: usize,
}

impl Default for KeccakHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl KeccakHasher {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: [0u64; 25],
            buf: [0u8; RATE],
            pos: 0,
        }
    }

    pub fn update(&mut self, mut input: &[u8]) {
        if self.pos > 0 {
            let take = (RATE - self.pos).min(input.len());
            self.buf[self.pos..self.pos + take].copy_from_slice(&input[..take]);
            self.pos += take;
            input = &input[take..];
            if self.pos == RATE {
                absorb_block(&mut self.state, &self.buf);
                self.pos = 0;
            }
        }
        while input.len() >= RATE {
            absorb_block(&mut self.state, &input[..RATE]);
            input = &input[RATE..];
        }
        if !input.is_empty() {
            self.buf[..input.len()].copy_from_slice(input);
            self.pos = input.len();
        }
    }

    pub fn finalize(mut self) -> H256 {
        self.buf[self.pos..RATE].fill(0);
        self.buf[self.pos] ^= 0x01;
        self.buf[RATE - 1] ^= 0x80;
        absorb_block(&mut self.state, &self.buf);
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..(i + 1) * 8].copy_from_slice(&self.state[i].to_le_bytes());
        }
        H256(out)
    }
}

#[inline(always)]
fn absorb_block(state: &mut [u64; 25], block: &[u8]) {
    debug_assert!(block.len() >= RATE);
    for (i, slot) in state.iter_mut().enumerate().take(17) {
        let o = i * 8;
        let w = u64::from_le_bytes([
            block[o],
            block[o + 1],
            block[o + 2],
            block[o + 3],
            block[o + 4],
            block[o + 5],
            block[o + 6],
            block[o + 7],
        ]);
        *slot ^= w;
    }
    keccak_f1600(state);
}

#[inline]
pub fn keccak256(input: &[u8]) -> H256 {
    let mut state = [0u64; 25];
    let mut rem = input;
    while rem.len() >= RATE {
        absorb_block(&mut state, &rem[..RATE]);
        rem = &rem[RATE..];
    }
    let mut pad = [0u8; RATE];
    pad[..rem.len()].copy_from_slice(rem);
    pad[rem.len()] ^= 0x01;
    pad[RATE - 1] ^= 0x80;
    absorb_block(&mut state, &pad);
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    H256(out)
}

/// 4-way SIMD Keccak-256 over 4 independent byte slices (AVX2 when available, scalar fallback).
pub fn keccak256_x4(inputs: [&[u8]; 4]) -> [H256; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            let max_len = inputs.iter().map(|s| s.len()).max().unwrap_or(0);
            if max_len < RATE {
                // Fast path: all 4 inputs fit in a single Keccak rate block (< 136 bytes).
                // SAFETY: AVX2 checked at runtime.
                return unsafe { keccak256_x4_single_block_avx2(inputs) };
            }
            // SAFETY: AVX2 checked at runtime.
            return unsafe { keccak256_x4_multi_block_avx2(inputs) };
        }
    }
    [
        keccak256(inputs[0]),
        keccak256(inputs[1]),
        keccak256(inputs[2]),
        keccak256(inputs[3]),
    ]
}

/// 8-way SIMD Keccak-256 over 8 independent byte slices (AVX-512F when available, else 2x AVX2).
pub fn keccak256_x8(inputs: [&[u8]; 8]) -> [H256; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            let max_len = inputs.iter().map(|s| s.len()).max().unwrap_or(0);
            if max_len < RATE {
                // SAFETY: AVX-512F verified at runtime.
                return unsafe { keccak256_x8_single_block_avx512(inputs) };
            }
            // SAFETY: AVX-512F verified at runtime.
            return unsafe { keccak256_x8_multi_block_avx512(inputs) };
        }
    }
    let a = keccak256_x4([inputs[0], inputs[1], inputs[2], inputs[3]]);
    let b = keccak256_x4([inputs[4], inputs[5], inputs[6], inputs[7]]);
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn keccak_f1600_x4_avx2(a: &mut [core::arch::x86_64::__m256i; 25]) {
    use core::arch::x86_64::*;

    macro_rules! rotl64_x4 {
        ($v:expr, $r:expr) => {
            _mm256_or_si256(
                _mm256_slli_epi64::<{ $r }>($v),
                _mm256_srli_epi64::<{ 64 - $r }>($v),
            )
        };
    }

    for &rc in &RC {
        let mut c = [_mm256_setzero_si256(); 5];
        for x in 0..5 {
            let t = _mm256_xor_si256(a[x], a[x + 5]);
            let t = _mm256_xor_si256(t, a[x + 10]);
            let t = _mm256_xor_si256(t, a[x + 15]);
            c[x] = _mm256_xor_si256(t, a[x + 20]);
        }
        for x in 0..5 {
            let r1 = rotl64_x4!(c[(x + 1) % 5], 1);
            let d = _mm256_xor_si256(c[(x + 4) % 5], r1);
            a[x] = _mm256_xor_si256(a[x], d);
            a[x + 5] = _mm256_xor_si256(a[x + 5], d);
            a[x + 10] = _mm256_xor_si256(a[x + 10], d);
            a[x + 15] = _mm256_xor_si256(a[x + 15], d);
            a[x + 20] = _mm256_xor_si256(a[x + 20], d);
        }
        let mut cur = a[1];
        macro_rules! step_pi_rho {
            ($(($j:expr, $r:expr)),* $(,)?) => {
                $(
                    let tmp = a[$j];
                    a[$j] = rotl64_x4!(cur, $r);
                    cur = tmp;
                )*
            };
        }
        step_pi_rho!(
            (10, 1),
            (7, 3),
            (11, 6),
            (17, 10),
            (18, 15),
            (3, 21),
            (5, 28),
            (16, 36),
            (8, 45),
            (21, 55),
            (24, 2),
            (4, 14),
            (15, 27),
            (23, 41),
            (19, 56),
            (13, 8),
            (12, 25),
            (2, 43),
            (20, 62),
            (14, 18),
            (22, 39),
            (9, 61),
            (6, 20),
            (1, 44),
        );
        let _ = cur;
        for y in (0..25).step_by(5) {
            let t0 = a[y];
            let t1 = a[y + 1];
            let t2 = a[y + 2];
            let t3 = a[y + 3];
            let t4 = a[y + 4];
            a[y] = _mm256_xor_si256(t0, _mm256_andnot_si256(t1, t2));
            a[y + 1] = _mm256_xor_si256(t1, _mm256_andnot_si256(t2, t3));
            a[y + 2] = _mm256_xor_si256(t2, _mm256_andnot_si256(t3, t4));
            a[y + 3] = _mm256_xor_si256(t3, _mm256_andnot_si256(t4, t0));
            a[y + 4] = _mm256_xor_si256(t4, _mm256_andnot_si256(t0, t1));
        }
        a[0] = _mm256_xor_si256(a[0], _mm256_set1_epi64x(rc as i64));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn keccak256_x4_single_block_avx2(inputs: [&[u8]; 4]) -> [H256; 4] {
    use core::arch::x86_64::*;
    let mut pads = [[0u8; RATE]; 4];
    for lane in 0..4 {
        let s = inputs[lane];
        pads[lane][..s.len()].copy_from_slice(s);
        pads[lane][s.len()] ^= 0x01;
        pads[lane][RATE - 1] ^= 0x80;
    }
    let mut state = [_mm256_setzero_si256(); 25];
    for (i, slot) in state.iter_mut().enumerate().take(17) {
        let o = i * 8;
        let w0 = u64::from_le_bytes(pads[0][o..o + 8].try_into().unwrap_or([0; 8])) as i64;
        let w1 = u64::from_le_bytes(pads[1][o..o + 8].try_into().unwrap_or([0; 8])) as i64;
        let w2 = u64::from_le_bytes(pads[2][o..o + 8].try_into().unwrap_or([0; 8])) as i64;
        let w3 = u64::from_le_bytes(pads[3][o..o + 8].try_into().unwrap_or([0; 8])) as i64;
        *slot = _mm256_set_epi64x(w3, w2, w1, w0);
    }
    unsafe { keccak_f1600_x4_avx2(&mut state) };
    unsafe { extract_x4_avx2(&state) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn keccak256_x4_multi_block_avx2(inputs: [&[u8]; 4]) -> [H256; 4] {
    use core::arch::x86_64::*;
    let mut state = [_mm256_setzero_si256(); 25];
    let mut done = [false; 4];
    let mut out = [H256::ZERO; 4];
    let mut offset = 0usize;

    loop {
        let mut any_active = false;
        let mut finished_this_round = [false; 4];
        let mut blocks = [[0u8; RATE]; 4];

        for lane in 0..4 {
            if done[lane] {
                continue;
            }
            any_active = true;
            let s = inputs[lane];
            if offset + RATE <= s.len() {
                blocks[lane].copy_from_slice(&s[offset..offset + RATE]);
            } else {
                let rem = s.len().saturating_sub(offset);
                if rem > 0 {
                    blocks[lane][..rem].copy_from_slice(&s[offset..]);
                }
                blocks[lane][rem] ^= 0x01;
                blocks[lane][RATE - 1] ^= 0x80;
                finished_this_round[lane] = true;
            }
        }
        if !any_active {
            break;
        }
        for (i, slot) in state.iter_mut().enumerate().take(17) {
            let o = i * 8;
            let w0 = u64::from_le_bytes(blocks[0][o..o + 8].try_into().unwrap_or([0; 8])) as i64;
            let w1 = u64::from_le_bytes(blocks[1][o..o + 8].try_into().unwrap_or([0; 8])) as i64;
            let w2 = u64::from_le_bytes(blocks[2][o..o + 8].try_into().unwrap_or([0; 8])) as i64;
            let w3 = u64::from_le_bytes(blocks[3][o..o + 8].try_into().unwrap_or([0; 8])) as i64;
            *slot = _mm256_xor_si256(*slot, _mm256_set_epi64x(w3, w2, w1, w0));
        }
        unsafe { keccak_f1600_x4_avx2(&mut state) };

        if finished_this_round.iter().any(|&b| b) {
            let snap = unsafe { extract_x4_avx2(&state) };
            for lane in 0..4 {
                if finished_this_round[lane] {
                    out[lane] = snap[lane];
                    done[lane] = true;
                }
            }
        }
        offset += RATE;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn extract_x4_avx2(state: &[core::arch::x86_64::__m256i; 25]) -> [H256; 4] {
    use core::arch::x86_64::_mm256_storeu_si256;
    let mut out = [[0u8; 32]; 4];
    for i in 0..4 {
        let mut tmp = [0u64; 4];
        // SAFETY: tmp has space for 4 u64s (32 bytes).
        unsafe { _mm256_storeu_si256(tmp.as_mut_ptr().cast(), state[i]) };
        for lane in 0..4 {
            out[lane][i * 8..(i + 1) * 8].copy_from_slice(&tmp[lane].to_le_bytes());
        }
    }
    [H256(out[0]), H256(out[1]), H256(out[2]), H256(out[3])]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn keccak_f1600_x8_avx512(a: &mut [core::arch::x86_64::__m512i; 25]) {
    use core::arch::x86_64::*;

    for &rc in &RC {
        let mut c = [_mm512_setzero_si512(); 5];
        for x in 0..5 {
            // ternarylogic 0x96 = A ^ B ^ C in one instruction.
            let t = _mm512_ternarylogic_epi64(a[x], a[x + 5], a[x + 10], 0x96);
            c[x] = _mm512_ternarylogic_epi64(t, a[x + 15], a[x + 20], 0x96);
        }
        for x in 0..5 {
            let r1 = _mm512_rol_epi64::<1>(c[(x + 1) % 5]);
            let d = _mm512_xor_si512(c[(x + 4) % 5], r1);
            a[x] = _mm512_xor_si512(a[x], d);
            a[x + 5] = _mm512_xor_si512(a[x + 5], d);
            a[x + 10] = _mm512_xor_si512(a[x + 10], d);
            a[x + 15] = _mm512_xor_si512(a[x + 15], d);
            a[x + 20] = _mm512_xor_si512(a[x + 20], d);
        }
        let mut cur = a[1];
        macro_rules! step_pi_rho {
            ($(($j:expr, $r:expr)),* $(,)?) => {
                $(
                    let tmp = a[$j];
                    a[$j] = _mm512_rol_epi64::<{$r}>(cur);
                    cur = tmp;
                )*
            };
        }
        step_pi_rho!(
            (10, 1),
            (7, 3),
            (11, 6),
            (17, 10),
            (18, 15),
            (3, 21),
            (5, 28),
            (16, 36),
            (8, 45),
            (21, 55),
            (24, 2),
            (4, 14),
            (15, 27),
            (23, 41),
            (19, 56),
            (13, 8),
            (12, 25),
            (2, 43),
            (20, 62),
            (14, 18),
            (22, 39),
            (9, 61),
            (6, 20),
            (1, 44),
        );
        let _ = cur;
        for y in (0..25).step_by(5) {
            let t0 = a[y];
            let t1 = a[y + 1];
            let t2 = a[y + 2];
            let t3 = a[y + 3];
            let t4 = a[y + 4];
            // ternarylogic 0xD2 = A ^ ((~B) & C) in one single AVX-512 instruction.
            a[y] = _mm512_ternarylogic_epi64(t0, t1, t2, 0xd2);
            a[y + 1] = _mm512_ternarylogic_epi64(t1, t2, t3, 0xd2);
            a[y + 2] = _mm512_ternarylogic_epi64(t2, t3, t4, 0xd2);
            a[y + 3] = _mm512_ternarylogic_epi64(t3, t4, t0, 0xd2);
            a[y + 4] = _mm512_ternarylogic_epi64(t4, t0, t1, 0xd2);
        }
        a[0] = _mm512_xor_si512(a[0], _mm512_set1_epi64(rc as i64));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn keccak256_x8_single_block_avx512(inputs: [&[u8]; 8]) -> [H256; 8] {
    use core::arch::x86_64::*;
    let mut pads = [[0u8; RATE]; 8];
    for lane in 0..8 {
        let s = inputs[lane];
        pads[lane][..s.len()].copy_from_slice(s);
        pads[lane][s.len()] ^= 0x01;
        pads[lane][RATE - 1] ^= 0x80;
    }
    let mut state = [_mm512_setzero_si512(); 25];
    for (i, slot) in state.iter_mut().enumerate().take(17) {
        let o = i * 8;
        let mut ws = [0u64; 8];
        for (lane, w) in ws.iter_mut().enumerate() {
            *w = u64::from_le_bytes(pads[lane][o..o + 8].try_into().unwrap_or([0; 8]));
        }
        // SAFETY: ws has 8 u64s (64 bytes).
        *slot = unsafe { _mm512_loadu_si512(ws.as_ptr().cast()) };
    }
    unsafe { keccak_f1600_x8_avx512(&mut state) };
    unsafe { extract_x8_avx512(&state) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn keccak256_x8_multi_block_avx512(inputs: [&[u8]; 8]) -> [H256; 8] {
    use core::arch::x86_64::*;
    let mut state = [_mm512_setzero_si512(); 25];
    let mut done = [false; 8];
    let mut out = [H256::ZERO; 8];
    let mut offset = 0usize;

    loop {
        let mut any_active = false;
        let mut finished_this_round = [false; 8];
        let mut blocks = [[0u8; RATE]; 8];

        for lane in 0..8 {
            if done[lane] {
                continue;
            }
            any_active = true;
            let s = inputs[lane];
            if offset + RATE <= s.len() {
                blocks[lane].copy_from_slice(&s[offset..offset + RATE]);
            } else {
                let rem = s.len().saturating_sub(offset);
                if rem > 0 {
                    blocks[lane][..rem].copy_from_slice(&s[offset..]);
                }
                blocks[lane][rem] ^= 0x01;
                blocks[lane][RATE - 1] ^= 0x80;
                finished_this_round[lane] = true;
            }
        }
        if !any_active {
            break;
        }
        for (i, slot) in state.iter_mut().enumerate().take(17) {
            let o = i * 8;
            let mut ws = [0u64; 8];
            for (lane, w) in ws.iter_mut().enumerate() {
                *w = u64::from_le_bytes(blocks[lane][o..o + 8].try_into().unwrap_or([0; 8]));
            }
            // SAFETY: ws has 8 u64s (64 bytes).
            let v = unsafe { _mm512_loadu_si512(ws.as_ptr().cast()) };
            *slot = _mm512_xor_si512(*slot, v);
        }
        unsafe { keccak_f1600_x8_avx512(&mut state) };

        if finished_this_round.iter().any(|&b| b) {
            let snap = unsafe { extract_x8_avx512(&state) };
            for lane in 0..8 {
                if finished_this_round[lane] {
                    out[lane] = snap[lane];
                    done[lane] = true;
                }
            }
        }
        offset += RATE;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn extract_x8_avx512(state: &[core::arch::x86_64::__m512i; 25]) -> [H256; 8] {
    use core::arch::x86_64::_mm512_storeu_si512;
    let mut out = [[0u8; 32]; 8];
    for i in 0..4 {
        let mut tmp = [0u64; 8];
        // SAFETY: tmp has space for 8 u64s (64 bytes).
        unsafe { _mm512_storeu_si512(tmp.as_mut_ptr().cast(), state[i]) };
        for lane in 0..8 {
            out[lane][i * 8..(i + 1) * 8].copy_from_slice(&tmp[lane].to_le_bytes());
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{EMPTY_CODE_HASH, EMPTY_ROOT_HASH};

    #[test]
    fn keccak_vectors_and_simd_equivalence() {
        assert_eq!(keccak256(b""), EMPTY_CODE_HASH);
        assert_eq!(keccak256(&[0x80]), EMPTY_ROOT_HASH);

        // Multi-block inputs (including exact RATE boundaries 135, 136, 137, 532).
        let lens = [0usize, 1, 32, 64, 135, 136, 137, 532];
        let mut bufs = Vec::new();
        for (i, &l) in lens.iter().enumerate() {
            let mut b = vec![0u8; l];
            for (j, byte) in b.iter_mut().enumerate() {
                *byte = ((i * 31 + j * 17) & 0xff) as u8;
            }
            bufs.push(b);
        }
        let x8 = keccak256_x8([
            &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], &bufs[7],
        ]);
        for i in 0..8 {
            let mut h = KeccakHasher::new();
            h.update(&bufs[i]);
            let expected = keccak256(&bufs[i]);
            assert_eq!(x8[i], expected, "x8 mismatch at lane {i} len {}", lens[i]);
            assert_eq!(h.finalize(), expected, "streaming mismatch at lane {i}");
        }
        let x4 = keccak256_x4([&bufs[0], &bufs[2], &bufs[5], &bufs[7]]);
        assert_eq!(x4[0], x8[0]);
        assert_eq!(x4[1], x8[2]);
        assert_eq!(x4[2], x8[5]);
        assert_eq!(x4[3], x8[7]);
    }
}
