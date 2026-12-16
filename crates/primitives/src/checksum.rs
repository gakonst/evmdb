use crate::types::{Address, SlotKey};

/// Software fallback table for CRC32C (Castagnoli polynomial 0x82F63B78).
const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0usize;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute CRC32C checksum over `data`, using hardware SSE4.2 instructions when available.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

/// Update an existing CRC32C checksum with additional `data`.
#[inline]
pub fn crc32c_update(init: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: SSE4.2 was verified at runtime.
            return unsafe { crc32c_sse42(init, data) };
        }
    }
    crc32c_sw(init, data)
}

#[inline]
fn crc32c_sw(init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(init: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
    let mut crc = (!init) as u64;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let v = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        crc = _mm_crc32_u64(crc, v);
    }
    let mut crc32 = crc as u32;
    for &b in chunks.remainder() {
        crc32 = _mm_crc32_u8(crc32, b);
    }
    !crc32
}

/// Fast keyed 64-bit mixing hash (wyhash/splitmix-style) for hot-tier raw-key probing.
#[inline]
pub const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub fn fast_hash64(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h = mix64(h ^ w);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = mix64(h ^ tail);
    }
    mix64(h)
}

#[inline]
pub fn fast_hash_addr(seed: u64, addr: &Address) -> u64 {
    let b = &addr.0;
    let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let w2 = u32::from_le_bytes([b[16], b[17], b[18], b[19]]) as u64;
    mix64(mix64(seed ^ w0) ^ mix64(w1 ^ (w2 << 17)))
}

#[inline]
pub fn fast_hash_slot(seed: u64, addr: &Address, slot: &SlotKey) -> u64 {
    let a = fast_hash_addr(seed, addr);
    let s = &slot.0;
    let s0 = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
    let s1 = u64::from_le_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]);
    let s2 = u64::from_le_bytes([s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23]]);
    let s3 = u64::from_le_bytes([s[24], s[25], s[26], s[27], s[28], s[29], s[30], s[31]]);
    mix64(mix64(a ^ s0) ^ mix64(s1 ^ s2) ^ mix64(s3 ^ 0x517c_c1b7_2722_0a95))
}
