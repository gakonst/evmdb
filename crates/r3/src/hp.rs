use tempodb_primitives::H256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NibblePath {
    pub nibbles: [u8; 64],
    pub len: u8,
}

impl NibblePath {
    pub const EMPTY: Self = Self {
        nibbles: [0u8; 64],
        len: 0,
    };

    #[inline]
    pub fn from_h256(h: &H256) -> Self {
        let mut nibbles = [0u8; 64];
        for i in 0..32 {
            let b = h.0[i];
            nibbles[i * 2] = b >> 4;
            nibbles[i * 2 + 1] = b & 0x0f;
        }
        Self { nibbles, len: 64 }
    }

    #[inline]
    pub fn from_slice(s: &[u8]) -> Self {
        assert!(s.len() <= 64);
        let mut nibbles = [0u8; 64];
        nibbles[..s.len()].copy_from_slice(s);
        Self {
            nibbles,
            len: s.len() as u8,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.nibbles[..self.len as usize]
    }
}

#[inline]
pub fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

#[inline]
pub fn encode_hp<'a>(
    nibbles: &[u8],
    is_leaf: bool,
    canary_wrong_hp: bool,
    out: &'a mut [u8; 33],
) -> &'a [u8] {
    assert!(nibbles.len() <= 64);
    let effective_leaf = if canary_wrong_hp { !is_leaf } else { is_leaf };
    let flag: u8 = if effective_leaf { 0x20 } else { 0x00 };
    if (nibbles.len() & 1) == 1 {
        out[0] = flag | 0x10 | (nibbles[0] & 0x0f);
        let pairs = (nibbles.len() - 1) >> 1;
        for i in 0..pairs {
            out[1 + i] = (nibbles[1 + i * 2] << 4) | (nibbles[2 + i * 2] & 0x0f);
        }
        &out[..1 + pairs]
    } else {
        out[0] = flag;
        let pairs = nibbles.len() >> 1;
        for i in 0..pairs {
            out[1 + i] = (nibbles[i * 2] << 4) | (nibbles[i * 2 + 1] & 0x0f);
        }
        &out[..1 + pairs]
    }
}
