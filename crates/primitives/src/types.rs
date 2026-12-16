use core::fmt;

pub const PAGE_SIZE: usize = 4096;
pub const SECTOR_SIZE: usize = 512;
pub const SUBPAGE_SIZE: usize = 512;
pub const EXPIRY_IMMORTAL: u32 = 0;

/// State expiry epoch marker. `EXPIRY_IMMORTAL` (0) never expires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ExpiryEpoch(pub u32);

impl ExpiryEpoch {
    pub const IMMORTAL: Self = Self(EXPIRY_IMMORTAL);

    #[inline]
    pub const fn is_expired(self, current_epoch: u32) -> bool {
        self.0 != EXPIRY_IMMORTAL && current_epoch >= self.0
    }
}

pub type BlockNum = u64;
pub type Epoch = u64;
pub type PageId = u32;
pub type SliceId = u16;

/// Keccak-256 of RLP("") = 0x80.
pub const EMPTY_ROOT_HASH: H256 = H256([
    0x56, 0xe8, 0x1f, 0x17, 0x1b, 0xcc, 0x55, 0xa6, 0xff, 0x83, 0x45, 0xe6, 0x92, 0xc0, 0xf8, 0x6e,
    0x5b, 0x48, 0xe0, 0x1b, 0x99, 0x6c, 0xad, 0xc0, 0x01, 0x62, 0x2f, 0xb5, 0xe3, 0x63, 0xb4, 0x21,
]);

/// Keccak-256 of empty byte slice "".
pub const EMPTY_CODE_HASH: H256 = H256([
    0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c, 0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03, 0xc0,
    0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b, 0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70,
]);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct H256(pub [u8; 32]);

impl H256 {
    pub const ZERO: Self = Self([0u8; 32]);

    #[inline]
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8; 32] {
        &mut self.0
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.0 == [0u8; 32]
    }

    /// First 8 bytes interpreted as big-endian u64 for fast ordered fence comparisons.
    #[inline]
    pub fn prefix_u64(&self) -> u64 {
        u64::from_be_bytes([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ])
    }

    /// Nibble at index `idx` (0..64), big-endian (high nibble first).
    #[inline]
    pub fn nibble(&self, idx: usize) -> u8 {
        debug_assert!(idx < 64);
        let b = self.0[idx >> 1];
        if (idx & 1) == 0 { b >> 4 } else { b & 0x0f }
    }

    /// Deterministic slice assignment: top bits of `key_prefix ^ owner_prefix`.
    #[inline]
    pub fn slice_for(owner: &H256, key: &H256, num_slices: u16) -> SliceId {
        debug_assert!(num_slices > 0 && num_slices.is_power_of_two());
        if num_slices == 1 {
            return 0;
        }
        let shift = 64 - num_slices.trailing_zeros();
        let mixed = key.prefix_u64() ^ owner.prefix_u64();
        (mixed >> shift) as SliceId
    }
}

impl fmt::Debug for H256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x")?;
        for b in &self.0[..4] {
            write!(f, "{b:02x}")?;
        }
        write!(f, "..")?;
        for b in &self.0[28..] {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct Address(pub [u8; 20]);

impl Address {
    pub const ZERO: Self = Self([0u8; 20]);

    #[inline]
    pub const fn new(bytes: [u8; 20]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 20] {
        &self.0
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        let mut out = [0u8; 20];
        out[12..20].copy_from_slice(&v.to_be_bytes());
        Self(out)
    }
}

impl fmt::Debug for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x")?;
        for b in &self.0[..4] {
            write!(f, "{b:02x}")?;
        }
        write!(f, "..")?;
        for b in &self.0[16..] {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

/// Big-endian 256-bit unsigned integer (32 bytes, Ethereum canonical order).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct U256(pub [u8; 32]);

impl U256 {
    pub const ZERO: Self = Self([0u8; 32]);

    #[inline]
    pub const fn from_be_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_be_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        let mut out = [0u8; 32];
        out[24..32].copy_from_slice(&v.to_be_bytes());
        Self(out)
    }

    #[inline]
    pub fn from_u128(v: u128) -> Self {
        let mut out = [0u8; 32];
        out[16..32].copy_from_slice(&v.to_be_bytes());
        Self(out)
    }

    #[inline]
    pub fn as_u64_low(&self) -> u64 {
        u64::from_be_bytes([
            self.0[24], self.0[25], self.0[26], self.0[27], self.0[28], self.0[29], self.0[30],
            self.0[31],
        ])
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.0 == [0u8; 32]
    }

    /// Minimal big-endian slice without leading zero bytes (empty slice for zero).
    #[inline]
    pub fn minimal_be_slice(&self) -> &[u8] {
        let mut i = 0usize;
        while i < 32 && self.0[i] == 0 {
            i += 1;
        }
        &self.0[i..]
    }

    /// Reconstruct from minimal big-endian bytes (len <= 32).
    #[inline]
    pub fn from_minimal_be(slice: &[u8]) -> Option<Self> {
        if slice.len() > 32 {
            return None;
        }
        let mut out = [0u8; 32];
        let start = 32 - slice.len();
        out[start..].copy_from_slice(slice);
        Some(Self(out))
    }

    /// Wrapping addition on 256-bit big-endian integers.
    pub fn wrapping_add(&self, rhs: &Self) -> Self {
        let mut out = [0u8; 32];
        let mut carry = 0u16;
        let mut i = 32usize;
        while i > 0 {
            i -= 1;
            let sum = (self.0[i] as u16) + (rhs.0[i] as u16) + carry;
            out[i] = sum as u8;
            carry = sum >> 8;
        }
        Self(out)
    }

    /// Checked subtraction on 256-bit big-endian integers.
    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        if self < rhs {
            return None;
        }
        let mut out = [0u8; 32];
        let mut borrow = 0i16;
        let mut i = 32usize;
        while i > 0 {
            i -= 1;
            let diff = (self.0[i] as i16) - (rhs.0[i] as i16) - borrow;
            if diff < 0 {
                out[i] = (diff + 256) as u8;
                borrow = 1;
            } else {
                out[i] = diff as u8;
                borrow = 0;
            }
        }
        Some(Self(out))
    }
}

impl fmt::Debug for U256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.minimal_be_slice();
        if s.is_empty() {
            write!(f, "0x0")
        } else {
            write!(f, "0x")?;
            for b in s {
                write!(f, "{b:02x}")?;
            }
            Ok(())
        }
    }
}

pub type SlotKey = U256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Account {
    pub nonce: u64,
    pub balance: U256,
    pub storage_root: H256,
    pub code_hash: H256,
}

impl Default for Account {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Account {
    pub const EMPTY: Self = Self {
        nonce: 0,
        balance: U256::ZERO,
        storage_root: EMPTY_ROOT_HASH,
        code_hash: EMPTY_CODE_HASH,
    };

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nonce == 0
            && self.balance.is_zero()
            && self.storage_root == EMPTY_ROOT_HASH
            && self.code_hash == EMPTY_CODE_HASH
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expiry_epoch_and_constants() {
        assert_eq!(SUBPAGE_SIZE, 512);
        assert_eq!(EXPIRY_IMMORTAL, 0);

        let immortal = ExpiryEpoch::IMMORTAL;
        assert_eq!(immortal, ExpiryEpoch::default());
        assert!(!immortal.is_expired(0));
        assert!(!immortal.is_expired(1));
        assert!(!immortal.is_expired(u32::MAX));

        let exp = ExpiryEpoch(10);
        assert!(!exp.is_expired(0));
        assert!(!exp.is_expired(9));
        assert!(exp.is_expired(10));
        assert!(exp.is_expired(11));
    }
}
