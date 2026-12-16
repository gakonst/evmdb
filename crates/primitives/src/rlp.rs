use crate::types::{Account, U256};

/// Stack-allocated zero-heap RLP builder for Ethereum MPT nodes and accounts.
#[derive(Debug, Clone)]
pub struct RlpBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> Default for RlpBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> RlpBuf<N> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline]
    pub fn push_raw_byte(&mut self, b: u8) {
        assert!(self.len < N, "RlpBuf overflow");
        self.buf[self.len] = b;
        self.len += 1;
    }

    #[inline]
    pub fn push_raw_slice(&mut self, s: &[u8]) {
        assert!(self.len + s.len() <= N, "RlpBuf overflow");
        self.buf[self.len..self.len + s.len()].copy_from_slice(s);
        self.len += s.len();
    }

    #[inline]
    pub fn encode_bytes(&mut self, bytes: &[u8]) {
        if bytes.len() == 1 && bytes[0] < 0x80 {
            self.push_raw_byte(bytes[0]);
        } else if bytes.len() <= 55 {
            self.push_raw_byte(0x80 + (bytes.len() as u8));
            self.push_raw_slice(bytes);
        } else {
            let mut len_buf = [0u8; 8];
            let len_bytes = encode_usize_be(bytes.len(), &mut len_buf);
            self.push_raw_byte(0xb7 + (len_bytes.len() as u8));
            self.push_raw_slice(len_bytes);
            self.push_raw_slice(bytes);
        }
    }

    #[inline]
    pub fn encode_u64(&mut self, v: u64) {
        if v == 0 {
            self.push_raw_byte(0x80);
        } else if v < 0x80 {
            self.push_raw_byte(v as u8);
        } else {
            let be = v.to_be_bytes();
            let mut i = 0usize;
            while i < 8 && be[i] == 0 {
                i += 1;
            }
            self.encode_bytes(&be[i..]);
        }
    }

    #[inline]
    pub fn encode_u256(&mut self, v: &U256) {
        self.encode_bytes(v.minimal_be_slice());
    }

    #[inline]
    pub fn encode_list_header(&mut self, payload_len: usize) {
        if payload_len <= 55 {
            self.push_raw_byte(0xc0 + (payload_len as u8));
        } else {
            let mut len_buf = [0u8; 8];
            let len_bytes = encode_usize_be(payload_len, &mut len_buf);
            self.push_raw_byte(0xf7 + (len_bytes.len() as u8));
            self.push_raw_slice(len_bytes);
        }
    }

    /// Encode an Ethereum account tuple [nonce, balance, storage_root, code_hash].
    pub fn encode_account(&mut self, acc: &Account) {
        let mut payload = RlpBuf::<128>::new();
        payload.encode_u64(acc.nonce);
        payload.encode_u256(&acc.balance);
        payload.encode_bytes(acc.storage_root.as_bytes());
        payload.encode_bytes(acc.code_hash.as_bytes());
        self.encode_list_header(payload.len());
        self.push_raw_slice(payload.as_slice());
    }
}

#[inline]
fn encode_usize_be(v: usize, buf: &mut [u8; 8]) -> &[u8] {
    let be = (v as u64).to_be_bytes();
    *buf = be;
    let mut i = 0usize;
    while i < 8 && buf[i] == 0 {
        i += 1;
    }
    &buf[i..]
}
