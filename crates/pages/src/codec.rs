use tempodb_primitives::{Account, Error, H256, Result, U256};

pub const ACCOUNT_ENCODED_LEN: usize = 104;

/// Encode an Ethereum Account into a fixed 104-byte canonical layout:
/// [nonce: u64 BE][balance: 32B BE][storage_root: 32B][code_hash: 32B].
#[inline]
pub fn encode_account(acc: &Account, out: &mut [u8; ACCOUNT_ENCODED_LEN]) {
    out[0..8].copy_from_slice(&acc.nonce.to_be_bytes());
    out[8..40].copy_from_slice(acc.balance.as_be_bytes());
    out[40..72].copy_from_slice(acc.storage_root.as_bytes());
    out[72..104].copy_from_slice(acc.code_hash.as_bytes());
}

#[inline]
pub fn decode_account(bytes: &[u8]) -> Result<Account> {
    if bytes.len() != ACCOUNT_ENCODED_LEN {
        return Err(Error::Corrupt("invalid encoded account length"));
    }
    let mut nonce_b = [0u8; 8];
    nonce_b.copy_from_slice(&bytes[0..8]);
    let mut bal = [0u8; 32];
    bal.copy_from_slice(&bytes[8..40]);
    let mut sroot = [0u8; 32];
    sroot.copy_from_slice(&bytes[40..72]);
    let mut chash = [0u8; 32];
    chash.copy_from_slice(&bytes[72..104]);
    Ok(Account {
        nonce: u64::from_be_bytes(nonce_b),
        balance: U256::from_be_bytes(bal),
        storage_root: H256::new(sroot),
        code_hash: H256::new(chash),
    })
}

/// Encode a U256 storage slot value as minimal big-endian bytes (0..=32 bytes).
#[inline]
pub fn encode_slot_value<'a>(val: &U256, out: &'a mut [u8; 32]) -> &'a [u8] {
    let min = val.minimal_be_slice();
    out[..min.len()].copy_from_slice(min);
    &out[..min.len()]
}

#[inline]
pub fn decode_slot_value(bytes: &[u8]) -> Result<U256> {
    U256::from_minimal_be(bytes).ok_or(Error::Corrupt("invalid encoded slot value length"))
}
