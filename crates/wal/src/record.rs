use tempodb_primitives::{
    Account, Address, BlockNum, Error, H256, Refusal, Result, SlotKey, StaticVec, U256,
};

pub const WAL_MAGIC: [u8; 8] = *b"TMPOWAL2";
pub const WAL_HEADER_LEN: usize = 136;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DeltaTag {
    PutAccount = 1,
    DeleteAccount = 2,
    PutSlot = 3,
    DeleteSlot = 4,
    DestroyAccount = 5,
    PutNdbSlot = 6,
    DeleteNdbSlot = 7,
}

impl DeltaTag {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::PutAccount),
            2 => Ok(Self::DeleteAccount),
            3 => Ok(Self::PutSlot),
            4 => Ok(Self::DeleteSlot),
            5 => Ok(Self::DestroyAccount),
            6 => Ok(Self::PutNdbSlot),
            7 => Ok(Self::DeleteNdbSlot),
            _ => Err(Error::Corrupt("unknown WAL delta tag")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccountWrite {
    pub address: Address,
    pub hashed_addr: H256,
    pub account: Option<Account>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotWrite {
    pub address: Address,
    pub hashed_addr: H256,
    pub slot: SlotKey,
    pub hashed_slot: H256,
    pub value: U256,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DestroyWrite {
    pub address: Address,
    pub hashed_addr: H256,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NdbSlotWrite {
    pub slot: SlotKey,
    pub hashed_slot: H256,
    pub value: U256,
}

#[derive(Debug)]
pub struct BlockDelta {
    pub block_num: BlockNum,
    pub parent_root: H256,
    pub state_root: H256,
    pub ndb_root: H256,
    pub accounts: StaticVec<AccountWrite>,
    pub slots: StaticVec<SlotWrite>,
    pub destroys: StaticVec<DestroyWrite>,
    pub ndb_slots: StaticVec<NdbSlotWrite>,
}

impl BlockDelta {
    pub fn with_capacity(
        max_accounts: usize,
        max_slots: usize,
        max_destroys: usize,
        max_ndb_slots: usize,
    ) -> Self {
        Self {
            block_num: 0,
            parent_root: H256::ZERO,
            state_root: H256::ZERO,
            ndb_root: H256::ZERO,
            accounts: StaticVec::with_capacity(max_accounts, "block_delta_accounts"),
            slots: StaticVec::with_capacity(max_slots, "block_delta_slots"),
            destroys: StaticVec::with_capacity(max_destroys, "block_delta_destroys"),
            ndb_slots: StaticVec::with_capacity(max_ndb_slots, "block_delta_ndb_slots"),
        }
    }

    pub fn clear(&mut self) {
        self.block_num = 0;
        self.parent_root = H256::ZERO;
        self.state_root = H256::ZERO;
        self.ndb_root = H256::ZERO;
        self.accounts.clear();
        self.slots.clear();
        self.destroys.clear();
        self.ndb_slots.clear();
    }

    pub fn total_entries(&self) -> usize {
        self.accounts.len() + self.slots.len() + self.destroys.len() + self.ndb_slots.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalHeader {
    pub seq: u64,
    pub block_num: u64,
    pub parent_root: H256,
    pub state_root: H256,
    pub ndb_root: H256,
    pub payload_len: u32,
    pub entry_count: u32,
    pub crc32c: u32,
    pub flags: u32,
}

pub const WAL_FLAG_WRAP: u32 = 1;

impl WalHeader {
    pub fn encode(&self, out: &mut [u8]) {
        assert!(out.len() >= WAL_HEADER_LEN);
        out[0..8].copy_from_slice(&WAL_MAGIC);
        out[8..16].copy_from_slice(&self.seq.to_le_bytes());
        out[16..24].copy_from_slice(&self.block_num.to_le_bytes());
        out[24..56].copy_from_slice(self.parent_root.as_bytes());
        out[56..88].copy_from_slice(self.state_root.as_bytes());
        out[88..120].copy_from_slice(self.ndb_root.as_bytes());
        out[120..124].copy_from_slice(&self.payload_len.to_le_bytes());
        out[124..128].copy_from_slice(&self.entry_count.to_le_bytes());
        out[128..132].copy_from_slice(&self.crc32c.to_le_bytes());
        out[132..136].copy_from_slice(&self.flags.to_le_bytes());
    }

    pub fn decode(src: &[u8]) -> Result<Self> {
        if src.len() < WAL_HEADER_LEN {
            return Err(Error::Corrupt("WAL header truncated"));
        }
        if src[0..8] != WAL_MAGIC {
            return Err(Error::Corrupt("invalid WAL magic"));
        }
        let seq = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let block_num = u64::from_le_bytes([
            src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
        ]);
        let mut parent_root = [0u8; 32];
        parent_root.copy_from_slice(&src[24..56]);
        let mut state_root = [0u8; 32];
        state_root.copy_from_slice(&src[56..88]);
        let mut ndb_root = [0u8; 32];
        ndb_root.copy_from_slice(&src[88..120]);
        let payload_len = u32::from_le_bytes([src[120], src[121], src[122], src[123]]);
        let entry_count = u32::from_le_bytes([src[124], src[125], src[126], src[127]]);
        let crc = u32::from_le_bytes([src[128], src[129], src[130], src[131]]);
        let flags = u32::from_le_bytes([src[132], src[133], src[134], src[135]]);
        Ok(Self {
            seq,
            block_num,
            parent_root: H256::new(parent_root),
            state_root: H256::new(state_root),
            ndb_root: H256::new(ndb_root),
            payload_len,
            entry_count,
            crc32c: crc,
            flags,
        })
    }
}

#[inline]
/// Align WAL writes to 4 KiB physical NVMe sectors to eliminate 512B->4K FTL RMW.
pub fn align_up_sector(n: usize) -> usize {
    const WAL_ALIGN: usize = 4096;
    (n + WAL_ALIGN - 1) & !(WAL_ALIGN - 1)
}

#[inline]
pub fn compute_wal_crc(record: &[u8], payload_len: usize) -> u32 {
    let total = WAL_HEADER_LEN + payload_len;
    let mut crc = tempodb_primitives::crc32c_update(0, &record[0..128]);
    crc = tempodb_primitives::crc32c_update(crc, &[0u8; 4]);
    tempodb_primitives::crc32c_update(crc, &record[132..total])
}

pub fn encode_wal_record(seq: u64, delta: &BlockDelta, out: &mut [u8]) -> Result<usize> {
    let mut o = WAL_HEADER_LEN;
    let check = |pos: usize, need: usize, cap: usize| -> Result<()> {
        if pos + need > cap {
            return Err(Error::Refusal(Refusal::Full {
                resource: "wal_encode_buf",
                capacity: cap,
            }));
        }
        Ok(())
    };

    for d in delta.destroys.as_slice() {
        check(o, 1 + 20 + 32, out.len())?;
        out[o] = DeltaTag::DestroyAccount as u8;
        out[o + 1..o + 21].copy_from_slice(d.address.as_bytes());
        out[o + 21..o + 53].copy_from_slice(d.hashed_addr.as_bytes());
        o += 53;
    }

    for a in delta.accounts.as_slice() {
        match a.account {
            Some(acc) => {
                check(o, 1 + 20 + 32 + 104, out.len())?;
                out[o] = DeltaTag::PutAccount as u8;
                out[o + 1..o + 21].copy_from_slice(a.address.as_bytes());
                out[o + 21..o + 53].copy_from_slice(a.hashed_addr.as_bytes());
                out[o + 53..o + 61].copy_from_slice(&acc.nonce.to_be_bytes());
                out[o + 61..o + 93].copy_from_slice(acc.balance.as_be_bytes());
                out[o + 93..o + 125].copy_from_slice(acc.storage_root.as_bytes());
                out[o + 125..o + 157].copy_from_slice(acc.code_hash.as_bytes());
                o += 157;
            }
            None => {
                check(o, 1 + 20 + 32, out.len())?;
                out[o] = DeltaTag::DeleteAccount as u8;
                out[o + 1..o + 21].copy_from_slice(a.address.as_bytes());
                out[o + 21..o + 53].copy_from_slice(a.hashed_addr.as_bytes());
                o += 53;
            }
        }
    }

    for s in delta.slots.as_slice() {
        if s.value.is_zero() {
            check(o, 1 + 20 + 32 + 32 + 32, out.len())?;
            out[o] = DeltaTag::DeleteSlot as u8;
            out[o + 1..o + 21].copy_from_slice(s.address.as_bytes());
            out[o + 21..o + 53].copy_from_slice(s.hashed_addr.as_bytes());
            out[o + 53..o + 85].copy_from_slice(s.slot.as_be_bytes());
            out[o + 85..o + 117].copy_from_slice(s.hashed_slot.as_bytes());
            o += 117;
        } else {
            check(o, 1 + 20 + 32 + 32 + 32 + 32, out.len())?;
            out[o] = DeltaTag::PutSlot as u8;
            out[o + 1..o + 21].copy_from_slice(s.address.as_bytes());
            out[o + 21..o + 53].copy_from_slice(s.hashed_addr.as_bytes());
            out[o + 53..o + 85].copy_from_slice(s.slot.as_be_bytes());
            out[o + 85..o + 117].copy_from_slice(s.hashed_slot.as_bytes());
            out[o + 117..o + 149].copy_from_slice(s.value.as_be_bytes());
            o += 149;
        }
    }

    for n in delta.ndb_slots.as_slice() {
        if n.value.is_zero() {
            check(o, 1 + 32 + 32, out.len())?;
            out[o] = DeltaTag::DeleteNdbSlot as u8;
            out[o + 1..o + 33].copy_from_slice(n.slot.as_be_bytes());
            out[o + 33..o + 65].copy_from_slice(n.hashed_slot.as_bytes());
            o += 65;
        } else {
            check(o, 1 + 32 + 32 + 32, out.len())?;
            out[o] = DeltaTag::PutNdbSlot as u8;
            out[o + 1..o + 33].copy_from_slice(n.slot.as_be_bytes());
            out[o + 33..o + 65].copy_from_slice(n.hashed_slot.as_bytes());
            out[o + 65..o + 97].copy_from_slice(n.value.as_be_bytes());
            o += 97;
        }
    }

    let payload_len = o - WAL_HEADER_LEN;
    let aligned_len = align_up_sector(o);
    if aligned_len > out.len() {
        return Err(Error::Refusal(Refusal::Full {
            resource: "wal_encode_buf",
            capacity: out.len(),
        }));
    }
    out[o..aligned_len].fill(0);

    let hdr = WalHeader {
        seq,
        block_num: delta.block_num,
        parent_root: delta.parent_root,
        state_root: delta.state_root,
        ndb_root: delta.ndb_root,
        payload_len: payload_len as u32,
        entry_count: delta.total_entries() as u32,
        crc32c: 0,
        flags: 0,
    };
    hdr.encode(&mut out[..WAL_HEADER_LEN]);
    let crc = compute_wal_crc(out, payload_len);
    out[128..132].copy_from_slice(&crc.to_le_bytes());
    Ok(aligned_len)
}

pub fn encode_wrap_record(seq: u64, out: &mut [u8]) -> usize {
    const WAL_ALIGN: usize = 4096;
    assert!(out.len() >= WAL_ALIGN);
    out[..WAL_ALIGN].fill(0);
    let hdr = WalHeader {
        seq,
        block_num: 0,
        parent_root: H256::ZERO,
        state_root: H256::ZERO,
        ndb_root: H256::ZERO,
        payload_len: 0,
        entry_count: 0,
        crc32c: 0,
        flags: WAL_FLAG_WRAP,
    };
    hdr.encode(&mut out[..WAL_HEADER_LEN]);
    let crc = compute_wal_crc(out, 0);
    out[128..132].copy_from_slice(&crc.to_le_bytes());
    WAL_ALIGN
}

pub fn decode_wal_record(
    src: &[u8],
    verify_crc: bool,
    delta: &mut BlockDelta,
) -> Result<WalHeader> {
    let hdr = WalHeader::decode(src)?;
    let plen = hdr.payload_len as usize;
    let total = WAL_HEADER_LEN + plen;
    if total > src.len() {
        return Err(Error::Corrupt("WAL payload exceeds buffer"));
    }
    if verify_crc {
        let actual = compute_wal_crc(src, plen);
        if actual != hdr.crc32c {
            return Err(Error::ChecksumMismatch {
                expected: hdr.crc32c,
                actual,
            });
        }
    }
    delta.clear();
    delta.block_num = hdr.block_num;
    delta.parent_root = hdr.parent_root;
    delta.state_root = hdr.state_root;
    delta.ndb_root = hdr.ndb_root;

    if (hdr.flags & WAL_FLAG_WRAP) != 0 {
        return Ok(hdr);
    }

    let mut o = WAL_HEADER_LEN;
    let mut decoded_entries = 0u32;
    while o < total {
        let tag = DeltaTag::from_u8(src[o])?;
        o += 1;
        match tag {
            DeltaTag::DestroyAccount => {
                if o + 52 > total {
                    return Err(Error::Corrupt("WAL DestroyAccount truncated"));
                }
                let mut addr = [0u8; 20];
                addr.copy_from_slice(&src[o..o + 20]);
                let mut h = [0u8; 32];
                h.copy_from_slice(&src[o + 20..o + 52]);
                o += 52;
                delta.destroys.push(DestroyWrite {
                    address: Address::new(addr),
                    hashed_addr: H256::new(h),
                })?;
            }
            DeltaTag::PutAccount => {
                if o + 156 > total {
                    return Err(Error::Corrupt("WAL PutAccount truncated"));
                }
                let mut addr = [0u8; 20];
                addr.copy_from_slice(&src[o..o + 20]);
                let mut h = [0u8; 32];
                h.copy_from_slice(&src[o + 20..o + 52]);
                let nonce = u64::from_be_bytes([
                    src[o + 52],
                    src[o + 53],
                    src[o + 54],
                    src[o + 55],
                    src[o + 56],
                    src[o + 57],
                    src[o + 58],
                    src[o + 59],
                ]);
                let mut bal = [0u8; 32];
                bal.copy_from_slice(&src[o + 60..o + 92]);
                let mut sr = [0u8; 32];
                sr.copy_from_slice(&src[o + 92..o + 124]);
                let mut ch = [0u8; 32];
                ch.copy_from_slice(&src[o + 124..o + 156]);
                o += 156;
                delta.accounts.push(AccountWrite {
                    address: Address::new(addr),
                    hashed_addr: H256::new(h),
                    account: Some(Account {
                        nonce,
                        balance: U256::from_be_bytes(bal),
                        storage_root: H256::new(sr),
                        code_hash: H256::new(ch),
                    }),
                })?;
            }
            DeltaTag::DeleteAccount => {
                if o + 52 > total {
                    return Err(Error::Corrupt("WAL DeleteAccount truncated"));
                }
                let mut addr = [0u8; 20];
                addr.copy_from_slice(&src[o..o + 20]);
                let mut h = [0u8; 32];
                h.copy_from_slice(&src[o + 20..o + 52]);
                o += 52;
                delta.accounts.push(AccountWrite {
                    address: Address::new(addr),
                    hashed_addr: H256::new(h),
                    account: None,
                })?;
            }
            DeltaTag::DeleteSlot => {
                if o + 116 > total {
                    return Err(Error::Corrupt("WAL DeleteSlot truncated"));
                }
                let mut addr = [0u8; 20];
                addr.copy_from_slice(&src[o..o + 20]);
                let mut ha = [0u8; 32];
                ha.copy_from_slice(&src[o + 20..o + 52]);
                let mut sk = [0u8; 32];
                sk.copy_from_slice(&src[o + 52..o + 84]);
                let mut hs = [0u8; 32];
                hs.copy_from_slice(&src[o + 84..o + 116]);
                o += 116;
                delta.slots.push(SlotWrite {
                    address: Address::new(addr),
                    hashed_addr: H256::new(ha),
                    slot: U256::from_be_bytes(sk),
                    hashed_slot: H256::new(hs),
                    value: U256::ZERO,
                })?;
            }
            DeltaTag::PutSlot => {
                if o + 148 > total {
                    return Err(Error::Corrupt("WAL PutSlot truncated"));
                }
                let mut addr = [0u8; 20];
                addr.copy_from_slice(&src[o..o + 20]);
                let mut ha = [0u8; 32];
                ha.copy_from_slice(&src[o + 20..o + 52]);
                let mut sk = [0u8; 32];
                sk.copy_from_slice(&src[o + 52..o + 84]);
                let mut hs = [0u8; 32];
                hs.copy_from_slice(&src[o + 84..o + 116]);
                let mut val = [0u8; 32];
                val.copy_from_slice(&src[o + 116..o + 148]);
                o += 148;
                delta.slots.push(SlotWrite {
                    address: Address::new(addr),
                    hashed_addr: H256::new(ha),
                    slot: U256::from_be_bytes(sk),
                    hashed_slot: H256::new(hs),
                    value: U256::from_be_bytes(val),
                })?;
            }
            DeltaTag::DeleteNdbSlot => {
                if o + 64 > total {
                    return Err(Error::Corrupt("WAL DeleteNdbSlot truncated"));
                }
                let mut sk = [0u8; 32];
                sk.copy_from_slice(&src[o..o + 32]);
                let mut hs = [0u8; 32];
                hs.copy_from_slice(&src[o + 32..o + 64]);
                o += 64;
                delta.ndb_slots.push(NdbSlotWrite {
                    slot: U256::from_be_bytes(sk),
                    hashed_slot: H256::new(hs),
                    value: U256::ZERO,
                })?;
            }
            DeltaTag::PutNdbSlot => {
                if o + 96 > total {
                    return Err(Error::Corrupt("WAL PutNdbSlot truncated"));
                }
                let mut sk = [0u8; 32];
                sk.copy_from_slice(&src[o..o + 32]);
                let mut hs = [0u8; 32];
                hs.copy_from_slice(&src[o + 32..o + 64]);
                let mut val = [0u8; 32];
                val.copy_from_slice(&src[o + 64..o + 96]);
                o += 96;
                delta.ndb_slots.push(NdbSlotWrite {
                    slot: U256::from_be_bytes(sk),
                    hashed_slot: H256::new(hs),
                    value: U256::from_be_bytes(val),
                })?;
            }
        }
        decoded_entries += 1;
    }
    if decoded_entries != hdr.entry_count {
        return Err(Error::Corrupt("WAL entry count mismatch"));
    }
    Ok(hdr)
}
