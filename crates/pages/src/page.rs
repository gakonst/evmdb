use tempodb_primitives::{Error, H256, PAGE_SIZE, PageId, Result, SliceId, crc32c, fast_hash64};

pub const PAGE_MAGIC: [u8; 4] = *b"TPG2";
pub const PAGE_HEADER_LEN: usize = 144;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PageKind {
    Fa = 1,
    Fs = 2,
    Code = 3,
    Tt = 4,
    Ix = 5,
    Meta = 6,
}

impl PageKind {
    #[inline]
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Fa),
            2 => Ok(Self::Fs),
            3 => Ok(Self::Code),
            4 => Ok(Self::Tt),
            5 => Ok(Self::Ix),
            6 => Ok(Self::Meta),
            _ => Err(Error::Corrupt("unknown page kind")),
        }
    }
}

/// 512-bit (64 B = 1 cache line) blocked bloom mask using k=6 Kirsch-Mitzenmacher double-hashing bits.
/// For 48 keys/page (m/n = 10.67 bits/key): theoretical FP rate = (1 - e^(-6*48/512))^6 = 0.63%!
#[inline]
pub fn bloom_add_key(bloom: &mut [u64; 8], key: &H256) {
    let h1 = fast_hash64(0x9e37_79b9_7f4a_7c15, key.as_bytes());
    let h2 = fast_hash64(0xbf58_476d_1ce4_e5b9, key.as_bytes()) | 1;
    let b0 = (h1 & 511) as usize;
    let b1 = (h1.wrapping_add(h2) & 511) as usize;
    let b2 = (h1.wrapping_add(h2.wrapping_mul(2)) & 511) as usize;
    let b3 = (h1.wrapping_add(h2.wrapping_mul(3)) & 511) as usize;
    let b4 = (h1.wrapping_add(h2.wrapping_mul(4)) & 511) as usize;
    let b5 = (h1.wrapping_add(h2.wrapping_mul(5)) & 511) as usize;
    bloom[b0 >> 6] |= 1u64 << (b0 & 63);
    bloom[b1 >> 6] |= 1u64 << (b1 & 63);
    bloom[b2 >> 6] |= 1u64 << (b2 & 63);
    bloom[b3 >> 6] |= 1u64 << (b3 & 63);
    bloom[b4 >> 6] |= 1u64 << (b4 & 63);
    bloom[b5 >> 6] |= 1u64 << (b5 & 63);
}

#[inline]
pub fn bloom_mask_for_key(key: &H256) -> [u64; 8] {
    let mut out = [0u8; 64];
    let _ = &mut out;
    let mut b = [0u64; 8];
    bloom_add_key(&mut b, key);
    b
}

#[inline]
pub fn bloom_may_contain(bloom: &[u64; 8], key: &H256) -> bool {
    let h1 = fast_hash64(0x9e37_79b9_7f4a_7c15, key.as_bytes());
    let h2 = fast_hash64(0xbf58_476d_1ce4_e5b9, key.as_bytes()) | 1;
    let b0 = (h1 & 511) as usize;
    let b1 = (h1.wrapping_add(h2) & 511) as usize;
    let b2 = (h1.wrapping_add(h2.wrapping_mul(2)) & 511) as usize;
    let b3 = (h1.wrapping_add(h2.wrapping_mul(3)) & 511) as usize;
    let b4 = (h1.wrapping_add(h2.wrapping_mul(4)) & 511) as usize;
    let b5 = (h1.wrapping_add(h2.wrapping_mul(5)) & 511) as usize;
    (bloom[b0 >> 6] & (1u64 << (b0 & 63))) != 0
        && (bloom[b1 >> 6] & (1u64 << (b1 & 63))) != 0
        && (bloom[b2 >> 6] & (1u64 << (b2 & 63))) != 0
        && (bloom[b3 >> 6] & (1u64 << (b3 & 63))) != 0
        && (bloom[b4 >> 6] & (1u64 << (b4 & 63))) != 0
        && (bloom[b5 >> 6] & (1u64 << (b5 & 63))) != 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageHeader {
    pub kind: PageKind,
    pub flags: u8,
    pub count: u16,
    pub payload_end: u16,
    pub slice_id: SliceId,
    pub generation: u64,
    pub crc32c: u32,
    pub next_page: PageId,
    pub owner: H256,
    pub fence_low: u64,
    pub fence_high: u64,
    pub bloom: [u64; 8],
}

impl PageHeader {
    pub fn encode(&self, dst: &mut [u8]) {
        assert!(dst.len() >= PAGE_HEADER_LEN);
        dst[0..4].copy_from_slice(&PAGE_MAGIC);
        dst[4] = self.kind as u8;
        dst[5] = self.flags;
        dst[6..8].copy_from_slice(&self.count.to_le_bytes());
        dst[8..10].copy_from_slice(&self.payload_end.to_le_bytes());
        dst[10..12].copy_from_slice(&self.slice_id.to_le_bytes());
        dst[12..20].copy_from_slice(&self.generation.to_le_bytes());
        dst[20..24].copy_from_slice(&self.crc32c.to_le_bytes());
        dst[24..28].copy_from_slice(&self.next_page.to_le_bytes());
        dst[28..32].copy_from_slice(&[0u8; 4]);
        dst[32..64].copy_from_slice(self.owner.as_bytes());
        dst[64..72].copy_from_slice(&self.fence_low.to_le_bytes());
        dst[72..80].copy_from_slice(&self.fence_high.to_le_bytes());
        dst[80..88].copy_from_slice(&self.bloom[0].to_le_bytes());
        dst[88..96].copy_from_slice(&self.bloom[1].to_le_bytes());
        dst[96..104].copy_from_slice(&self.bloom[2].to_le_bytes());
        dst[104..112].copy_from_slice(&self.bloom[3].to_le_bytes());
        dst[112..120].copy_from_slice(&self.bloom[4].to_le_bytes());
        dst[120..128].copy_from_slice(&self.bloom[5].to_le_bytes());
        dst[128..136].copy_from_slice(&self.bloom[6].to_le_bytes());
        dst[136..144].copy_from_slice(&self.bloom[7].to_le_bytes());
    }

    pub fn decode(src: &[u8]) -> Result<Self> {
        if src.len() < PAGE_HEADER_LEN {
            return Err(Error::Corrupt("page shorter than header"));
        }
        if src[0..4] != PAGE_MAGIC {
            return Err(Error::Corrupt("invalid page magic"));
        }
        let kind = PageKind::from_u8(src[4])?;
        let flags = src[5];
        let count = u16::from_le_bytes([src[6], src[7]]);
        let payload_end = u16::from_le_bytes([src[8], src[9]]);
        let slice_id = u16::from_le_bytes([src[10], src[11]]);
        let generation = u64::from_le_bytes([
            src[12], src[13], src[14], src[15], src[16], src[17], src[18], src[19],
        ]);
        let crc = u32::from_le_bytes([src[20], src[21], src[22], src[23]]);
        let next_page = u32::from_le_bytes([src[24], src[25], src[26], src[27]]);
        let mut owner = [0u8; 32];
        owner.copy_from_slice(&src[32..64]);
        let fence_low = u64::from_le_bytes([
            src[64], src[65], src[66], src[67], src[68], src[69], src[70], src[71],
        ]);
        let fence_high = u64::from_le_bytes([
            src[72], src[73], src[74], src[75], src[76], src[77], src[78], src[79],
        ]);
        let r64 = |o: usize| -> u64 {
            u64::from_le_bytes([
                src[o],
                src[o + 1],
                src[o + 2],
                src[o + 3],
                src[o + 4],
                src[o + 5],
                src[o + 6],
                src[o + 7],
            ])
        };
        let bloom = [
            r64(80),
            r64(88),
            r64(96),
            r64(104),
            r64(112),
            r64(120),
            r64(128),
            r64(136),
        ];
        Ok(Self {
            kind,
            flags,
            count,
            payload_end,
            slice_id,
            generation,
            crc32c: crc,
            next_page,
            owner: H256::new(owner),
            fence_low,
            fence_high,
            bloom,
        })
    }
}

#[inline]
pub fn compute_page_crc(page: &[u8; PAGE_SIZE]) -> u32 {
    let mut crc = tempodb_primitives::crc32c_update(0, &page[0..20]);
    crc = tempodb_primitives::crc32c_update(crc, &[0u8; 4]);
    tempodb_primitives::crc32c_update(crc, &page[24..PAGE_SIZE])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltPageMeta {
    pub kind: PageKind,
    pub owner: H256,
    pub key_low: H256,
    pub key_high: H256,
    pub bloom: [u64; 8],
    pub count: u16,
}

#[derive(Debug)]
pub struct PageBuilder<'a> {
    buf: &'a mut [u8; PAGE_SIZE],
    kind: PageKind,
    slice_id: SliceId,
    generation: u64,
    owner: H256,
    count: u16,
    payload_end: usize,
    key_low: H256,
    key_high: H256,
    bloom: [u64; 8],
}

impl<'a> PageBuilder<'a> {
    pub fn new(
        buf: &'a mut [u8; PAGE_SIZE],
        kind: PageKind,
        slice_id: SliceId,
        generation: u64,
        owner: H256,
    ) -> Self {
        buf.fill(0);
        Self {
            buf,
            kind,
            slice_id,
            generation,
            owner,
            count: 0,
            payload_end: PAGE_HEADER_LEN,
            key_low: H256::ZERO,
            key_high: H256::ZERO,
            bloom: [0u64; 8],
        }
    }

    #[inline]
    pub fn count(&self) -> u16 {
        self.count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn can_fit(&self, val_len: usize) -> bool {
        let entry_len = 32 + 2 + val_len;
        let dir_start = PAGE_SIZE - ((self.count as usize + 1) * 2);
        self.payload_end + entry_len <= dir_start
    }

    pub fn push(&mut self, key: H256, value: &[u8]) -> bool {
        assert!(value.len() <= u16::MAX as usize);
        if self.count > 0 {
            assert!(
                key > self.key_high,
                "PageBuilder requires strictly ascending keys"
            );
        }
        if !self.can_fit(value.len()) {
            return false;
        }
        let off = self.payload_end;
        self.buf[off..off + 32].copy_from_slice(key.as_bytes());
        self.buf[off + 32..off + 34].copy_from_slice(&(value.len() as u16).to_le_bytes());
        self.buf[off + 34..off + 34 + value.len()].copy_from_slice(value);
        self.payload_end = off + 34 + value.len();

        if self.count == 0 {
            self.key_low = key;
        }
        self.key_high = key;
        bloom_add_key(&mut self.bloom, &key);

        let dir_pos = PAGE_SIZE - ((self.count as usize + 1) * 2);
        self.buf[dir_pos..dir_pos + 2].copy_from_slice(&(off as u16).to_le_bytes());
        self.count += 1;
        true
    }

    pub fn finish(self) -> BuiltPageMeta {
        assert!(self.count > 0, "cannot finish empty data page");
        let hdr = PageHeader {
            kind: self.kind,
            flags: 0,
            count: self.count,
            payload_end: self.payload_end as u16,
            slice_id: self.slice_id,
            generation: self.generation,
            crc32c: 0,
            next_page: 0,
            owner: self.owner,
            fence_low: self.key_low.prefix_u64(),
            fence_high: self.key_high.prefix_u64(),
            bloom: self.bloom,
        };
        hdr.encode(&mut self.buf[..PAGE_HEADER_LEN]);
        let crc = compute_page_crc(self.buf);
        self.buf[20..24].copy_from_slice(&crc.to_le_bytes());

        BuiltPageMeta {
            kind: self.kind,
            owner: self.owner,
            key_low: self.key_low,
            key_high: self.key_high,
            bloom: self.bloom,
            count: self.count,
        }
    }
}

#[derive(Debug)]
pub struct PageReader<'a> {
    buf: &'a [u8; PAGE_SIZE],
    header: PageHeader,
}

impl<'a> PageReader<'a> {
    pub fn open(buf: &'a [u8; PAGE_SIZE], verify_crc: bool) -> Result<Self> {
        let header = PageHeader::decode(buf)?;
        if verify_crc {
            let actual = compute_page_crc(buf);
            if actual != header.crc32c {
                return Err(Error::ChecksumMismatch {
                    expected: header.crc32c,
                    actual,
                });
            }
        }
        let dir_bytes = (header.count as usize) * 2;
        if (header.payload_end as usize) < PAGE_HEADER_LEN
            || (header.payload_end as usize) + dir_bytes > PAGE_SIZE
        {
            return Err(Error::Corrupt("page payload_end/count out of bounds"));
        }
        Ok(Self { buf, header })
    }

    #[inline]
    pub fn header(&self) -> &PageHeader {
        &self.header
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.header.count as usize
    }

    #[inline]
    fn entry_offset(&self, idx: usize) -> usize {
        let dir_pos = PAGE_SIZE - ((idx + 1) * 2);
        u16::from_le_bytes([self.buf[dir_pos], self.buf[dir_pos + 1]]) as usize
    }

    #[inline]
    pub fn entry_at(&self, idx: usize) -> Result<(H256, &'a [u8])> {
        if idx >= self.count() {
            return Err(Error::Corrupt("page entry index out of bounds"));
        }
        let off = self.entry_offset(idx);
        if off < PAGE_HEADER_LEN || off + 34 > self.header.payload_end as usize {
            return Err(Error::Corrupt("page entry offset corrupt"));
        }
        let mut key = [0u8; 32];
        key.copy_from_slice(&self.buf[off..off + 32]);
        let vlen = u16::from_le_bytes([self.buf[off + 32], self.buf[off + 33]]) as usize;
        let vstart = off + 34;
        let vend = vstart + vlen;
        if vend > self.header.payload_end as usize {
            return Err(Error::Corrupt("page entry value extends past payload_end"));
        }
        Ok((H256::new(key), &self.buf[vstart..vend]))
    }

    pub fn get(&self, key: &H256) -> Result<Option<&'a [u8]>> {
        if self.header.count == 0 {
            return Ok(None);
        }
        let kp = key.prefix_u64();
        if kp < self.header.fence_low || kp > self.header.fence_high {
            return Ok(None);
        }
        if !bloom_may_contain(&self.header.bloom, key) {
            return Ok(None);
        }
        let mut lo = 0usize;
        let mut hi = self.count();
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let (mk, val) = self.entry_at(mid)?;
            match mk.cmp(key) {
                core::cmp::Ordering::Equal => return Ok(Some(val)),
                core::cmp::Ordering::Less => lo = mid + 1,
                core::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }
}

#[inline]
pub fn slice_crc32c(data: &[u8]) -> u32 {
    crc32c(data)
}
