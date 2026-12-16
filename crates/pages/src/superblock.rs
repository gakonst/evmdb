use tempodb_primitives::{Error, H256, PAGE_SIZE, PageId, Result, crc32c};

pub const SUPERBLOCK_MAGIC: [u8; 8] = *b"TMPO_SB2";
pub const SUPERBLOCK_VERSION: u32 = 2;
pub const MAX_SLICES: usize = 64;
pub const FIRST_DATA_PAGE: PageId = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SliceMeta {
    pub manifest_page: PageId,
    pub merged_block: u64,
    pub page_count: u32,
    pub key_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Superblock {
    pub version: u32,
    pub generation: u64,
    pub block_num: u64,
    pub state_root: H256,
    pub wal_seq: u64,
    pub wal_offset: u64,
    pub ndb_gen: u64,
    pub ndb_block: u64,
    pub ndb_root: H256,
    pub ndb_wal_seq: u64,
    pub ndb_wal_offset: u64,
    pub num_slices: u16,
    pub next_free_page: PageId,
    pub max_pages: PageId,
    pub slices: [SliceMeta; MAX_SLICES],
}

impl Superblock {
    pub fn new_empty(num_slices: u16, max_pages: PageId) -> Self {
        assert!(
            num_slices > 0 && (num_slices as usize) <= MAX_SLICES && num_slices.is_power_of_two(),
            "num_slices must be power of two in 1..={MAX_SLICES}"
        );
        assert!(max_pages > FIRST_DATA_PAGE);
        Self {
            version: SUPERBLOCK_VERSION,
            generation: 0,
            block_num: 0,
            state_root: tempodb_primitives::EMPTY_ROOT_HASH,
            wal_seq: 0,
            wal_offset: 0,
            ndb_gen: 0,
            ndb_block: 0,
            ndb_root: tempodb_primitives::EMPTY_ROOT_HASH,
            ndb_wal_seq: 0,
            ndb_wal_offset: 0,
            num_slices,
            next_free_page: FIRST_DATA_PAGE,
            max_pages,
            slices: [SliceMeta::default(); MAX_SLICES],
        }
    }

    #[inline]
    pub const fn page_id_for_generation(generation: u64) -> PageId {
        (generation & 1) as PageId
    }

    #[inline]
    pub const fn target_page_id(&self) -> PageId {
        Self::page_id_for_generation(self.generation)
    }

    pub fn encode(&self, out: &mut [u8; PAGE_SIZE]) {
        out.fill(0);
        let mut o = 0usize;
        let put = |buf: &mut [u8], pos: &mut usize, src: &[u8]| {
            buf[*pos..*pos + src.len()].copy_from_slice(src);
            *pos += src.len();
        };
        put(out, &mut o, &SUPERBLOCK_MAGIC);
        put(out, &mut o, &self.version.to_le_bytes());
        put(out, &mut o, &self.generation.to_le_bytes());
        put(out, &mut o, &self.block_num.to_le_bytes());
        put(out, &mut o, self.state_root.as_bytes());
        put(out, &mut o, &self.wal_seq.to_le_bytes());
        put(out, &mut o, &self.wal_offset.to_le_bytes());
        put(out, &mut o, &self.ndb_gen.to_le_bytes());
        put(out, &mut o, &self.ndb_block.to_le_bytes());
        put(out, &mut o, self.ndb_root.as_bytes());
        put(out, &mut o, &self.ndb_wal_seq.to_le_bytes());
        put(out, &mut o, &self.ndb_wal_offset.to_le_bytes());
        put(out, &mut o, &self.num_slices.to_le_bytes());
        put(out, &mut o, &[0u8; 2]);
        put(out, &mut o, &self.next_free_page.to_le_bytes());
        put(out, &mut o, &self.max_pages.to_le_bytes());
        for s in &self.slices {
            put(out, &mut o, &s.manifest_page.to_le_bytes());
            put(out, &mut o, &s.merged_block.to_le_bytes());
            put(out, &mut o, &s.page_count.to_le_bytes());
            put(out, &mut o, &s.key_count.to_le_bytes());
        }
        let crc = crc32c(&out[..o]);
        put(out, &mut o, &crc.to_le_bytes());
        assert!(o <= PAGE_SIZE);
    }

    pub fn decode(page: &[u8; PAGE_SIZE], verify_crc: bool) -> Result<Self> {
        let mut o = 0usize;
        if page[0..8] != SUPERBLOCK_MAGIC {
            return Err(Error::Corrupt("invalid superblock magic"));
        }
        o += 8;
        let version = read_u32(page, &mut o);
        if version != SUPERBLOCK_VERSION {
            return Err(Error::Corrupt("unsupported superblock version"));
        }
        let generation = read_u64(page, &mut o);
        let block_num = read_u64(page, &mut o);
        let state_root = read_h256(page, &mut o);
        let wal_seq = read_u64(page, &mut o);
        let wal_offset = read_u64(page, &mut o);
        let ndb_gen = read_u64(page, &mut o);
        let ndb_block = read_u64(page, &mut o);
        let ndb_root = read_h256(page, &mut o);
        let ndb_wal_seq = read_u64(page, &mut o);
        let ndb_wal_offset = read_u64(page, &mut o);
        let num_slices = read_u16(page, &mut o);
        o += 2;
        let next_free_page = read_u32(page, &mut o);
        let max_pages = read_u32(page, &mut o);
        let mut slices = [SliceMeta::default(); MAX_SLICES];
        for s in &mut slices {
            s.manifest_page = read_u32(page, &mut o);
            s.merged_block = read_u64(page, &mut o);
            s.page_count = read_u32(page, &mut o);
            s.key_count = read_u32(page, &mut o);
        }
        let expected_crc = crc32c(&page[..o]);
        let stored_crc = read_u32(page, &mut o);
        if verify_crc && stored_crc != expected_crc {
            return Err(Error::ChecksumMismatch {
                expected: stored_crc,
                actual: expected_crc,
            });
        }
        if num_slices == 0 || (num_slices as usize) > MAX_SLICES || !num_slices.is_power_of_two() {
            return Err(Error::Corrupt("superblock invalid num_slices"));
        }
        Ok(Self {
            version,
            generation,
            block_num,
            state_root,
            wal_seq,
            wal_offset,
            ndb_gen,
            ndb_block,
            ndb_root,
            ndb_wal_seq,
            ndb_wal_offset,
            num_slices,
            next_free_page,
            max_pages,
            slices,
        })
    }

    pub fn pick_latest(sb0: Result<Self>, sb1: Result<Self>) -> Result<Self> {
        match (sb0, sb1) {
            (Ok(a), Ok(b)) => Ok(if b.generation >= a.generation { b } else { a }),
            (Ok(a), Err(_)) => Ok(a),
            (Err(_), Ok(b)) => Ok(b),
            (Err(e), Err(_)) => Err(e),
        }
    }
}

#[inline]
fn read_u16(b: &[u8], o: &mut usize) -> u16 {
    let v = u16::from_le_bytes([b[*o], b[*o + 1]]);
    *o += 2;
    v
}

#[inline]
fn read_u32(b: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes([b[*o], b[*o + 1], b[*o + 2], b[*o + 3]]);
    *o += 4;
    v
}

#[inline]
fn read_u64(b: &[u8], o: &mut usize) -> u64 {
    let v = u64::from_le_bytes([
        b[*o],
        b[*o + 1],
        b[*o + 2],
        b[*o + 3],
        b[*o + 4],
        b[*o + 5],
        b[*o + 6],
        b[*o + 7],
    ]);
    *o += 8;
    v
}

#[inline]
fn read_h256(b: &[u8], o: &mut usize) -> H256 {
    let mut out = [0u8; 32];
    out.copy_from_slice(&b[*o..*o + 32]);
    *o += 32;
    H256::new(out)
}
