use tempodb_primitives::{Error, PAGE_SIZE, PageId, Result};

use crate::alloc::PageAllocator;
use crate::superblock::{FIRST_DATA_PAGE, Superblock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuperblockState {
    Uninitialized,
    Recovering,
    Clean,
    WritingData,
    SyncingData,
    FlippingSb,
    SyncingSb,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SuperblockCanaries {
    pub skip_data_sync: bool,
    pub reuse_active_page: bool,
    pub ignore_sb_crc: bool,
}

/// Pure Sans-IO Superblock + 2-generation CoW PageAllocator state machine.
#[derive(Debug)]
pub struct SuperblockMachine {
    state: SuperblockState,
    active: Superblock,
    pending: Option<Superblock>,
    allocator: PageAllocator,
    pub canaries: SuperblockCanaries,
}

impl SuperblockMachine {
    pub fn new(num_slices: u16, max_pages: PageId) -> Self {
        Self {
            state: SuperblockState::Uninitialized,
            active: Superblock::new_empty(num_slices, max_pages),
            pending: None,
            allocator: PageAllocator::new(max_pages),
            canaries: SuperblockCanaries::default(),
        }
    }

    #[inline]
    pub fn state(&self) -> SuperblockState {
        self.state
    }

    #[inline]
    pub fn active(&self) -> &Superblock {
        &self.active
    }

    #[inline]
    pub fn allocator(&self) -> &PageAllocator {
        &self.allocator
    }

    #[inline]
    pub fn allocator_mut(&mut self) -> &mut PageAllocator {
        &mut self.allocator
    }

    pub fn begin_bootstrap(&mut self) -> Result<[u8; PAGE_SIZE]> {
        if self.state != SuperblockState::Uninitialized {
            return Err(Error::InvalidInput("SuperblockMachine already initialized"));
        }
        self.state = SuperblockState::SyncingSb;
        let mut page = [0u8; PAGE_SIZE];
        self.active.encode(&mut page);
        Ok(page)
    }

    pub fn finish_bootstrap(&mut self) -> Result<()> {
        if self.state != SuperblockState::SyncingSb {
            return Err(Error::InvalidInput("expected SyncingSb state"));
        }
        self.state = SuperblockState::Clean;
        self.check_invariants();
        Ok(())
    }

    pub fn begin_recover(&mut self) -> Result<()> {
        self.state = SuperblockState::Recovering;
        self.pending = None;
        self.allocator.reset_for_recovery();
        Ok(())
    }

    pub fn finish_recover(
        &mut self,
        p0: &[u8; PAGE_SIZE],
        p1: &[u8; PAGE_SIZE],
    ) -> Result<&Superblock> {
        if self.state != SuperblockState::Recovering {
            return Err(Error::InvalidInput("expected Recovering state"));
        }
        let verify_crc = !self.canaries.ignore_sb_crc;
        let sb0 = Superblock::decode(p0, verify_crc);
        let sb1 = Superblock::decode(p1, verify_crc);
        let chosen = Superblock::pick_latest(sb0, sb1)?;
        self.active = chosen;
        self.allocator.set_cursor(chosen.next_free_page);
        self.state = SuperblockState::Clean;
        self.check_invariants();
        Ok(&self.active)
    }

    pub fn begin_data_write(&mut self) -> Result<()> {
        if self.state != SuperblockState::Clean {
            return Err(Error::InvalidInput("SuperblockMachine not Clean"));
        }
        self.state = SuperblockState::WritingData;
        Ok(())
    }

    pub fn alloc_cow_page(&mut self) -> Result<PageId> {
        if self.state != SuperblockState::WritingData {
            return Err(Error::InvalidInput("alloc_cow_page outside WritingData"));
        }
        if self.canaries.reuse_active_page {
            // Planted canary: illegally return page 2 even if active.
            return Ok(FIRST_DATA_PAGE);
        }
        Ok(self.allocator.alloc_page()?)
    }

    pub fn on_data_written(&mut self) -> Result<bool> {
        if self.state != SuperblockState::WritingData {
            return Err(Error::InvalidInput("expected WritingData"));
        }
        if self.canaries.skip_data_sync {
            // Planted canary: bypass SyncingData barrier!
            self.state = SuperblockState::FlippingSb;
            return Ok(false);
        }
        self.state = SuperblockState::SyncingData;
        Ok(true)
    }

    pub fn on_data_synced(&mut self) -> Result<()> {
        if self.state != SuperblockState::SyncingData {
            return Err(Error::InvalidInput("expected SyncingData"));
        }
        self.state = SuperblockState::FlippingSb;
        Ok(())
    }

    pub fn encode_next_superblock(
        &mut self,
        mut next_sb: Superblock,
        out: &mut [u8; PAGE_SIZE],
    ) -> Result<PageId> {
        if self.state != SuperblockState::FlippingSb {
            return Err(Error::InvalidInput("expected FlippingSb"));
        }
        next_sb.generation = self.active.generation + 1;
        next_sb.next_free_page = self.allocator.cursor();
        next_sb.encode(out);
        let target = next_sb.target_page_id();
        self.pending = Some(next_sb);
        self.state = SuperblockState::SyncingSb;
        Ok(target)
    }

    pub fn on_superblock_synced(&mut self) -> Result<&Superblock> {
        if self.state != SuperblockState::SyncingSb {
            return Err(Error::InvalidInput("expected SyncingSb"));
        }
        let next = self
            .pending
            .take()
            .ok_or(Error::InvalidInput("missing pending superblock"))?;
        assert!(next.generation == self.active.generation + 1);
        self.active = next;
        self.allocator.commit_generation();
        self.state = SuperblockState::Clean;
        self.check_invariants();
        Ok(&self.active)
    }

    pub fn abort_pending(&mut self) {
        self.pending = None;
        self.allocator.abort_generation();
        if matches!(
            self.state,
            SuperblockState::WritingData
                | SuperblockState::SyncingData
                | SuperblockState::FlippingSb
                | SuperblockState::SyncingSb
        ) {
            self.state = SuperblockState::Clean;
        }
    }

    pub fn check_invariants(&self) {
        assert!(self.active.num_slices > 0 && self.active.num_slices.is_power_of_two());
        assert!(self.active.max_pages > FIRST_DATA_PAGE);
        assert!(self.active.target_page_id() <= 1);
        if self.state == SuperblockState::Clean {
            assert!(self.pending.is_none());
        }
    }
}
