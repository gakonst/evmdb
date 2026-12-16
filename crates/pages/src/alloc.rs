use tempodb_primitives::{PageId, Refusal, StaticBitSet};

use crate::superblock::FIRST_DATA_PAGE;

/// Two-generation CoW page allocator backed by static bitsets.
#[derive(Debug)]
pub struct PageAllocator {
    max_pages: PageId,
    active: StaticBitSet,
    staged: StaticBitSet,
    to_free: StaticBitSet,
    cursor: PageId,
}

impl PageAllocator {
    pub fn new(max_pages: PageId) -> Self {
        assert!(max_pages > FIRST_DATA_PAGE);
        let mut active = StaticBitSet::new(max_pages as usize);
        active.set(0);
        active.set(1);
        Self {
            max_pages,
            active,
            staged: StaticBitSet::new(max_pages as usize),
            to_free: StaticBitSet::new(max_pages as usize),
            cursor: FIRST_DATA_PAGE,
        }
    }

    #[inline]
    pub fn max_pages(&self) -> PageId {
        self.max_pages
    }

    #[inline]
    pub fn cursor(&self) -> PageId {
        self.cursor
    }

    pub fn set_cursor(&mut self, cursor: PageId) {
        if cursor >= FIRST_DATA_PAGE && cursor < self.max_pages {
            self.cursor = cursor;
        } else {
            self.cursor = FIRST_DATA_PAGE;
        }
    }

    pub fn mark_active(&mut self, page_id: PageId) {
        assert!(page_id < self.max_pages);
        self.active.set(page_id as usize);
    }

    pub fn reset_for_recovery(&mut self) {
        self.active.clear_all();
        self.staged.clear_all();
        self.to_free.clear_all();
        self.active.set(0);
        self.active.set(1);
        self.cursor = FIRST_DATA_PAGE;
    }

    pub fn alloc_page(&mut self) -> core::result::Result<PageId, Refusal> {
        let total_data = (self.max_pages - FIRST_DATA_PAGE) as usize;
        let mut checked = 0usize;
        let mut p = self.cursor;
        while checked < total_data {
            if p >= self.max_pages || p < FIRST_DATA_PAGE {
                p = FIRST_DATA_PAGE;
            }
            let idx = p as usize;
            if !self.active.get(idx) && !self.staged.get(idx) {
                self.staged.set(idx);
                self.cursor = if p + 1 < self.max_pages {
                    p + 1
                } else {
                    FIRST_DATA_PAGE
                };
                return Ok(p);
            }
            p += 1;
            checked += 1;
        }
        Err(Refusal::Full {
            resource: "data_pages",
            capacity: total_data,
        })
    }

    pub fn defer_free(&mut self, page_id: PageId) {
        assert!(page_id >= FIRST_DATA_PAGE && page_id < self.max_pages);
        self.to_free.set(page_id as usize);
    }

    pub fn commit_generation(&mut self) {
        let n = self.max_pages as usize;
        for idx in (FIRST_DATA_PAGE as usize)..n {
            if self.to_free.get(idx) {
                self.active.clear(idx);
                self.to_free.clear(idx);
            }
            if self.staged.get(idx) {
                self.active.set(idx);
                self.staged.clear(idx);
            }
        }
    }

    pub fn abort_generation(&mut self) {
        self.staged.clear_all();
        self.to_free.clear_all();
    }

    pub fn active_count(&self) -> usize {
        self.active.count_ones()
    }
}
