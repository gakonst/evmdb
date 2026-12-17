use crate::error::Refusal;
use core::mem::MaybeUninit;

/// Fixed-capacity vector preallocated once at startup. Never reallocates.
pub struct StaticVec<T> {
    buf: Box<[MaybeUninit<T>]>,
    len: usize,
    name: &'static str,
}

impl<T: core::fmt::Debug> core::fmt::Debug for StaticVec<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StaticVec")
            .field("name", &self.name)
            .field("len", &self.len)
            .field("cap", &self.buf.len())
            .finish()
    }
}

impl<T> StaticVec<T> {
    pub fn with_capacity(cap: usize, name: &'static str) -> Self {
        let mut v = Vec::with_capacity(cap);
        // SAFETY: MaybeUninit<T> does not require initialization.
        unsafe { v.set_len(cap) };
        Self {
            buf: v.into_boxed_slice(),
            len: 0,
            name,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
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
    pub fn is_full(&self) -> bool {
        self.len == self.buf.len()
    }

    #[inline]
    pub fn push(&mut self, value: T) -> core::result::Result<(), Refusal> {
        if self.len >= self.buf.len() {
            return Err(Refusal::Full {
                resource: self.name,
                capacity: self.buf.len(),
            });
        }
        self.buf[self.len].write(value);
        self.len += 1;
        Ok(())
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: Element at self.len was initialized.
        Some(unsafe { self.buf[self.len].assume_init_read() })
    }

    #[inline]
    pub fn clear(&mut self) {
        if core::mem::needs_drop::<T>() {
            while self.len > 0 {
                self.len -= 1;
                // SAFETY: Element at self.len was initialized.
                unsafe { self.buf[self.len].assume_init_drop() };
            }
        } else {
            self.len = 0;
        }
    }

    #[inline]
    pub fn extend_from_slice(&mut self, src: &[T]) -> core::result::Result<(), Refusal>
    where
        T: Copy,
    {
        let n = src.len();
        if n == 0 {
            return Ok(());
        }
        if self.len.saturating_add(n) > self.buf.len() {
            return Err(Refusal::Full {
                resource: self.name,
                capacity: self.buf.len(),
            });
        }
        // SAFETY: Both slices are valid for `n` elements and non-overlapping; `T: Copy`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.buf.as_mut_ptr().add(self.len).cast::<T>(),
                n,
            );
        }
        self.len += n;
        Ok(())
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: First self.len elements are initialized.
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: First self.len elements are initialized.
        unsafe { core::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<T>(), self.len) }
    }
}

impl<T> Drop for StaticVec<T> {
    fn drop(&mut self) {
        self.clear();
    }
}

const FREE_END: u32 = u32::MAX;

enum SlabSlot<T> {
    Vacant { next_free: u32 },
    Occupied(T),
}

/// Fixed-capacity O(1) object slab with intrusive free list.
/// Never reallocates during `alloc()`; callers may explicitly expand capacity
/// in-place via `grow()` while preserving all existing live slot indices.
pub struct StaticSlab<T> {
    slots: Vec<SlabSlot<T>>,
    free_head: u32,
    live: u32,
    name: &'static str,
}

impl<T> core::fmt::Debug for StaticSlab<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StaticSlab")
            .field("name", &self.name)
            .field("live", &self.live)
            .field("cap", &self.slots.len())
            .finish()
    }
}

impl<T> StaticSlab<T> {
    pub fn with_capacity(cap: usize, name: &'static str) -> Self {
        assert!(
            cap < u32::MAX as usize,
            "StaticSlab capacity must fit in u32"
        );
        let mut slots = Vec::with_capacity(cap);
        for i in 0..cap {
            let next_free = if i + 1 < cap {
                (i + 1) as u32
            } else {
                FREE_END
            };
            slots.push(SlabSlot::Vacant { next_free });
        }
        Self {
            slots,
            free_head: if cap > 0 { 0 } else { FREE_END },
            live: 0,
            name,
        }
    }

    /// Grow slab capacity in-place to `new_cap`, preserving every existing live slot index.
    pub fn grow(&mut self, new_cap: usize) {
        let old_cap = self.slots.len();
        if new_cap <= old_cap {
            return;
        }
        assert!(
            new_cap < u32::MAX as usize,
            "StaticSlab capacity must fit in u32"
        );
        self.slots.reserve_exact(new_cap - old_cap);
        let old_free_head = self.free_head;
        for i in old_cap..new_cap {
            let next_free = if i + 1 < new_cap {
                (i + 1) as u32
            } else {
                old_free_head
            };
            self.slots.push(SlabSlot::Vacant { next_free });
        }
        self.free_head = old_cap as u32;
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn live_count(&self) -> u32 {
        self.live
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.free_head == FREE_END
    }

    #[inline]
    pub fn alloc(&mut self, value: T) -> core::result::Result<u32, Refusal> {
        let idx = self.free_head;
        if idx == FREE_END {
            return Err(Refusal::Full {
                resource: self.name,
                capacity: self.slots.len(),
            });
        }
        let slot = &mut self.slots[idx as usize];
        let next = match *slot {
            SlabSlot::Vacant { next_free } => next_free,
            SlabSlot::Occupied(_) => unreachable!("free list pointed to occupied slot"),
        };
        *slot = SlabSlot::Occupied(value);
        self.free_head = next;
        self.live += 1;
        Ok(idx)
    }

    #[inline]
    pub fn free(&mut self, idx: u32) -> Option<T> {
        let slot = self.slots.get_mut(idx as usize)?;
        let prev = core::mem::replace(
            slot,
            SlabSlot::Vacant {
                next_free: self.free_head,
            },
        );
        match prev {
            SlabSlot::Occupied(val) => {
                self.free_head = idx;
                self.live -= 1;
                Some(val)
            }
            SlabSlot::Vacant { next_free } => {
                // Restore invariant if caller double-freed.
                *slot = SlabSlot::Vacant { next_free };
                None
            }
        }
    }

    #[inline]
    pub fn get(&self, idx: u32) -> Option<&T> {
        match self.slots.get(idx as usize)? {
            SlabSlot::Occupied(v) => Some(v),
            SlabSlot::Vacant { .. } => None,
        }
    }

    #[inline]
    pub fn get_mut(&mut self, idx: u32) -> Option<&mut T> {
        match self.slots.get_mut(idx as usize)? {
            SlabSlot::Occupied(v) => Some(v),
            SlabSlot::Vacant { .. } => None,
        }
    }

    pub fn clear(&mut self) {
        let cap = self.slots.len();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let next_free = if i + 1 < cap {
                (i + 1) as u32
            } else {
                FREE_END
            };
            *slot = SlabSlot::Vacant { next_free };
        }
        self.free_head = if cap > 0 { 0 } else { FREE_END };
        self.live = 0;
    }
}

/// Fixed power-of-two circular queue. Never reallocates.
pub struct StaticRing<T> {
    buf: Box<[MaybeUninit<T>]>,
    mask: usize,
    head: usize,
    tail: usize,
    name: &'static str,
}

impl<T> core::fmt::Debug for StaticRing<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StaticRing")
            .field("name", &self.name)
            .field("len", &self.len())
            .field("cap", &self.capacity())
            .finish()
    }
}

impl<T> StaticRing<T> {
    pub fn with_capacity_pow2(cap: usize, name: &'static str) -> Self {
        assert!(
            cap > 0 && cap.is_power_of_two(),
            "StaticRing requires power-of-two capacity"
        );
        let mut v = Vec::with_capacity(cap);
        // SAFETY: MaybeUninit<T> does not require initialization.
        unsafe { v.set_len(cap) };
        Self {
            buf: v.into_boxed_slice(),
            mask: cap - 1,
            head: 0,
            tail: 0,
            name,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tail.wrapping_sub(self.head)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head == self.tail
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == self.buf.len()
    }

    #[inline]
    pub fn push(&mut self, value: T) -> core::result::Result<(), Refusal> {
        if self.is_full() {
            return Err(Refusal::Full {
                resource: self.name,
                capacity: self.buf.len(),
            });
        }
        self.buf[self.tail & self.mask].write(value);
        self.tail = self.tail.wrapping_add(1);
        Ok(())
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.is_empty() {
            return None;
        }
        // SAFETY: Element at head is initialized.
        let val = unsafe { self.buf[self.head & self.mask].assume_init_read() };
        self.head = self.head.wrapping_add(1);
        Some(val)
    }

    #[inline]
    pub fn peek(&self) -> Option<&T> {
        if self.is_empty() {
            return None;
        }
        // SAFETY: Element at head is initialized.
        Some(unsafe { self.buf[self.head & self.mask].assume_init_ref() })
    }

    pub fn clear(&mut self) {
        while self.pop().is_some() {}
    }
}

impl<T> Drop for StaticRing<T> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Fixed-capacity bitset backed by a preallocated boxed u64 slice.
#[derive(Debug)]
pub struct StaticBitSet {
    words: Box<[u64]>,
    bits: usize,
}

impl StaticBitSet {
    pub fn new(bits: usize) -> Self {
        let words = bits.div_ceil(64);
        Self {
            words: vec![0u64; words].into_boxed_slice(),
            bits,
        }
    }

    #[inline]
    pub fn len_bits(&self) -> usize {
        self.bits
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        assert!(idx < self.bits);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        assert!(idx < self.bits);
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        assert!(idx < self.bits);
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    pub fn count_ones(&self) -> usize {
        let mut total = 0usize;
        for &w in &self.words {
            total += w.count_ones() as usize;
        }
        total
    }

    pub fn first_zero(&self) -> Option<usize> {
        for (wi, &w) in self.words.iter().enumerate() {
            if w != u64::MAX {
                let bit = (!w).trailing_zeros() as usize;
                let idx = (wi << 6) + bit;
                if idx < self.bits {
                    return Some(idx);
                }
            }
        }
        None
    }
}
