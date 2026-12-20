//! The runtime's allocator: Rust's global allocator with a byte limit. Every QuickJS allocation,
//! ArrayBuffer contents included, goes through it. A refused allocation sets `exhausted`, and the
//! engine treats the runtime as dead from then on, even if the plugin's code went on running.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use rquickjs::allocator::{Allocator, RustAllocator};

pub(crate) struct LimitedAllocator {
    pub used: usize,
    pub limit: usize,
    pub exhausted: Arc<AtomicBool>,
    pub shared_used: Arc<AtomicUsize>,
}

impl LimitedAllocator {
    fn refuse(&self) -> *mut u8 {
        self.exhausted.store(true, Ordering::SeqCst);
        std::ptr::null_mut()
    }

    fn set_used(&mut self, used: usize) {
        self.used = used;
        self.shared_used.store(used, Ordering::Relaxed);
    }
}

unsafe impl Allocator for LimitedAllocator {
    fn alloc(&mut self, size: usize) -> *mut u8 {
        if self.used.saturating_add(size) > self.limit {
            return self.refuse();
        }
        let ptr = RustAllocator.alloc(size);
        if ptr.is_null() {
            return self.refuse();
        }
        let next = self.used + unsafe { RustAllocator::usable_size(ptr) };
        self.set_used(next);
        ptr
    }

    fn calloc(&mut self, count: usize, size: usize) -> *mut u8 {
        let Some(total) = count.checked_mul(size) else {
            return self.refuse();
        };
        if total == 0 {
            return std::ptr::null_mut();
        }
        if self.used.saturating_add(total) > self.limit {
            return self.refuse();
        }
        let ptr = RustAllocator.calloc(count, size);
        if ptr.is_null() {
            return self.refuse();
        }
        let next = self.used + unsafe { RustAllocator::usable_size(ptr) };
        self.set_used(next);
        ptr
    }

    unsafe fn dealloc(&mut self, ptr: *mut u8) {
        let next = self.used.saturating_sub(RustAllocator::usable_size(ptr));
        self.set_used(next);
        RustAllocator.dealloc(ptr);
    }

    unsafe fn realloc(&mut self, ptr: *mut u8, new_size: usize) -> *mut u8 {
        if ptr.is_null() {
            return self.alloc(new_size);
        }
        let old = RustAllocator::usable_size(ptr);
        if self.used.saturating_sub(old).saturating_add(new_size) > self.limit {
            return self.refuse();
        }
        let out = RustAllocator.realloc(ptr, new_size);
        if out.is_null() {
            return self.refuse();
        }
        let next = self.used.saturating_sub(old) + RustAllocator::usable_size(out);
        self.set_used(next);
        out
    }

    unsafe fn usable_size(ptr: *mut u8) -> usize {
        RustAllocator::usable_size(ptr)
    }
}
