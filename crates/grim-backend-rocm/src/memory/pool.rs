//! Green-phase implementation of the device scratch memory pool. [see: `hipMalloc`, `PooledBuffer`]

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use grim_tensor::error::{Error, Result};

use crate::{check_hip, hipFree, hipMalloc, hipMallocManaged};

/// 2 MiB big-page VMM physical mapping floor on RDNA4 (`gfx1201`).
pub const VMM_GRANULARITY_FLOOR_BYTES: usize = 2 * 1024 * 1024;

/// Round `bytes` up to `driver_granularity.max(VMM_GRANULARITY_FLOOR_BYTES)`.
#[inline]
pub fn align_vmm_elastic_chunk(bytes: usize, driver_granularity: usize) -> usize {
    let gran = driver_granularity.max(VMM_GRANULARITY_FLOOR_BYTES);
    bytes.max(1).div_ceil(gran) * gran
}

/// Layout key for the scratch pool: (rounded size, alignment). [see: `hipMalloc`]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolLayout {
    pub size: usize,
    pub align: usize,
}

impl PoolLayout {
    pub fn new(size: usize, align: usize) -> Self {
        let bucket = if size < 256 {
            256
        } else {
            size.next_power_of_two()
        };
        Self {
            size: bucket,
            align,
        }
    }
}

/// RAII handle for a pooled device buffer. On `Drop` the underlying [see: `hipMalloc`]
pub struct PooledBuffer {
    ptr: *mut std::ffi::c_void,
    layout: PoolLayout,
    pool: Arc<DeviceScratchPool>,
}

impl PooledBuffer {
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    /// Borrowed view of the underlying device pointer. Used by the [see: `Drop`, `PooledBuffer`]
    pub fn as_device_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    pub fn layout(&self) -> PoolLayout {
        self.layout
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            self.pool.return_buffer(self.ptr, self.layout);
        }
    }
}

/// Thread-safe scratch buffer pool with power-of-2 bucketization.
#[derive(Debug)]
pub struct DeviceScratchPool {
    buckets: Mutex<HashMap<PoolLayout, Vec<*mut std::ffi::c_void>>>,
    peak_bytes: AtomicUsize,
    current_bytes: AtomicUsize,
    /// The device these cached pointers belong to.
    ///
    /// `hipMalloc` allocates in the *calling thread's* current device context,
    /// not in "the device this pool belongs to". Without a guard around the
    /// allocation, a thread sitting on device 0 that calls into device 1's pool
    /// gets a device-0 pointer recorded in device 1's bucket list, and the next
    /// kernel launched on device 1 writes to foreign memory -- the same
    /// "Page not present / failed to write segment data" fault the launch path's
    /// P1-3 discipline exists to prevent. See `RocmCachingAllocator::alloc`, which
    /// carries the same guard and the same WI-M1 note.
    ordinal: usize,
}

impl DeviceScratchPool {
    /// Build a new, empty pool. State lives in atomic counters and a [see: `get()`] Bucket entries are raw
    /// device pointers that only the pool mutex dereferences; the Arc is deliberately shared across threads despite the pointer type.
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new(ordinal: usize) -> Arc<Self> {
        Arc::new(Self {
            buckets: Mutex::new(HashMap::new()),
            peak_bytes: AtomicUsize::new(0),
            current_bytes: AtomicUsize::new(0),
            ordinal,
        })
    }

    /// Get a buffer of at least `size` bytes, `align`-aligned. Recycles [see: `hipMalloc`]
    pub fn get(self: &Arc<Self>, size: usize, align: usize) -> Result<PooledBuffer> {
        let layout = PoolLayout::new(size, align);
        let ptr = {
            let mut buckets = self
                .buckets
                .lock()
                .map_err(|_| Error::Backend("DeviceScratchPool bucket mutex poisoned".into()))?;
            buckets.get_mut(&layout).and_then(|v| v.pop())
        };

        let ptr = match ptr {
            Some(p) => p,
            None => {
                let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
                // Pin the device across the allocation. Scoped to this `None`
                // arm: a recycled pointer needs no driver call, and holding a
                // guard across the bucket pop would serialise every hit.
                let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                let mut status = unsafe { hipMalloc(&mut p, layout.size) };
                if status != crate::hipSuccess {
                    // The scratch pool also serves temporary activations.
                    // Use managed memory as the last allocation tier when VRAM is exhausted; hipFree remains valid.
                    status = unsafe { hipMallocManaged(&mut p, layout.size, 1) };
                }
                check_hip("scratch pool allocation", status)?;
                self.current_bytes.fetch_add(layout.size, Ordering::Relaxed);
                let cur = self.current_bytes.load(Ordering::Relaxed);
                let mut peak = self.peak_bytes.load(Ordering::Relaxed);
                while cur > peak {
                    match self.peak_bytes.compare_exchange(
                        peak,
                        cur,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(actual) => peak = actual,
                    }
                }
                p
            }
        };

        Ok(PooledBuffer {
            ptr,
            layout,
            pool: self.clone(),
        })
    }

    /// Internal recycle. Called from `PooledBuffer::drop`.
    fn return_buffer(&self, ptr: *mut std::ffi::c_void, layout: PoolLayout) {
        if let Ok(mut buckets) = self.buckets.lock() {
            buckets.entry(layout).or_default().push(ptr);
        } else {
            // Mutex poisoned (e.g. from an earlier panic): free eagerly instead
            // of silently leaking VRAM. [P1-12 fix: hipFree on poison.]
            //
            // Pinned for the same reason as the allocation: hipFree releases on
            // the calling thread's current device, so freeing a device-1 pointer
            // from a thread sitting on device 0 leaks the allocation -- the
            // failure P1-12 was fixing in the first place.
            if !ptr.is_null() {
                let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                let _ = unsafe { hipFree(ptr) };
            }
        }
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes.load(Ordering::Relaxed)
    }

    pub fn current_bytes(&self) -> usize {
        self.current_bytes.load(Ordering::Relaxed)
    }

    /// Free every cached pointer back to the GPU. Used by `Drop` to avoid
    /// use-after-free when async kernels may still be reading pooled buffers.
    fn drain(&self) {
        // Synchronize before freeing — async kernels on pooled streams may
        // still be reading returned buffers. [P1-11 fix: add hipDeviceSynchronize.]
        //
        // Pinned: the synchronize and the frees below all act on the calling
        // thread's current device, which need not be the device these pointers
        // were allocated on.
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let _ = unsafe { crate::hipDeviceSynchronize() };
        let mut buckets = match self.buckets.lock() {
            Ok(b) => b,
            Err(_) => return,
        };
        for v in buckets.values() {
            for &p in v {
                if !p.is_null() {
                    let _ = unsafe { hipFree(p) };
                }
            }
        }
        // MOD-1 fix: clear the bucket map so current_bytes() reflects reality.
        buckets.clear();
        self.current_bytes.store(0, Ordering::Relaxed);
    }
}

impl Drop for DeviceScratchPool {
    fn drop(&mut self) {
        self.drain();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 2 MiB big-page floor wins over a small driver granularity (ROCm
    /// reports 4 KiB on gfx1201), and a larger driver granularity wins over
    /// the floor. Rounding is always up, and zero bytes still maps one chunk.
    #[test]
    fn vmm_elastic_chunk_aligns_to_the_2mib_floor() {
        assert_eq!(VMM_GRANULARITY_FLOOR_BYTES, 2 * 1024 * 1024);
        assert_eq!(
            align_vmm_elastic_chunk(512 * 1024, 64 * 1024),
            VMM_GRANULARITY_FLOOR_BYTES
        );
        assert_eq!(
            align_vmm_elastic_chunk(0, 4096),
            VMM_GRANULARITY_FLOOR_BYTES
        );
        assert_eq!(
            align_vmm_elastic_chunk(2 * 1024 * 1024, 4096),
            2 * 1024 * 1024
        );
        assert_eq!(
            align_vmm_elastic_chunk(2 * 1024 * 1024 + 1, 4096),
            4 * 1024 * 1024
        );
        assert_eq!(align_vmm_elastic_chunk(1, 4 * 1024 * 1024), 4 * 1024 * 1024);
        assert_eq!(
            align_vmm_elastic_chunk(9 * 1024 * 1024, 4 * 1024 * 1024),
            12 * 1024 * 1024
        );
    }
}
