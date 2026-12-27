use std::cell::RefCell;
use std::ffi::c_void;
use std::marker::PhantomData;

use grim_tensor::error::Result;

use crate::{check_hip, hipHostFree, hipHostMalloc};

/// A host-side staging buffer allocated with `hipHostMalloc` (pinned / page-locked [see: `hipMemcpyAsync`, `Vec`]
pub struct RocmPinnedBuffer<T> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

// The buffer is only touched from the owning thread; the raw pointer is not shared.
unsafe impl<T: Send> Send for RocmPinnedBuffer<T> {}

impl<T> std::fmt::Debug for RocmPinnedBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmPinnedBuffer")
            .field("len", &self.len)
            .finish()
    }
}

impl<T: Copy> RocmPinnedBuffer<T> {
    /// Allocate `len` elements of pinned host memory with the thread's HIP
    /// context pinned to `ordinal` — scythe2/GRAVE lesson: unpinned
    /// `hipHostMalloc` can land on a foreign device context and page-fault on
    /// later copies. New code must use this, not `alloc`.
    pub fn alloc_on(ordinal: usize, len: usize) -> Result<Self> {
        let _guard = crate::device::util::DeviceGuard::set(ordinal as i32);
        Self::alloc(len)
    }

    /// Allocate `len` elements of pinned host memory.
    pub fn alloc(len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(RocmPinnedBuffer {
                ptr: std::ptr::null_mut(),
                len: 0,
                _marker: PhantomData,
            });
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // flags = 0 → default portable pinned memory (hipHostMallocDefault).
        check_hip("hipHostMalloc", unsafe {
            hipHostMalloc(&mut ptr, len * std::mem::size_of::<T>(), 0)
        })?;
        Ok(RocmPinnedBuffer {
            ptr: ptr as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    /// Allocate mapped, coherent pinned host memory for GPU reads over PCIe
    /// (Task 1 hybrid overflow; Radiance `core/place/heat.h`, Strata
    /// `ink_hip_hybrid.hpp:395`). Returns the buffer plus its device-accessible
    /// pointer from `hipHostGetDevicePointer`. One allocation, never a pool.
    pub fn alloc_mapped_on(ordinal: usize, len: usize) -> Result<(Self, u64)> {
        let _guard = crate::device::util::DeviceGuard::set(ordinal as i32);
        if len == 0 {
            return Ok((
                RocmPinnedBuffer {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                    _marker: PhantomData,
                },
                0,
            ));
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // HIP_GUARD_EXEMPT: hipHostMalloc allocates pinned host memory only — no device
        // context or kernel launch; mapped+coherent flags expose it to the GPU.
        let flags = grim_hip_sys::hipHostMallocMapped | grim_hip_sys::hipHostMallocCoherent;
        check_hip("hipHostMalloc(mapped)", unsafe {
            crate::hipHostMalloc(&mut ptr, len * std::mem::size_of::<T>(), flags)
        })?;
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        // HIP_GUARD_EXEMPT: query the device mapping of the pinned allocation, no compute.
        check_hip("hipHostGetDevicePointer", unsafe {
            grim_hip_sys::hipHostGetDevicePointer(&mut dev_ptr, ptr, 0u32) as i32
        })?;
        Ok((
            RocmPinnedBuffer {
                ptr: ptr as *mut T,
                len,
                _marker: PhantomData,
            },
            dev_ptr as u64,
        ))
    }

    /// Allocate pinned memory and copy `slice` into it.
    pub fn from_slice(slice: &[T]) -> Result<Self> {
        let buf = Self::alloc(slice.len())?;
        if !slice.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), buf.ptr, slice.len());
            }
        }
        Ok(buf)
    }

    pub fn as_slice(&self) -> &[T] {
        if self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> Drop for RocmPinnedBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipHostFree(self.ptr as *mut c_void);
            }
        }
    }
}

/// A thread-safe pool of reusable pinned host buffers for high-speed PCIe DMA streaming.
pub struct PinnedStagingPool {
    capacity_elements: usize,
    free_buffers: std::sync::Mutex<Vec<RocmPinnedBuffer<u8>>>,
}

impl PinnedStagingPool {
    /// Create a new pinned staging pool with pre-allocated buffer capacity.
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_elements: capacity_bytes,
            free_buffers: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Acquire a pinned host buffer of at least `min_bytes` capacity.
    pub fn acquire(&self, min_bytes: usize) -> Result<RocmPinnedBuffer<u8>> {
        let mut lock = self.free_buffers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = lock.iter().position(|b| b.len() >= min_bytes) {
            Ok(lock.swap_remove(pos))
        } else {
            let alloc_size = min_bytes.max(self.capacity_elements);
            RocmPinnedBuffer::alloc(alloc_size)
        }
    }

    /// Release a buffer back into the pool for reuse.
    pub fn release(&self, buffer: RocmPinnedBuffer<u8>) {
        let mut lock = self.free_buffers.lock().unwrap_or_else(|e| e.into_inner());
        if lock.len() < 8 {
            lock.push(buffer);
        }
    }
}

thread_local! {
    static H2D_STAGE_RING: std::cell::RefCell<Vec<(usize, StageRing)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

const STAGE_RING_SLOTS: usize = 16;
const STAGE_RING_MAX_BYTES: usize = 64 * 1024;

struct StageRing {
    slots: Vec<RocmPinnedBuffer<u8>>,
    next: usize,
}

/// Stage `host` into the ring slot for `ordinal` and return the pinned pointer.
/// Falls back to the input pointer for oversized uploads (caller then copies
/// from pageable memory, as before).
// Thread-local pinned staging ring for small per-step H2D uploads (token ids,
// positions, scalars). Pageable-memory `hipMemcpyAsync` takes the driver's
// slow staged path (~0.4 ms per call observed on gfx1201), which dominated
// decode time; copying into pinned memory first avoids it entirely.
// SAFETY: the returned pointer stays valid until this thread stages
// `SLOTS` more times. Decode steps end with a blocking sampled-token D2H
// (stream fully drained), and a step issues far fewer than `SLOTS` staged
// copies, so a slot is never rewritten while its copy is in flight.
pub fn stage_h2d_pinned<'a>(ordinal: usize, host: &'a [u8]) -> (*const u8, bool) {
    if host.is_empty() || host.len() > STAGE_RING_MAX_BYTES {
        return (host.as_ptr(), false);
    }
    H2D_STAGE_RING.with(|cell| {
        let mut rings = cell.borrow_mut();
        let entry = match rings.iter_mut().find(|(o, _)| *o == ordinal) {
            Some(e) => &mut e.1,
            None => {
                rings.push((
                    ordinal,
                    StageRing {
                        slots: Vec::new(),
                        next: 0,
                    },
                ));
                match rings.last_mut() {
                    Some(r) => &mut r.1,
                    None => unreachable!("just pushed above"),
                }
            }
        };
        if entry.slots.len() < STAGE_RING_SLOTS {
            // scythe2 lesson: hipHostMalloc is a raw HIP seam — pin the
            // thread's context to the owning ordinal or the pinned pages can
            // land on a foreign device context (page fault on later copies).
            let _guard = crate::device::util::DeviceGuard::set(ordinal as i32);
            match RocmPinnedBuffer::<u8>::alloc(STAGE_RING_MAX_BYTES) {
                Ok(buf) => entry.slots.push(buf),
                Err(_) => return (host.as_ptr(), false),
            }
        }
        let idx = entry.next % entry.slots.len();
        entry.next = entry.next.wrapping_add(1);
        let n_slots = entry.slots.len();
        let slot = &mut entry.slots[idx];
        let dst = slot.as_mut_slice();
        dst[..host.len()].copy_from_slice(host);
        let dst_ptr = dst.as_ptr() as usize;
        if std::env::var("GRIM_ALLOC_TRACE").is_ok() {
            eprintln!(
                "[stage-trace] ordinal {ordinal} slot {idx}/{n_slots} bytes {} ptr {dst_ptr:#x} thread {:?}",
                host.len(),
                std::thread::current().id()
            );
        }
        (dst.as_ptr(), true)
    })
}

// Per-ordinal "last staged H2D" event for the pinned stage ring.
//
// The ring (`stage_h2d_pinned`) recycles STAGE_RING_SLOTS pinned buffers
// with NO stream ordering of its own: if more copies are in flight than
// slots, a queued H2D reads a slot that a later call already overwrote.
// The original contract assumed decode steps end with a blocking D2H that
// drains the stream; the MTP wrapper violates that (it returns CPU logits,
// so steps never drain), letting ring depth exceed 16 within one step.
//
// The fix is an event chain per ordinal: every staged H2D waits for the
// previous one before overwriting a slot, then records the event. Reuse is
// now stream-ordered regardless of the caller's drain behavior.
thread_local! {
    static LAST_H2D_EVENT: RefCell<std::collections::HashMap<usize, *mut c_void>> =
        RefCell::new(std::collections::HashMap::new());
}

pub fn h2d_stage_order_event(ordinal: usize, stream: *mut c_void) -> Result<*mut c_void> {
    LAST_H2D_EVENT.with(|cell| {
        let mut map = cell.borrow_mut();
        let ev = match map.get(&ordinal) {
            Some(ev) => *ev,
            None => {
                let mut ev: *mut c_void = std::ptr::null_mut();
                let st = unsafe { crate::hipEventCreate(&mut ev) };
                if st != crate::hipSuccess {
                    return Err(grim_tensor::error::Error::Backend(format!(
                        "h2d_stage_order_event: hipEventCreate failed {st}"
                    )));
                }
                map.insert(ordinal, ev);
                ev
            }
        };
        // This stream waits for the previous staged H2D to complete before
        // the new one overwrites a ring slot.
        let st = unsafe { crate::hipStreamWaitEvent(stream, ev, 0) };
        if st != crate::hipSuccess {
            return Err(grim_tensor::error::Error::Backend(format!(
                "h2d_stage_order_event: hipStreamWaitEvent failed {st}"
            )));
        }
        Ok(ev)
    })
}

pub fn h2d_stage_record(ordinal: usize, stream: *mut c_void) -> Result<()> {
    LAST_H2D_EVENT.with(|cell| {
        let map = cell.borrow_mut();
        if let Some(ev) = map.get(&ordinal) {
            let st = unsafe { crate::hipEventRecord(*ev, stream) };
            if st != crate::hipSuccess {
                return Err(grim_tensor::error::Error::Backend(format!(
                    "h2d_stage_record: hipEventRecord failed {st}"
                )));
            }
        }
        Ok(())
    })
}
