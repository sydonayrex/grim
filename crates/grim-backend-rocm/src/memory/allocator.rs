//! Implementation of `RocmCachingAllocator` — a size-bucketed free-list [see: `hipMalloc`, `hipFree`, `RocmStorage::drop`, `Send + Sync`]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use grim_tensor::error::Result;

use crate::device::util::EnvKnob;
use crate::{check_hip, hipFree, hipMalloc};

// ── HIP call seam ────────────────────────────────────────────────────────────
//
// The allocator's reuse fence is the one place where stream-ordering
// correctness is decided, and it cannot be exercised on a GPU-less box. This
// seam lets a test double model stream dependencies so the documented
// cross-stream hazard is reproduced (and the fix verified) on CPU. Production
// uses [`RealHipCalls`]; nothing else implements it outside tests.

/// The HIP calls the allocator's fence/poison paths make.
trait HipCalls {
    fn event_create(&self) -> Option<*mut c_void>;
    fn event_record(&self, event: *mut c_void, stream: *mut c_void);
    fn event_destroy(&self, event: *mut c_void);
    fn device_synchronize(&self);
    fn memset(&self, ordinal: i32, ptr: *mut c_void, byte: i32, len: usize);
}

/// The real HIP runtime.
struct RealHipCalls;

static REAL_HIP: RealHipCalls = RealHipCalls;

impl HipCalls for RealHipCalls {
    fn event_create(&self) -> Option<*mut c_void> {
        let mut ev: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ev` is a valid out-pointer for a fresh event handle.
        let status = unsafe { crate::hipEventCreate(&mut ev) };
        (status == 0 && !ev.is_null()).then_some(ev)
    }

    fn event_record(&self, event: *mut c_void, stream: *mut c_void) {
        // SAFETY: `event` is a live handle from `event_create`; `stream` is the
        // device's live stream (checked non-null by the caller).
        unsafe {
            let _ = crate::hipEventRecord(event, stream);
        }
    }

    fn event_destroy(&self, event: *mut c_void) {
        // SAFETY: the caller owns `event` and drops it exactly once.
        unsafe {
            let _ = crate::hipEventDestroy(event);
        }
    }

    fn device_synchronize(&self) {
        // SAFETY: no arguments; drains every stream on the current device.
        unsafe {
            let _ = crate::hipDeviceSynchronize();
        }
    }

    fn memset(&self, ordinal: i32, ptr: *mut c_void, byte: i32, len: usize) {
        // Context discipline: hipMemset runs in the calling thread's context,
        // and the seam hides the caller's guard from the HIP-guard gate, so
        // pin the owning ordinal here.
        let _guard = crate::device::util::DeviceGuard::set(ordinal);
        // SAFETY: `ptr`/`len` describe a live device allocation owned by the
        // caller of the poison diagnostic.
        unsafe {
            let _ = crate::hipMemset(ptr, byte, len);
        }
    }
}

/// Fence a block at `free()` time by recording one event on `stream`.
///
/// Returns a null event when `stream` is null (nothing to fence) or event
/// creation fails. NOTE the limitation that keeps the device sync below: this
/// event only orders work queued on `stream`, and the block's last consumers
/// may run on other streams.
fn record_free_event(hip: &dyn HipCalls, stream: *mut c_void) -> *mut c_void {
    if stream.is_null() {
        return std::ptr::null_mut();
    }
    let Some(ev) = hip.event_create() else {
        return std::ptr::null_mut();
    };
    hip.event_record(ev, stream);
    ev
}

/// Order a new owner's writes after EVERY in-flight consumer of a reused block.
///
/// The event recorded at `free()` time only fences the stream that was current
/// then. The d2d decode path runs kernels on capture streams that are not
/// current when their output buffers are dropped, so a stream-ordered wait let
/// the new owner overwrite a block a consumer on another stream was still
/// reading/writing - the Qwen3.5-9B d2d decode gibberish (h_normed
/// [1024..4096) garbage, GRIM_ALLOC_NO_POOL=1 clean). A device-wide
/// synchronize is correct for any stream; at decode's ~25-30 ms/token it is
/// small but measurable, and it stays until a per-stream fence design passes
/// a cross-stream stress test (`free_time_event_does_not_fence_another_stream`
/// documents why the single event is not that design).
fn fence_reused_block(hip: &dyn HipCalls, entry: &PoolEntry) {
    // The device-wide synchronize below covers HIP streams only. A block
    // whose last consumer was a native AQL packet must see that packet
    // complete before it is handed to a new owner.
    crate::device::aql::bridge::flush_pending_blocking();
    hip.device_synchronize();
    if !entry.event.is_null() {
        // The event fence is superseded by the synchronize above.
        hip.event_destroy(entry.event);
    }
}

// ── Latched diagnostics ─────────────────────────────────────────────────────

/// Process-latched `GRIM_ALLOC_AUDIT` probe: exactly `1` enables the audit,
/// matching the historical `var(..).as_deref() == Ok("1")`.
pub(crate) fn alloc_audit_enabled() -> bool {
    alloc_audit_enabled_for(&crate::device::util::knobs::GRIM_ALLOC_AUDIT)
}

/// The latch policy, split out so a test can pin it on a private knob.
fn alloc_audit_enabled_for(knob: &EnvKnob) -> bool {
    matches!(knob.get(), Ok("1"))
}

/// Process-latched `GRIM_POISON_ALLOC` byte (see [`parse_poison_byte`]).
fn poison_alloc_byte() -> Option<u8> {
    parse_poison_byte(crate::device::util::knobs::GRIM_POISON_ALLOC.get().ok())
}

/// Parse the documented `GRIM_POISON_ALLOC` values: `nan`/`0xff`/`255` mean
/// `0xff`, a decimal byte is itself, anything else poisons with `0x00`.
fn parse_poison_byte(val: Option<&str>) -> Option<u8> {
    let val = val?;
    Some(if val == "nan" || val == "0xff" || val == "255" {
        0xff
    } else if let Ok(parsed) = val.parse::<u8>() {
        parsed
    } else {
        0x00
    })
}

// ── Allocator state ─────────────────────────────────────────────────────────

/// A 128 MiB slab bump-allocated for small blocks (pool-disabled mode).
#[derive(Debug)]
struct Slab {
    base: u64,
    size: usize,
    bump: usize,
}

/// A pooled device block plus the fence event recorded when it was freed.
#[derive(Debug)]
struct PoolEntry {
    ptr: u64,
    event: *mut c_void,
}

unsafe impl Send for PoolEntry {}

/// Everything the allocator protects, under ONE mutex.
///
/// The free-list, the cached-byte total, the live set and the slab bookkeeping
/// used to be four to five separate process-global mutexes, taken in sequence
/// on every allocation and free. Merging them makes the invariants local:
/// "a block is in exactly one of pool/live/slab" is checked against one
/// consistent snapshot instead of a set of locks acquired one at a time.
#[derive(Debug, Default)]
struct PoolState {
    /// Free-list: size class -> available device pointers (stored as `u64` so the [see: `Send + Sync`]
    /// P0-1: each entry carries an event recorded on the stream that was
    /// current at free() time; a later `alloc` reusing the block waits on
    /// that event first, so an in-flight consumer on another stream can
    /// never race the new owner's writes.
    pool: HashMap<usize, Vec<PoolEntry>>,
    /// Total bytes currently held in `pool` (not returned to the driver).
    cached_bytes: usize,
    /// GRIM_ALLOC_AUDIT=1: live-set integrity audit. Maps every handed-out
    /// pointer to its size class; a pointer handed out twice while live, or
    /// freed twice, is the deterministic aliasing that produced the d2d
    /// decode gibberish.
    ///
    /// This is an INVARIANT, not a debug aid: `empty_cache` refuses to unmap
    /// a slab or pool buffer that a live entry still points into, and it can
    /// only do that if this map is always accurate. Gating the maintenance on
    /// the audit flag left it empty in production, which made the guard a
    /// no-op and let a slab be unmapped under a live RocmStorage.
    live: HashMap<u64, usize>,
    /// GRIM_ALLOC_AUDIT=1: next live-bytes total (GiB) at which to log.
    next_live_report: usize,
    /// Pool-disabled small-allocation slabs (see `alloc`).
    slabs: Vec<Slab>,
    /// Recycled slab slots: slot class -> freed device addresses.
    slab_free: HashMap<usize, Vec<u64>>,
}

impl PoolState {
    fn audit_trace(&self, id: usize, what: &str, ptr: u64, cls: usize) {
        if !alloc_audit_enabled() || cls != 16384 {
            return;
        }
        eprintln!("[alloc-trace] {} {ptr:#x} c{cls} id{}", what, id);
    }

    fn audit_insert(&mut self, id: usize, ptr: u64, cls: usize) {
        if let Some(old) = self.live.insert(ptr, cls) {
            if alloc_audit_enabled() {
                eprintln!(
                    "[alloc-audit] DOUBLE-BOOKING: {ptr:#x} id{id} handed out while live (class {old}, now {cls})"
                );
            }
        }
        if alloc_audit_enabled() {
            let live_bytes: usize = self.live.values().sum();
            if live_bytes >= self.next_live_report {
                eprintln!(
                    "[alloc-audit] live total: {:.2} GiB across {} blocks",
                    live_bytes as f64 / (1 << 30) as f64,
                    self.live.len()
                );
                self.next_live_report += 1 << 30;
            }
        }
    }

    fn audit_remove(&mut self, id: usize, ptr: u64, cls: usize) {
        match self.live.remove(&ptr) {
            None => {
                if !alloc_audit_enabled() {
                    return;
                }
                eprintln!("[alloc-audit] FREE OF UNKNOWN: {ptr:#x} class {cls} not live");
                // One-shot backtrace names the duplicate-free caller.
                static ONCE: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("{:?}", std::backtrace::Backtrace::force_capture());
                }
            }
            Some(c) if c != cls => {
                if alloc_audit_enabled() {
                    eprintln!(
                        "[alloc-audit] CLASS MISMATCH on free: {ptr:#x} live {c}, freed as {cls} (id{id}))"
                    );
                }
            }
            _ => {}
        }
    }

    /// Pop a pooled block and move ALL of its bookkeeping together: the
    /// free-list entry, the cached-byte total and the live set. This is the
    /// "one allocation takes one lock" core - splitting it back into separate
    /// critical sections is exactly the regression the test pins.
    fn take_reuse(&mut self, id: usize, cls: usize) -> Option<PoolEntry> {
        let entry = self.pool.get_mut(&cls)?.pop()?;
        self.cached_bytes = self.cached_bytes.saturating_sub(cls);
        self.audit_trace(id, "POP ", entry.ptr, cls);
        self.audit_insert(id, entry.ptr, cls);
        Some(entry)
    }

    /// Pop one recycled slab slot for `slot_cls`, recording it live.
    fn take_slab_slot(&mut self, id: usize, slot_cls: usize) -> Option<u64> {
        let ptr = self.slab_free.get_mut(&slot_cls)?.pop()?;
        self.audit_trace(id, "SPOP ", ptr, slot_cls);
        self.audit_insert(id, ptr, slot_cls);
        Some(ptr)
    }

    /// Whether `[ptr, ptr + len)` lies inside a mapped slab.
    fn slab_contains(&self, ptr: u64, len: u64) -> bool {
        self.slabs
            .iter()
            .any(|s| ptr >= s.base && ptr + len <= s.base + s.size as u64)
    }

    /// Decide what `empty_cache` may unmap from ONE consistent snapshot.
    ///
    /// A slab may only be unmapped once NOTHING live points into it: a
    /// slab-served pointer is an interior offset into its slab, so a live
    /// entry inside [base, base+size) means some RocmStorage still reads and
    /// writes through this slab. Freeing it regardless is a silent
    /// use-after-free - the storage keeps an `Arc` to this allocator, so the
    /// allocator outlives the slab and nothing downstream notices until a
    /// DtoH reports the pointer as unregistered (`hipPointerGetAttributes` ->
    /// device -2). That is what `MoeFfn::forward_rocm` hit: it allocates its
    /// output from a LOCAL `RocmDevice`, returns the tensor, and drops the
    /// device on the way out, and `Drop` calls here.
    ///
    /// The same guard covers pool buffers: a live entry there is a handed-out
    /// block, and unmapping it is the identical defect. A live pooled entry is
    /// discarded from the free-list (never handed out again) but not unmapped.
    fn plan_empty_cache(&mut self) -> EmptyPlan {
        let live: std::collections::HashSet<u64> = self.live.keys().copied().collect();
        let mut kept_slabs = Vec::with_capacity(self.slabs.len());
        let mut freed_slabs = Vec::new();
        for s in self.slabs.drain(..) {
            let lo = s.base;
            let hi = s.base + s.size as u64;
            if live.iter().any(|p| *p >= lo && *p < hi) {
                // Still referenced: leave mapped. It becomes freeable on
                // a later empty_cache once its last slot is released.
                kept_slabs.push(s);
            } else {
                freed_slabs.push(s);
            }
        }
        self.slabs = kept_slabs;
        self.slab_free.clear();
        let mut freed_pool = Vec::new();
        for bufs in self.pool.drain().map(|(_, v)| v) {
            for entry in bufs {
                if !live.contains(&entry.ptr) {
                    freed_pool.push(entry);
                }
            }
        }
        self.cached_bytes = 0;
        EmptyPlan {
            freed_slabs,
            freed_pool,
        }
    }
}

/// Driver releases `empty_cache` decided to perform, from one snapshot.
struct EmptyPlan {
    freed_slabs: Vec<Slab>,
    freed_pool: Vec<PoolEntry>,
}

/// Size-bucketed caching allocator for device memory. [see: `hipMalloc`, `hipFree`, `Drop for RocmStorage`, `Arc`]
#[derive(Debug)]
pub struct RocmCachingAllocator {
    /// Unique instance id (audit diagnosis: instance address reuse lies).
    id: usize,
    /// Every piece of allocator state, under one lock (see [`PoolState`]).
    state: Mutex<PoolState>,
    /// Soft cap on cached bytes. Once exceeded, freed buffers are actually [see: `hipFree`]
    cap_bytes: usize,
    /// Device ordinal this allocator serves. Pinned around every driver call so a thread whose
    /// HIP context drifted to another device cannot `hipMalloc`/`hipFree` against the wrong one (WI-M1 context discipline).
    ordinal: usize,
    /// Count of real `hipMalloc` calls (misses). Always incremented.
    malloc_count: AtomicUsize,
    /// Count of real `hipFree` calls (evictions / cap overflow). Always incremented.
    free_count: AtomicUsize,
}

static NEXT_ALLOCATOR_ID: AtomicUsize = AtomicUsize::new(1);

/// Test-only count of [`PoolState`] lock acquisitions, so "one allocation
/// takes one lock" is an assertion and not a claim.
#[cfg(test)]
static STATE_LOCK_ACQUISITIONS: AtomicUsize = AtomicUsize::new(0);

impl RocmCachingAllocator {
    pub fn new(ordinal: usize, cap_bytes: usize) -> Self {
        let id = NEXT_ALLOCATOR_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            state: Mutex::new(PoolState::default()),
            cap_bytes,
            ordinal,
            malloc_count: AtomicUsize::new(0),
            free_count: AtomicUsize::new(0),
        }
    }

    /// The one lock: every allocator invariant is read and written under it.
    fn lock_state(&self) -> std::sync::MutexGuard<'_, PoolState> {
        #[cfg(test)]
        STATE_LOCK_ACQUISITIONS.fetch_add(1, Ordering::Relaxed);
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Round a byte size up to the next power of two. Class 0 is treated as 1 to [see: `hipMalloc`]
    pub fn size_class_of(bytes: usize) -> usize {
        Self::size_class(bytes)
    }

    /// Slab sub-allocation bounds (pool-disabled mode, small blocks only).
    const SLAB_SIZE: usize = 128 << 20;
    const SMALL_MAX: usize = 4 << 20;
    const SLOT_GRAN: usize = 4096;

    /// 4 KiB-aligned slab slot class for `<= SMALL_MAX` allocations.
    /// Avoids power-of-two inflation on 30k+ small quantized expert weight tensors
    /// (which wasted 4.35 GiB on Qwen4-35B-A3B).
    #[inline]
    fn slab_slot_class(bytes: usize) -> usize {
        bytes.max(1).div_ceil(Self::SLOT_GRAN) * Self::SLOT_GRAN
    }

    fn pooling_enabled() -> bool {
        std::env::var("GRIM_ALLOC_POOL").as_deref() == Ok("1")
    }

    fn size_class(bytes: usize) -> usize {
        if bytes <= 1 {
            1
        } else if std::env::var("GRIM_ALLOC_POOL").as_deref() == Ok("1") {
            bytes.next_power_of_two()
        } else {
            // Pool disabled (the default since a6900918): power-of-two binning
            // serves reuse only, and with a real free per alloc it is pure
            // waste — it inflated the 12.92 GiB Xing4.0 checkpoint to ~15 GiB
            // of blocks and exhausted a 17.1 GB card. Exact size, 256-B aligned.
            bytes.div_ceil(256) * 256
        }
    }

    /// Allocate a device buffer of at least `bytes` usable bytes, reusing a pooled
    pub fn alloc(&self, bytes: usize) -> Result<*mut c_void> {
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let cls = Self::size_class(bytes);
        // Pool disabled (the default): serve SMALL allocations from 128 MiB
        // slabs. gfx1200's hipMalloc commit granularity costs ~0.5 MB per
        // block; a 7.7k-block checkpoint load (many KB-scale norm/bias/
        // scale tensors) wasted 3.5 GiB of VRAM to that overhead alone and
        // exhausted the card (probe: 11.39 GiB requested -> 15.40 GiB
        // resident). Slab slots are 4 KiB-granular; freed slots recycle.
        if !Self::pooling_enabled() && bytes <= Self::SMALL_MAX {
            let slot_cls = Self::slab_slot_class(bytes);
            let mut state = self.lock_state();
            if let Some(ptr) = state.take_slab_slot(self.id, slot_cls) {
                return Ok(ptr as *mut c_void);
            }
            let need = slot_cls;
            // Bump from the last slab if it fits; else hipMalloc a new one.
            let bump_from = state
                .slabs
                .last_mut()
                .filter(|s| s.bump + need <= s.size)
                .map(|s| (s.base + s.bump as u64, s.size));
            let (ptr, fresh_slab) = match bump_from {
                Some((ptr, _size)) => (ptr, None),
                None => {
                    let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                    let mut p: *mut c_void = std::ptr::null_mut();
                    let res = check_hip("hipMalloc(slab)", unsafe {
                        hipMalloc(&mut p, Self::SLAB_SIZE)
                    });
                    if res.is_err() {
                        drop(state);
                        self.empty_cache();
                        let mut state = self.lock_state();
                        let retry = check_hip("hipMalloc(slab)", unsafe {
                            hipMalloc(&mut p, Self::SLAB_SIZE)
                        });
                        if retry.is_ok() {
                            self.malloc_count.fetch_add(1, Ordering::Relaxed);
                            let base = p as u64;
                            state.slabs.push(Slab {
                                base,
                                size: Self::SLAB_SIZE,
                                bump: need,
                            });
                            state.audit_trace(self.id, "SALLOC", base, slot_cls);
                            state.audit_insert(self.id, base, slot_cls);
                            return Ok(p);
                        }
                        // Fall through to exact-size hipMalloc below.
                        let mut exact_p: *mut c_void = std::ptr::null_mut();
                        check_hip("hipMalloc(slab-fallback)", unsafe {
                            hipMalloc(&mut exact_p, slot_cls)
                        })?;
                        self.malloc_count.fetch_add(1, Ordering::Relaxed);
                        state.audit_trace(self.id, "MALLOC", exact_p as u64, slot_cls);
                        state.audit_insert(self.id, exact_p as u64, slot_cls);
                        return Ok(exact_p);
                    }
                    drop(_guard);
                    self.malloc_count.fetch_add(1, Ordering::Relaxed);
                    (p as u64, Some(Self::SLAB_SIZE))
                }
            };
            if let Some(size) = fresh_slab {
                state.slabs.push(Slab {
                    base: ptr,
                    size,
                    bump: 0,
                });
            }
            if let Some(s) = state.slabs.last_mut() {
                s.bump += need;
            }
            state.audit_trace(self.id, "SALLOC", ptr, slot_cls);
            state.audit_insert(self.id, ptr, slot_cls);
            return Ok(ptr as *mut c_void);
        }
        let reused = {
            let mut state = self.lock_state();
            state.take_reuse(self.id, cls)
        };
        if let Some(entry) = reused {
            // Order the new owner's writes after EVERY in-flight consumer of
            // this block. The recorded event only fences the stream that was
            // current at `free()` time; the cross-stream rationale (and why
            // the device sync stays until a per-stream design is stress-tested)
            // is on `fence_reused_block`.
            fence_reused_block(&REAL_HIP, &entry);
            if let Some(byte) = poison_alloc_byte() {
                REAL_HIP.memset(
                    self.ordinal as i32,
                    entry.ptr as *mut c_void,
                    byte as i32,
                    cls,
                );
            }
            return Ok(entry.ptr as *mut c_void);
        }

        // WI-M1: `hipMalloc` allocates in the calling thread's current device context.
        // Pin this allocator's ordinal - a pool miss from a drifted thread must not materialise.
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut dev_ptr_void: *mut c_void = std::ptr::null_mut();
        crate::device::util::report_rocm_progress("hipMalloc:in-flight");
        let res = check_hip("hipMalloc", unsafe { hipMalloc(&mut dev_ptr_void, cls) });
        crate::device::util::report_rocm_progress("hipMalloc:done");
        if res.is_err() {
            if crate::device::util::alloc_trace_enabled() {
                eprintln!(
                    "[alloc] hipMalloc({cls}) FAILED — empty_cache + one retry (managed fallback next if this fails)"
                );
            }
            self.empty_cache();
            let retried = check_hip("hipMalloc", unsafe { hipMalloc(&mut dev_ptr_void, cls) });
            if retried.is_err() && cls <= Self::SLAB_SIZE {
                // FRAGMENTATION fallback: free VRAM exists but no contiguous
                // cls-sized region (the 27B at decode: 0.45 GiB free, live
                // 128 MiB slabs everywhere, hipMalloc(16 MiB) failing). A
                // fresh slab CAN fit — hipMalloc(128 MiB) — and the bump
                // allocator serves the request from it. The slab system is
                // active whenever the first small alloc ran; if it never
                // did, this path just falls through to the error and the
                // managed fallback as before.
                let mut state = self.lock_state();
                let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                let mut p: *mut c_void = std::ptr::null_mut();
                if check_hip("hipMalloc(fragmentation slab)", unsafe {
                    hipMalloc(&mut p, Self::SLAB_SIZE)
                })
                .is_ok()
                {
                    self.malloc_count.fetch_add(1, Ordering::Relaxed);
                    let base = p as u64;
                    let slot = cls.div_ceil(Self::SLOT_GRAN) * Self::SLOT_GRAN;
                    state.slabs.push(Slab {
                        base,
                        size: Self::SLAB_SIZE,
                        bump: slot,
                    });
                    state.audit_trace(self.id, "FSLAB", base, slot);
                    state.audit_insert(self.id, base, slot);
                    return Ok(p);
                }
            }
            retried?;
        }
        drop(_guard);
        self.malloc_count.fetch_add(1, Ordering::Relaxed);
        {
            let mut state = self.lock_state();
            state.audit_trace(self.id, "MALLOC", dev_ptr_void as u64, cls);
            state.audit_insert(self.id, dev_ptr_void as u64, cls);
        }
        Ok(dev_ptr_void)
    }

    /// Return a buffer to the pool (or actually free it if over cap).
    ///
    /// DEFAULT IS NO POOL. The size-classed free list has a broken ownership
    /// invariant: a block can be pooled while a duplicate owner still holds
    /// it, and the driver can then hand the same address to a fresh
    /// `hipMalloc` — two live owners, deterministic memory corruption. This
    /// was the Qwen3.5-9B d2d decode gibberish (arbitration: pool on ->
    /// h_normed[1024..4096) garbage and step-1 logprobs "&lt" -1.93; pool
    /// off -> byte-equal to the host reference). GRIM_ALLOC_AUDIT=1 traces
    /// the violations ([alloc-audit]/[alloc-trace]); GRIM_ALLOC_POOL=1 opts
    /// back into reuse for perf work once the duplicate-owner site is fixed.
    pub fn free(&self, ptr: *mut c_void, bytes: usize) {
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let pooling = Self::pooling_enabled();
        let mut state = self.lock_state();
        // Audit BEFORE any branch: the no-pool path returns below and the
        // live-set must still see the release, or every later handout of a
        // legitimately recycled driver address prints as phantom
        // double-booking.
        // Slot class must match what alloc() recorded for slab-served small
        // blocks (4 KiB granularity), or the audit prints phantom CLASS
        // MISMATCH on every small free.
        let cls = if !pooling
            && bytes <= Self::SMALL_MAX
            && !ptr.is_null()
            && state.slab_contains(ptr as u64, Self::slab_slot_class(bytes) as u64)
        {
            Self::slab_slot_class(bytes)
        } else {
            Self::size_class(bytes)
        };
        state.audit_trace(self.id, "FREE ", ptr as u64, cls);
        state.audit_remove(self.id, ptr as u64, cls);
        if !pooling {
            // Small slab slot: recycle in place (no driver work).
            if bytes <= Self::SMALL_MAX {
                let slot_cls = Self::slab_slot_class(bytes);
                if state.slab_contains(ptr as u64, slot_cls as u64) {
                    state
                        .slab_free
                        .entry(slot_cls)
                        .or_default()
                        .push(ptr as u64);
                    return;
                }
            }
            // Correct-by-default path: device-wide synchronize (any stream's
            // in-flight consumer is done) then a real driver release.
            // The native AQL queue is NOT a HIP stream, so the device-wide
            // synchronize below cannot see its in-flight packets: drain them
            // first or `hipFree` unmaps a buffer an AQL kernel still reads.
            crate::device::aql::bridge::flush_pending_blocking();
            // WI-M1: pin the owning ordinal for the real release.
            let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            REAL_HIP.device_synchronize();
            unsafe {
                let _ = hipFree(ptr);
            }
            self.free_count.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let over_cap = state.cached_bytes + cls > self.cap_bytes;
        if over_cap || ptr.is_null() {
            // P0-1 (PLAN-improve-grim-perf): a real release must be ordered
            // after EVERY in-flight consumer, not just null-stream work. The
            // previous `hipFreeAsync(ptr, null stream)` could unmap a page
            // while a compute-stream kernel still read it — the "Page not
            // present" UAF (fused Q8_0 QKV fault, GPU 1 speed test). Eviction
            // is rare (only over cap), so a device-wide synchronize before
            // the free costs nothing measurable and is correct for any stream.
            // The AQL queue is outside every HIP stream: drain it first.
            crate::device::aql::bridge::flush_pending_blocking();
            let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
            REAL_HIP.device_synchronize();
            unsafe {
                let _ = hipFree(ptr);
            }
            self.free_count.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // P0-1: fence the block against in-flight consumers. Record an event
        // on the stream that was current at free() time. NOTE: this event
        // covers only that stream; reuse still device-synchronizes (see
        // `fence_reused_block`), so the event is a diagnostic breadcrumb, not
        // the safety mechanism.
        let fence = crate::device::roc_device::RocmDevice::shared(self.ordinal).active_stream();
        let event = record_free_event(&REAL_HIP, fence);
        state.pool.entry(cls).or_default().push(PoolEntry {
            ptr: ptr as u64,
            event,
        });
        state.cached_bytes += cls;
    }

    /// Release every pooled buffer back to the driver. Mirrors `torch.cuda.empty_cache()`.
    pub fn empty_cache(&self) {
        // Pin the device (P1-7 discipline): hipDeviceSynchronize targets the calling thread's current device, which may
        // differ from `self.ordinal` on a multi-GPU host where another device's teardown ran on this thread.
        // Native AQL packets are not on any HIP stream; drain before any
        // release below can unmap their buffers.
        crate::device::aql::bridge::flush_pending_blocking();
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        REAL_HIP.device_synchronize();
        // One snapshot decides every release: the live set, the slabs and the
        // pool are read under the same lock, so a slab cannot be judged free
        // and then unmapped under a block that went live in between (see
        // `PoolState::plan_empty_cache`).
        let plan = {
            let mut state = self.lock_state();
            state.plan_empty_cache()
        };
        for slab in plan.freed_slabs {
            unsafe {
                let _ = hipFree(slab.base as *mut c_void);
            }
            // A slab release IS a real driver free: the counter's contract is
            // "real driver calls since start", and
            // `empty_cache_releases_pooled_buffers` asserts on it. Without
            // this the count only moved for pool-class buffers, so a device
            // whose small allocations all went to slabs reported "released
            // nothing" while hipFreeing.
            self.free_count.fetch_add(1, Ordering::Relaxed);
        }
        for entry in plan.freed_pool {
            unsafe {
                let _ = hipFree(entry.ptr as *mut c_void);
            }
            if !entry.event.is_null() {
                REAL_HIP.event_destroy(entry.event);
            }
            self.free_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// `(malloc_count, free_count)` — real driver allocation calls since start.
    pub fn stats(&self) -> (usize, usize) {
        (
            self.malloc_count.load(Ordering::Relaxed),
            self.free_count.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod slab_class_tests {
    use super::*;

    #[test]
    fn slab_slot_class_is_4kib_aligned_without_power_of_two_inflation() {
        // 270,336 B (IQ2_XXS expert) must NOT round up to 524,288 B (+94% waste).
        let iq2 = 270_336usize;
        let cls = RocmCachingAllocator::slab_slot_class(iq2);
        assert_eq!(cls, 270_336);
        assert_eq!(cls % RocmCachingAllocator::SLOT_GRAN, 0);

        let iq3 = 401_408usize;
        assert_eq!(RocmCachingAllocator::slab_slot_class(iq3), 401_408);
        assert_eq!(RocmCachingAllocator::slab_slot_class(1), 4096);
    }

    /// T1.9/T1.10: reusing a pooled block updates the free-list, the cached
    /// total and the live set under ONE lock acquisition. Split the state
    /// again and this fails.
    #[test]
    fn pooled_reuse_updates_pool_cached_and_live_under_one_lock() {
        let alloc = RocmCachingAllocator::new(0, 1 << 30);
        {
            let mut st = alloc.lock_state();
            st.pool.entry(256).or_default().push(PoolEntry {
                ptr: 0xabc000,
                event: std::ptr::null_mut(),
            });
            st.cached_bytes = 256;
        }
        let before = STATE_LOCK_ACQUISITIONS.load(Ordering::Relaxed);
        let entry = {
            let mut st = alloc.lock_state();
            st.take_reuse(alloc.id, 256).expect("pooled block")
        };
        assert_eq!(
            STATE_LOCK_ACQUISITIONS.load(Ordering::Relaxed) - before,
            1,
            "one allocation takes one lock"
        );
        assert_eq!(entry.ptr, 0xabc000);
        let st = alloc.lock_state();
        assert_eq!(st.cached_bytes, 0, "cached accounting moved with the pop");
        assert_eq!(
            st.live.get(&0xabc000),
            Some(&256),
            "live set moved with the pop"
        );
        assert!(st.pool.get(&256).is_none_or(|v| v.is_empty()));
    }

    /// T1.9: `empty_cache` still refuses to unmap a live span, and does unmap
    /// everything else from the same snapshot.
    #[test]
    fn empty_cache_refuses_to_unmap_a_live_span() {
        let mut st = PoolState {
            next_live_report: 1 << 30,
            ..PoolState::default()
        };
        st.slabs.push(Slab {
            base: 0x1000,
            size: 0x4000,
            bump: 0x4000,
        });
        st.slabs.push(Slab {
            base: 0x9000,
            size: 0x4000,
            bump: 0x4000,
        });
        st.live.insert(0x1800, 16); // interior pointer into the first slab
        st.pool.entry(64).or_default().push(PoolEntry {
            ptr: 0x4000,
            event: std::ptr::null_mut(),
        });
        st.pool.entry(64).or_default().push(PoolEntry {
            ptr: 0x1800,
            event: std::ptr::null_mut(),
        });
        let plan = st.plan_empty_cache();
        assert_eq!(
            plan.freed_slabs.len(),
            1,
            "only the unreferenced slab is unmapped"
        );
        assert_eq!(plan.freed_slabs[0].base, 0x9000);
        assert_eq!(st.slabs.len(), 1, "the live slab stays mapped");
        assert_eq!(st.slabs[0].base, 0x1000);
        assert_eq!(
            plan.freed_pool.len(),
            1,
            "only the unreferenced pooled block is unmapped"
        );
        assert_eq!(plan.freed_pool[0].ptr, 0x4000);
        assert!(
            st.pool.is_empty(),
            "a live pooled entry is discarded, never re-handed out"
        );
    }

    /// T1.7 RED: the documented hazard, reproduced. A single free-time event
    /// fences only the stream that was current at `free()`; a consumer on
    /// another stream is not ordered before reuse.
    #[test]
    fn free_time_event_does_not_fence_another_stream() {
        let hip = MockHipCalls::default();
        let consumer = hip.submit_work(2);
        // Block dropped while stream 0 is current: one event on stream 0.
        let ev = record_free_event(&hip, hip.stream(0));
        assert!(!ev.is_null());
        // Reuse waits on that event from stream 1 (the old stream-ordered design).
        hip.stream_wait_event(hip.stream(1), ev);
        assert!(
            !hip.happens_before(consumer, 1),
            "a single free-time event cannot fence the consumer on stream 2"
        );
    }

    /// T1.8 GREEN: choosing to keep the device sync, the reuse IS fenced for
    /// the cross-stream consumer.
    #[test]
    fn device_sync_fences_every_stream_before_reuse() {
        let hip = MockHipCalls::default();
        let consumer = hip.submit_work(2);
        let entry = PoolEntry {
            ptr: 0x1000,
            event: record_free_event(&hip, hip.stream(0)),
        };
        fence_reused_block(&hip, &entry);
        assert!(
            hip.happens_before(consumer, 1),
            "the device synchronize drains the consumer on stream 2"
        );
        assert!(hip.destroyed_events().contains(&(entry.event as usize)));
    }

    #[test]
    fn poison_alloc_parses_documented_values() {
        assert_eq!(parse_poison_byte(None), None);
        assert_eq!(parse_poison_byte(Some("nan")), Some(0xff));
        assert_eq!(parse_poison_byte(Some("0xff")), Some(0xff));
        assert_eq!(parse_poison_byte(Some("255")), Some(0xff));
        assert_eq!(parse_poison_byte(Some("7")), Some(7));
        assert_eq!(parse_poison_byte(Some("bogus")), Some(0));
    }

    #[test]
    fn alloc_audit_latch_reads_only_exact_one() {
        let one = EnvKnob::new("GRIM_TEST_ALLOC_AUDIT_ONE");
        temp_env::with_var("GRIM_TEST_ALLOC_AUDIT_ONE", Some("1"), || {
            assert!(alloc_audit_enabled_for(&one))
        });
        let truthy = EnvKnob::new("GRIM_TEST_ALLOC_AUDIT_TRUTHY");
        temp_env::with_var("GRIM_TEST_ALLOC_AUDIT_TRUTHY", Some("true"), || {
            assert!(
                !alloc_audit_enabled_for(&truthy),
                "the historical contract is exactly \"1\""
            )
        });
    }

    // ── HipCalls test double ────────────────────────────────────────────────

    /// Models streams as ordered work queues so `happens_before` answers the
    /// question the fence exists for: does work queued later on stream B
    /// observe work queued earlier on stream C?
    #[derive(Default)]
    struct MockHipCalls {
        inner: Mutex<MockHipState>,
    }

    #[derive(Default)]
    struct MockHipState {
        /// Monotonic work sequence.
        seq: u64,
        /// Per-stream frontier: the highest work sequence that stream has
        /// synchronized with (its own work plus everything it waited on).
        frontier: HashMap<i32, u64>,
        /// event id -> frontier captured at record time.
        events: HashMap<usize, u64>,
        next_event: usize,
        /// Work already completed by a device synchronize.
        completed_through: u64,
        syncs: usize,
        destroyed: Vec<usize>,
    }

    impl MockHipCalls {
        /// Fake stream handle: a small non-null integer.
        fn stream(&self, id: i32) -> *mut c_void {
            (id as usize + 1) as *mut c_void
        }

        fn stream_id(stream: *mut c_void) -> i32 {
            stream as usize as i32 - 1
        }

        /// Queue one unit of work on `stream`; returns its sequence number.
        fn submit_work(&self, stream: i32) -> u64 {
            let mut s = self.inner.lock().unwrap();
            s.seq += 1;
            let seq = s.seq;
            let f = s.frontier.entry(stream).or_default();
            *f = (*f).max(seq);
            seq
        }

        /// Does work queued later on `later_stream` observe `earlier_work`
        /// (a sequence submitted on some stream)?
        fn happens_before(&self, earlier_work: u64, later_stream: i32) -> bool {
            let s = self.inner.lock().unwrap();
            earlier_work <= s.completed_through
                || earlier_work <= s.frontier.get(&later_stream).copied().unwrap_or(0)
        }

        fn destroyed_events(&self) -> Vec<usize> {
            self.inner.lock().unwrap().destroyed.clone()
        }

        /// Reuse-side stream wait (the old stream-ordered design the hazard
        /// test reproduces; production keeps the device sync instead).
        fn stream_wait_event(&self, stream: *mut c_void, event: *mut c_void) {
            let mut s = self.inner.lock().unwrap();
            let observed = s.events.get(&(event as usize)).copied().unwrap_or(0);
            let f = s.frontier.entry(Self::stream_id(stream)).or_default();
            *f = (*f).max(observed);
        }
    }

    impl HipCalls for MockHipCalls {
        fn event_create(&self) -> Option<*mut c_void> {
            let mut s = self.inner.lock().unwrap();
            s.next_event += 1;
            Some(s.next_event as *mut c_void)
        }

        fn event_record(&self, event: *mut c_void, stream: *mut c_void) {
            let mut s = self.inner.lock().unwrap();
            let frontier = s
                .frontier
                .get(&Self::stream_id(stream))
                .copied()
                .unwrap_or(0);
            s.events.insert(event as usize, frontier);
        }

        fn event_destroy(&self, event: *mut c_void) {
            self.inner.lock().unwrap().destroyed.push(event as usize);
        }

        fn device_synchronize(&self) {
            let mut s = self.inner.lock().unwrap();
            s.syncs += 1;
            let seq = s.seq;
            s.completed_through = seq;
            for f in s.frontier.values_mut() {
                *f = seq;
            }
        }

        fn memset(&self, _ordinal: i32, _ptr: *mut c_void, _byte: i32, _len: usize) {}
    }
}

#[cfg(test)]
mod allocator_gpu_tests {
    use crate::*;

    /// [GPU-deferred] Pool reuse is bitwise transparent: a block handed out
    /// again after `free()` carries no stale bytes from its previous owner
    /// once the new owner has fully written it, and the reuse fence does not
    /// change the result.
    ///
    /// Phase-4 commands:
    /// `GRIM_ALLOC_TRACE=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --lib allocator_reuse`
    /// plus `grim-cli bench --mode decode` (5 repeats) for the step p50 A/B and
    /// the allocator sync count before/after from the `GRIM_ALLOC_TRACE` log.
    #[test]
    #[ignore = "GPU-deferred: needs a ROCm device; observed in Phase 4"]
    fn allocator_reuse_is_bitwise() {
        if !crate::device::util::gpu_test_enabled() {
            eprintln!("[skipped: GRIM_GPU_TEST not set]");
            return;
        }
        let _lock = crate::device::util::take_gpu_test_lock_logged();
        let dev = crate::RocmDevice::new(0);
        let shape = crate::Shape::new(vec![1024]);
        let data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
        let a = dev
            .from_cpu(&data, &shape, crate::DType::F32)
            .expect("upload");
        let want = a.to_cpu_vec_f32().expect("readback");
        assert_eq!(want, data);
        drop(a); // returns the block to the allocator
        let b = dev
            .from_cpu(&data, &shape, crate::DType::F32)
            .expect("re-upload");
        let got = b.to_cpu_vec_f32().expect("re-readback");
        assert_eq!(got, want, "pooled reuse must be bitwise transparent");
    }
}
