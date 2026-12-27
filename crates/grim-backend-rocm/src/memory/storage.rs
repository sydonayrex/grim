//! `RocmStorage`: ROCm-side device buffer + metadata, plus its [see: `BackendStorage`, `alloc_gpu`]

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use grim_tensor::backend::BackendStorage;
use grim_tensor::dtype::KQuantScheme;
use grim_tensor::error::{Error, Result};

// Re-exports used by the type's field types. The actual type declarations
use crate::{
    DType, DTypeStorage, HipMemcpyKind, QuantProvenance, RocmCachingAllocator, RocmDevice, Shape,
    check_hip, hipMallocManaged, hipMemPrefetchAsync, hipMemcpy, hipSuccess,
};

// ── Copy ledger (D2) ────────────────────────────────────────────────────────

/// Host copies per step, by kind: H2D, D2H, and blocking D2H.
///
/// A blocking D2H is a HOST ROUND-TRIP: it cannot complete until the device
/// has finished everything queued before it, so every one of these drains the
/// pipeline. That is the metric the res7 corpus's §9c finding is about ("any
/// device-side chaining scheme that waits on completion at fine granularity
/// serialises, and the drains multiply with the number of transfers per
/// step"), and the metric the M7.0 A/B needs to name a speed difference's
/// MECHANISM rather than infer it.
///
/// It is process-global for the same reason the wave-launch counter is: the
/// copies happen on whichever storage the caller holds, and the question the
/// A/B asks is "how many host round-trips did this step cost", which is a
/// property of the step and not of one device.
///
/// Every add sits behind [`copy_ledger_enabled`] (latched), so turning the
/// diagnostic off leaves one relaxed branch per copy.
#[derive(Debug)]
pub struct CopyLedger {
    h2d: AtomicU64,
    d2h: AtomicU64,
    blocking: AtomicU64,
}

static COPY_LEDGER: CopyLedger = CopyLedger::new();

impl CopyLedger {
    const fn new() -> Self {
        Self {
            h2d: AtomicU64::new(0),
            d2h: AtomicU64::new(0),
            blocking: AtomicU64::new(0),
        }
    }

    fn note_h2d(&self, enabled: bool) {
        if enabled {
            self.h2d.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn note_d2h(&self, enabled: bool) {
        if enabled {
            self.d2h.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn note_blocking(&self, enabled: bool) {
        if enabled {
            self.blocking.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// `(h2d, d2h, blocking)` copies since the last reset.
    pub fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.h2d.load(Ordering::Relaxed),
            self.d2h.load(Ordering::Relaxed),
            self.blocking.load(Ordering::Relaxed),
        )
    }

    fn reset(&self) {
        self.h2d.store(0, Ordering::Relaxed);
        self.d2h.store(0, Ordering::Relaxed);
        self.blocking.store(0, Ordering::Relaxed);
    }
}

/// The copy-ledger policy: on unless explicitly `0`/`false`/`off`.
///
/// Default-on keeps the pre-existing blocking-D2H counter (consumed by the
/// Inkling2 and Qwen4 decode diagnostics) exact; the latch makes the whole
/// ledger turn-off-able at one relaxed branch.
fn copy_ledger_enabled_for(raw: Option<&str>) -> bool {
    !matches!(raw, Some("0" | "false" | "off"))
}

/// Process-latched copy-ledger switch.
fn copy_ledger_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| copy_ledger_enabled_for(std::env::var("GRIM_COPY_LEDGER").ok().as_deref()))
}

/// Count one host-to-device copy.
pub fn count_h2d() {
    COPY_LEDGER.note_h2d(copy_ledger_enabled());
}

/// Count one device-to-host copy.
pub fn count_d2h() {
    COPY_LEDGER.note_d2h(copy_ledger_enabled());
}

/// Count one blocking device-to-host copy.
///
/// Called from every `hipMemcpy` with `DeviceToHost` on this backend, and
/// from every `hipMemcpyAsync` with `DeviceToHost` that is immediately
/// followed by a `hipStreamSynchronize` (an async copy the host then waits
/// on is the same host round-trip as a blocking one). The count is what
/// makes the drain visible; the copies themselves are unchanged.
pub fn count_blocking_d2h() {
    COPY_LEDGER.note_blocking(copy_ledger_enabled());
}

/// Copy-ledger snapshot `(h2d, d2h, blocking)`.
pub fn copy_ledger_snapshot() -> (u64, u64, u64) {
    COPY_LEDGER.snapshot()
}

/// Reset every copy-ledger counter.
pub fn reset_copy_ledger() {
    COPY_LEDGER.reset();
}

/// Blocking device-to-host copies since the last [`reset_blocking_d2h_count`].
pub fn blocking_d2h_count() -> u64 {
    COPY_LEDGER.blocking.load(Ordering::Relaxed)
}

/// Reset the blocking-D2H counter to zero.
pub fn reset_blocking_d2h_count() {
    COPY_LEDGER.blocking.store(0, Ordering::Relaxed);
}

// ── Pinned host staging for storage copies ──────────────────────────────────
//
// The copy engine must never touch pageable host memory: a D2H into a
// caller's `Vec` (or an H2D from one) is the SDMA-on-host-VA fault class the
// KMD reports as `Faulty UTCL2 client ID: SDMA0` on an unmapped HOST VA.
// Every storage copy stages through pinned memory instead and moves the bytes
// across on the CPU; the public APIs keep their blocking contract.

thread_local! {
    /// Reusable pinned readback stage, tagged with the device ordinal it was
    /// registered against (pinned memory is context-bound).
    static D2H_STAGE: std::cell::RefCell<Option<(usize, crate::memory::pinned::RocmPinnedBuffer<u8>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Largest pinned stage for one D2H chunk. Readbacks above this copy in
/// chunks: big readbacks are cold, and one huge pinned allocation can exceed
/// the process locked-memory limit.
const D2H_STAGE_MAX_CHUNK: usize = 8 << 20;

/// Mirrors the pinned H2D ring's per-call maximum (`STAGE_RING_MAX_BYTES` in
/// `memory::pinned`), so every H2D chunk is served from that ring.
const H2D_STAGE_CHUNK: usize = 64 << 10;

/// Stream for storage host copies: the legacy default stream.
///
/// The synchronous `hipMemcpy` these paths replace ran on the legacy default
/// stream, and the device's own streams are created non-blocking, so staying
/// on the default stream preserves the original ordering exactly. The staged
/// copy is drained before it returns either way.
fn host_copy_stream() -> *mut c_void {
    std::ptr::null_mut()
}

/// Whether the cached stage can serve `bytes` on `ordinal` without a new pin.
fn stage_is_reusable(cached: Option<(usize, usize)>, ordinal: usize, bytes: usize) -> bool {
    matches!(cached, Some((o, cap)) if o == ordinal && cap >= bytes)
}

/// Order one staged D2H: copy into the pinned stage, drain the stream, and
/// only then publish to the caller's buffer.
///
/// Split from the HIP calls so a test can pin the order (copy -> sync ->
/// publish) and the failure behaviour (a failed copy or drain publishes
/// nothing) with doubles.
fn staged_d2h_publish(
    dst: &mut [u8],
    stage: &mut [u8],
    copy: impl FnOnce(*mut u8) -> Result<()>,
    sync: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let stage_len = stage.len();
    let stage = stage.get_mut(..dst.len()).ok_or_else(|| {
        Error::Backend(format!(
            "D2H staging too short: {stage_len} B < {} B",
            dst.len()
        ))
    })?;
    copy(stage.as_mut_ptr())?;
    sync()?;
    // The stream is drained and the copy wrote the pinned stage, so the bytes
    // are stable: publish them to the caller.
    dst.copy_from_slice(stage);
    Ok(())
}

/// Device-to-host copy through pinned staging, ordered on `stream` and
/// complete on return (the caller's `dst` is only written after the drain).
fn staged_copy_d2h(
    ordinal: usize,
    stream: *mut c_void,
    dst: &mut [u8],
    src_dev: u64,
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let _guard = crate::device::util::DeviceGuard::set(ordinal as i32);
    let stage_bytes = dst.len().min(D2H_STAGE_MAX_CHUNK);
    D2H_STAGE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let cached = slot.as_ref().map(|(o, b)| (*o, b.len()));
        if !stage_is_reusable(cached, ordinal, stage_bytes) {
            let buf = crate::memory::pinned::RocmPinnedBuffer::<u8>::alloc_on(ordinal, stage_bytes)
                .map_err(|e| {
                    Error::Backend(format!(
                        "D2H staging unavailable for {stage_bytes} B on rocm:{ordinal}: {e}"
                    ))
                })?;
            *slot = Some((ordinal, buf));
        }
        let (_, buf) = slot
            .as_mut()
            .ok_or_else(|| Error::Backend("D2H staging lost after allocation".to_string()))?;
        let stage = &mut buf.as_mut_slice()[..stage_bytes];
        let mut off = 0;
        while off < dst.len() {
            let chunk = (dst.len() - off).min(stage.len());
            let src = src_dev + off as u64;
            staged_d2h_publish(
                &mut dst[off..off + chunk],
                &mut stage[..chunk],
                |p| {
                    count_d2h();
                    check_hip("staged D2H hipMemcpyAsync", unsafe {
                        crate::hipMemcpyAsync(
                            p as *mut c_void,
                            src as *const c_void,
                            chunk,
                            HipMemcpyKind::DeviceToHost,
                            stream,
                        )
                    })
                },
                || {
                    check_hip("staged D2H stream sync", unsafe {
                        crate::hipStreamSynchronize(stream)
                    })
                },
            )?;
            off += chunk;
        }
        Ok(())
    })
}

/// Order one staged H2D: stage the bytes into pinned memory, then copy from
/// there to the device.
///
/// A missing stage is an explicit error - never a pageable fallback.
fn staged_h2d_from_ring(
    src: &[u8],
    stage: impl FnOnce(&[u8]) -> (*const u8, bool),
    copy: impl FnOnce(*const u8, usize) -> Result<()>,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let (ptr, pinned) = stage(src);
    if !pinned {
        return Err(Error::Backend(format!(
            "H2D staging unavailable for {} B: refusing a pageable copy",
            src.len()
        )));
    }
    copy(ptr, src.len())
}

/// Host-to-device copy through the pinned H2D ring (chunked at the ring's
/// per-call maximum), keeping the blocking contract of the `hipMemcpy` it
/// replaces.
fn staged_copy_h2d(ordinal: usize, dst_dev: u64, src: &[u8]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let _guard = crate::device::util::DeviceGuard::set(ordinal as i32);
    for chunk in src.chunks(H2D_STAGE_CHUNK) {
        let offset = (chunk.as_ptr() as usize - src.as_ptr() as usize) as u64;
        staged_h2d_from_ring(
            chunk,
            |c| crate::memory::pinned::stage_h2d_pinned(ordinal, c),
            |ptr, len| {
                count_h2d();
                check_hip("staged H2D hipMemcpy", unsafe {
                    hipMemcpy(
                        (dst_dev + offset) as *mut c_void,
                        ptr as *const c_void,
                        len,
                        HipMemcpyKind::HostToDevice,
                    )
                })
            },
        )?;
    }
    Ok(())
}

static NEXT_STORAGE_UID: AtomicU64 = AtomicU64::new(1);

fn next_storage_uid() -> u64 {
    NEXT_STORAGE_UID.fetch_add(1, Ordering::Relaxed)
}

/// ROCm-side tensor storage. Holds a hipDeviceptr_t (as u64) plus shape/dtype/provenance metadata.
#[derive(Debug)]
pub struct RocmStorage {
    /// Monotonic unique ID (never recycled even if `device_ptr` is freed/reused).
    pub(crate) uid: u64,
    /// Opaque device pointer, stored as u64
    pub(crate) device_ptr: Option<u64>,
    pub(crate) bytes: usize,
    pub(crate) shape: Shape,
    pub(crate) dtype: DType,
    pub(crate) provenance: QuantProvenance,
    pub(crate) ordinal: usize,
    /// Back-reference to the owning device allocator; used by `Drop` to return the [see: `hipFree`]
    pub(crate) allocator: Arc<RocmCachingAllocator>,
    /// Managed allocations may migrate between VRAM and host RAM under HIP.
    pub(crate) managed: bool,
    /// When true, this storage is a non-owning view of another `RocmStorage`'s
    /// device pointer (e.g. shared per-device decode-graph scratch) and must NOT
    /// free the pointer on `Drop`.
    pub(crate) alias: bool,
    /// When true, the underlying GPU buffer was explicitly released (e.g. after
    /// in-place `u4` lane repack via `GRIM_U4_REPLACE_SOURCE=1`) and must NOT
    /// be freed again on `Drop`.
    pub(crate) released: std::sync::atomic::AtomicBool,
}

/// Human-readable label for a ledger entry. Deliberately cheap: it is built
/// once per allocation, and the pointer range is what actually identifies the
/// allocation, not this string.
fn alloc_label(dtype: &DType, shape: &Shape) -> String {
    format!("{:?} {:?}B", dtype, shape)
}

impl RocmStorage {
    pub fn shape_metadata(&self) -> &Shape {
        &self.shape
    }

    pub fn device_ordinal(&self) -> usize {
        self.ordinal
    }

    /// Create a non-owning alias pointing to the same device memory.
    /// Caller must ensure the owning `RocmStorage` outlives all aliases.
    pub(crate) fn non_owning_alias(&self) -> Self {
        Self {
            uid: self.uid,
            device_ptr: self.device_ptr,
            bytes: self.bytes,
            shape: self.shape.clone(),
            dtype: self.dtype.clone(),
            provenance: self.provenance.clone(),
            ordinal: self.ordinal,
            allocator: Arc::clone(&self.allocator),
            managed: self.managed,
            alias: true,
            released: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Non-owning view over `ptr` (device pointer to GPU VRAM or mapped pinned
    /// host memory). `Drop` never frees `ptr`; the owner must outlive the view.
    pub fn device_view(
        ptr: u64,
        bytes: usize,
        shape: Shape,
        dtype: DType,
        provenance: QuantProvenance,
        ordinal: usize,
        allocator: Arc<RocmCachingAllocator>,
    ) -> Self {
        Self {
            uid: next_storage_uid(),
            device_ptr: Some(ptr),
            bytes,
            shape,
            dtype,
            provenance,
            ordinal,
            allocator,
            managed: false,
            alias: true,
            released: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub(crate) fn is_released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }

    /// Release the underlying GPU buffer immediately (e.g. after in-place `u4`
    /// lane repack) while keeping `uid` intact for cache lookup. Safe to call
    /// multiple times; `Drop` becomes a no-op once released.
    pub(crate) fn release_source_vram(&self) {
        if self.alias || self.released.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(ptr_val) = self.device_ptr {
            if self.managed {
                let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                unsafe {
                    let _ = crate::hipFree(ptr_val as *mut c_void);
                }
            } else {
                self.allocator.free(ptr_val as *mut c_void, self.bytes);
                let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                self.allocator.empty_cache();
            }
        }
    }

    pub fn device_ptr_is_valid(&self) -> bool {
        self.device_ptr.is_some()
    }

    /// Raw HIP device pointer for integrations that invoke an external collective (for example RCCL) directly on this allocation.
    /// Callers must keep this storage alive and use the owning device ordinal.
    pub fn device_ptr_u64(&self) -> Option<u64> {
        self.device_ptr
    }

    /// Device pointer as a structured [`Result`], for the decode/prefill hot path - an un-uploaded (CPU-resident,
    /// `device_ptr == None`) tensor reaching a device op surfaces an error instead of panicking on `.device_ptr.unwrap()`.
    pub fn device_ptr_checked(&self) -> Result<u64> {
        self.device_ptr.ok_or_else(|| {
            Error::Backend(
                "expected device-resident ROCm storage (device_ptr is None) \
                 — a CPU tensor reached a device op"
                    .to_string(),
            )
        })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Update logical shape metadata without reallocating device memory
    /// (used for zero-copy eager KV -> DecodeGraph arena adoption).
    pub fn set_shape(&mut self, shape: Shape) {
        self.shape = shape;
    }

    /// Whether this storage uses HIP managed memory and may reside in host RAM.
    pub fn is_managed(&self) -> bool {
        self.managed
    }

    /// Allocates GPU memory via a caching allocator with explicit byte count.
    pub fn alloc_gpu_with_bytes(
        shape: &Shape,
        dtype: DType,
        bytes: usize,
        allocator: &Arc<RocmCachingAllocator>,
        ordinal: usize,
    ) -> Result<Self> {
        // Decode-graph capture scratch: when armed, carve from the pre-allocated
        // arena instead of the caching allocator. Inside a capture bracket a
        // cache-miss would fire hipMalloc and poison the graph, and post-capture
        // pool reuse could hand a baked kernel pointer to someone else — the
        // carved arena is owned by the graph for its whole lifetime and every
        // carve is `alias: true` so drops never free back into the pool.
        // Strict capture mode: while a scratch arena is armed for this
        // ordinal, every allocation must carve (never hit the caching
        // allocator — an in-bracket hipMalloc poisons the graph).
        let carve_strict = capture_scratch_armed_for(ordinal)
            && std::env::var("GRIM_CAPTURE_SCRATCH_STRICT").as_deref() != Ok("0");
        if carve_strict && capture_scratch_carve_peek(bytes, ordinal).is_none() {
            return Err(Error::Backend(format!(
                "residency: capture scratch carve mismatch: alloc ord {ordinal} has no armed arena room (bytes {bytes})"
            )));
        }
        if let Some(carved) = capture_scratch_carve(bytes, ordinal) {
            return Ok(RocmStorage {
                uid: next_storage_uid(),
                device_ptr: Some(carved),
                bytes,
                shape: shape.clone(),
                dtype,
                provenance: QuantProvenance::GrimNative,
                ordinal,
                allocator: Arc::clone(allocator),
                managed: false,
                alias: true,
                released: std::sync::atomic::AtomicBool::new(false),
            });
        }
        // GRIM_ALLOC_TRACE: name every large allocation so per-token churn is
        // attributable (the 27B 16 MiB-per-decode-step hunt).
        if bytes >= 8 * 1024 * 1024 && crate::device::util::alloc_trace_enabled() {
            eprintln!(
                "[alloc-big] {} bytes={} shape={:?}",
                alloc_label(&dtype, shape),
                bytes,
                shape.dims()
            );
        }
        if crate::memory::budget::use_managed_allocation(ordinal, bytes) {
            crate::memory::budget::note_managed_fallback(ordinal, bytes);
            // WI-M1 context discipline: `hipMallocManaged` binds the new allocation to the CALLING THREAD's current device.
            // Park on the owning ordinal or a drifted thread materialises the buffer on another device.
            let _ctx = crate::device::util::DeviceGuard::set(ordinal as i32);
            let mut ptr = std::ptr::null_mut();
            check_hip("hipMallocManaged", unsafe {
                hipMallocManaged(&mut ptr, bytes, 1)
            })?;
            crate::memory::ledger::register(
                ptr as u64,
                bytes as u64,
                ordinal,
                true,
                &alloc_label(&dtype, shape),
            );
            return Ok(RocmStorage {
                uid: next_storage_uid(),
                device_ptr: Some(ptr as u64),
                bytes,
                shape: shape.clone(),
                dtype,
                provenance: QuantProvenance::GrimNative,
                ordinal,
                allocator: Arc::clone(allocator),
                managed: true,
                alias: false,
                released: std::sync::atomic::AtomicBool::new(false),
            });
        }
        let dev_ptr_void = match allocator.alloc(bytes) {
            Ok(ptr) => ptr,
            Err(vram_error) => {
                let allow_managed = matches!(
                    std::env::var("GRIM_ROCM_MANAGED_FALLBACK").as_deref(),
                    Ok("allow" | "1" | "true" | "on")
                );
                if !allow_managed {
                    return Err(Error::Backend(format!(
                        "GRIM_ROCM_MANAGED_FALLBACK=deny (default): allocation of {bytes} bytes on rocm:{ordinal} denied: {vram_error}"
                    )));
                }
                let _ctx = crate::device::util::DeviceGuard::set(ordinal as i32);
                let mut ptr = std::ptr::null_mut();
                if unsafe { hipMallocManaged(&mut ptr, bytes, 1) } == hipSuccess {
                    crate::memory::budget::note_managed_fallback(ordinal, bytes);
                    crate::memory::ledger::register(
                        ptr as u64,
                        bytes as u64,
                        ordinal,
                        true,
                        &alloc_label(&dtype, shape),
                    );
                    return Ok(RocmStorage {
                        uid: next_storage_uid(),
                        device_ptr: Some(ptr as u64),
                        bytes,
                        shape: shape.clone(),
                        dtype,
                        provenance: QuantProvenance::GrimNative,
                        ordinal,
                        allocator: Arc::clone(allocator),
                        managed: true,
                        alias: false,
                        released: std::sync::atomic::AtomicBool::new(false),
                    });
                }
                return Err(vram_error);
            }
        };
        crate::memory::ledger::register(
            dev_ptr_void as u64,
            bytes as u64,
            ordinal,
            false,
            &alloc_label(&dtype, shape),
        );
        Ok(RocmStorage {
            uid: next_storage_uid(),
            device_ptr: Some(dev_ptr_void as u64),
            bytes,
            shape: shape.clone(),
            dtype,
            provenance: QuantProvenance::GrimNative,
            ordinal,
            allocator: Arc::clone(allocator),
            managed: false,
            alias: false,
            released: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Allocates GPU memory via a caching allocator. Returns the storage on success. [see: `Arc<RocmCachingAllocator>`, `&RocmDevice`]
    pub fn alloc_gpu(
        shape: &Shape,
        dtype: DType,
        allocator: &Arc<RocmCachingAllocator>,
        ordinal: usize,
    ) -> Result<Self> {
        let bytes = shape.elem_count() * crate::dtype_byte_size(&dtype);
        Self::alloc_gpu_with_bytes(shape, dtype, bytes, allocator, ordinal)
    }

    /// Copies data from host to GPU using the caching allocator + `hipMemcpy`. [see: `alloc_gpu`, `&[f32]`]
    /// SPEED-ROC: overwrite this existing device buffer with host f32 data.
    /// No reallocation — for fixed-shape hot-path reuse (decode loop).
    pub fn write_host_f32(&self, host: &[f32]) -> Result<()> {
        let need = host.len() * 4;
        if self.bytes < need {
            return Err(Error::Backend(format!(
                "write_host_f32: buffer {} bytes < {} needed",
                self.bytes, need
            )));
        }
        let dev_ptr_void = self.device_ptr_checked()?;
        // Stage through pinned memory: the copy engine never reads the
        // caller's pageable slice.
        // SAFETY: reinterpreting `[f32]` as the same number of bytes; the
        // staged copy reads them synchronously.
        let host_bytes = unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, need) };
        staged_copy_h2d(self.ordinal, dev_ptr_void, host_bytes)
    }

    /// Async H2D overwrite, no host sync. Caller must ensure `host` outlives
    /// the enqueue (stack 4B inputs: copy completes before return on most
    /// paths, but ordering vs later launches is via `stream`).
    /// Later work on the same `stream` is ordered after the copy — no fence needed.
    pub fn write_host_f32_async(&self, host: &[f32], stream: *mut c_void) -> Result<()> {
        let need = host.len() * 4;
        if self.bytes < need {
            return Err(Error::Backend(format!(
                "write_host_f32_async: buffer {} bytes < {} needed",
                self.bytes, need
            )));
        }
        if stream.is_null() {
            return self.write_host_f32(host);
        }
        let dev_ptr_void = self.device_ptr_checked()? as *mut c_void;
        let _ctx = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        // Stage through pinned memory: pageable `hipMemcpyAsync` takes the
        // driver's slow staged path (~0.4 ms/call on gfx1201), which dominated
        // per-token decode time. Ring reuse is safe: decode steps end with a
        // blocking D2H (stream drained) and issue few staged copies per step.
        let host_bytes = unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, need) };
        let (src_ptr, pinned) = crate::memory::pinned::stage_h2d_pinned(self.ordinal, host_bytes);
        let _keep = host_bytes; // pageable fallback source (same as host.as_ptr())
        // SAFETY: dst device mem owned by self; src is pinned stage (or the
        // original host slice for oversized/failed-stage fallback), valid for
        // the enqueue per `stage_h2d_pinned`'s safety contract.
        //
        // Ring-slot ordering: the stage ring recycles 16 pinned slots with no
        // internal stream ordering, and the MTP wrapper returns CPU logits so
        // decode steps here no longer end with a blocking D2H that would drain
        // the stream — in-flight staged copies can exceed the slot count and
        // read overwritten slots. This event chain serializes staged H2Ds per
        // ordinal (each waits for the previous one before overwriting a
        // slot). Overhead: one event wait + record per staged copy.
        let _ev = crate::memory::pinned::h2d_stage_order_event(self.ordinal, stream)?;
        if pinned {
            // Pinned stage: SYNC copy from pinned memory is fast (µs for the
            // 4 B-64 KB staged sizes) and completes before this call returns,
            // so the ring slot can never be recycled under an in-flight copy.
            // History: this was hipMemcpyAsync + the event chain above, and
            // it still faulted — the ring filled to capacity and the teardown
            // freed slots under the last in-flight copy (host-VA 'page not
            // present', coredump 707667 + stage traces). Synchronous pinned
            // copies remove the entire in-flight class.
            let res = unsafe {
                count_h2d();
                hipMemcpy(
                    dev_ptr_void,
                    src_ptr as *const c_void,
                    need,
                    HipMemcpyKind::HostToDevice,
                )
            };
            if res != hipSuccess {
                return Err(Error::Backend(format!(
                    "write_host_f32_async: hipMemcpy failed {}",
                    res
                )));
            }
        } else {
            if crate::device::util::alloc_trace_enabled() {
                eprintln!(
                    "[stage-fallback] ordinal {} SYNC copy of {} bytes (oversized for stage ring)",
                    self.ordinal, need
                );
            }
            // OVERSIZED fallback (> STAGE_RING_MAX_BYTES): the source is the
            // caller's raw host slice, frequently a TEMPORARY Vec. A pageable
            // hipMemcpyAsync from a temporary is not safe on this driver
            // (the copy engine can read the pages after the Vec is dropped —
            // 'page not present' faults at heap segment boundaries, caught
            // via coredump 707667). Chunk through the pinned ring instead: the
            // copy engine only ever reads registered memory, and each chunk's
            // synchronous transfer completes before the slot is recycled.
            let bytes = unsafe { std::slice::from_raw_parts(src_ptr, need) };
            staged_copy_h2d(self.ordinal, dev_ptr_void as u64, bytes)?;
        }
        Ok(())
    }

    pub fn copy_from_host(
        host_data: &[f32],
        shape: &Shape,
        dtype: DType,
        allocator: &Arc<RocmCachingAllocator>,
        ordinal: usize,
    ) -> Result<Self> {
        if crate::device::util::alloc_trace_enabled() {
            eprintln!(
                "[alloc-trace] copy_from_host bytes={} shape={:?}",
                host_data.len() * 4,
                shape.dims()
            );
        }
        // FAIL FAST under graph capture: a synchronous hipMemcpy on a stream
        // that is capturing is illegal, and on gfx1201 the driver's own 906
        // detection corrupts its host heap after the refused call (the
        // poison-gate SIGABRT family). Refuse HERE, before the driver sees the
        // call: the capture contract is identical (H2D inside capture is an
        // error) but the process survives to say so.
        if let Some(dev) = crate::RocmDevice::shared_if_alive(ordinal) {
            if dev.is_capturing() {
                return Err(Error::Backend(format!(
                    "copy_from_host: H2D upload refused - a graph-capture session is active on \
                     ordinal {ordinal} (fail-closed before the driver's capture check)"
                )));
            }
        }
        let arith = dtype.arith;
        let mut storage = Self::alloc_gpu(shape, dtype, allocator, ordinal)?;
        let dev_ptr_void = storage.device_ptr_checked()? as *mut c_void;

        // WI-M1 context discipline: a synchronous `hipMemcpy` executes in the calling thread's current device context.
        // Pin the owning ordinal or a drifted thread writes the tensor onto another device's memory.
        let _ctx = crate::device::util::DeviceGuard::set(ordinal as i32);
        // F16/BF16: the host provides f32 values but the device buffer holds
        let upload_result: Result<()> = match arith {
            grim_tensor::ArithType::F16 => {
                let f16_vec: Vec<half::f16> =
                    host_data.iter().map(|&f| half::f16::from_f32(f)).collect();
                let bytes = f16_vec.len() * 2;
                // SAFETY: reinterpreting the f16 vec as bytes for the staged copy.
                let src =
                    unsafe { std::slice::from_raw_parts(f16_vec.as_ptr() as *const u8, bytes) };
                staged_copy_h2d(ordinal, dev_ptr_void as u64, src)
            }
            grim_tensor::ArithType::BF16 => {
                let bf16_vec: Vec<half::bf16> =
                    host_data.iter().map(|&f| half::bf16::from_f32(f)).collect();
                let bytes = bf16_vec.len() * 2;
                // SAFETY: reinterpreting the bf16 vec as bytes for the staged copy.
                let src =
                    unsafe { std::slice::from_raw_parts(bf16_vec.as_ptr() as *const u8, bytes) };
                staged_copy_h2d(ordinal, dev_ptr_void as u64, src)
            }
            // F32 and integer types: direct memcpy (source is already f32 bytes).
            _ => {
                let host_bytes = host_data.len() * std::mem::size_of::<f32>();
                if host_bytes < storage.bytes {
                    storage.allocator.free(dev_ptr_void, storage.bytes);
                    storage.device_ptr = None;
                    return Err(Error::Backend(format!(
                        "copy_from_host: host slice {} bytes < {} required for shape {:?}",
                        host_bytes,
                        storage.bytes,
                        shape.dims()
                    )));
                }
                // SAFETY: the f32 slice is `storage.bytes` long (checked above).
                let src = unsafe {
                    std::slice::from_raw_parts(host_data.as_ptr() as *const u8, storage.bytes)
                };
                staged_copy_h2d(ordinal, dev_ptr_void as u64, src)
            }
        };

        if let Err(upload_error) = upload_result {
            storage.allocator.free(dev_ptr_void, storage.bytes);
            storage.device_ptr = None;
            return Err(Error::Backend(format!(
                "hipMemcpyHostToDevice failed: {upload_error}"
            )));
        }

        Ok(storage)
    }

    /// Allocate HIP managed memory and initialize it from host data.
    /// The returned pointer is valid to ROCm kernels exactly like ordinary device storage; HIP may.
    pub fn copy_from_host_managed(
        host_data: &[f32],
        shape: &Shape,
        dtype: DType,
        allocator: &Arc<RocmCachingAllocator>,
        ordinal: usize,
    ) -> Result<Self> {
        if dtype.arith != grim_tensor::ArithType::F32 {
            return Err(Error::Unimplemented(
                "managed host-backed upload currently supports F32 weights only".into(),
            ));
        }
        let bytes = shape.elem_count() * crate::dtype_byte_size(&dtype);
        // WI-M1 context discipline: managed malloc + H2D fill both bind to the
        // calling thread's current device; pin the owning ordinal.
        let _ctx = crate::device::util::DeviceGuard::set(ordinal as i32);
        let mut ptr = std::ptr::null_mut();
        check_hip("hipMallocManaged", unsafe {
            hipMallocManaged(&mut ptr, bytes, 1)
        })?;
        let storage = Self {
            uid: next_storage_uid(),
            device_ptr: Some(ptr as u64),
            bytes,
            shape: shape.clone(),
            dtype: dtype.clone(),
            provenance: QuantProvenance::GrimNative,
            ordinal,
            allocator: Arc::clone(allocator),
            managed: true,
            alias: false,
            released: std::sync::atomic::AtomicBool::new(false),
        };
        // SAFETY: the f32 slice is `bytes` long (one f32 per element).
        let src = unsafe { std::slice::from_raw_parts(host_data.as_ptr() as *const u8, bytes) };
        let result = staged_copy_h2d(ordinal, ptr as u64, src);
        if let Err(result) = result {
            unsafe {
                let _ = crate::hipFree(ptr);
            }
            return Err(Error::Backend(format!(
                "hipMemcpyHostToDevice for managed storage failed: {result}"
            )));
        }
        Ok(storage)
    }

    /// Copies raw packed bytes (e.g. Q4_K, Q8_0, GPTQ) from host memory to GPU.
    pub fn copy_from_host_raw_bytes(
        host_bytes: &[u8],
        shape: &Shape,
        dtype: DType,
        allocator: &Arc<RocmCachingAllocator>,
        ordinal: usize,
    ) -> Result<Self> {
        // IQ2_XXS zero-padding repack: convert 66B/block (d@0, qs[64]@2) to
        // 80B/block (d@0, pad[14]@2, qs[64]@16) at ROCm upload so every qs load
        // is 16-byte aligned across all ROCm IQ2_XXS kernels.
        let repacked_iq2xxs: Option<Vec<u8>> = if dtype.storage
            == grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ2XXS)
            && shape.elem_count() % 256 == 0
            && host_bytes.len() == (shape.elem_count() / 256) * 66
        {
            let n_blocks = shape.elem_count() / 256;
            let mut dst = vec![0u8; n_blocks * 80];
            for b in 0..n_blocks {
                let s = &host_bytes[b * 66..(b + 1) * 66];
                let d = &mut dst[b * 80..(b + 1) * 80];
                d[0..2].copy_from_slice(&s[0..2]);
                d[16..80].copy_from_slice(&s[2..66]);
            }
            Some(dst)
        } else {
            None
        };
        let host_bytes: &[u8] = repacked_iq2xxs.as_deref().unwrap_or(host_bytes);
        if crate::device::util::alloc_trace_enabled() {
            eprintln!(
                "[alloc-trace] raw_bytes len={} shape={:?}",
                host_bytes.len(),
                shape.dims()
            );
        }
        let bytes = host_bytes.len();
        // WI-M1 context discipline: every branch below mixes a thread-context-bound allocation (`hipMallocManaged` / allocator miss) with a synchronous H2D fill.
        // Pin the owning ordinal for the whole seam so a drifted thread cannot land the.
        let _ctx = crate::device::util::DeviceGuard::set(ordinal as i32);
        if crate::memory::budget::use_managed_allocation(ordinal, bytes) {
            let mut ptr = std::ptr::null_mut();
            check_hip("hipMallocManaged", unsafe {
                hipMallocManaged(&mut ptr, bytes, 1)
            })?;
            let result = staged_copy_h2d(ordinal, ptr as u64, host_bytes);
            if let Err(result) = result {
                unsafe {
                    let _ = crate::hipFree(ptr);
                }
                return Err(Error::Backend(format!(
                    "hipMemcpyHostToDevice for managed raw storage failed: {result}"
                )));
            }
            return Ok(RocmStorage {
                uid: next_storage_uid(),
                device_ptr: Some(ptr as u64),
                bytes,
                shape: shape.clone(),
                dtype,
                provenance: QuantProvenance::GrimNative,
                ordinal,
                allocator: Arc::clone(allocator),
                managed: true,
                alias: false,
                released: std::sync::atomic::AtomicBool::new(false),
            });
        }
        let dev_ptr_void = match allocator.alloc(bytes) {
            Ok(ptr) => ptr,
            Err(vram_error) => {
                let allow_managed = matches!(
                    std::env::var("GRIM_ROCM_MANAGED_FALLBACK").as_deref(),
                    Ok("allow" | "1" | "true" | "on")
                );
                if !allow_managed {
                    return Err(Error::Backend(format!(
                        "GRIM_ROCM_MANAGED_FALLBACK=deny (default): allocation of {bytes} bytes on rocm:{ordinal} denied: {vram_error}"
                    )));
                }
                let _ctx = crate::device::util::DeviceGuard::set(ordinal as i32);
                let mut ptr = std::ptr::null_mut();
                if unsafe { hipMallocManaged(&mut ptr, bytes, 1) } == hipSuccess {
                    if staged_copy_h2d(ordinal, ptr as u64, host_bytes).is_ok() {
                        return Ok(RocmStorage {
                            uid: next_storage_uid(),
                            device_ptr: Some(ptr as u64),
                            bytes,
                            shape: shape.clone(),
                            dtype,
                            provenance: QuantProvenance::GrimNative,
                            ordinal,
                            allocator: Arc::clone(allocator),
                            managed: true,
                            alias: false,
                            released: std::sync::atomic::AtomicBool::new(false),
                        });
                    }
                    unsafe {
                        let _ = crate::hipFree(ptr);
                    }
                }
                return Err(vram_error);
            }
        };

        // The lane-cache key is a hash of the packed bytes, and the conversion
        // runs on the decode path where those bytes live only on the device.
        // Uploading is the one moment they are in host memory, so take the
        // hash here: it removes a full D2H plus the hashing (measured 2.5 s
        // across 201 weights) from the first decode step. It is ALSO the
        // identity the in-memory memo verifies on every hit (recycled device
        // pointers), so every lane-served weight registers regardless of
        // size — hashing kilobytes is negligible next to the upload itself.
        if let grim_tensor::Storage::KQuant(scheme) = dtype.storage {
            use grim_tensor::KQuantScheme as S;
            let lane_served = matches!(
                scheme,
                S::Q4K | S::Q5K | S::Q6K | S::Q3K | S::IQ3S | S::Q2K | S::IQ4NL | S::GsqRco3p5
            );
            if lane_served {
                crate::device::compute::gemm_launchers::register_weight_source_hash(
                    dev_ptr_void as u64,
                    bytes,
                    seahash::hash(host_bytes),
                );
            }
        }
        let upload_result = staged_copy_h2d(ordinal, dev_ptr_void as u64, host_bytes);

        if let Err(upload_result) = upload_result {
            allocator.free(dev_ptr_void, bytes);
            return Err(Error::Backend(format!(
                "hipMemcpyHostToDevice raw bytes failed: {upload_result}"
            )));
        }

        Ok(RocmStorage {
            uid: next_storage_uid(),
            device_ptr: Some(dev_ptr_void as u64),
            bytes,
            shape: shape.clone(),
            dtype,
            provenance: QuantProvenance::GrimNative,
            ordinal,
            allocator: Arc::clone(allocator),
            managed: false,
            alias: false,
            released: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Read the raw device buffer bytes back to host.
    pub fn copy_to_host(&self) -> Result<Vec<u8>> {
        let dev_ptr = self.device_ptr_checked()?;
        let mut raw = vec![0u8; self.bytes];
        // A pending native AQL batch may be the producer of these bytes.
        crate::device::aql::bridge::flush_pending_blocking();
        // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
        count_blocking_d2h();
        staged_copy_d2h(self.ordinal, host_copy_stream(), &mut raw, dev_ptr)?;
        Ok(raw)
    }
}

impl Drop for RocmStorage {
    fn drop(&mut self) {
        if self.alias || self.released.load(Ordering::Acquire) {
            return;
        }
        if let Some(ptr_val) = self.device_ptr {
            // GRIM_ALLOC_AUDIT=1: per-drop provenance for the duplicate-owner
            // hunt — every drop of a 16 KB-class block prints a backtrace so
            // the two owners of a double-freed pointer can be diffed.
            if crate::memory::allocator::alloc_audit_enabled()
                && RocmCachingAllocator::size_class_of(self.bytes) >= 16384
            {
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 400 {
                    eprintln!(
                        "[drop-trace] #{n} ptr={ptr_val:#x} bytes={} managed={}",
                        self.bytes, self.managed
                    );
                    eprintln!("{:?}", std::backtrace::Backtrace::force_capture());
                }
            }
            // Pool returns (managed == false) do no HIP work, and real driver releases are pinned inside `RocmCachingAllocator::free` / `empty_cache` - so that branch stays guard-free to avoid an extra hipGetDevice+hipSetDevice pair per drop (which once widened a host-timing window in fused stream pipelines: mxfp4 rmsnorm→gemm→rope_kv parity flaked to all-zero outputs).
            // The managed branch issues a real `hipFree` and MUST pin the owning ordinal - a.
            if self.managed {
                let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                // Only the managed branch really unmaps memory: `hipFree` returns the
                // range to the driver, so the ledger record must go with it. Pooled
                // (non-managed) memory deliberately stays registered - the caching
                // allocator still has it mapped and may hand the same range out again,
                // so a fault into it is still a real fault. Deregistering here would
                // erase a live allocation and hide exactly the faults we want.
                crate::memory::ledger::deregister(ptr_val);
                unsafe {
                    let _ = crate::hipFree(ptr_val as *mut c_void);
                }
            } else {
                self.allocator.free(ptr_val as *mut c_void, self.bytes);
            }
        }
    }
}

impl BackendStorage for RocmStorage {
    fn dtype(&self) -> DType {
        self.dtype.clone()
    }

    fn provenance(&self) -> QuantProvenance {
        self.provenance.clone()
    }

    fn set_provenance(&mut self, provenance: QuantProvenance) {
        self.provenance = provenance;
    }

    fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Read back a U32-typed storage (e.g. the MoE router's expert-id
    /// buffer). Without this, reading one with `to_cpu_vec_f32` falls through
    /// to `dequant_cpu`, which returns zeros for an integer dtype — and a
    /// buffer of zeros is indistinguishable from a router that selected
    /// expert 0 everywhere.
    fn to_cpu_vec_u32(&self) -> Result<Vec<u32>> {
        let dev_ptr_void = self.device_ptr_checked()? as *mut c_void;
        let elem_count = self.shape.elem_count();
        let need = (elem_count as u64).saturating_mul(crate::dtype_byte_size(&self.dtype) as u64);
        if need as usize > self.bytes {
            return Err(crate::Error::Shape(format!(
                "to_cpu_vec_u32: shape needs {need} B, allocation is {} B",
                self.bytes
            )));
        }
        let mut raw = vec![0u8; need as usize];
        // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
        count_blocking_d2h();
        staged_copy_d2h(
            self.ordinal,
            host_copy_stream(),
            &mut raw,
            dev_ptr_void as u64,
        )?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn to_cpu_vec_f32(&self) -> Result<Vec<f32>> {
        let dev_ptr_void = self.device_ptr_checked()? as *mut c_void;
        let elem_count = self.shape.elem_count();
        // A shape larger than the allocation makes every DtoH below read past
        // the end of the mapping. That is not a wrong answer, it is a device
        // page fault - and it surfaces far from its cause, attributed to
        // whatever kernel happened to be resident rather than to the view that
        // had the wrong extent. Checked before any branch so every dtype path
        // is covered, including the quantized one that copies `self.bytes`.
        //
        // A 9B Qwen3.5 run faulted 196 KB past a [4096] f32 allocation: a large
        // overrun, which is the signature of a size derived from a wrong shape
        // rather than a loop bound being off by one.
        let need = (elem_count as u64).saturating_mul(crate::dtype_byte_size(&self.dtype) as u64);
        // Packed storages (KQuant/FloatPack/…) hold ~bits-per-weight bytes, so
        // elem_count × arith-size (IQ4_NL carries arith F32 → 4 B/elem) is NOT
        // the resident size, and this guard rejected every packed readback whose
        // arith exceeds the packing. Their DtoH copies exactly `self.bytes`
        // below, which cannot exceed the allocation. Enforce the elementwise
        // bound only for linear (non-packed) storages.
        let packed = matches!(
            &self.dtype.storage,
            DTypeStorage::KQuant(_)
                | DTypeStorage::FloatPack(_)
                | DTypeStorage::ResidualPacked(_)
                | DTypeStorage::GroupInt(_)
        );
        if !packed && need > self.bytes as u64 {
            return Err(Error::Backend(format!(
                "DtoH shape exceeds allocation: shape {:?} at {} bytes/elem needs {need} bytes, \
                 but only {} are allocated",
                self.shape,
                crate::dtype_byte_size(&self.dtype),
                self.bytes
            )));
        }

        // WI-M1 context discipline: every DtoH branch below issues a synchronous `hipMemcpy` against the calling thread's current device context.
        // Pin the owning ordinal so a drifted thread reads the right allocation (and so the.
        let _ctx = crate::device::util::DeviceGuard::set(self.ordinal as i32);

        // Quantized storage (Q8_0, Q4K, …) or FloatPack (FP8): the device buffer holds packed bytes.
        // We copy the packed bytes DToH and dequantize them on GPU using the RocmDevice launchers.
        if matches!(
            &self.dtype.storage,
            DTypeStorage::KQuant(_) | DTypeStorage::FloatPack(_)
        ) {
            let mut raw = vec![0u8; self.bytes];
            // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
            count_blocking_d2h();
            staged_copy_d2h(
                self.ordinal,
                host_copy_stream(),
                &mut raw,
                dev_ptr_void as u64,
            )?;

            let dev = RocmDevice::shared(self.ordinal);
            let gpu_deq = match self.dtype.storage {
                DTypeStorage::KQuant(KQuantScheme::Q80) => {
                    dev.dequantize_q8_0_host(&raw, elem_count)
                }
                DTypeStorage::FloatPack(grim_tensor::FloatPackScheme::Fp8) => {
                    dev.dequantize_fp8_host(&raw, elem_count)
                }
                DTypeStorage::KQuant(KQuantScheme::Q4K) => {
                    dev.dequantize_q4k_host(&raw, elem_count)
                }
                DTypeStorage::FloatPack(grim_tensor::FloatPackScheme::MxFp4) => {
                    dev.dequantize_mxfp4_host(&raw, elem_count)
                }
                DTypeStorage::FloatPack(grim_tensor::FloatPackScheme::NutFp4) => {
                    dev.dequantize_nutcracker_host(&raw, elem_count)
                }
                DTypeStorage::KQuant(KQuantScheme::IQ4NL) => {
                    dev.dequantize_iq4nl_host(&raw, elem_count)
                }
                DTypeStorage::KQuant(KQuantScheme::IQ4XS) => {
                    dev.dequantize_iq4xs_host(&raw, elem_count)
                }
                DTypeStorage::KQuant(KQuantScheme::IQ3XXS) => {
                    dev.dequantize_iq3xxs_host(&raw, elem_count)
                }
                DTypeStorage::KQuant(KQuantScheme::IQ3S) => {
                    dev.dequantize_iq3s_host(&raw, elem_count)
                }
                DTypeStorage::KQuant(KQuantScheme::IQ2XXS) => {
                    dev.dequantize_iq2xxs_host(&raw, elem_count)
                }
                DTypeStorage::KQuant(KQuantScheme::IQ2XS) => {
                    dev.dequantize_iq2xs_host(&raw, elem_count)
                }
                _ => dequant_cpu(&raw, elem_count, &self.dtype),
            };

            let mut values = gpu_deq.or_else(|_| dequant_cpu(&raw, elem_count, &self.dtype))?;
            values.truncate(elem_count);
            return Ok(values);
        }

        // Pre-fault writable 4 KiB pages on freshly calloc/mmap'd host Vecs before
        // `hipMemcpy(..., DeviceToHost)` so `xnack=false` RDNA4 SDMA never hits
        // untouched read-only zero-pages (`Page not present or supervisor privilege`).
        #[inline]
        fn prefault_writable_pages(ptr: *mut u8, len: usize) {
            if len == 0 {
                return;
            }
            let mut off = 0usize;
            while off < len {
                unsafe {
                    std::ptr::write_volatile(ptr.add(off), 0u8);
                }
                off += 4096;
            }
            unsafe {
                std::ptr::write_volatile(ptr.add(len - 1), 0u8);
            }
        }

        // F16/BF16 storage: the device buffer holds 2-byte elements, but the
        let copy_bytes = need as usize;
        match self.dtype.arith {
            grim_tensor::ArithType::F16 => {
                let mut raw = vec![0u8; elem_count * 2];
                prefault_writable_pages(raw.as_mut_ptr(), raw.len());
                // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
                count_blocking_d2h();
                staged_copy_d2h(
                    self.ordinal,
                    host_copy_stream(),
                    &mut raw,
                    dev_ptr_void as u64,
                )?;
                // Reinterpret the byte buffer as f16 (little-endian) and convert.
                let f16_slice: &[half::f16] = unsafe {
                    std::slice::from_raw_parts(raw.as_ptr() as *const half::f16, elem_count)
                };
                Ok(f16_slice.iter().map(|&h| h.to_f32()).collect())
            }
            grim_tensor::ArithType::BF16 => {
                let mut raw = vec![0u8; elem_count * 2];
                prefault_writable_pages(raw.as_mut_ptr(), raw.len());
                // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
                count_blocking_d2h();
                staged_copy_d2h(
                    self.ordinal,
                    host_copy_stream(),
                    &mut raw,
                    dev_ptr_void as u64,
                )?;
                let bf16_slice: &[half::bf16] = unsafe {
                    std::slice::from_raw_parts(raw.as_ptr() as *const half::bf16, elem_count)
                };
                Ok(bf16_slice.iter().map(|&b| b.to_f32()).collect())
            }
            grim_tensor::ArithType::U8 => {
                let mut raw = vec![0u8; elem_count];
                prefault_writable_pages(raw.as_mut_ptr(), raw.len());
                // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
                count_blocking_d2h();
                staged_copy_d2h(
                    self.ordinal,
                    host_copy_stream(),
                    &mut raw,
                    dev_ptr_void as u64,
                )?;
                Ok(raw.iter().map(|&b| b as f32).collect())
            }
            // F32 and integer types: direct memcpy into f32 buffer.
            _ => {
                let mut host_data = vec![0.0f32; elem_count];
                prefault_writable_pages(
                    host_data.as_mut_ptr() as *mut u8,
                    elem_count * std::mem::size_of::<f32>(),
                );
                // BLOCKING D2H: a host round-trip that drains the pipeline (see `blocking_d2h_count`).
                count_blocking_d2h();
                let host_bytes = unsafe {
                    std::slice::from_raw_parts_mut(host_data.as_mut_ptr() as *mut u8, copy_bytes)
                };
                staged_copy_d2h(
                    self.ordinal,
                    host_copy_stream(),
                    host_bytes,
                    dev_ptr_void as u64,
                )?;
                Ok(host_data)
            }
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }

    fn device_ptr(&self) -> Option<u64> {
        self.device_ptr
    }

    fn device_ordinal(&self) -> u32 {
        self.ordinal as u32
    }

    fn prefetch_to_device(&self) -> Result<()> {
        if !self.managed {
            return Ok(());
        }
        let ptr = self
            .device_ptr
            .ok_or_else(|| Error::Backend("managed storage has no device pointer".into()))?;
        let _ctx = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        check_hip("hipMemPrefetchAsync", unsafe {
            hipMemPrefetchAsync(
                ptr as *const c_void,
                self.bytes,
                self.ordinal as i32,
                std::ptr::null_mut(),
            )
        })
    }
}

/// Minimal host-side dequantizer for when a quantized tensor needs to be [see: `Vec<f32>`]
pub(crate) fn dequant_cpu(raw: &[u8], elem_count: usize, dtype: &DType) -> Result<Vec<f32>> {
    let start = std::time::Instant::now();
    let result = match &dtype.storage {
        DTypeStorage::KQuant(KQuantScheme::Q80) => {
            const QK8_0: usize = 32;
            let expected = (elem_count.div_ceil(QK8_0)) * (QK8_0 + 2);
            if raw.len() < expected {
                return Err(Error::Backend(format!(
                    "Q8_0 dequant: raw buffer {} bytes too small for {} elements (need {})",
                    raw.len(),
                    elem_count,
                    expected
                )));
            }
            let mut out = Vec::with_capacity(elem_count);
            for blk in raw.chunks_exact(QK8_0 + 2).take(elem_count.div_ceil(QK8_0)) {
                let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                let d = half::f16::from_bits(d_bits).to_f32();
                let qs = &blk[2..2 + QK8_0];
                for &q in qs {
                    if out.len() < elem_count {
                        out.push(d * (q as i8 as f32));
                    }
                }
            }
            Ok(out)
        }
        DTypeStorage::KQuant(KQuantScheme::Q2K) => grim_quant::dequant_q2k(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::Q3K) => grim_quant::dequant_q3k(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::Q4K) => grim_quant::dequant_q4k(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::Q5K) => grim_quant::dequant_q5k(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::Q6K) => grim_quant::dequant_q6k(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::IQ4NL) => grim_quant::dequant_iq4nl(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::IQ4XS) => grim_quant::dequant_iq4xs(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::IQ3XXS) => grim_quant::dequant_iq3xxs(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::IQ3S) => grim_quant::dequant_iq3s(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::IQ2XXS) => {
            if elem_count % 256 == 0 && raw.len() == (elem_count / 256) * 80 {
                let n_blocks = elem_count / 256;
                let mut unpacked = vec![0u8; n_blocks * 66];
                for b in 0..n_blocks {
                    let s = &raw[b * 80..(b + 1) * 80];
                    let d = &mut unpacked[b * 66..(b + 1) * 66];
                    d[0..2].copy_from_slice(&s[0..2]);
                    d[2..66].copy_from_slice(&s[16..80]);
                }
                grim_quant::dequant_iq2xxs(&unpacked, elem_count)
            } else {
                grim_quant::dequant_iq2xxs(raw, elem_count)
            }
        }
        DTypeStorage::KQuant(KQuantScheme::IQ2XS) => grim_quant::dequant_iq2xs(raw, elem_count),
        DTypeStorage::KQuant(KQuantScheme::IQ2S) => grim_quant::dequant_iq2s(raw, elem_count),
        DTypeStorage::FloatPack(grim_tensor::FloatPackScheme::Fp8) => {
            if raw.len() < 4 + elem_count {
                return Err(Error::Backend(format!(
                    "FP8 dequant: raw buffer {} bytes too small for {} elements",
                    raw.len(),
                    elem_count
                )));
            }
            let scale_bits = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let scale = f32::from_bits(scale_bits);
            let mut out = Vec::with_capacity(elem_count);
            for &byte in &raw[4..4 + elem_count] {
                let f_val = grim_quant::fp8_e4m3_to_f32(byte);
                out.push(scale * f_val);
            }
            Ok(out)
        }
        DTypeStorage::FloatPack(grim_tensor::FloatPackScheme::MxFp4) => {
            grim_quant::dequant_mxfp4(raw, elem_count)
        }
        DTypeStorage::FloatPack(grim_tensor::FloatPackScheme::NutFp4) => {
            grim_quant::dequant_nutcracker(raw, elem_count)
        }
        _ => Err(Error::Backend(format!(
            "to_cpu_vec_f32: host dequant not yet implemented for {:?}",
            dtype.storage
        ))),
    };
    // Priority 3: surface progress for the host-side dequant fallback.
    // Without this, a legitimate ~10-minute load is silent between `[alias]` log lines and is indistinguishable.
    if let Ok(out) = &result {
        eprintln!(
            "[grim] Host dequantized {:?} ({} elements) in {:.2}s",
            dtype.storage,
            out.len(),
            start.elapsed().as_secs_f64()
        );
    }
    result
}

/// Decode-graph capture scratch (single capture at a time, one device).
/// Armed by the inkling2 graph capture before the bracket; every
/// `alloc_gpu_with_bytes` while armed carves deterministically from the arena
/// (bump order = recorded kernel arg order), so replay reads/writes the exact
/// same stable addresses for the graph's lifetime.
pub struct CaptureScratch {
    pub ptr: u64,
    pub total: usize,
    pub offset: usize,
    pub ordinal: usize,
}

static CAPTURE_SCRATCH: std::sync::Mutex<Option<CaptureScratch>> = std::sync::Mutex::new(None);

/// Arm the capture scratch over `ptr` (device memory owned by the caller for
/// the graph lifetime) and reset the bump offset. Returns total capacity.
pub fn capture_scratch_arm(ptr: u64, total: usize, ordinal: usize) -> usize {
    let mut g = CAPTURE_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    *g = Some(CaptureScratch {
        ptr,
        total,
        offset: 0,
        ordinal,
    });
    total
}

/// Disarm (idempotent).
pub fn capture_scratch_disarm() {
    *CAPTURE_SCRATCH.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn capture_scratch_carve(bytes: usize, ordinal: usize) -> Option<u64> {
    let mut g = CAPTURE_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.as_mut()?;
    if s.ordinal != ordinal || s.offset + bytes > s.total {
        return None;
    }
    let aligned = (bytes + 255) & !255;
    let carve = s.ptr + s.offset as u64;
    s.offset += aligned;
    Some(carve)
}

fn capture_scratch_armed_for(ordinal: usize) -> bool {
    CAPTURE_SCRATCH
        .lock()
        .unwrap()
        .as_ref()
        .map(|s| s.ordinal == ordinal)
        .unwrap_or(false)
}

/// Peek: would the carve succeed? Returns the pointer without consuming.
fn capture_scratch_carve_peek(bytes: usize, ordinal: usize) -> Option<u64> {
    let g = CAPTURE_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.as_ref()?;
    if s.ordinal != ordinal || s.offset + bytes > s.total {
        return None;
    }
    Some(s.ptr + s.offset as u64)
}

#[cfg(test)]
mod capture_scratch_tests {
    use super::*;

    #[test]
    fn capture_scratch_arm_carve_consume_cycle() {
        // simulate: arm 1 KiB arena on ordinal 2
        capture_scratch_arm(0x_1000_0000, 1024, 2);
        // carve 256 -> offset advances
        let a = capture_scratch_carve(256, 2).expect("first carve");
        assert_eq!(a, 0x_1000_0000);
        // peek next carve lands after 256-byte alignment
        let peeked = capture_scratch_carve_peek(256, 2).expect("peek");
        assert_eq!(peeked, 0x_1000_0000 + 256);
        // consume it
        let b = capture_scratch_carve(256, 2).expect("second carve");
        assert_eq!(b, 0x_1000_0000 + 256);
        // armed_for matches only this ordinal
        assert!(capture_scratch_armed_for(2));
        assert!(!capture_scratch_armed_for(0));
        capture_scratch_disarm();
        assert!(!capture_scratch_armed_for(2));
        // disarmed -> carve None
        assert!(capture_scratch_carve(256, 2).is_none());
    }

    #[test]
    fn capture_scratch_exhaustion_returns_none() {
        capture_scratch_arm(0x_2000_0000, 512, 3);
        assert!(capture_scratch_carve_peek(600, 3).is_none());
        assert!(capture_scratch_carve(600, 3).is_none());
        capture_scratch_disarm();
    }

    #[test]
    fn capture_scratch_ordinal_mismatch_returns_none() {
        capture_scratch_arm(0x_3000_0000, 1024, 4);
        assert!(capture_scratch_carve_peek(64, 5).is_none());
        assert!(capture_scratch_carve(64, 5).is_none());
        assert!(capture_scratch_carve_peek(64, 0).is_none());
        capture_scratch_disarm();
    }

    #[test]
    fn iq2xxs_repack_80b_roundtrip_matches_cpu_dequant() {
        let n_blocks = 4usize;
        let elem_count = n_blocks * 256;
        let mut raw66 = vec![0u8; n_blocks * 66];
        for b in 0..n_blocks {
            let s = &mut raw66[b * 66..(b + 1) * 66];
            s[0] = 0x00;
            s[1] = 0x3C; // d = 1.0 f16
            for i in 2..66 {
                s[i] = ((b * 37 + i * 13) & 0xFF) as u8;
            }
        }
        let mut repacked80 = vec![0u8; n_blocks * 80];
        for b in 0..n_blocks {
            let s = &raw66[b * 66..(b + 1) * 66];
            let d = &mut repacked80[b * 80..(b + 1) * 80];
            d[0..2].copy_from_slice(&s[0..2]);
            d[16..80].copy_from_slice(&s[2..66]);
            assert!(d[2..16].iter().all(|&x| x == 0), "padding must be zero");
        }
        let ref_f32 = grim_quant::dequant_iq2xxs(&raw66, elem_count).expect("ref dequant");
        let dt = DType {
            arith: grim_tensor::ArithType::F32,
            storage: grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::IQ2XXS),
        };
        let got_f32 = dequant_cpu(&repacked80, elem_count, &dt).expect("repacked dequant");
        assert_eq!(
            got_f32, ref_f32,
            "80B repacked IQ2_XXS must unpack bit-identically to 66B"
        );
    }
}

#[cfg(test)]
mod copy_ledger_tests {
    use super::*;

    /// T1.13: the counters exist and only move when the latched flag is on.
    #[test]
    fn copy_ledger_counts_only_when_enabled() {
        let ledger = CopyLedger::new();
        ledger.note_h2d(false);
        ledger.note_d2h(false);
        ledger.note_blocking(false);
        assert_eq!(
            ledger.snapshot(),
            (0, 0, 0),
            "off: one branch, no counter moves"
        );
        ledger.note_h2d(true);
        ledger.note_h2d(true);
        ledger.note_d2h(true);
        ledger.note_blocking(true);
        assert_eq!(ledger.snapshot(), (2, 1, 1));
        ledger.reset();
        assert_eq!(ledger.snapshot(), (0, 0, 0));
    }

    /// The latch policy: on by default (the pre-existing blocking-D2H counter
    /// keeps working), off only for the documented values.
    #[test]
    fn copy_ledger_latch_policy() {
        assert!(copy_ledger_enabled_for(None));
        assert!(copy_ledger_enabled_for(Some("1")));
        assert!(!copy_ledger_enabled_for(Some("0")));
        assert!(!copy_ledger_enabled_for(Some("false")));
        assert!(!copy_ledger_enabled_for(Some("off")));
    }
}

#[cfg(test)]
mod staging_tests {
    use super::*;

    /// The cached stage is reused only for the same device and enough bytes:
    /// pinned memory is context-bound and a short stage would truncate.
    #[test]
    fn stage_reuse_requires_same_ordinal_and_capacity() {
        assert!(stage_is_reusable(Some((0, 64)), 0, 64));
        assert!(stage_is_reusable(Some((0, 64)), 0, 1));
        assert!(
            !stage_is_reusable(Some((0, 64)), 0, 65),
            "too small must re-pin"
        );
        assert!(
            !stage_is_reusable(Some((0, 64)), 1, 1),
            "pinned memory is context-bound"
        );
        assert!(!stage_is_reusable(None, 0, 1));
    }

    /// The publish order is copy -> drain -> read, and the caller's buffer is
    /// only written after the drain.
    #[test]
    fn staged_d2h_publishes_only_after_the_drain() {
        let mut dst = [0u8; 4];
        let mut stage = [0u8; 4];
        let calls = std::cell::RefCell::new(Vec::new());
        staged_d2h_publish(
            &mut dst,
            &mut stage,
            |p| {
                calls.borrow_mut().push("copy");
                // SAFETY: `p` is the 4-byte stage the caller passed.
                unsafe { std::ptr::copy_nonoverlapping([9u8, 8, 7, 6].as_ptr(), p, 4) };
                Ok(())
            },
            || {
                calls.borrow_mut().push("sync");
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            *calls.borrow(),
            ["copy", "sync"],
            "the drain must follow the copy"
        );
        assert_eq!(
            dst,
            [9, 8, 7, 6],
            "the caller sees the bytes only after the drain"
        );
    }

    /// A failed copy or a failed drain publishes nothing - no partial or
    /// stale bytes reach the caller.
    #[test]
    fn staged_d2h_failure_publishes_nothing() {
        let mut dst = [1u8; 4];
        let mut stage = [0u8; 4];
        assert!(
            staged_d2h_publish(
                &mut dst,
                &mut stage,
                |_| Err(Error::Backend("copy failed".into())),
                || Ok(()),
            )
            .is_err()
        );
        assert_eq!(dst, [1u8; 4], "a failed copy must not publish garbage");

        assert!(
            staged_d2h_publish(
                &mut dst,
                &mut stage,
                |p| {
                    // SAFETY: `p` is the 4-byte stage the caller passed.
                    unsafe { std::ptr::write_bytes(p, 5, 4) };
                    Ok(())
                },
                || Err(Error::Backend("drain failed".into())),
            )
            .is_err()
        );
        assert_eq!(dst, [1u8; 4], "a failed drain must not publish the stage");
    }

    /// A stage shorter than the copy is refused, never truncated.
    #[test]
    fn staged_d2h_refuses_a_short_stage() {
        let mut dst = [0u8; 8];
        let mut stage = [0u8; 4];
        let err = staged_d2h_publish(&mut dst, &mut stage, |_| Ok(()), || Ok(()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("staging too short"), "{err}");
    }

    /// H2D refuses a pageable fallback and copies from the staged pointer.
    #[test]
    fn staged_h2d_refuses_pageable_and_copies_from_pinned() {
        let src = [1u8, 2, 3, 4];
        let mut copied = None;
        let err = staged_h2d_from_ring(
            &src,
            |_| (src.as_ptr(), false),
            |p, len| {
                copied = Some((p, len));
                Ok(())
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("staging unavailable"), "{err}");
        assert!(copied.is_none(), "no copy may run without staging");

        staged_h2d_from_ring(
            &src,
            |_| (src.as_ptr(), true),
            |p, len| {
                copied = Some((p, len));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(copied, Some((src.as_ptr(), src.len())));
    }
}
