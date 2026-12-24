//! Module-level utilities used by the `RocmDevice` impl blocks. None of [see: `linear_launch`, `as_rocm`, `dev_ptr`, `arg`]

use std::ffi::{CString, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

#[cfg(test)]
use std::cell::Cell;

use grim_tensor::dtype::{DType, Storage as DTypeStorage};
use grim_tensor::{ArithType, BackendStorage, Error, Result};

use crate::{RocmStorage, hipGetDeviceProperties};

// ======== Progress Watchdog ========
static WATCHDOG_STARTED: OnceLock<()> = OnceLock::new();
/// Monotonic count of reported ROCm operations.
///
/// The launch path bumps this with one relaxed add and nothing else; the
/// watchdog thread samples it once a second and turns a change into elapsed
/// time. It used to store a clock reading and take the description lock on
/// every launch, which put a `SystemTime::now` plus an `RwLock` write under
/// every eager kernel.
static PROGRESS_SEQ: AtomicU64 = AtomicU64::new(0);
static LAST_OP_DESC: std::sync::RwLock<&'static str> = std::sync::RwLock::new("idle");
static WATCHDOG_ARMED: AtomicBool = AtomicBool::new(false);
static LOADING_BYTES: AtomicU64 = AtomicU64::new(0);

fn current_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Notify the watchdog of active model loading bytes to extend the timeout floor (1s per GiB).
pub fn notify_model_loading_bytes(bytes: u64) {
    LOADING_BYTES.fetch_max(bytes, Ordering::Release);
}

/// Arm the watchdog for execution. Called after first successful inference step or once model load completes.
pub fn arm_rocm_watchdog() {
    WATCHDOG_ARMED.store(true, Ordering::Release);
    report_rocm_progress("armed");
}

/// Disarm the watchdog (e.g. during planned long sync or model weight streaming).
pub fn disarm_rocm_watchdog() {
    WATCHDOG_ARMED.store(false, Ordering::Release);
}

/// Whether the watchdog is currently armed (observable for tests / diagnostics).
pub fn watchdog_armed() -> bool {
    WATCHDOG_ARMED.load(Ordering::Acquire)
}

/// Notify the ROCm progress watchdog of an active operation or successful completion.
///
/// One relaxed atomic add. This runs on every eager launch (twice per launch
/// in the stream-bound path), so it must not read the clock and must not take
/// a lock: the watchdog thread derives elapsed time from the sequence, and the
/// human-readable description is only maintained when `GRIM_DEBUG` is on.
pub fn report_rocm_progress(op: &'static str) {
    report_progress(op, &PROGRESS_SEQ, &LAST_OP_DESC, is_debug_enabled());
}

/// The per-launch progress body, split out so a test can pin the contract on
/// private state: the sequence always advances; the description is written
/// only when the debug diagnostic is enabled.
fn report_progress(
    op: &'static str,
    seq: &AtomicU64,
    desc: &std::sync::RwLock<&'static str>,
    debug: bool,
) {
    seq.fetch_add(1, Ordering::Relaxed);
    if debug {
        if let Ok(mut d) = desc.write() {
            *d = op;
        }
    }
}

/// Current progress sequence (observable for tests / diagnostics).
pub fn rocm_progress_sequence() -> u64 {
    PROGRESS_SEQ.load(Ordering::Relaxed)
}

/// Pure watchdog decision: the timeout fires only when the progress sequence
/// has not advanced for longer than `timeout_ms`. Split out so the
/// counter-driven timeout is testable without a thread or a clock.
fn watchdog_timed_out(ms_since_progress: u64, timeout_ms: u64) -> bool {
    ms_since_progress > timeout_ms
}

/// Ensure the background watchdog thread is running.
/// Configurable via `GRIM_WATCHDOG_TIMEOUT_SECS` (default 30s).
/// Task 6.2: Load exemption — watchdog only enforces timeout when armed or adjusts timeout floor (≥ 1s/GiB).
pub fn ensure_rocm_watchdog_started() {
    WATCHDOG_STARTED.get_or_init(|| {
        let base_timeout_secs: u64 = std::env::var("GRIM_WATCHDOG_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30);

        if base_timeout_secs == 0 {
            return;
        }

        report_rocm_progress("startup");

        std::thread::Builder::new()
            .name("grim-rocm-watchdog".into())
            .spawn(move || {
                let interval = Duration::from_millis(1000);
                // The sequence replaces the per-launch clock store: the thread
                // is the only clock reader. `last_progress_ms` only moves when
                // the sequence does.
                let mut last_seq = PROGRESS_SEQ.load(Ordering::Relaxed);
                let mut last_progress_ms = current_epoch_ms();
                loop {
                    std::thread::sleep(interval);

                    // If not armed yet and no explicit override forces arming, skip deadlock kill
                    let is_armed = WATCHDOG_ARMED.load(Ordering::Acquire);
                    let force_arm = std::env::var("GRIM_WATCHDOG_STRICT").as_deref() == Ok("1");

                    if !is_armed && !force_arm {
                        // Keep the reference point fresh while disarmed so a
                        // later arming does not inherit a stale timeout.
                        last_seq = PROGRESS_SEQ.load(Ordering::Relaxed);
                        last_progress_ms = current_epoch_ms();
                        continue;
                    }

                    let load_bytes = LOADING_BYTES.load(Ordering::Acquire);
                    let gib_floor = (load_bytes / (1024 * 1024 * 1024)).saturating_mul(1);
                    let effective_timeout_secs = base_timeout_secs.max(gib_floor).max(30);
                    let timeout_ms = effective_timeout_secs * 1000;

                    let seq = PROGRESS_SEQ.load(Ordering::Relaxed);
                    if seq != last_seq {
                        last_seq = seq;
                        last_progress_ms = current_epoch_ms();
                    }
                    let now = current_epoch_ms();
                    if watchdog_timed_out(now.saturating_sub(last_progress_ms), timeout_ms) {
                        let op = LAST_OP_DESC.read().map(|g| *g).unwrap_or("unknown");
                        eprintln!(
                            "\n=======================================================\n\
                             [ROCM WATCHDOG TIMEOUT] No progress detected for {} seconds!\n\
                             Last recorded in-flight ROCm operation: {:?} (progress sequence {seq}; \
                             operation text is tracked only under GRIM_DEBUG)\n\
                             A kernel or runtime call has stalled or deadlocked.\n\
                             (Exit code 101: GPU deadlock / unrecoverable driver stall)\n\
                             =======================================================\n",
                            effective_timeout_secs, op
                        );
                        // Loud preflight/deadlock exit
                        std::process::exit(101);
                    }
                }
            })
            .expect("failed to spawn rocm watchdog thread");
    });
}

/// Returns true if GRIM_DEBUG is set (e.g. GRIM_DEBUG=1, true, or any non-empty non-zero value).
pub fn is_debug_enabled() -> bool {
    static DEBUG_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEBUG_ON.get_or_init(|| {
        std::env::var("GRIM_DEBUG")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v == "all")
            .unwrap_or(false)
    })
}

/// Default launch block size for 1-D elementwise launches (rotary, scale-bias, copy): 256 threads.
/// These are latency-bound elementwise ops where more threads improve occupancy without register-pressure concerns.
pub const ROCM_COMPUTE_BLOCK: u32 = 256;

/// Grid/block dims for a 1-D launch over `total` elements.
pub fn linear_launch(total: usize) -> (crate::HipDim3, crate::HipDim3) {
    let grid = (total as u32).div_ceil(ROCM_COMPUTE_BLOCK);
    (
        crate::HipDim3::new(grid, 1, 1),
        crate::HipDim3::new(ROCM_COMPUTE_BLOCK, 1, 1),
    )
}

/// Grid/block dims for warp-per-row kernels (`grim_rms_norm`, `grim_add_rms_norm`, `grim_softmax`): 256-thread blocks
/// = 8 warps, each warp owning one row with `__shfl_xor` reductions.
pub fn warp_rows_launch(rows: usize) -> (crate::HipDim3, crate::HipDim3) {
    const WARPS_PER_BLOCK: usize = (ROCM_COMPUTE_BLOCK as usize) / 32;
    let grid = (rows.max(1).div_ceil(WARPS_PER_BLOCK)) as u32;
    (
        crate::HipDim3::new(grid, 1, 1),
        crate::HipDim3::new(ROCM_COMPUTE_BLOCK, 1, 1),
    )
}

/// Residency check (`GRIM_RESIDENCY_CHECK=1`, default on in debug builds):
/// every device pointer a kernel reads must live on the dispatching device.
/// A wrong-device read is an async GPU page fault with no named cause; this
/// turns it into a named error before launch. One cached env read + compare.
pub fn residency_check_enabled() -> bool {
    match std::env::var("GRIM_RESIDENCY_CHECK").as_deref() {
        Ok("0" | "false" | "off") => false,
        Ok("1" | "true" | "on") => true,
        _ => cfg!(debug_assertions),
    }
}

/// Named error when `storage` lives on another device than `dispatch_ord`.
pub fn residency_check(op: &str, storage: &dyn BackendStorage, dispatch_ord: usize) -> Result<()> {
    if !residency_check_enabled() {
        return Ok(());
    }
    let ord = storage.device_ordinal() as usize;
    residency_check_ord(op, ord, dispatch_ord)
}

/// Pure ordinal comparison (unit-testable without a GPU storage).
pub fn residency_check_ord(op: &str, ord: usize, dispatch_ord: usize) -> Result<()> {
    if !residency_check_enabled() {
        return Ok(());
    }
    if ord != dispatch_ord {
        if std::env::var_os("GRIM_RESIDENCY_TRACE").is_some() {
            eprintln!(
                "[residency] {op}: ord {ord} != dispatch {dispatch_ord} bt={:?}",
                std::backtrace::Backtrace::force_capture()
            );
        }
        return Err(Error::Backend(format!(
            "residency: {op}: storage ord {ord} != dispatch ord {dispatch_ord}"
        )));
    }
    Ok(())
}

/// Pure decision for [`residency_check_raw_ptr`]: `owning` is the device
/// ordinal reported by HIP for the address, or -1 when HIP does not recognize
/// it as a device allocation.
pub fn raw_ptr_mismatch_msg(op: &str, owning: i32, dispatch_ord: usize) -> Option<String> {
    match owning {
        -1 => Some(format!(
            "residency: {op}: raw pointer is not a device allocation (dispatch ord {dispatch_ord})"
        )),
        o if o as usize != dispatch_ord => Some(format!(
            "residency: {op}: raw pointer owning device {o} != dispatch ord {dispatch_ord}"
        )),
        _ => None,
    }
}

/// Named error when a raw device pointer (not carried by a storage, e.g. a
/// device-side scalars buffer) does not belong to `dispatch_ord`. Uses HIP's
/// own page-table answer, so a stale or foreign pointer is reported by name
/// instead of faulting the GPU asynchronously. `ptr == 0` (an absent optional
/// kernel argument) is always accepted.
pub fn residency_check_raw_ptr(op: &str, ptr: u64, dispatch_ord: usize) -> Result<()> {
    if !residency_check_enabled() || ptr == 0 {
        return Ok(());
    }
    let owning = pointer_owning_device(ptr as *const std::ffi::c_void);
    if let Some(msg) = raw_ptr_mismatch_msg(op, owning, dispatch_ord) {
        if std::env::var_os("GRIM_RESIDENCY_TRACE").is_some() {
            eprintln!("[residency] {msg} ptr={ptr:#x}");
        }
        return Err(Error::Backend(msg));
    }
    Ok(())
}

/// Helper: downcast a `BackendStorage` to `RocmStorage`, returning a
pub fn as_rocm(s: &dyn BackendStorage) -> Result<&RocmStorage> {
    s.as_any().downcast_ref::<RocmStorage>().ok_or_else(|| {
        // TEMP DEBUG: identify the caller feeding a CPU storage.
        if std::env::var_os("GRIM_AS_ROCM_TRACE").is_some() {
            eprintln!(
                "[as-rocm-fail] dtype={:?} shape={:?} backtrace:\n{}",
                s.dtype(),
                s.shape().dims(),
                std::backtrace::Backtrace::force_capture()
            );
        }
        Error::Backend("expected RocmStorage input".into())
    })
}

/// Helper: require a valid device pointer on a `RocmStorage`.
pub fn dev_ptr(s: &RocmStorage) -> Result<u64> {
    s.device_ptr
        .ok_or_else(|| Error::Backend("RocmStorage has no device pointer".into()))
}

/// Like [`dev_ptr`] but via the `BackendStorage` trait, so it also accepts a
/// [`crate::memory::view::RocmStorageView`] (a byte-offset view over a parent
/// allocation). Used by ops that must consume views without copying.
pub fn dev_ptr_dyn(s: &dyn BackendStorage) -> Result<*mut c_void> {
    s.device_ptr()
        .map(|p| p as *mut c_void)
        .ok_or_else(|| Error::Backend("storage has no device pointer".into()))
}

/// Helper: turn a mutable borrow of a kernel argument into the [see: `*mut c_void`]
pub fn arg<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

/// Build the AMD-clang hipRTC `--offload-arch=<arch>` option. Defaults [see: `gfx900`, `GRIM_GPU_TARGET`]
pub fn gpu_target_arch() -> String {
    std::env::var("GRIM_GPU_TARGET").unwrap_or_else(|_| "gfx900".into())
}

/// Canonical GPU test check. Defaults to `GRIM_GPU_TEST=1`, but also recognizes
/// legacy aliases `GRIM_RUN_GPU_TESTS=1` and `GRIM_RUN_GPU_TEST=1`.
pub fn gpu_test_enabled() -> bool {
    let check = |var: &str| {
        std::env::var(var)
            .map(|val| val == "1" || val.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    };
    check("GRIM_GPU_TEST") || check("GRIM_RUN_GPU_TESTS") || check("GRIM_RUN_GPU_TEST")
}

/// Serialize tests that capture HIP graphs (or otherwise drive the whole
/// device). Concurrent graph capture on one GPU segfaults
/// (`hipModuleLaunchKernel` races + graph-capture mode poisoning), so every
/// capture/replay test takes this lock first. `cargo test` runs test
/// BINARIES sequentially, so a process-wide mutex is sufficient; threads
/// within one binary are what need serializing.
///
/// Poison-recovering on purpose: a panicking GPU test must not poison the
/// lock and fail every sibling with a lock error.
pub fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Like [`gpu_test_lock`], but logs `[gpu-lock]` to stderr once acquired so a
/// local GPU-tier run shows which test holds the device lock (with `--nocapture`).
/// Tests should call this instead of `gpu_test_lock()` directly.
pub fn take_gpu_test_lock_logged() -> std::sync::MutexGuard<'static, ()> {
    let guard = gpu_test_lock();
    eprintln!(
        "[gpu-lock] acquired by {}",
        std::thread::current().name().unwrap_or("<unnamed>")
    );
    guard
}

/// Fail-loud gate for tests that opt into the GPU tier explicitly.
///
/// Consumer-ROCm local-run contract (no automatic GPU CI): `GRIM_GPU_TEST=1`
/// enables the tier, but in its default form a missing GPU is a *silent*
/// skip (`gpu_device() -> None` → `return Ok(())`). This is how a broken
/// HIP layer passes vacuously. Setting `GRIM_REQUIRE_GPU=1` (always used
/// together with `--ignored`) makes device acquisition **panicking**: the
/// test goes red instead of green when the tier was explicitly requested
/// but no GPU answers.
///
/// Usage in the common `gpu_device()` shape:
///
/// ```text
/// fn gpu_device() -> Option<RocmDevice> {
///     if !grim_backend_rocm::device::util::gpu_test_enabled() { return None; }
///     grim_backend_rocm::device::util::require_gpu_device()
/// }
/// ```
pub fn require_gpu_device() -> Option<crate::RocmDevice> {
    if !gpu_test_enabled() {
        return None;
    }
    let dev = std::panic::catch_unwind(|| crate::RocmDevice::try_new(0))
        .ok()
        .and_then(|r| r.ok());
    if dev.is_none() && gpu_require_enabled() {
        panic!(
            "GRIM_REQUIRE_GPU=1: GPU test tier explicitly requested but RocmDevice::try_new(0) failed — \
             is a GPU present, is hipcc correct, does --offload-arch match gcnArchName?"
        );
    }
    dev
}

/// Standardize architecture gates: return `Some(reason)` when the device
/// arch does not start with `prefix`, `None` when it does. Tests print the
/// reason instead of bare `return`, so an arch mismatch is visible in the
/// test log with the detected arch (and, when available, the ROCm version).
///
/// ```text
/// if let Some(reason) = grim_backend_rocm::device::util::skip_unless_arch("gfx12") {
///     eprintln!("{reason}");
///     return;
/// }
/// ```
pub fn skip_unless_arch(prefix: &str) -> Option<String> {
    let arch = detect_gpu_arch(0);
    if arch.starts_with(prefix) {
        None
    } else {
        let rocm_version = crate::rocm_detect::rocm_version_string().unwrap_or("unknown".into());
        Some(format!(
            "[SKIP] requires {prefix} (got {arch}, ROCm {rocm_version})"
        ))
    }
}

/// Whether the GPU tier was explicitly required (local manual run). Defaults
/// to false; defaults to silent skip so CPU-only `cargo test` (the only CI
/// mode in this consumer-ROCm project — see `.github/workflows/`) stays
/// green without a GPU.
pub fn gpu_require_enabled() -> bool {
    std::env::var("GRIM_REQUIRE_GPU")
        .map(|val| val == "1" || val.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// RAII guard that switches the calling thread to `ordinal` and restores the previous current device on drop.
/// Probes that call `hipSetDevice` on multi-GPU boxes must use this: leaving the thread on a.
pub struct DeviceGuard {
    prev: i32,
}

thread_local! {
    /// SPEED-CEREMONY: cached HIP current device for this thread (-1 = unknown).
    /// Every device switch must keep this in sync with the real HIP context -
    /// including [`raw_set_device`], which is called outside `DeviceGuard` from
    /// the device constructor. A stale entry makes `DeviceGuard::set` skip the
    /// `hipSetDevice` for a device the thread is not actually on, so a
    /// `gfx1201` code object gets loaded while the thread sits on `gfx1200` and
    /// `hipModuleLoad` fails with 209 (`hipErrorNoBinaryForGpu`).
    /// Saves 3 driver calls per launch (get + set + restore).
    static CUR_DEV: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
}

/// Record the device this thread is known to be on, so a later [`DeviceGuard`]
/// fast path cannot mistake a stale value for the real HIP context.
pub(crate) fn note_current_device(ordinal: i32) {
    CUR_DEV.with(|c| c.set(ordinal));
}

impl DeviceGuard {
    pub fn set(ordinal: i32) -> Self {
        let cur = CUR_DEV.with(|c| c.get());
        if cur == ordinal {
            // Already pinned to the target device — no driver calls, no restore.
            emit_ctx_trace("DeviceGuard", ordinal, cur);
            return Self { prev: -1 };
        }
        let mut prev: i32 = 0;
        unsafe {
            let _ = crate::device::handles::hipGetDevice(&mut prev);
            let _ = crate::device::handles::hipSetDevice(ordinal);
        }
        CUR_DEV.with(|c| c.set(ordinal));
        emit_ctx_trace("DeviceGuard", ordinal, prev);
        Self { prev }
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if self.prev < 0 {
            return; // no-op guard — thread was already on the target device
        }
        unsafe {
            let _ = crate::device::handles::hipSetDevice(self.prev);
        }
        CUR_DEV.with(|c| c.set(self.prev));
    }
}

/// Query the PCI bus id string (e.g. "0000:03:00.0") for a ROCm ordinal via HIP.
pub fn get_device_pci_bus_id(ordinal: usize) -> Option<String> {
    let mut buf = [0i8; 64];
    let ret = unsafe {
        crate::device::handles::hipDeviceGetPCIBusId(buf.as_mut_ptr(), 64, ordinal as i32)
    };
    if ret == 0 {
        let c_str = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
        c_str.to_str().ok().map(|s| s.trim().to_string())
    } else {
        None
    }
}

/// Map a ROCm device ordinal to its Linux DRM sysfs card name (e.g. "card1")
/// by resolving the DRM device symlinks to PCI slot numbers.
pub fn get_device_sysfs_card(ordinal: usize) -> Option<String> {
    let pci = get_device_pci_bus_id(ordinal)?;
    let pci_lower = pci.to_lowercase();
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let name_str = file_name.to_string_lossy();
            if name_str.starts_with("card") && !name_str.contains('-') {
                let dev_link = entry.path().join("device");
                if let Ok(target) = std::fs::read_link(&dev_link) {
                    let target_str = target.to_string_lossy().to_lowercase();
                    if target_str.contains(&pci_lower) {
                        return Some(name_str.into_owned());
                    }
                }
            }
        }
    }
    None
}

// ── Context-drift watch (gguf_multigpu_context_plan.md WI-M1/M2) ────────────

/// Process-wide latch set by the engine for the duration of a prefill pass.
/// While it is up, ANY context switch to a non-zero ordinal is traced with a.
static PREFILL_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

/// Mark the beginning (`true`) or end (`false`) of a prefill pass. Called by
/// the engine around `drive_prefill`; cheap enough to leave permanently wired.
pub fn set_prefill_in_flight(on: bool) {
    PREFILL_IN_FLIGHT.store(on, Ordering::SeqCst);
    if !on {
        // Drop transient prefill scratch buffers across all probed ROCm devices.
        // Opt-out: GRIM_KEEP_PREFILL_SCRATCH=1 keeps the pooled F16 dequant
        // scratch resident so back-to-back prefills skip the re-alloc + re-dequant
        // module traffic. Default stays release: on near-full cards (27B dual-GPU)
        // holding the scratch can OOM the next decode-graph capture.
        let keep = matches!(
            std::env::var("GRIM_KEEP_PREFILL_SCRATCH").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        );
        if !keep {
            if let Ok(devs) = crate::RocmDevice::probe() {
                for d in devs {
                    d.release_prefill_scratch();
                }
            }
        }
    }
}

/// Current state of the drift-watch latch.
pub fn prefill_in_flight() -> bool {
    PREFILL_IN_FLIGHT.load(Ordering::SeqCst)
}

// ── Latched environment knobs ────────────────────────────────────────────────

/// One process-wide latch over a `GRIM_*` environment knob.
///
/// Reading the environment takes the process env lock and allocates a
/// `String`; dispatch code reads the same knobs once per projection. Each knob
/// is therefore read exactly once per process and cached here. Semantics for a
/// process that sets its knobs before the first dispatch (every real run and
/// every test) are unchanged; changing a knob afterwards has no effect.
///
/// The `Result<&str, VarError>` shape of [`get`](Self::get) matches
/// `std::env::var(name).as_deref()`, so call sites keep their existing
/// `Ok("1")` / `matches!(.., Ok("0" | "off"))` patterns.
pub(crate) struct EnvKnob {
    name: &'static str,
    latch: OnceLock<Option<String>>,
    /// Test-only override, the same pattern as the `GRIM_KERNEL_TIMES`
    /// latch: `-1` uses the latch, `0`/`1` force off/on.
    #[cfg(test)]
    forced: std::sync::atomic::AtomicI8,
}

impl EnvKnob {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            name,
            latch: OnceLock::new(),
            #[cfg(test)]
            forced: std::sync::atomic::AtomicI8::new(-1),
        }
    }

    /// The latched value: `Ok(value)` when the knob is set (any value,
    /// including the empty string), `Err(NotPresent)` when it is not.
    #[inline]
    pub(crate) fn get(&self) -> std::result::Result<&str, std::env::VarError> {
        #[cfg(test)]
        match self.forced.load(Ordering::Relaxed) {
            0 => return Err(std::env::VarError::NotPresent),
            1 => return Ok("1"),
            _ => {}
        }
        match self.latch.get_or_init(|| read_env(self.name)) {
            Some(v) => Ok(v.as_str()),
            None => Err(std::env::VarError::NotPresent),
        }
    }

    /// Whether the knob is set (any value), latched like [`get`](Self::get).
    #[inline]
    pub(crate) fn is_set(&self) -> bool {
        self.get().is_ok()
    }

    /// Force a value for the rest of this test process, or `None` to go back
    /// to the latch. Test-only, mirroring `KERNEL_TIMES_TEST_OVERRIDE`.
    #[cfg(test)]
    pub(crate) fn force_for_test(&self, value: Option<bool>) {
        self.forced.store(
            match value {
                None => -1,
                Some(false) => 0,
                Some(true) => 1,
            },
            Ordering::Relaxed,
        );
    }

    /// Whether the latch has been initialised (observable for tests).
    #[cfg(test)]
    pub(crate) fn is_initialized(&self) -> bool {
        self.latch.get().is_some()
    }
}

/// The real environment read behind every [`EnvKnob`] - once per knob per
/// process. Test builds count these reads so a test can prove dispatch does
/// not re-read the environment.
fn read_env(name: &'static str) -> Option<String> {
    #[cfg(test)]
    count_env_read(name);
    std::env::var(name).ok()
}

#[cfg(test)]
static ENV_READ_COUNTS: std::sync::Mutex<Vec<(&'static str, usize)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
fn count_env_read(name: &'static str) {
    if let Ok(mut counts) = ENV_READ_COUNTS.lock() {
        match counts.iter_mut().find(|(n, _)| *n == name) {
            Some((_, count)) => *count += 1,
            None => counts.push((name, 1)),
        }
    }
}

/// How many times `name` was actually read from the environment since the
/// last [`reset_env_read_counts`]. Test-only: the whole point of [`EnvKnob`]
/// is that this stays at most one per process.
#[cfg(test)]
pub(crate) fn env_read_count(name: &str) -> usize {
    ENV_READ_COUNTS
        .lock()
        .map(|counts| {
            counts
                .iter()
                .filter(|(n, _)| *n == name)
                .map(|(_, c)| *c)
                .sum()
        })
        .unwrap_or(0)
}

/// Clear the test-only environment read counts.
#[cfg(test)]
pub(crate) fn reset_env_read_counts() {
    if let Ok(mut counts) = ENV_READ_COUNTS.lock() {
        counts.clear();
    }
}

/// Serialize tests that reset or assert on the shared environment read
/// counts, so one test's reset cannot race another's assertion.
#[cfg(test)]
pub(crate) fn env_read_count_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The `GRIM_*` knobs read on dispatch paths, one latch each.
///
/// Every knob is declared exactly once so all read sites share one latch: the
/// environment is read once per process per knob, not once per site.
pub(crate) mod knobs {
    use super::EnvKnob;

    // Allocation diagnostics / policy.
    pub(crate) static GRIM_ALLOC_TRACE: EnvKnob = EnvKnob::new("GRIM_ALLOC_TRACE");
    pub(crate) static GRIM_ALLOC_AUDIT: EnvKnob = EnvKnob::new("GRIM_ALLOC_AUDIT");
    pub(crate) static GRIM_POISON_ALLOC: EnvKnob = EnvKnob::new("GRIM_POISON_ALLOC");
    pub(crate) static GRIM_ROUTE_COUNTERS: EnvKnob = EnvKnob::new("GRIM_ROUTE_COUNTERS");

    // Quantized dispatch switches.
    pub(crate) static GRIM_EAGER_Q81_CACHE: EnvKnob = EnvKnob::new("GRIM_EAGER_Q81_CACHE");
    pub(crate) static GRIM_KQUANT_DEQUANT_PREFILL: EnvKnob =
        EnvKnob::new("GRIM_KQUANT_DEQUANT_PREFILL");
    pub(crate) static GRIM_KQUANT_DEQUANT_PREFILL_GFX1200: EnvKnob =
        EnvKnob::new("GRIM_KQUANT_DEQUANT_PREFILL_GFX1200");
    pub(crate) static GRIM_Q6K_HEAD_Q81: EnvKnob = EnvKnob::new("GRIM_Q6K_HEAD_Q81");
    pub(crate) static GRIM_Q6K_HEAD_WMMA: EnvKnob = EnvKnob::new("GRIM_Q6K_HEAD_WMMA");
    pub(crate) static GRIM_Q6K_DOT4: EnvKnob = EnvKnob::new("GRIM_Q6K_DOT4");
    pub(crate) static GRIM_Q3K_DOT4: EnvKnob = EnvKnob::new("GRIM_Q3K_DOT4");
    pub(crate) static GRIM_IQ2XXS_DOT4: EnvKnob = EnvKnob::new("GRIM_IQ2XXS_DOT4");
    pub(crate) static GRIM_IQ2XS_DOT4: EnvKnob = EnvKnob::new("GRIM_IQ2XS_DOT4");
    pub(crate) static GRIM_IQ2S_DOT4: EnvKnob = EnvKnob::new("GRIM_IQ2S_DOT4");
    pub(crate) static GRIM_IQ3XXS_DOT4: EnvKnob = EnvKnob::new("GRIM_IQ3XXS_DOT4");
    pub(crate) static GRIM_IQ3S_DOT4: EnvKnob = EnvKnob::new("GRIM_IQ3S_DOT4");
    pub(crate) static GRIM_IQ4NL_DOT4: EnvKnob = EnvKnob::new("GRIM_IQ4NL_DOT4");
    pub(crate) static GRIM_IQ4XS_DOT4: EnvKnob = EnvKnob::new("GRIM_IQ4XS_DOT4");
    pub(crate) static GRIM_PQ2_F32ACT: EnvKnob = EnvKnob::new("GRIM_PQ2_F32ACT");
    pub(crate) static GRIM_FP16_ACT: EnvKnob = EnvKnob::new("GRIM_FP16_ACT");
    pub(crate) static GRIM_FP16_VERIFY: EnvKnob = EnvKnob::new("GRIM_FP16_VERIFY");
    pub(crate) static GRIM_WMMA_I8_DOUBLEK: EnvKnob = EnvKnob::new("GRIM_WMMA_I8_DOUBLEK");
    pub(crate) static GRIM_WMMA_W4A8: EnvKnob = EnvKnob::new("GRIM_WMMA_W4A8");
    pub(crate) static GRIM_WMMA_IQ_FAST: EnvKnob = EnvKnob::new("GRIM_WMMA_IQ_FAST");
    /// Default-off gate for the S2 zero-point factorized sudot4 Q2_0 GEMV.
    pub(crate) static GRIM_STRATA_S2_GEMV: EnvKnob = EnvKnob::new("GRIM_STRATA_S2_GEMV");
    pub(crate) static GRIM_PREFILL_DOT4_M_MAX: EnvKnob = EnvKnob::new("GRIM_PREFILL_DOT4_M_MAX");
    /// Default-off gate for the device-side QSA top-k select (WS2a T2.2).
    pub(crate) static GRIM_QSA_DEVICE_SELECT: EnvKnob = EnvKnob::new("GRIM_QSA_DEVICE_SELECT");

    // GEMM dispatch / diagnostics.
    pub(crate) static GRIM_GREY_RAVEN_PROLOGUE_V2: EnvKnob =
        EnvKnob::new("GRIM_GREY_RAVEN_PROLOGUE_V2");
    pub(crate) static GRIM_GREY_RAVEN_V3: EnvKnob = EnvKnob::new("GRIM_GREY_RAVEN_V3");
    pub(crate) static GRIM_GREY_RAVEN_V2: EnvKnob = EnvKnob::new("GRIM_GREY_RAVEN_V2");
    pub(crate) static GRIM_BIG_GEMM_TRACE: EnvKnob = EnvKnob::new("GRIM_BIG_GEMM_TRACE");
    pub(crate) static GRIM_QMM_TRACE: EnvKnob = EnvKnob::new("GRIM_QMM_TRACE");
    pub(crate) static GRIM_DEBUG_TOPLOGITS: EnvKnob = EnvKnob::new("GRIM_DEBUG_TOPLOGITS");
    pub(crate) static GRIM_SPARSE_PROBE: EnvKnob = EnvKnob::new("GRIM_SPARSE_PROBE");
    pub(crate) static GRIM_SPARSE_PROBE_MAX_CALLS: EnvKnob =
        EnvKnob::new("GRIM_SPARSE_PROBE_MAX_CALLS");

    // WhiteCrow / u4-lane cache.
    pub(crate) static GRIM_U4_TRACE: EnvKnob = EnvKnob::new("GRIM_U4_TRACE");
    pub(crate) static GRIM_U4_RESERVE_MB: EnvKnob = EnvKnob::new("GRIM_U4_RESERVE_MB");
    pub(crate) static GRIM_U4_REPLACE_SOURCE: EnvKnob = EnvKnob::new("GRIM_U4_REPLACE_SOURCE");
    pub(crate) static GRIM_OSTQUANT_CACHE: EnvKnob = EnvKnob::new("GRIM_OSTQUANT_CACHE");
    pub(crate) static GRIM_OSTQUANT_CACHE_DIR: EnvKnob = EnvKnob::new("GRIM_OSTQUANT_CACHE_DIR");
}

/// Process-latched `GRIM_ALLOC_TRACE` probe: any value (including empty)
/// enables the trace, exactly as the old `var_os(..).is_some()` did.
pub(crate) fn alloc_trace_enabled() -> bool {
    knobs::GRIM_ALLOC_TRACE.is_set()
}

/// Emit one `[ctx-trace]` line plus a forced backtrace when `target` is a context switch worth naming: the legacy TEMP-DIAG case (anything parking on ordinal 2) and - new in WI-M2 - any switch to a non-zero device while the prefill latch is up.
/// The thread id is recorded next to `prev` so cross-thread flips are obvious in the.
/// D1: pure decision + message format for `[ctx-trace]` lines, split out so
/// tests can pin the exact smoking-gun contract without capturing stderr or
/// mutating process env (`trace_on` stands in for `GRIM_ALLOC_TRACE`).
fn ctx_trace_line(
    site: &str,
    target: i32,
    prev: i32,
    latch_up: bool,
    trace_on: bool,
) -> Option<String> {
    if target != 2 && !(latch_up && target != 0) {
        return None;
    }
    if !trace_on {
        return None;
    }
    Some(format!(
        "[ctx-trace] {site} set({target}) prev={prev} prefill_latch={latch_up}"
    ))
}

fn emit_ctx_trace(site: &str, target: i32, prev: i32) {
    let Some(line) = ctx_trace_line(
        site,
        target,
        prev,
        prefill_in_flight(),
        alloc_trace_enabled(),
    ) else {
        return;
    };
    eprintln!("{line} tid={:?}", std::thread::current().id());
    eprintln!("{}", std::backtrace::Backtrace::force_capture());
}

/// The sanctioned raw-context setter. Every `hipSetDevice` call outside `DeviceGuard` (i.e.
///
/// The [`CUR_DEV`] cache is updated on success so a following [`DeviceGuard`]
/// fast path sees the true context. Without this the constructor's switch to
/// `ordinal` is invisible to the cache, and the next guard can skip a required
/// `hipSetDevice` - which is how a `gfx1201` module ended up loaded on the
/// `gfx1200` device and failed with HIP error 209.
pub fn raw_set_device(ordinal: i32) -> crate::HipErrorT {
    let mut prev: i32 = 0;
    unsafe {
        let _ = crate::device::handles::hipGetDevice(&mut prev);
    }
    let status = unsafe { crate::device::handles::hipSetDevice(ordinal) };
    if status == crate::hipSuccess {
        note_current_device(ordinal);
    }
    emit_ctx_trace("raw_set_device", ordinal, prev);
    status
}

// Test-only launch-seam stamps used by the WI-M3 context-drift gates: every kernel launch records (self_dev, ctx_dev)
// so a test can assert the launching thread was not parked on a foreign device.
// Thread-local so parallel tests running on other threads don't stomp each other's values.
#[cfg(test)]
thread_local! {
    static LAUNCH_SELF_STAMP: Cell<i32> = const { Cell::new(-1) };
    static LAUNCH_CTX_STAMP:  Cell<i32> = const { Cell::new(-1) };
}

#[cfg(test)]
pub(crate) fn stamp_launch_context(self_dev: i32, ctx_dev: i32) {
    LAUNCH_SELF_STAMP.with(|c| c.set(self_dev));
    LAUNCH_CTX_STAMP.with(|c| c.set(ctx_dev));
}

#[cfg(test)]
pub(crate) fn last_launch_context() -> (i32, i32) {
    (
        LAUNCH_SELF_STAMP.with(|c| c.get()),
        LAUNCH_CTX_STAMP.with(|c| c.get()),
    )
}

/// Query the device's real gfx target so JIT-compiled kernels always [see: `GRIM_GPU_TARGET`, `temp_env`, `hipDeviceProp_t`, `gcnArchName`]
pub fn detect_gpu_arch(device: i32) -> String {
    let mut buf = vec![0u8; 8192];
    unsafe {
        if hipGetDeviceProperties(buf.as_mut_ptr() as *mut c_void, device) == 0 {
            let mut i = 0;
            while i + 3 < buf.len() {
                if buf[i] == b'g' && buf[i + 1] == b'f' && buf[i + 2] == b'x' {
                    let start = i;
                    let mut end = start;
                    while end < buf.len() && buf[end] != 0 {
                        end += 1;
                    }
                    let s = std::str::from_utf8(&buf[start..end]).unwrap_or("");
                    let base: String = s
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric())
                        .collect();
                    if base.starts_with("gfx") {
                        return base;
                    }
                    i = end + 1;
                } else {
                    i += 1;
                }
            }
        }
    }
    gpu_target_arch()
}

/// Build `--offload-arch=<arch>` options string for AMD hipRTC.
pub fn gpu_target_flag(arch: &str) -> CString {
    CString::new(format!("--offload-arch={arch}")).expect("GRIM_GPU_TARGET contains interior NUL")
}

/// True for CDNA-class targets (gfx9xx, MI-series), where Matrix-FMA (MFMA) is Wave64-native.
/// RDNA (gfx10/11/12) uses Wave32 and Wave32-only WMMA, so forcing Wave64 there faults at runtime.
fn is_cdna(arch: &str) -> bool {
    arch.starts_with("gfx9")
}

/// Build compiler options list for AMD hipRTC based on detected hardware target `arch`.
/// [see: `gfx103x`, `gfx11xx`, `gfx12xx`, `gfx9xx`] Injects the ROCm include directory (`-I`) so that JIT-compiled HIP.
pub fn hiprtc_options_for_arch(arch: &str) -> Vec<CString> {
    let mut opts = vec![
        // rocWMMA 2.x targets C++17 (`inline constexpr`, nested namespace definitions, `namespace X::Y`), and its headers are pulled in by kernels on gfx11/gfx12 targets.
        // Other HIP kernels in this crate are a strict subset of C++17, so --std=c++17 is.
        #[allow(clippy::unwrap_used)]
        CString::new("--std=c++17").unwrap(),
    ];
    if is_cdna(arch) {
        // CDNA / MFMA is Wave64-native: do NOT force a wave size, let hipRTC
        // pick the 64-wide wavefront the Matrix-FMA path expects.
    } else {
        // RDNA2/3/4 (incl. gfx1036): these are Wave32-native and WMMA is Wave32-only.
    }
    opts.push(gpu_target_flag(arch));
    // HIPRTC does not search the ROCm include tree by default.
    // Add the discovered include directory so `<rocwmma/rocwmma.hpp>` and friends resolve at JIT-compile time.
    if let Some(include_dir) = crate::rocm_detect::rocm_include_dir() {
        let inc_flag = format!("-I{}", include_dir.display());
        if let Ok(c) = CString::new(inc_flag) {
            opts.push(c);
        }
    }
    opts
}

/// Build the canonical F32 native dtype used by every compute op in this crate.
pub fn dtype_f32() -> DType {
    DType {
        arith: ArithType::F32,
        storage: DTypeStorage::Native,
    }
}

/// Helper function to retrieve the size in bytes of a data type.
pub fn dtype_byte_size(dtype: &DType) -> usize {
    match dtype.arith {
        ArithType::F32 | ArithType::U32 => 4,
        ArithType::F16 | ArithType::BF16 => 2,
        ArithType::I64 => 8,
        ArithType::U8 => 1,
    }
}

/// Return the device ordinal that owns the allocation at `ptr`, queried via
/// `hipPointerGetAttributes`. Returns -1 on error (no valid device).
pub fn pointer_owning_device(ptr: *const std::ffi::c_void) -> i32 {
    use crate::device::handles::hipPointerGetAttributes;
    use std::mem::MaybeUninit;
    let mut attr = MaybeUninit::<crate::device::handles::HipPointerAttribute>::uninit();
    // SAFETY: attr points to valid uninit memory for HipPointerAttribute.
    // hipPointerGetAttributes safely accepts any pointer and returns non-success on invalid addresses.
    let code = unsafe { hipPointerGetAttributes(attr.as_mut_ptr(), ptr) };
    if code == crate::hipSuccess {
        // SAFETY: hipPointerGetAttributes returned hipSuccess, indicating attr was fully populated.
        unsafe { attr.assume_init() }.device
    } else {
        -1
    }
}

#[cfg(test)]
mod util_self_tests {
    use super::*;

    #[test]
    fn watchdog_arm_disarm_roundtrip() {
        // CPU-only: pin the arming contract Task 6.2 wires — the engine arms
        // after the first successful step and the timeout loop honors the flag.
        disarm_rocm_watchdog();
        assert!(!watchdog_armed());
        arm_rocm_watchdog();
        assert!(watchdog_armed());
        disarm_rocm_watchdog();
        assert!(!watchdog_armed());
    }

    /// T1.1/T1.2: a knob reads the environment once and keeps the first value.
    ///
    /// Uses private knobs on unique variable names so it neither depends on
    /// nor disturbs the process-wide latches.
    #[test]
    fn env_knob_latches_first_value_across_env_changes() {
        const ON: &str = "GRIM_TEST_ENV_LATCH_ON";
        let knob = EnvKnob::new(ON);
        temp_env::with_var(ON, Some("1"), || {
            assert_eq!(knob.get(), Ok("1"), "first read sees the variable");
            unsafe { std::env::remove_var(ON) };
            assert!(
                std::env::var_os(ON).is_none(),
                "the variable is really gone"
            );
            assert_eq!(
                knob.get(),
                Ok("1"),
                "latched on: removing it later must not disable"
            );
        });

        const OFF: &str = "GRIM_TEST_ENV_LATCH_OFF";
        let knob = EnvKnob::new(OFF);
        temp_env::with_var_unset(OFF, || {
            assert_eq!(knob.get(), Err(std::env::VarError::NotPresent));
            unsafe { std::env::set_var(OFF, "1") };
            assert_eq!(
                knob.get(),
                Err(std::env::VarError::NotPresent),
                "latched off: setting it later must not enable"
            );
        });
    }

    /// The counting env double: repeated reads through one knob touch the
    /// environment exactly once.
    #[test]
    fn env_knob_reads_the_environment_exactly_once() {
        let _count_lock = env_read_count_lock();
        const NAME: &str = "GRIM_TEST_ENV_READ_ONCE";
        let knob = EnvKnob::new(NAME);
        reset_env_read_counts();
        temp_env::with_var(NAME, Some("1"), || {
            for _ in 0..64 {
                assert_eq!(knob.get(), Ok("1"));
            }
        });
        assert_eq!(
            env_read_count(NAME),
            1,
            "64 reads through a latched knob must hit the environment once"
        );
    }

    /// The test-only override supersedes the latch and can be cleared, the
    /// same contract as the `GRIM_KERNEL_TIMES` override.
    #[test]
    fn env_knob_test_override_supersedes_the_latch() {
        const NAME: &str = "GRIM_TEST_ENV_OVERRIDE";
        let knob = EnvKnob::new(NAME);
        temp_env::with_var(NAME, Some("1"), || {
            knob.force_for_test(Some(false));
            assert_eq!(
                knob.get(),
                Err(std::env::VarError::NotPresent),
                "forced off wins over the environment"
            );
            knob.force_for_test(Some(true));
            assert_eq!(knob.get(), Ok("1"), "forced on wins");
            knob.force_for_test(None);
            assert_eq!(knob.get(), Ok("1"), "cleared: back on the latch");
        });
    }

    /// T1.3/T1.4: the per-launch progress body advances a relaxed counter and
    /// never touches the description lock unless the debug diagnostic is on.
    #[test]
    fn progress_counter_bumps_and_description_is_debug_only() {
        let seq = AtomicU64::new(0);
        let desc = std::sync::RwLock::new("idle");
        report_progress("op-a", &seq, &desc, false);
        report_progress("op-b", &seq, &desc, false);
        assert_eq!(
            seq.load(Ordering::Relaxed),
            2,
            "every report advances the counter"
        );
        assert_eq!(
            *desc.read().unwrap(),
            "idle",
            "the description must not be written when GRIM_DEBUG is off"
        );
        report_progress("op-c", &seq, &desc, true);
        assert_eq!(
            *desc.read().unwrap(),
            "op-c",
            "debug reports update the description"
        );
        assert_eq!(seq.load(Ordering::Relaxed), 3);
    }

    /// The watchdog timeout is a function of the progress sequence, not of a
    /// clock value stored by the launch path.
    #[test]
    fn watchdog_timeout_is_driven_by_ms_since_progress() {
        assert!(!watchdog_timed_out(0, 30_000));
        assert!(!watchdog_timed_out(30_000, 30_000));
        assert!(watchdog_timed_out(30_001, 30_000));
    }

    #[test]
    fn notify_model_loading_bytes_raises_floor() {
        // fetch_max semantics: a larger load never lowers the recorded floor.
        notify_model_loading_bytes(1);
        notify_model_loading_bytes(4 * 1024 * 1024 * 1024);
        assert!(LOADING_BYTES.load(Ordering::Acquire) >= 4 * 1024 * 1024 * 1024);
        LOADING_BYTES.store(0, Ordering::Release);
    }

    #[test]
    fn linear_launch_uses_default_block_of_256() {
        let (grid, block) = linear_launch(1024);
        assert_eq!(block.x, 256);
        assert_eq!(grid.x, 4);
        assert_eq!(grid.y, 1);
        assert_eq!(grid.z, 1);
    }

    #[test]
    fn linear_launch_rounds_grid_up() {
        let (grid, _) = linear_launch(257);
        assert_eq!(grid.x, 2); // (257 + 256 - 1) / 256
    }

    #[test]
    fn dtype_f32_returns_native_f32() {
        let d = dtype_f32();
        assert_eq!(d.arith, ArithType::F32);
        assert_eq!(d.storage, DTypeStorage::Native);
    }

    #[test]
    fn dtype_byte_size_matches_arith() {
        let f32_dt = dtype_f32();
        assert_eq!(dtype_byte_size(&f32_dt), 4);
        let f16_dt = DType {
            arith: ArithType::F16,
            storage: DTypeStorage::Native,
        };
        assert_eq!(dtype_byte_size(&f16_dt), 2);
        let bf16_dt = DType {
            arith: ArithType::BF16,
            storage: DTypeStorage::Native,
        };
        assert_eq!(dtype_byte_size(&bf16_dt), 2);
        let i64_dt = DType {
            arith: ArithType::I64,
            storage: DTypeStorage::Native,
        };
        assert_eq!(dtype_byte_size(&i64_dt), 8);
        let u8_dt = DType {
            arith: ArithType::U8,
            storage: DTypeStorage::Native,
        };
        assert_eq!(dtype_byte_size(&u8_dt), 1);
    }

    #[test]
    fn gpu_target_flag_contains_arch() {
        let flag = gpu_target_flag("gfx1036");
        let s = flag.into_string().expect("CString → String");
        assert_eq!(s, "--offload-arch=gfx1036");
    }

    #[test]
    fn rdna_does_not_pass_rejected_wavefront_flag() {
        let opts: Vec<String> = hiprtc_options_for_arch("gfx1036")
            .into_iter()
            .map(|c| c.into_string().unwrap())
            .collect();
        // hipRTC rejects `-mwavefrontsize32` with "unknown argument" (confirmed: hiprtcCompileProgram status 6 on ROCm 7.2 / gfx1036).
        // The flag is unnecessary: hipRTC derives wave size from the `--offload-arch=gfx1036` target automatically.
        assert!(
            !opts.iter().any(|o| o == "-mwavefrontsize32"),
            "RDNA must not pass -mwavefrontsize32 to hipRTC (rejected): {opts:?}"
        );
        assert!(
            !opts.iter().any(|o| o == "-mwavefrontsize64"),
            "RDNA must never force Wave64: {opts:?}"
        );
    }

    #[test]
    fn cdna_uses_native_wave_size() {
        let opts: Vec<String> = hiprtc_options_for_arch("gfx90a")
            .into_iter()
            .map(|c| c.into_string().unwrap())
            .collect();
        assert!(
            !opts.iter().any(|o| o.starts_with("-mwavefrontsize")),
            "CDNA (gfx90a) must leave wave size to native MFMA: {opts:?}"
        );
    }
}

#[cfg(test)]
mod ctx_trace_tests {
    use super::ctx_trace_line;

    /// D1: pin the smoking-gun contract — which switches emit `[ctx-trace]`
    /// and the exact line format. The legacy TEMP-DIAG case (ordinal 2)
    /// always fires; otherwise only under the prefill latch on non-zero
    /// targets; never without the trace flag. No stderr capture, no env
    /// mutation, no GPU needed.
    #[test]
    fn ctx_trace_line_decision_matrix() {
        // Ordinal 2 always fires when tracing is on.
        let line = ctx_trace_line("DeviceGuard", 2, 0, false, true).expect("ordinal 2 fires");
        assert!(line.starts_with("[ctx-trace] DeviceGuard set(2) prev=0"));
        assert!(line.ends_with("prefill_latch=false"));
        // Latch + non-zero target fires.
        assert!(ctx_trace_line("DeviceGuard", 1, 0, true, true).is_some());
        // Ordinary switches stay silent.
        assert!(ctx_trace_line("DeviceGuard", 0, 0, false, true).is_none());
        assert!(ctx_trace_line("DeviceGuard", 1, 0, false, true).is_none());
        // Flag off silences everything, including ordinal 2.
        assert!(ctx_trace_line("DeviceGuard", 2, 0, true, false).is_none());
    }
}

#[cfg(test)]
mod residency_tests {
    use super::*;

    /// Sequential: these tests share the GRIM_RESIDENCY_CHECK env var.
    #[test]
    fn residency_env_and_ord_semantics() {
        unsafe { std::env::set_var("GRIM_RESIDENCY_CHECK", "1") };
        assert!(residency_check_enabled());
        assert!(residency_check_ord("op", 1, 1).is_ok());
        assert!(residency_check_ord("op", 0, 0).is_ok());
        let err = residency_check_ord("attn: q", 0, 1).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("residency:"), "msg: {msg}");
        assert!(msg.contains("ord 0 != dispatch ord 1"), "msg: {msg}");
        assert!(msg.contains("attn: q"), "msg: {msg}");
        unsafe { std::env::set_var("GRIM_RESIDENCY_CHECK", "0") };
        assert!(!residency_check_enabled());
        assert!(residency_check_ord("op", 5, 1).is_ok());
    }

    /// Raw-pointer variant: the truth oracle for kernel args that are not
    /// storages (e.g. the devlen scalars buffer). Pure decision logic.
    #[test]
    fn raw_ptr_mismatch_semantics() {
        assert!(raw_ptr_mismatch_msg("op", 1, 1).is_none());
        let msg = raw_ptr_mismatch_msg("inkling2 devlen: scalars", 0, 1).unwrap();
        assert!(msg.contains("residency:"), "msg: {msg}");
        assert!(msg.contains("owning device 0"), "msg: {msg}");
        assert!(msg.contains("dispatch ord 1"), "msg: {msg}");
        // Unregistered address: distinct message, still a hard error.
        let msg = raw_ptr_mismatch_msg("op", -1, 1).unwrap();
        assert!(msg.contains("not a device allocation"), "msg: {msg}");
    }

    /// GPU truth check: `hipPointerGetAttributes` must report the allocation's
    /// real device, so cross-device pointers are named instead of faulting.
    #[test]
    #[ignore]
    fn raw_ptr_check_reports_owning_device() {
        if !crate::gpu_test_enabled() {
            eprintln!("[skipped: GRIM_GPU_TEST not set]");
            return;
        }
        unsafe { std::env::set_var("GRIM_RESIDENCY_CHECK", "1") };
        if crate::vram_info_detailed(1).2 == 0 {
            eprintln!("[skipped: needs 2 GPUs]");
            return;
        }
        use grim_tensor::CoreTensorOps;
        let dev1 = crate::RocmDevice::try_new(1).expect("dev1");
        let t = dev1
            .zeros(&grim_tensor::Shape::new(vec![8]), grim_tensor::DType::F32)
            .expect("alloc on dev1");
        let ptr = BackendStorage::device_ptr(t.as_ref()).expect("ptr");
        assert!(
            residency_check_raw_ptr("t", ptr, 1).is_ok(),
            "owning device must be accepted"
        );
        let err = residency_check_raw_ptr("t", ptr, 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("owning device 1"), "msg: {err}");
        // Null is always fine (optional kernel args).
        assert!(residency_check_raw_ptr("t", 0, 0).is_ok());
    }
}
