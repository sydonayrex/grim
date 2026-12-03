//! WS-2: Centralized auto-detecting GPU completion-wait policy (`WaitMode`).
//!
//! Resolves Conflict #3: automatically selects `Blocking` when CPU host offload
//! or `<= 4` host cores are present, and `Active { spin_ns }` on pure-GPU hosts
//! with spare cores. Rollback switch: `GRIM_WAIT_MODE=legacy`.

use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{Duration, Instant};

/// Default active-spin budget (10 ms) before falling back to blocking event wait.
pub const DEFAULT_COMPLETION_SPIN_NS: u64 = 10_000_000;

/// Sentinel stored in `GLOBAL_WAIT_SPIN_NS` for `WaitMode::Legacy`.
const SENTINEL_LEGACY: i64 = -1;

/// Completion-wait policy for HIP stream synchronization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitMode {
    /// Poll `hipStreamQuery` up to `spin_ns` nanoseconds, then fall back to blocking wait.
    Active { spin_ns: u64 },
    /// Zero-spin blocking synchronization (`hipEventBlockingSync`).
    Blocking,
    /// Rollback path: direct `ffi::hipStreamSynchronize`.
    Legacy,
}

static GLOBAL_WAIT_SPIN_NS: AtomicI64 = AtomicI64::new(SENTINEL_LEGACY);

/// Pure policy resolver (unit-testable without mutating process env).
pub fn auto_detect_wait_mode(
    has_cpu_offload: bool,
    host_cores: usize,
    mode_override: Option<&str>,
    spin_ns_override: Option<&str>,
) -> WaitMode {
    let spin_ns = spin_ns_override
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_COMPLETION_SPIN_NS);

    if let Some(raw) = mode_override {
        match raw.trim().to_ascii_lowercase().as_str() {
            "active" => {
                return if spin_ns == 0 {
                    WaitMode::Blocking
                } else {
                    WaitMode::Active { spin_ns }
                };
            }
            "blocking" => return WaitMode::Blocking,
            "legacy" => return WaitMode::Legacy,
            _ => {}
        }
    }

    if has_cpu_offload || host_cores <= 4 {
        WaitMode::Blocking
    } else if spin_ns == 0 {
        WaitMode::Blocking
    } else {
        WaitMode::Active { spin_ns }
    }
}

/// Auto-detect `WaitMode` from process environment and host hardware.
pub fn auto_detect_from_env(has_cpu_offload: bool) -> WaitMode {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mode_env = std::env::var("GRIM_WAIT_MODE").ok();
    let spin_env = std::env::var("GRIM_COMPLETION_SPIN_NS").ok();
    auto_detect_wait_mode(
        has_cpu_offload,
        cores,
        mode_env.as_deref(),
        spin_env.as_deref(),
    )
}

/// Set the process-wide ROCm stream-wait policy.
pub fn set_global_wait_mode(mode: WaitMode) {
    let encoded = match mode {
        WaitMode::Legacy => SENTINEL_LEGACY,
        WaitMode::Blocking => 0,
        WaitMode::Active { spin_ns } => {
            if spin_ns == 0 {
                0
            } else {
                spin_ns.min(i64::MAX as u64) as i64
            }
        }
    };
    GLOBAL_WAIT_SPIN_NS.store(encoded, Ordering::Relaxed);
}

/// Read the current process-wide ROCm stream-wait policy.
pub fn global_wait_mode() -> WaitMode {
    match GLOBAL_WAIT_SPIN_NS.load(Ordering::Relaxed) {
        v if v < 0 => WaitMode::Legacy,
        0 => WaitMode::Blocking,
        v => WaitMode::Active { spin_ns: v as u64 },
    }
}

/// Generic bounded-poll state machine (pure CPU, unit-testable with mocks).
///
/// Calls `query()` (`0` = ready, `600` = `hipErrorNotReady`, other = error).
/// If `spin_ns == 0` or the budget expires while still not ready, invokes `block_wait()`.
pub fn poll_until_ready<Q, B>(spin_ns: u64, mut query: Q, mut block_wait: B) -> i32
where
    Q: FnMut() -> i32,
    B: FnMut() -> i32,
{
    const HIP_SUCCESS: i32 = 0;
    const HIP_ERROR_NOT_READY: i32 = 600;

    if spin_ns == 0 {
        return block_wait();
    }

    let deadline = Instant::now() + Duration::from_nanos(spin_ns);
    loop {
        let rc = query();
        if rc == HIP_SUCCESS || rc != HIP_ERROR_NOT_READY {
            return rc;
        }
        if Instant::now() >= deadline {
            return block_wait();
        }
        std::hint::spin_loop();
    }
}
