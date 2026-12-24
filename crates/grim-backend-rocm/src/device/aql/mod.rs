//! Direct KFD/AQL submission prototype (default-off).
//!
//! The HIP path stays the default. This module is the native alternative:
//! grim owns an AQL queue on `/dev/kfd` and publishes dispatch packets itself,
//! without ROCr or HIP on the submission path.
//!
//! `GRIM_AQL_SUBMIT=1` enables the path. Any failure is counted and logged
//! once, and the caller falls back to HIP explicitly - never silently.

pub mod abi;
#[cfg(target_os = "linux")]
pub mod bridge;
#[cfg(target_os = "linux")]
pub mod dispatch;
pub mod hsaco;
#[cfg(target_os = "linux")]
pub mod kfd;
pub mod packet;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Test-only override for the latched `GRIM_AQL_SUBMIT` probe.
/// `-1` means "use the latch"; `0`/`1` force off/on.
#[cfg(test)]
pub static AQL_SUBMIT_TEST_OVERRIDE: std::sync::atomic::AtomicI8 =
    std::sync::atomic::AtomicI8::new(-1);

/// Process-latched `GRIM_AQL_SUBMIT` probe.
pub fn aql_submit_enabled() -> bool {
    #[cfg(test)]
    match AQL_SUBMIT_TEST_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        // Set and not an explicit off value enables the path.
        matches!(
            std::env::var("GRIM_AQL_SUBMIT").ok().as_deref(),
            Some(v) if !matches!(v, "0" | "false" | "off" | "False" | "OFF")
        )
    })
}

/// Native dispatches published through the AQL queue.
static AQL_DISPATCHES: AtomicU64 = AtomicU64::new(0);
/// Launches that requested AQL but fell back to HIP (always with a reason).
static AQL_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Record one successful native dispatch.
pub fn record_aql_dispatch() {
    AQL_DISPATCHES.fetch_add(1, Ordering::Relaxed);
}

/// Record one explicit fallback to HIP.
pub fn record_aql_fallback() {
    AQL_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// `(dispatches, fallbacks)` since process start.
pub fn aql_counters() -> (u64, u64) {
    (
        AQL_DISPATCHES.load(Ordering::Relaxed),
        AQL_FALLBACKS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_accumulate() {
        let (dispatches, fallbacks) = aql_counters();
        record_aql_dispatch();
        record_aql_fallback();
        let (d2, f2) = aql_counters();
        assert_eq!(d2, dispatches + 1);
        assert_eq!(f2, fallbacks + 1);
    }
}
