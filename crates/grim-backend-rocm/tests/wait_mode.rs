//! TDD tests for WS-2: Centralized Auto-Detecting GPU Completion-Wait Policy (`WaitMode`).
//! Pure policy & poll-loop tests run on CPU-only CI; hardware HIP test is feature + device guarded.

use grim_backend_rocm::wait_mode::{
    DEFAULT_COMPLETION_SPIN_NS, WaitMode, auto_detect_wait_mode, global_wait_mode,
    poll_until_ready, set_global_wait_mode,
};

#[test]
fn auto_detect_blocking_on_cpu_offload() {
    let mode = auto_detect_wait_mode(true, 16, None, None);
    assert_eq!(mode, WaitMode::Blocking);
}

#[test]
fn auto_detect_blocking_on_four_or_fewer_cores() {
    assert_eq!(
        auto_detect_wait_mode(false, 4, None, None),
        WaitMode::Blocking
    );
    assert_eq!(
        auto_detect_wait_mode(false, 2, None, None),
        WaitMode::Blocking
    );
}

#[test]
fn auto_detect_active_on_pure_gpu_many_cores() {
    let mode = auto_detect_wait_mode(false, 8, None, None);
    assert_eq!(
        mode,
        WaitMode::Active {
            spin_ns: DEFAULT_COMPLETION_SPIN_NS
        }
    );
}

#[test]
fn env_overrides_honor_active_blocking_legacy_and_spin_ns() {
    assert_eq!(
        auto_detect_wait_mode(false, 16, Some("blocking"), None),
        WaitMode::Blocking
    );
    assert_eq!(
        auto_detect_wait_mode(true, 2, Some("active"), Some("5000000")),
        WaitMode::Active { spin_ns: 5_000_000 }
    );
    assert_eq!(
        auto_detect_wait_mode(false, 16, Some("legacy"), None),
        WaitMode::Legacy
    );
    // Garbage override falls back cleanly to auto-detect.
    assert_eq!(
        auto_detect_wait_mode(true, 8, Some("not_a_mode"), None),
        WaitMode::Blocking
    );
}

#[test]
fn global_wait_mode_roundtrips_all_variants() {
    let prev = global_wait_mode();
    set_global_wait_mode(WaitMode::Blocking);
    assert_eq!(global_wait_mode(), WaitMode::Blocking);
    set_global_wait_mode(WaitMode::Active { spin_ns: 2_500_000 });
    assert_eq!(global_wait_mode(), WaitMode::Active { spin_ns: 2_500_000 });
    set_global_wait_mode(WaitMode::Legacy);
    assert_eq!(global_wait_mode(), WaitMode::Legacy);
    set_global_wait_mode(prev);
}

#[test]
fn bounded_poll_state_machine_exits_on_ready_or_falls_back_to_block() {
    // Ready on 3rd poll -> never invokes blocking fallback.
    let mut polls = 0usize;
    let mut blocked = false;
    let rc = poll_until_ready(
        10_000_000,
        || {
            polls += 1;
            if polls >= 3 { 0 } else { 600 } // 0 = hipSuccess, 600 = hipErrorNotReady
        },
        || {
            blocked = true;
            0
        },
    );
    assert_eq!(rc, 0);
    assert_eq!(polls, 3);
    assert!(!blocked);

    // Zero spin budget -> invokes blocking fallback immediately.
    let mut blocked2 = false;
    let rc2 = poll_until_ready(
        0,
        || 600,
        || {
            blocked2 = true;
            0
        },
    );
    assert_eq!(rc2, 0);
    assert!(blocked2);
}

#[test]
fn seeded_property_poll_never_hangs_over_1000_trials() {
    let mut state: u64 = 0x5EED_9A17_0000_0002;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..1_000 {
        let ready_at = (next_u64() % 5) as usize;
        let spin_ns = if next_u64() % 2 == 0 { 0 } else { 1_000 };
        let mut polls = 0usize;
        let rc = poll_until_ready(
            spin_ns,
            || {
                polls += 1;
                if polls > ready_at { 0 } else { 600 }
            },
            || 0,
        );
        assert_eq!(rc, 0);
    }
}

#[cfg(feature = "rocm")]
#[test]
fn hardware_hip_stream_synchronize_succeeds_in_all_wait_modes() {
    use grim_backend_rocm::device::handles::{
        hipGetDeviceCount, hipStreamCreateWithFlags, hipStreamDestroy, hipStreamSynchronize,
    };

    let mut count = 0i32;
    let rc = unsafe { hipGetDeviceCount(&mut count) };
    if rc != 0 || count <= 0 {
        eprintln!(
            "[ws2-gpu] skipping hardware test: no ROCm GPU detected (rc={rc}, count={count})"
        );
        return;
    }

    let mut stream: *mut std::ffi::c_void = std::ptr::null_mut();
    let crc = unsafe { hipStreamCreateWithFlags(&mut stream, 0, 0) };
    assert_eq!(crc, 0, "hipStreamCreateWithPriority failed: {crc}");
    assert!(!stream.is_null());

    let prev = global_wait_mode();
    for mode in [
        WaitMode::Legacy,
        WaitMode::Blocking,
        WaitMode::Active { spin_ns: 1_000_000 },
    ] {
        set_global_wait_mode(mode);
        let src = unsafe { hipStreamSynchronize(stream) };
        assert_eq!(src, 0, "hipStreamSynchronize failed under {mode:?}: {src}");
    }
    set_global_wait_mode(prev);
    let _ = unsafe { hipStreamDestroy(stream) };
}
