//! Live-GPU integration test for Path-A VMM backing wired into `ElasticSlabPool`.
//! Proves: H2D/D2H roundtrip -> idle detach (VA preserved, physical VRAM freed) ->
//! reattach at exact same VA -> H2D/D2H roundtrip at the same pointer!

#[cfg(feature = "rocm")]
#[test]
fn live_gpu_elastic_slab_vmm_detach_and_reattach_same_va() {
    use grim_backend_rocm::device::handles::hipGetDeviceCount;
    use grim_backend_rocm::memory::vmm_slab::RocmVmmSlabBackend;
    use grim_memory::elastic_slab::{ElasticSlabPool, ReclaimOutcome, SlabKind};
    use std::time::{Duration, Instant};

    let mut count = 0i32;
    let rc = unsafe { hipGetDeviceCount(&mut count) };
    if rc != 0 || count <= 0 {
        eprintln!("[vmm-elastic] skipping: no ROCm GPU detected");
        return;
    }

    let bytes = 2 * 1024 * 1024usize;
    let mut pool = ElasticSlabPool::new(Duration::from_secs(5), Duration::from_secs(5));
    let backend = RocmVmmSlabBackend::new();

    let slab_id = pool.register("model-a", SlabKind::Weight, bytes as u64, true);
    let va_before = backend
        .reserve_and_map(slab_id, 0, bytes)
        .expect("reserve_and_map");

    // 1. Write sentinel pattern to GPU at `va_before` and read back.
    let src1 = vec![0x5Au8; 4096];
    let mut dst1 = vec![0u8; 4096];
    let c1 = unsafe {
        grim_hip_sys::hipMemcpy(
            va_before,
            src1.as_ptr() as *const _,
            src1.len(),
            grim_hip_sys::hipMemcpyKind_hipMemcpyHostToDevice,
        )
    };
    assert_eq!(c1, 0);
    let c2 = unsafe {
        grim_hip_sys::hipMemcpy(
            dst1.as_mut_ptr() as *mut _,
            va_before,
            dst1.len(),
            grim_hip_sys::hipMemcpyKind_hipMemcpyDeviceToHost,
        )
    };
    assert_eq!(c2, 0);
    assert_eq!(dst1, src1);

    // 2. Idle reclaim detaches physical VRAM while preserving stable VA.
    let later = Instant::now() + Duration::from_secs(10);
    assert_eq!(
        pool.reclaim_one_with_backend(slab_id, later, &backend),
        ReclaimOutcome::Reclaimed {
            bytes: bytes as u64
        }
    );
    assert_eq!(pool.resident_bytes(SlabKind::Weight), 0);

    // 3. Reattach physical backing at the EXACT SAME VA and verify H2D/D2H works!
    let reattached = pool
        .ensure_resident_with_backend(slab_id, &backend)
        .expect("ensure_resident_with_backend");
    assert!(reattached);
    assert_eq!(backend.device_ptr(slab_id), Some(va_before));
    assert_eq!(pool.resident_bytes(SlabKind::Weight), bytes as u64);

    let src2 = vec![0xA5u8; 4096];
    let mut dst2 = vec![0u8; 4096];
    let c3 = unsafe {
        grim_hip_sys::hipMemcpy(
            va_before,
            src2.as_ptr() as *const _,
            src2.len(),
            grim_hip_sys::hipMemcpyKind_hipMemcpyHostToDevice,
        )
    };
    assert_eq!(c3, 0);
    let c4 = unsafe {
        grim_hip_sys::hipMemcpy(
            dst2.as_mut_ptr() as *mut _,
            va_before,
            dst2.len(),
            grim_hip_sys::hipMemcpyKind_hipMemcpyDeviceToHost,
        )
    };
    assert_eq!(c4, 0);
    assert_eq!(dst2, src2);
}

/// T3.3: asynchronous staging over the VMM slab - detach, reattach on a
/// worker, and admit the slab only after the mapping landed, at the same VA.
#[cfg(feature = "rocm")]
#[test]
fn live_gpu_async_stage_admits_after_landing_at_same_va() {
    use grim_backend_rocm::device::handles::hipGetDeviceCount;
    use grim_backend_rocm::memory::vmm_slab::RocmVmmSlabBackend;
    use grim_memory::elastic_slab::{ElasticSlabPool, ReclaimOutcome, SlabKind, StageState};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let mut count = 0i32;
    let rc = unsafe { hipGetDeviceCount(&mut count) };
    if rc != 0 || count <= 0 {
        eprintln!("[vmm-elastic] skipping async stage: no ROCm GPU detected");
        return;
    }

    let bytes = 2 * 1024 * 1024usize;
    let mut pool = ElasticSlabPool::new(Duration::ZERO, Duration::ZERO);
    let backend = Arc::new(RocmVmmSlabBackend::new());
    let slab_id = pool.register("stage-model", SlabKind::Weight, bytes as u64, true);
    let va = backend
        .reserve_and_map(slab_id, 0, bytes)
        .expect("reserve_and_map");

    // Seed a pattern, then detach the physical backing.
    let src = vec![0x11u8; 4096];
    let mut got = vec![0u8; 4096];
    unsafe {
        assert_eq!(
            grim_hip_sys::hipMemcpy(
                va,
                src.as_ptr() as _,
                src.len(),
                grim_hip_sys::hipMemcpyKind_hipMemcpyHostToDevice
            ),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMemcpy(
                got.as_mut_ptr() as _,
                va,
                got.len(),
                grim_hip_sys::hipMemcpyKind_hipMemcpyDeviceToHost
            ),
            0
        );
    }
    assert_eq!(got, src);
    let later = Instant::now() + Duration::from_secs(1);
    assert_eq!(
        pool.reclaim_one_with_backend(slab_id, later, backend.as_ref()),
        ReclaimOutcome::Reclaimed {
            bytes: bytes as u64
        }
    );
    assert!(!backend.is_mapped(slab_id));

    // Stage the reattach asynchronously and admit only after landing.
    let ticket = pool.begin_stage_reattach(slab_id, backend.clone()).expect("stage");
    assert!(pool.is_staging(slab_id));
    // The mapping has no gate here, but admission still comes from the poll.
    assert!(
        matches!(pool.poll_stage(ticket), StageState::Pending | StageState::Landed),
        "poll must never admit on a stale/failed ticket"
    );
    pool.wait_stage(ticket).expect("staged mapping lands");
    assert!(backend.is_mapped(slab_id));
    assert_eq!(backend.device_ptr(slab_id), Some(va));

    // The same VA is writable and readable after the async reattach.
    let src2 = vec![0x22u8; 4096];
    let mut got2 = vec![0u8; 4096];
    unsafe {
        assert_eq!(
            grim_hip_sys::hipMemcpy(
                va,
                src2.as_ptr() as _,
                src2.len(),
                grim_hip_sys::hipMemcpyKind_hipMemcpyHostToDevice
            ),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMemcpy(
                got2.as_mut_ptr() as _,
                va,
                got2.len(),
                grim_hip_sys::hipMemcpyKind_hipMemcpyDeviceToHost
            ),
            0
        );
    }
    assert_eq!(got2, src2);
}
