//! DG-1 Live-GPU Test: Capture a HIP graph reading packed KV5 weights from a
//! `RocmVmmSlabBackend` stable VA -> `ElasticSlabPool::reclaim_one_with_backend`
//! (unmaps + frees physical VRAM) -> `ensure_resident_with_backend` (remaps new physical
//! handle at the EXACT SAME VA) -> reload data -> replay the SAME `hipGraphExec_t`
//! with ZERO re-capture and 0-ULP output parity!

#[cfg(feature = "rocm")]
#[test]
fn dg1_vmm_detach_reattach_replays_same_hip_graph_with_zero_recapture() {
    use grim_backend_rocm::device::handles::{
        hipGetDeviceCount, hipStreamCreateWithFlags, hipStreamDestroy, hipStreamSynchronize,
    };
    use grim_backend_rocm::memory::vmm_slab::RocmVmmSlabBackend;
    use grim_memory::elastic_slab::{ElasticSlabPool, ReclaimOutcome, SlabKind};
    use std::ffi::c_void;
    use std::time::{Duration, Instant};

    let mut count = 0i32;
    if unsafe { hipGetDeviceCount(&mut count) } != 0 || count <= 0 {
        return;
    }

    let bytes = 2 * 1024 * 1024usize;
    let mut pool = ElasticSlabPool::new(Duration::from_secs(5), Duration::from_secs(5));
    let backend = RocmVmmSlabBackend::new();
    let slab_id = pool.register("dg1-model", SlabKind::Weight, bytes as u64, true);
    let vmm_va = backend
        .reserve_and_map(slab_id, 0, bytes)
        .expect("reserve_and_map");

    let mut d_dst: *mut c_void = std::ptr::null_mut();
    let mut stream: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_dst, 4096), 0);
        assert_eq!(hipStreamCreateWithFlags(&mut stream, 0, 0), 0);

        let h2d = grim_hip_sys::hipMemcpyHostToDevice;
        let d2h = grim_hip_sys::hipMemcpyDeviceToHost;
        let d2d = grim_hip_sys::hipMemcpyDeviceToDevice;

        // 1. Capture HIP graph once reading from `vmm_va` -> `d_dst`.
        assert_eq!(
            grim_hip_sys::hipStreamBeginCapture(
                stream as _,
                grim_hip_sys::hipStreamCaptureModeThreadLocal
            ),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMemcpyAsync(d_dst, vmm_va, 4096, d2d, stream as _),
            0
        );
        let mut graph: grim_hip_sys::hipGraph_t = std::ptr::null_mut();
        assert_eq!(
            grim_hip_sys::hipStreamEndCapture(stream as _, &mut graph),
            0
        );
        let mut exec: grim_hip_sys::hipGraphExec_t = std::ptr::null_mut();
        assert_eq!(
            grim_hip_sys::hipGraphInstantiate(
                &mut exec,
                graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0
            ),
            0
        );

        // 2. First replay with pattern 0x33
        let p1 = vec![0x33u8; 4096];
        let mut out1 = vec![0u8; 4096];
        assert_eq!(
            grim_hip_sys::hipMemcpy(vmm_va, p1.as_ptr() as _, 4096, h2d),
            0
        );
        assert_eq!(grim_hip_sys::hipGraphLaunch(exec, stream as _), 0);
        assert_eq!(hipStreamSynchronize(stream), 0);
        assert_eq!(
            grim_hip_sys::hipMemcpy(out1.as_mut_ptr() as _, d_dst, 4096, d2h),
            0
        );
        assert_eq!(out1, p1);

        // 3. Idle reclaim -> detaches physical VRAM while VA stays fixed!
        let later = Instant::now() + Duration::from_secs(10);
        assert_eq!(
            pool.reclaim_one_with_backend(slab_id, later, &backend),
            ReclaimOutcome::Reclaimed {
                bytes: bytes as u64
            }
        );

        // 4. Reattach fresh physical VRAM at the EXACT SAME VA -> replay SAME `exec` (0 re-captures!)
        assert!(
            pool.ensure_resident_with_backend(slab_id, &backend)
                .expect("reattach")
        );
        assert_eq!(backend.device_ptr(slab_id), Some(vmm_va));
        let p2 = vec![0xCCu8; 4096];
        let mut out2 = vec![0u8; 4096];
        assert_eq!(
            grim_hip_sys::hipMemcpy(vmm_va, p2.as_ptr() as _, 4096, h2d),
            0
        );
        assert_eq!(grim_hip_sys::hipGraphLaunch(exec, stream as _), 0);
        assert_eq!(hipStreamSynchronize(stream), 0);
        assert_eq!(
            grim_hip_sys::hipMemcpy(out2.as_mut_ptr() as _, d_dst, 4096, d2h),
            0
        );
        assert_eq!(out2, p2);

        let _ = grim_hip_sys::hipGraphExecDestroy(exec);
        let _ = grim_hip_sys::hipGraphDestroy(graph);
        let _ = grim_hip_sys::hipFree(d_dst);
        let _ = hipStreamDestroy(stream);
    }
}
