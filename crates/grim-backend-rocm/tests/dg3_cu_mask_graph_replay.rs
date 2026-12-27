//! DG-3 Live-GPU Test: Capture and replay a HIP graph on a decode `CuMask` stream
//! concurrently with work on the disjoint prefill `CuMask` stream -> 0-ULP output parity.

#[cfg(feature = "rocm")]
#[test]
fn dg3_cu_mask_decode_graph_replays_concurrently_with_prefill_stream() {
    use grim_backend_rocm::cu_mask::CuMask;
    use grim_backend_rocm::device::handles::{
        hipGetDeviceCount, hipStreamDestroy, hipStreamSynchronize,
    };
    use std::ffi::c_void;

    let mut count = 0i32;
    if unsafe { hipGetDeviceCount(&mut count) } != 0 || count <= 0 {
        return;
    }

    let (dec_mask, pref_mask) = CuMask::split_decode_prefill(32, 0.25);
    assert!(dec_mask.is_disjoint(&pref_mask));
    let s_dec = dec_mask.create_hip_stream().expect("decode CU stream");
    let s_pref = pref_mask.create_hip_stream().expect("prefill CU stream");

    let mut d_src: *mut c_void = std::ptr::null_mut();
    let mut d_dst: *mut c_void = std::ptr::null_mut();
    let mut d_pref: *mut c_void = std::ptr::null_mut();
    unsafe {
        let h2d = grim_hip_sys::hipMemcpyHostToDevice;
        let d2h = grim_hip_sys::hipMemcpyDeviceToHost;
        let d2d = grim_hip_sys::hipMemcpyDeviceToDevice;
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_src, 4096), 0);
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_dst, 4096), 0);
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_pref, 4096), 0);

        let pat = vec![0x7Eu8; 4096];
        assert_eq!(
            grim_hip_sys::hipMemcpy(d_src, pat.as_ptr() as _, 4096, h2d),
            0
        );

        // Capture decode graph on `s_dec`
        assert_eq!(
            grim_hip_sys::hipStreamBeginCapture(
                s_dec as _,
                grim_hip_sys::hipStreamCaptureModeThreadLocal
            ),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMemcpyAsync(d_dst, d_src, 4096, d2d, s_dec as _),
            0
        );
        let mut graph: grim_hip_sys::hipGraph_t = std::ptr::null_mut();
        assert_eq!(grim_hip_sys::hipStreamEndCapture(s_dec as _, &mut graph), 0);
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

        // Launch decode graph on `s_dec` concurrently with prefill copy on `s_pref`
        assert_eq!(grim_hip_sys::hipGraphLaunch(exec, s_dec as _), 0);
        assert_eq!(
            grim_hip_sys::hipMemcpyAsync(d_pref, d_src, 4096, d2d, s_pref as _),
            0
        );
        assert_eq!(hipStreamSynchronize(s_dec), 0);
        assert_eq!(hipStreamSynchronize(s_pref), 0);

        let mut out = vec![0u8; 4096];
        assert_eq!(
            grim_hip_sys::hipMemcpy(out.as_mut_ptr() as _, d_dst, 4096, d2h),
            0
        );
        assert_eq!(out, pat);

        let _ = grim_hip_sys::hipGraphExecDestroy(exec);
        let _ = grim_hip_sys::hipGraphDestroy(graph);
        let _ = grim_hip_sys::hipFree(d_src);
        let _ = grim_hip_sys::hipFree(d_dst);
        let _ = grim_hip_sys::hipFree(d_pref);
        let _ = hipStreamDestroy(s_dec);
        let _ = hipStreamDestroy(s_pref);
    }
}
