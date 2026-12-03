//! Tests for hrx P1.2b CU-subset compute queues (`CuMask` + live-GPU `hipExtStreamCreateWithCUMask`).

use grim_backend_rocm::cu_mask::CuMask;

#[test]
fn split_decode_prefill_is_disjoint_and_covers_all_cus() {
    for total in [2usize, 16, 32, 60, 64, 96, 128] {
        let (dec, pref) = CuMask::split_decode_prefill(total, 0.25);
        assert!(dec.is_disjoint(&pref), "decode/prefill masks must be disjoint");
        assert_eq!(dec.enabled_count() + pref.enabled_count(), total);
        assert!(dec.enabled_count() >= 1);
        assert!(pref.enabled_count() >= 1);
    }
}

#[cfg(feature = "rocm")]
#[test]
fn live_gpu_cu_mask_stream_create_and_sync() {
    use grim_backend_rocm::device::handles::{
        hipGetDeviceCount, hipStreamDestroy, hipStreamSynchronize,
    };
    let mut count = 0i32;
    let rc = unsafe { hipGetDeviceCount(&mut count) };
    if rc != 0 || count <= 0 {
        return;
    }
    let (dec_mask, pref_mask) = CuMask::split_decode_prefill(32, 0.25);
    let s_dec = dec_mask.create_hip_stream().expect("create decode CU-mask stream");
    let s_pref = pref_mask.create_hip_stream().expect("create prefill CU-mask stream");
    assert_eq!(unsafe { hipStreamSynchronize(s_dec) }, 0);
    assert_eq!(unsafe { hipStreamSynchronize(s_pref) }, 0);
    let _ = unsafe { hipStreamDestroy(s_dec) };
    let _ = unsafe { hipStreamDestroy(s_pref) };
}
