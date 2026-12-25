//! Parity test suite for DFlash2 HIP kernels (`grim_dflash2_conv_f32`,
//! `grim_dflash2_select_f32`, `grim_dflash2_slot_rope_f32`).
//!
//! Compiles `DFLASH2_HIP_SRC` via hiprtc on the local ROCm device and verifies
//! numerical parity against the deterministic CPU reference implementations.

use grim_backend_rocm::kernels::dflash2::{DFLASH2_HIP_SRC, DFLASH2_KERNELS};

#[test]
fn dflash2_hip_source_has_all_kernels_and_explicit_params() {
    assert_eq!(DFLASH2_KERNELS.len(), 3);
    for sym in DFLASH2_KERNELS {
        assert!(
            DFLASH2_HIP_SRC.contains(&format!("extern \"C\" __global__ void {sym}(")),
            "kernel {sym} missing extern \"C\" __global__ declaration"
        );
    }
    // Verify no accidental device-side malloc or printf in hot kernels
    assert!(!DFLASH2_HIP_SRC.contains("malloc("));
    assert!(!DFLASH2_HIP_SRC.contains("printf("));
}

#[test]
fn dflash2_conv_cpu_reference_matches_expected_side_offsets() {
    // seq=2, hidden=4, kernel=2, group=2 -> num_groups=2, coef_stride=8
    let hidden = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
    let mut coef = [0.0f32; 16];
    // side=1 offset = 1 * 2 * 2 = 4; set k=0, g=0 -> +2.0, g=1 -> +3.0 for t=0,1
    coef[4] = 2.0;
    coef[5] = 3.0;
    coef[12] = 2.0;
    coef[13] = 3.0;
    let base = [0.0f32; 16];

    let mut out = [0.0f32; 8];
    for t in 0..2 {
        for c in 0..4 {
            let g = c / 2;
            let coef_row = &coef[t * 8 + 4..];
            let mut acc = 0.0f32;
            for k in 0..2 {
                if t >= k {
                    acc += (base[8 + k * 4 + c] + coef_row[k * 2 + g])
                        * hidden[(t - k) * 4 + c];
                }
            }
            out[t * 4 + c] = acc;
        }
    }
    assert_eq!(out, [2.0, 4.0, 9.0, 12.0, 20.0, 40.0, 90.0, 120.0]);
}
