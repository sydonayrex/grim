//! Oracle for the Strata S2 zero-point factorized `sudot4` Q2_0 x Q8_0 GEMV
//! (`grim_dot4_q2_0_s2_fast_gemv`).
//!
//! The fast kernel replaces 32 scalar `(code - 1) * qy` steps per 32-weight
//! half-block with 8 x `V_DOT4_I32_IU8`: 4 dots against the packed 2-bit codes
//! plus 4 dots against a ones operand for `sum(qy)`, then subtracts. All of it
//! is integer arithmetic, so the only float ops are the same `d1 * (float)x`
//! and `d0 * sumi` the scalar kernel performs, in the same order. This test
//! mirrors BOTH kernels on the host over full 64-weight Q2_0 blocks (two Q8_0
//! activation halves) and demands bit-identical f32 results.

use grim_backend_rocm::kernels::dot_gemv::KERNEL_SOURCE;

/// `V_DOT4_I32_IU8` with signed x signed bytes, as `grim_sdot4` selects on
/// RDNA3/4.
fn sdot4(a: u32, b: u32, c: i32) -> i32 {
    let mut acc = c;
    for lane in 0..4 {
        let ab = ((a >> (8 * lane)) & 0xFF) as u8 as i8 as i32;
        let bb = ((b >> (8 * lane)) & 0xFF) as u8 as i8 as i32;
        acc += ab * bb;
    }
    acc
}

/// Host mirror of `grim_dot4_q2_0_q80_gemv` (scalar reference).
fn scalar_block(d0: f32, d1: [f32; 2], qs: &[u8; 16], qy: &[i8; 64]) -> f32 {
    let mut sumi = 0.0f32;
    for half in 0..2 {
        let mut sumi_block = 0i32;
        for b in 0..8 {
            let byte = qs[half * 8 + b];
            for p in 0..4 {
                sumi_block +=
                    (((byte >> (2 * p)) & 3) as i32 - 1) * (qy[half * 32 + b * 4 + p] as i32);
            }
        }
        sumi += d1[half] * (sumi_block as f32);
    }
    d0 * sumi
}

/// Host mirror of `grim_dot4_q2_0_s2_fast_gemv` (zero-point factorized).
fn factorized_block(d0: f32, d1: [f32; 2], qs: &[u8; 16], qy: &[i8; 64]) -> f32 {
    let mut half_acc = 0.0f32;
    for half in 0..2 {
        let mut act_t = [[0u32; 4]; 2];
        let mut sum_qy = 0i32;
        for g in 0..2 {
            for p in 0..4 {
                let mut packed = 0u32;
                for b in 0..4 {
                    packed |= (qy[half * 32 + g * 16 + b * 4 + p] as u8 as u32) << (8 * b);
                }
                act_t[g][p] = packed;
                sum_qy = sdot4(packed, 0x0101_0101, sum_qy);
            }
        }
        let mut dot_u = 0i32;
        for g in 0..2 {
            let w = u32::from_le_bytes([
                qs[half * 8 + g * 4],
                qs[half * 8 + g * 4 + 1],
                qs[half * 8 + g * 4 + 2],
                qs[half * 8 + g * 4 + 3],
            ]);
            for p in 0..4 {
                dot_u = sdot4(act_t[g][p], (w >> (2 * p)) & 0x0303_0303, dot_u);
            }
        }
        half_acc += d1[half] * ((dot_u - sum_qy) as f32);
    }
    d0 * half_acc
}

#[test]
fn strata_oracle_s2_zero_point_factorization_is_bit_exact_with_scalar_gemv() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng
    };
    for trial in 0..2048 {
        let mut qs = [0u8; 16];
        for b in &mut qs {
            *b = (next() >> 32) as u8;
        }
        let mut qy = [0i8; 64];
        for a in &mut qy {
            *a = (next() >> 32) as i8;
        }
        let d0 = ((next() >> 40) as f32) / 16_777_216.0 - 0.5;
        let d1 = [
            ((next() >> 40) as f32) / 16_777_216.0 - 0.25,
            ((next() >> 40) as f32) / 16_777_216.0 + 0.125,
        ];
        let want = scalar_block(d0, d1, &qs, &qy);
        let got = factorized_block(d0, d1, &qs, &qy);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "trial {trial}: factorized {got} != scalar {want}"
        );
    }
}

#[test]
fn strata_oracle_s2_sum_qy_uses_precomputed_activation_header_sum() {
    // sum(qy) via 8 dots against 0x01010101 (the Q8_1 header-shortcut shape).
    let qy: [i8; 32] = std::array::from_fn(|i| ((i as i32 * 37 + 11) % 255 - 127) as i8);
    let mut via_dot = 0i32;
    for g in 0..2 {
        for p in 0..4 {
            let mut pk = 0u32;
            for b in 0..4 {
                pk |= (qy[g * 16 + b * 4 + p] as u8 as u32) << (8 * b);
            }
            via_dot = sdot4(pk, 0x0101_0101, via_dot);
        }
    }
    let direct: i32 = qy.iter().map(|&x| x as i32).sum();
    assert_eq!(via_dot, direct);
}

#[test]
fn dot_gemv_source_contains_strata_s2_fast_kernel() {
    assert!(KERNEL_SOURCE.contains("grim_dot4_q2_0_s2_fast_gemv"));
}
