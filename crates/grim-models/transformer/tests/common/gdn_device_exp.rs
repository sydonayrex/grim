//! Bit-exact host twin of the device GDN/SiLU/RMSNorm arithmetic.
//!
//! The production GDN kernel (`grim_kda_gated_delta_rule_batched`,
//! `grim_sigmoid`, `grim_rms_norm`) uses `grim_portable_expf` and
//! `#pragma clang fp contract(off)` so HIPRTC and Rust libm produce the same
//! f32 bits. This module mirrors those operations in Rust, including the
//! 32-lane butterfly reduction of `grim_rms_norm`, so bitwise parity gates
//! compare the real device math rather than a different host convention.

/// Bit-identical twin of `grim_portable_sqrtf` in `compute_kernels.rs`.
pub fn portable_sqrt(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut r = f32::from_bits(0x5f37_59dfu32 - (bits >> 1));
    let h = 0.5f32 * x;
    for _ in 0..3 {
        r = r * (1.5f32 - (h * r) * r);
    }
    x * r
}

/// Bit-identical twin of `grim_portable_expf` in `compute_kernels.rs`.
pub fn portable_expf(x: f32) -> f32 {
    if x < -80.0 {
        return 0.0;
    }
    if x > 80.0 {
        return f32::MAX;
    }
    let kf = (x * 1.4426950408889634f32 + 0.5f32).floor();
    let r = (kf as f32).mul_add(-0.6931471805599453f32, x);
    let mut p = 0.0000248015873015873f32; // 1/8!
    p = p.mul_add(r, 0.0001984126984126984f32); // 1/7!
    p = p.mul_add(r, 0.001388888888888889f32); // 1/6!
    p = p.mul_add(r, 0.008333333333333333f32); // 1/5!
    p = p.mul_add(r, 0.041666666666666664f32); // 1/4!
    p = p.mul_add(r, 0.16666666666666666f32); // 1/3!
    p = p.mul_add(r, 0.5f32); // 1/2!
    p = p.mul_add(r, 1.0f32); // 1/1!
    p = p.mul_add(r, 1.0f32); // 1/0!
    p * f32::from_bits(((kf as i32 + 127) as u32) << 23)
}

pub fn portable_silu(x: f32) -> f32 {
    x / (1.0f32 + portable_expf(-x))
}

pub fn portable_sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + portable_expf(-x))
}

pub fn portable_softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        portable_expf(x)
    } else {
        ((1.0f64 + portable_expf(x) as f64).ln()) as f32
    }
}

/// Host twin of one `grim_kda_gated_delta_rule_batched` launch.
///
/// `conv_mix` is the already-SiLU'd `[conv_dim]` stream (device applies SiLU
/// on read via `kda_silu_dev`, so its output is the SiLU'd stream), `state`
/// is `[num_v * head_dim * head_dim]` in-place column-major, and `acc` is
/// `[num_v * head_dim]`. `eps` is the kernel's `eps * head_dim`.
#[allow(clippy::too_many_arguments)]
pub fn host_kda_step(
    conv_mix: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    state: &mut [f32],
    acc: &mut [f32],
    num_v: usize,
    num_k: usize,
    head_dim: usize,
    eps: f32,
) {
    let key_dim = num_k * head_dim;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    for h in 0..num_v {
        let kh = h % num_k;
        for j in 0..head_dim {
            let q_raw = &conv_mix[kh * head_dim..(kh + 1) * head_dim];
            let k_raw = &conv_mix[key_dim + kh * head_dim..key_dim + (kh + 1) * head_dim];
            let v_raw = &conv_mix[2 * key_dim + h * head_dim..2 * key_dim + (h + 1) * head_dim];

            let gate = portable_softplus(alpha[h] + dt_bias[h]) * ssm_a[h];
            let beta_val = portable_sigmoid(beta[h]);
            let decay = portable_expf(gate);

            // kss/qss loop: 4-wide unroll, identical sequential accumulation.
            let mut kss = 0.0f32;
            let mut qss = 0.0f32;
            let mut i = 0;
            while i + 3 < head_dim {
                let k0 = portable_silu(k_raw[i]);
                let k1 = portable_silu(k_raw[i + 1]);
                let k2 = portable_silu(k_raw[i + 2]);
                let k3 = portable_silu(k_raw[i + 3]);
                let q0 = portable_silu(q_raw[i]);
                let q1 = portable_silu(q_raw[i + 1]);
                let q2 = portable_silu(q_raw[i + 2]);
                let q3 = portable_silu(q_raw[i + 3]);
                kss += k0 * k0;
                kss += k1 * k1;
                kss += k2 * k2;
                kss += k3 * k3;
                qss += q0 * q0;
                qss += q1 * q1;
                qss += q2 * q2;
                qss += q3 * q3;
                i += 4;
            }
            while i < head_dim {
                let kk = portable_silu(k_raw[i]);
                let qq = portable_silu(q_raw[i]);
                kss += kk * kk;
                qss += qq * qq;
                i += 1;
            }
            let kden = portable_sqrt(kss + eps);
            let qden = portable_sqrt(qss + eps);

            let s_off = (h * head_dim + j) * head_dim;
            let s_row = &mut state[s_off..s_off + head_dim];

            // pred = sum_k k * (decay * S), decay BEFORE the dot.
            let mut pred = 0.0f32;
            let mut i = 0;
            while i + 3 < head_dim {
                let s0 = decay * s_row[i];
                let s1 = decay * s_row[i + 1];
                let s2 = decay * s_row[i + 2];
                let s3 = decay * s_row[i + 3];
                let k0 = portable_silu(k_raw[i]) / kden;
                let k1 = portable_silu(k_raw[i + 1]) / kden;
                let k2 = portable_silu(k_raw[i + 2]) / kden;
                let k3 = portable_silu(k_raw[i + 3]) / kden;
                pred += k0 * s0;
                pred += k1 * s1;
                pred += k2 * s2;
                pred += k3 * s3;
                i += 4;
            }
            while i < head_dim {
                let kk = portable_silu(k_raw[i]) / kden;
                pred += kk * (decay * s_row[i]);
                i += 1;
            }
            let delta = beta_val * (portable_silu(v_raw[j]) - pred);

            let mut a = 0.0f32;
            let mut i = 0;
            while i + 3 < head_dim {
                let nk0 = portable_silu(k_raw[i]) / kden;
                let nk1 = portable_silu(k_raw[i + 1]) / kden;
                let nk2 = portable_silu(k_raw[i + 2]) / kden;
                let nk3 = portable_silu(k_raw[i + 3]) / kden;
                let nq0 = portable_silu(q_raw[i]) / qden;
                let nq1 = portable_silu(q_raw[i + 1]) / qden;
                let nq2 = portable_silu(q_raw[i + 2]) / qden;
                let nq3 = portable_silu(q_raw[i + 3]) / qden;
                let s0 = decay * s_row[i] + nk0 * delta;
                let s1 = decay * s_row[i + 1] + nk1 * delta;
                let s2 = decay * s_row[i + 2] + nk2 * delta;
                let s3 = decay * s_row[i + 3] + nk3 * delta;
                s_row[i] = s0;
                s_row[i + 1] = s1;
                s_row[i + 2] = s2;
                s_row[i + 3] = s3;
                a += nq0 * s0;
                a += nq1 * s1;
                a += nq2 * s2;
                a += nq3 * s3;
                i += 4;
            }
            while i < head_dim {
                let kk = portable_silu(k_raw[i]) / kden;
                let qq = portable_silu(q_raw[i]) / qden;
                let s = decay * s_row[i] + kk * delta;
                s_row[i] = s;
                a += qq * s;
                i += 1;
            }
            acc[h * head_dim + j] = a * inv_sqrt_d;
        }
    }
}

/// Host twin of `grim_rms_norm` (warp-per-row, 32 lanes, butterfly xor 16..1).
pub fn host_grim_rms_norm(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for row in 0..rows {
        let xr = &x[row * dim..(row + 1) * dim];
        let mut lane = [0.0f32; 32];
        for l in 0..32usize {
            let mut ss = 0.0f32;
            let mut c = l;
            while c < dim {
                let v = xr[c];
                ss += v * v;
                c += 32;
            }
            lane[l] = ss;
        }
        for off in [16usize, 8, 4, 2, 1] {
            let prev = lane;
            for l in 0..32usize {
                lane[l] = prev[l] + prev[l ^ off];
            }
        }
        let inv_rms = 1.0f32 / portable_sqrt((lane[0] / dim as f32) + eps);
        let orow = &mut out[row * dim..(row + 1) * dim];
        for lane in 0..32usize {
            let mut col = lane;
            while col < dim {
                for l in 0..4usize {
                    let c = col + l * 32;
                    if c < dim {
                        orow[c] = (xr[c] * inv_rms) * w[c];
                    }
                }
                col += 128;
            }
        }
    }
    out
}
