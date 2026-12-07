//! PLAN-qwen38-top5-perf Phase 0 gate: the CHUNK64 GDN scan (`v5_chunk64`,
//! `grim_gdn_chunk64_prep_cumsum` -> `_kkt` -> `_fwd`) against an f64 CPU
//! oracle, at the 27B's real KDA geometry (nv=48, nk=16, d=128).
//!
//! The variant is selected from the process environment
//! (`GRIM_KDA_SCAN_V5=1`), so this file owns a process where the chunk64 scan
//! is the expected variant — the same pattern as `kda_scan_chunked_parity.rs`.
//!
//! House bars (kda_scan_chunked_parity.rs): rel_L2 <= 1e-3 on `out`, final
//! state cosine >= 0.99999. Max-abs is printed, not asserted.
//!
//! Gated: `GRIM_GPU_TEST=1` + a real ROCm device on gfx1200/1201 (the variant
//! is arch-gated; on another arch the "v5 actually ran" assertion fails
//! loudly rather than passing while measuring the wrong kernel).

use grim_backend_rocm::device::device_recurrent::kda_scan_choice;
use grim_backend_rocm::{RecurrentOps, RocmDevice, RocmStorage};
use grim_tensor::CoreTensorOps;
use grim_tensor::{DType, Shape};
use std::sync::Arc;

const EPS: f32 = 1e-6;
/// 27B: `ssm_dt_rank` (value heads), `ssm_n_group` (key heads), `ssm_d_state`.
const NV: usize = 48;
const NK: usize = 16;
const D: usize = 128;
const CONV_DIM: usize = 2 * NK * D + NV * D;

fn gpu_device() -> Option<Arc<RocmDevice>> {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return None;
    }
    let _lock = grim_backend_rocm::device::util::gpu_test_lock();
    Some(Arc::new(RocmDevice::try_new(0).expect(
        "GRIM_GPU_TEST=1 is set but RocmDevice::try_new(0) failed. Failing loudly rather \
         than swallowing init failure, which would turn this gate GREEN with zero \
         assertions run.",
    )))
}

/// Selects the v5 arm for the whole test body. The dispatch reads
/// `GRIM_KDA_SCAN_V5` at every scan call, so the env must be set before the
/// first scan (and stays set — this binary has exactly one test).
fn select_v5_guard() {
    unsafe {
        std::env::set_var("GRIM_KDA_SCAN_V5", "1");
        std::env::remove_var("GRIM_KDA_SCAN_CHUNKED");
        std::env::remove_var("GRIM_KDA_SCAN_REG");
    }
}

/// Assert the dispatch actually picks v5 for this shape before measuring it.
/// Without this the gate can pass while silently comparing v3 to the oracle.
fn assert_v5_selected(dev: &Arc<RocmDevice>, seq_len: usize) {
    let choice = kda_scan_choice(D, seq_len, NV, dev.gpu_arch(), false, false);
    assert_eq!(
        choice.variant, "v5_chunk64",
        "the chunk64 scan must be selected at T={seq_len} on {} (got {}); \
         measuring it against the oracle otherwise proves nothing",
        dev.gpu_arch(),
        choice.variant,
    );
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn copy_f32(st: &dyn grim_tensor::BackendStorage) -> Vec<f32> {
    let rocm = st
        .as_any()
        .downcast_ref::<RocmStorage>()
        .expect("RocmStorage");
    let bytes = rocm.copy_to_host().expect("copy_to_host");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// f64 oracle: sequential per-token gated-delta-rule scan, same arithmetic
/// order as `v3_reg128` (the landed reference).
#[allow(clippy::too_many_arguments)]
fn cpu_gdn_reference_f64(
    conv_out: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    norm_w: &[f32],
    z: &[f32],
    s_state: &mut [f64],
    seq_len: usize,
    nv: usize,
    nk: usize,
    hd: usize,
    eps: f64,
) -> Vec<f64> {
    let key_dim = nk * hd;
    let val_dim = nv * hd;
    let conv_dim = 2 * key_dim + val_dim;
    let rstd_d = (hd as f64).sqrt().recip();
    let mut out = vec![0.0f64; seq_len * val_dim];

    for h in 0..nv {
        let kh_off = (h % nk) * hd;
        let dt_b = dt_bias[h] as f64;
        let a_h = ssm_a[h] as f64;
        for t in 0..seq_len {
            let conv_tok = &conv_out[t * conv_dim..(t + 1) * conv_dim];
            let mut q = vec![0.0f64; hd];
            let mut k = vec![0.0f64; hd];
            let mut q_ss = 0.0f64;
            let mut k_ss = 0.0f64;
            for d in 0..hd {
                let qq = silu(conv_tok[kh_off + d] as f64);
                let kk = silu(conv_tok[key_dim + kh_off + d] as f64);
                q[d] = qq;
                k[d] = kk;
                q_ss += qq * qq;
                k_ss += kk * kk;
            }
            let qden = (q_ss + eps).sqrt();
            let kden = (k_ss + eps).sqrt();
            for d in 0..hd {
                q[d] /= qden;
                k[d] /= kden;
            }
            let decay = (softplus(alpha[t * nv + h] as f64 + dt_b) * a_h).exp();
            let beta_val = 1.0 / (1.0 + (-(beta[t * nv + h] as f64)).exp());

            let mut a_scaled = vec![0.0f64; hd];
            let mut out_ss = 0.0f64;
            for j in 0..hd {
                let vv = silu(conv_tok[2 * key_dim + h * hd + j] as f64);
                let s_row = &mut s_state[(h * hd + j) * hd..(h * hd + j + 1) * hd];
                let mut pred = 0.0f64;
                for i in 0..hd {
                    pred += k[i] * (decay * s_row[i]);
                }
                let delta = beta_val * (vv - pred);
                let mut a = 0.0f64;
                for i in 0..hd {
                    let s2 = decay * s_row[i] + k[i] * delta;
                    s_row[i] = s2;
                    a += q[i] * s2;
                }
                let sc = a * rstd_d;
                a_scaled[j] = sc;
                out_ss += sc * sc;
            }
            let inv_rms = 1.0 / (out_ss * rstd_d * rstd_d + eps).sqrt();
            for j in 0..hd {
                let g = silu(z[t * val_dim + h * hd + j] as f64);
                out[t * val_dim + h * hd + j] = a_scaled[j] * inv_rms * (norm_w[j] as f64) * g;
            }
        }
    }
    out
}

fn rel_l2(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = *x as f64 - *y;
            d * d
        })
        .sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    num.sqrt() / (den.sqrt() + 1e-30)
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| *x as f64 * *y).sum();
    let na: f64 = a.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    dot / (na * nb + 1e-30)
}

#[test]
fn gdn_chunk64_matches_f64_oracle_on_gpu0() {
    let Some(dev) = gpu_device() else { return };
    select_v5_guard();

    let val_dim = NV * D;
    let dt_bias_h = det_vec(NV, 1, 0.2);
    // Negative ssm_a so decay = exp(softplus(alpha + dt_bias) * ssm_a) in (0, 1).
    let ssm_a_h: Vec<f32> = det_vec(NV, 2, 0.25)
        .into_iter()
        .map(|v| -(v.abs() + 0.05))
        .collect();
    let norm_w_h: Vec<f32> = det_vec(D, 3, 0.2).into_iter().map(|v| 1.0 + v).collect();

    let dt_bias = dev
        .from_cpu(&dt_bias_h, &Shape::new(vec![NV]), DType::F32)
        .unwrap();
    let ssm_a = dev
        .from_cpu(&ssm_a_h, &Shape::new(vec![NV]), DType::F32)
        .unwrap();
    let norm_w = dev
        .from_cpu(&norm_w_h, &Shape::new(vec![D]), DType::F32)
        .unwrap();

    // Exact-multiple (64, 128, 192), non-multiple (513), and a long point
    // (2048) at the house T=2048 bar.
    for &seq_len in &[64usize, 128, 192, 513, 2048] {
        let conv_h = det_vec(seq_len * CONV_DIM, 10 + seq_len as u64, 0.5);
        let alpha_h = det_vec(seq_len * NV, 20 + seq_len as u64, 0.5);
        let beta_h = det_vec(seq_len * NV, 30 + seq_len as u64, 0.5);
        let z_h = det_vec(seq_len * val_dim, 40 + seq_len as u64, 0.5);
        let s0_h = det_vec(NV * D * D, 50 + seq_len as u64, 0.1);

        let conv = dev
            .from_cpu(&conv_h, &Shape::new(vec![seq_len, CONV_DIM]), DType::F32)
            .unwrap();
        let alpha = dev
            .from_cpu(&alpha_h, &Shape::new(vec![seq_len, NV]), DType::F32)
            .unwrap();
        let beta = dev
            .from_cpu(&beta_h, &Shape::new(vec![seq_len, NV]), DType::F32)
            .unwrap();
        let z = dev
            .from_cpu(&z_h, &Shape::new(vec![seq_len, val_dim]), DType::F32)
            .unwrap();
        let s_dev = dev
            .from_cpu(&s0_h, &Shape::new(vec![NV, D, D]), DType::F32)
            .unwrap();

        assert_v5_selected(&dev, seq_len);

        let out_shape = Shape::new(vec![seq_len, val_dim]);
        let (out_v5, _h5) = dev
            .kda_gated_delta_rule_scan(
                conv.as_ref(),
                alpha.as_ref(),
                beta.as_ref(),
                dt_bias.as_ref(),
                ssm_a.as_ref(),
                norm_w.as_ref(),
                Some(z.as_ref()),
                s_dev.as_ref(),
                seq_len,
                NV,
                NK,
                D,
                EPS,
                &out_shape,
            )
            .expect("v5_chunk64 scan");
        dev.synchronize();

        let mut s_ref = vec![0.0f64; NV * D * D];
        for (r, v) in s_ref.iter_mut().zip(s0_h.iter()) {
            *r = *v as f64;
        }
        let y_ref = cpu_gdn_reference_f64(
            &conv_h,
            &alpha_h,
            &beta_h,
            &dt_bias_h,
            &ssm_a_h,
            &norm_w_h,
            &z_h,
            &mut s_ref,
            seq_len,
            NV,
            NK,
            D,
            EPS as f64,
        );

        let y5 = copy_f32(out_v5.as_ref());
        let s5 = copy_f32(s_dev.as_ref());

        let out_rel = rel_l2(&y5, &y_ref);
        let state_cos = cosine(&s5, &s_ref);
        let out_max: f32 = y5
            .iter()
            .zip(y_ref.iter())
            .map(|(x, y)| (*x as f64 - *y).abs() as f32)
            .fold(0.0f32, f32::max);
        eprintln!(
            "[gdn-chunk64-parity] seq_len={seq_len}: rel_L2={out_rel:.3e}, state_cos={state_cos:.9}, out_max={out_max:.3e}"
        );
        assert!(
            out_rel <= 1e-3,
            "seq_len={seq_len}: out rel_L2={out_rel} > 1e-3"
        );
        assert!(
            state_cos >= 0.999_99,
            "seq_len={seq_len}: state cosine {state_cos} < 0.99999"
        );
    }
}
