//! Live GPU0 parity test: `v5_chunk64` (`grim_gdn_chunk64_*`) vs an independent
//! FP32 sequential CPU reference.
//!
//! Verifies:
//! 1. `hiprtc` compiles all three `grim_gdn_chunk64_*` kernels cleanly on RDNA (`<= 64 KiB` LDS).
//! 2. `v5_chunk64` matches the sequential reference within `2e-3` on output `out` and
//!    `1e-4` on the final recurrent state `S` across exact-multiple (`64, 128, 192`) and
//!    non-multiple (`513`) sequence lengths at real Qwen3.8-27B geometry
//!    (`nv=48, nk=16, head_dim=128`).
//!
//! A v5-vs-v3 comparison cannot run inside one process: the v3 override is
//! `GRIM_GDN_DEBUG`, cached in a `OnceLock` at first use. The v3 control lives in
//! `kda_scan_chunked_parity.rs` as an ignored gate launched with
//! `GRIM_GDN_DEBUG=force_v3`.

use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_tensor::{CoreTensorOps, DType, MemoryOps, RecurrentOps, Shape};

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn cpu_gdn_reference(
    conv_out: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    norm_w: &[f32],
    z: &[f32],
    s_state: &mut [f32],
    seq_len: usize,
    nv: usize,
    nk: usize,
    hd: usize,
    eps: f32,
) -> Vec<f32> {
    let key_dim = nk * hd;
    let val_dim = nv * hd;
    let conv_dim = 2 * key_dim + val_dim;
    let rstd_d = (hd as f32).sqrt().recip();
    let mut out = vec![0.0f32; seq_len * val_dim];

    for h in 0..nv {
        let kh_off = (h % nk) * hd;
        let dt_b = dt_bias[h];
        let a_h = ssm_a[h];
        for t in 0..seq_len {
            let conv_tok = &conv_out[t * conv_dim..(t + 1) * conv_dim];
            let mut q = vec![0.0f32; hd];
            let mut k = vec![0.0f32; hd];
            let mut q_ss = 0.0f32;
            let mut k_ss = 0.0f32;
            for d in 0..hd {
                let qq = silu(conv_tok[kh_off + d]);
                let kk = silu(conv_tok[key_dim + kh_off + d]);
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
            let decay = (softplus(alpha[t * nv + h] + dt_b) * a_h).exp();
            let beta_val = 1.0 / (1.0 + (-beta[t * nv + h]).exp());

            let mut a_scaled = vec![0.0f32; hd];
            let mut out_ss = 0.0f32;
            for j in 0..hd {
                let vv = silu(conv_tok[2 * key_dim + h * hd + j]);
                let s_row = &mut s_state[(h * hd + j) * hd..(h * hd + j + 1) * hd];
                let mut pred = 0.0f32;
                for i in 0..hd {
                    pred += k[i] * (decay * s_row[i]);
                }
                let delta = beta_val * (vv - pred);
                let mut a = 0.0f32;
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
                let g = silu(z[t * val_dim + h * hd + j]);
                out[t * val_dim + h * hd + j] = a_scaled[j] * inv_rms * norm_w[j] * g;
            }
        }
    }
    out
}

#[test]
fn gdn_chunk64_matches_sequential_oracle_on_gpu0() {
    let dev = RocmDevice::shared(0);
    let nv = 48usize;
    let nk = 16usize;
    let hd = 128usize;
    let key_dim = nk * hd;
    let val_dim = nv * hd;
    let conv_dim = 2 * key_dim + val_dim;
    let eps = 1e-6f32;

    let dt_bias_h = det_vec(nv, 1, 0.2);
    // Negative ssm_a so decay = exp(softplus(alpha + dt_bias) * ssm_a) in (0, 1).
    let ssm_a_h: Vec<f32> = det_vec(nv, 2, 0.25)
        .into_iter()
        .map(|v| -(v.abs() + 0.05))
        .collect();
    let norm_w_h: Vec<f32> = det_vec(hd, 3, 0.2).into_iter().map(|v| 1.0 + v).collect();

    let dt_bias = dev
        .from_cpu(&dt_bias_h, &Shape::new(vec![nv]), DType::F32)
        .unwrap();
    let ssm_a = dev
        .from_cpu(&ssm_a_h, &Shape::new(vec![nv]), DType::F32)
        .unwrap();
    let norm_w = dev
        .from_cpu(&norm_w_h, &Shape::new(vec![hd]), DType::F32)
        .unwrap();

    for &seq_len in &[64usize, 128, 192, 513] {
        let conv_h = det_vec(seq_len * conv_dim, 10 + seq_len as u64, 0.5);
        let alpha_h = det_vec(seq_len * nv, 20 + seq_len as u64, 0.5);
        let beta_h = det_vec(seq_len * nv, 30 + seq_len as u64, 0.5);
        let z_h = det_vec(seq_len * val_dim, 40 + seq_len as u64, 0.5);
        let s0_h = det_vec(nv * hd * hd, 50 + seq_len as u64, 0.1);

        let conv = dev
            .from_cpu(&conv_h, &Shape::new(vec![seq_len, conv_dim]), DType::F32)
            .unwrap();
        let alpha = dev
            .from_cpu(&alpha_h, &Shape::new(vec![seq_len, nv]), DType::F32)
            .unwrap();
        let beta = dev
            .from_cpu(&beta_h, &Shape::new(vec![seq_len, nv]), DType::F32)
            .unwrap();
        let z = dev
            .from_cpu(&z_h, &Shape::new(vec![seq_len, val_dim]), DType::F32)
            .unwrap();
        let s_v5 = dev
            .from_cpu(&s0_h, &Shape::new(vec![nv, hd, hd]), DType::F32)
            .unwrap();

        // 1) Run v5_chunk64 (automatic default for head_dim == 128 && seq_len >= 64).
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
                s_v5.as_ref(),
                seq_len,
                nv,
                nk,
                hd,
                eps,
                &out_shape,
            )
            .expect("v5_chunk64 scan");
        dev.synchronize();

        // 2) Run independent FP32 CPU reference on identical inputs.
        let mut s_ref = s0_h.clone();
        let y_ref = cpu_gdn_reference(
            &conv_h, &alpha_h, &beta_h, &dt_bias_h, &ssm_a_h, &norm_w_h, &z_h, &mut s_ref, seq_len,
            nv, nk, hd, eps,
        );

        let y5 = copy_f32(out_v5.as_ref());
        let s5 = copy_f32(s_v5.as_ref());

        // Raw f32 dump for bit-exactness checks between GDN arms: run this
        // test once per arm with GRIM_GDN_DUMP_DIR (and a distinct
        // GRIM_GDN_DUMP_TAG) and compare the files byte for byte / max|diff|.
        if let Ok(dir) = std::env::var("GRIM_GDN_DUMP_DIR") {
            let tag = std::env::var("GRIM_GDN_DUMP_TAG").unwrap_or_else(|_| "arm".to_string());
            std::fs::create_dir_all(&dir).expect("create dump dir");
            let raw = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
            std::fs::write(format!("{dir}/{tag}_out_T{seq_len}.f32"), raw(&y5)).expect("dump out");
            std::fs::write(format!("{dir}/{tag}_state_T{seq_len}.f32"), raw(&s5))
                .expect("dump state");
        }

        let y_diff = max_abs_diff(&y5, &y_ref);
        let s_diff = max_abs_diff(&s5, &s_ref);
        eprintln!(
            "[phase1-wmma12-parity] seq_len={seq_len}: out_max_diff={y_diff:.3e}, state_max_diff={s_diff:.3e}"
        );
        // FP16 WMMA12 operands with FP32 accumulators & FP32 state: expect < 2e-3 on out, < 1e-4 on state.
        assert!(
            y_diff < 2e-3,
            "seq_len={seq_len}: out_max_diff={y_diff} >= 2e-3"
        );
        assert!(
            s_diff < 1e-4,
            "seq_len={seq_len}: state_max_diff={s_diff} >= 1e-4"
        );
    }
}

#[test]
fn hc4_fused_scale_silu_and_sigmoid_stream_reduce_parity_on_gpu0() {
    let dev = RocmDevice::shared(0);
    let seq_len = 4usize;
    let hc = 4usize;
    let hidden = 2560usize;

    let x_h = det_vec(seq_len * 320, 101, 2.0);
    let scale = 1.0f32 / hc as f32;
    let x_dev = dev
        .from_cpu(&x_h, &Shape::new(vec![seq_len, 320]), DType::F32)
        .unwrap();
    let y_dev = dev
        .scale_silu(x_dev.as_ref(), scale, &Shape::new(vec![seq_len, 320]))
        .expect("scale_silu");
    dev.synchronize();
    let y_gpu = copy_f32(&y_dev);
    let y_cpu: Vec<f32> = x_h.iter().map(|&v| silu(v * scale)).collect();
    let ss_diff = max_abs_diff(&y_gpu, &y_cpu);
    eprintln!("[phase2-hc4-parity] scale_silu max_diff={ss_diff:.3e}");
    assert!(ss_diff < 1e-5, "scale_silu max_diff={ss_diff}");

    let xn_h = det_vec(seq_len * hc * hidden, 102, 1.0);
    let mix_h = det_vec(seq_len * hc * hidden, 103, 1.5);
    let xn_dev = dev
        .from_cpu(&xn_h, &Shape::new(vec![seq_len, hc * hidden]), DType::F32)
        .unwrap();
    let mix_dev = dev
        .from_cpu(&mix_h, &Shape::new(vec![seq_len, hc * hidden]), DType::F32)
        .unwrap();
    let red_dev = dev
        .sigmoid_weighted_stream_reduce(xn_dev.as_ref(), mix_dev.as_ref(), seq_len, hc, hidden)
        .expect("sigmoid_weighted_stream_reduce");
    dev.synchronize();
    let red_gpu = copy_f32(&red_dev);

    let mut red_cpu = vec![0.0f32; seq_len * hidden];
    for t in 0..seq_len {
        for d in 0..hidden {
            let mut acc = 0.0f32;
            for c in 0..hc {
                let off = t * hc * hidden + c * hidden + d;
                let w = 1.0f32 / (1.0f32 + (-mix_h[off]).exp());
                acc += w * xn_h[off];
            }
            red_cpu[t * hidden + d] = acc;
        }
    }
    let red_diff = max_abs_diff(&red_gpu, &red_cpu);
    eprintln!("[phase2-hc4-parity] sigmoid_weighted_stream_reduce max_diff={red_diff:.3e}");
    assert!(
        red_diff < 1e-5,
        "sigmoid_weighted_stream_reduce max_diff={red_diff}"
    );
}

#[test]
fn gdn_commit_conv_n_is_bit_exact_on_gpu0() {
    let dev = RocmDevice::shared(0);
    let channels = 10240usize;
    let km1 = 3usize;

    for &n_accept in &[1usize, 2, 3, 5] {
        let hist0 = det_vec(channels * km1, 200 + n_accept as u64, 1.0);
        let window = det_vec(n_accept * channels, 300 + n_accept as u64, 1.0);

        let st_dev = dev
            .from_cpu(&hist0, &Shape::new(vec![channels, km1]), DType::F32)
            .unwrap();
        let win_dev = dev
            .from_cpu(&window, &Shape::new(vec![n_accept, channels]), DType::F32)
            .unwrap();
        dev.gdn_commit_conv_n(st_dev.as_ref(), win_dev.as_ref(), channels, km1, n_accept)
            .expect("gdn_commit_conv_n");
        dev.synchronize();
        let got = copy_f32(st_dev.as_ref());

        // Independent sequential CPU shift reference.
        let mut expected = hist0.clone();
        for t in 0..n_accept {
            for c in 0..channels {
                for j in 0..(km1 - 1) {
                    expected[c * km1 + j] = expected[c * km1 + j + 1];
                }
                expected[c * km1 + km1 - 1] = window[t * channels + c];
            }
        }
        let diff = max_abs_diff(&got, &expected);
        eprintln!("[phase5-gdn-commit] n_accept={n_accept}: max_diff={diff:.3e}");
        assert_eq!(diff, 0.0, "gdn_commit_conv_n must be bit-exact");
    }
}

#[test]
fn gdn_commit_ssm_n_and_pack_router_parity_on_gpu0() {
    let dev = RocmDevice::shared(0);

    // 1) Phase 5: grim_gdn_commit_ssm_n parity vs sequential FP32 CPU steps.
    let nv = 16usize;
    let nk = 4usize;
    let hd = 128usize;
    let n_accept = 3usize;
    let s0 = det_vec(nv * hd * hd, 401, 0.2);
    let nk_w = det_vec(n_accept * nk * hd, 402, 0.2);
    let v_w = det_vec(n_accept * nv * hd, 403, 0.5);
    let dec_w: Vec<f32> = det_vec(n_accept * nv, 404, 0.3)
        .into_iter()
        .map(|x| 0.7 + x.abs() * 0.2)
        .collect();
    let beta_w: Vec<f32> = det_vec(n_accept * nv, 405, 0.3)
        .into_iter()
        .map(|x| 0.2 + x.abs() * 0.5)
        .collect();

    let s_dev = dev
        .from_cpu(&s0, &Shape::new(vec![nv, hd, hd]), DType::F32)
        .unwrap();
    let nk_dev = dev
        .from_cpu(&nk_w, &Shape::new(vec![n_accept, nk, hd]), DType::F32)
        .unwrap();
    let v_dev = dev
        .from_cpu(&v_w, &Shape::new(vec![n_accept, nv, hd]), DType::F32)
        .unwrap();
    let dec_dev = dev
        .from_cpu(&dec_w, &Shape::new(vec![n_accept, nv]), DType::F32)
        .unwrap();
    let b_dev = dev
        .from_cpu(&beta_w, &Shape::new(vec![n_accept, nv]), DType::F32)
        .unwrap();

    dev.gdn_commit_ssm_n(
        s_dev.as_ref(),
        nk_dev.as_ref(),
        v_dev.as_ref(),
        dec_dev.as_ref(),
        b_dev.as_ref(),
        nv,
        nk,
        n_accept,
    )
    .expect("gdn_commit_ssm_n");
    dev.synchronize();
    let s_gpu = copy_f32(s_dev.as_ref());

    let mut s_cpu = s0.clone();
    for h in 0..nv {
        let kh = h % nk;
        for t in 0..n_accept {
            let dec = dec_w[t * nv + h];
            let b = beta_w[t * nv + h];
            let nk_t = &nk_w[(t * nk + kh) * hd..(t * nk + kh + 1) * hd];
            for j in 0..hd {
                let vv = v_w[(t * nv + h) * hd + j];
                let row = &mut s_cpu[(h * hd + j) * hd..(h * hd + j + 1) * hd];
                let mut pred = 0.0f32;
                for i in 0..hd {
                    pred += nk_t[i] * (dec * row[i]);
                }
                let delta = b * (vv - pred);
                for i in 0..hd {
                    row[i] = dec * row[i] + nk_t[i] * delta;
                }
            }
        }
    }
    let ssm_diff = max_abs_diff(&s_gpu, &s_cpu);
    eprintln!("[phase5-gdn-commit-ssm] n_accept={n_accept}: max_diff={ssm_diff:.3e}");
    assert!(ssm_diff < 1e-5, "gdn_commit_ssm_n max_diff={ssm_diff}");

    // 2) Phase 2: pack_router_topk_into 1-copy D2H parity.
    let k = 10usize;
    let ids_u32: Vec<u32> = (0..k).map(|i| (i * 37 + 5) as u32).collect();
    let weights_f32: Vec<f32> = (0..k).map(|i| 0.05 * (i as f32 + 1.0)).collect();
    let scale = 2.5f32;
    let u32_dt = DType {
        arith: grim_tensor::ArithType::U32,
        storage: grim_tensor::dtype::Storage::Native,
    };
    let ids_bytes: Vec<u8> = ids_u32.iter().flat_map(|u| u.to_le_bytes()).collect();
    let e_dev = dev
        .from_cpu_bytes(&ids_bytes, &Shape::new(vec![k]), u32_dt.clone())
        .unwrap();
    let w_dev = dev
        .from_cpu(&weights_f32, &Shape::new(vec![k]), DType::F32)
        .unwrap();
    let p_dev = dev.zeros(&Shape::new(vec![2 * k]), u32_dt).unwrap();
    dev.pack_router_topk_into(e_dev.as_ref(), w_dev.as_ref(), p_dev.as_ref(), k, scale)
        .expect("pack_router_topk_into");
    dev.synchronize();
    let p_rocm = p_dev.as_any().downcast_ref::<RocmStorage>().unwrap();
    let packed = p_rocm.copy_to_host().unwrap();
    let (eb, wb) = packed.split_at(k * 4);
    let got_ids: Vec<u32> = eb
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let got_w: Vec<f32> = wb
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got_ids, ids_u32);
    for (g, e) in got_w.iter().zip(weights_f32.iter().map(|w| w * scale)) {
        assert!((g - e).abs() < 1e-6);
    }
    eprintln!("[phase2-router-pack] 1-copy D2H bit-exact for k={k}");
}

#[test]
fn kv_fp4_e2m1_append_and_attend_27b_geometry_on_gpu0() {
    let dev = RocmDevice::shared(0);
    // Real Qwen3.8-27B full-attention geometry: 24 Q heads, 4 KV heads, head_dim = 256.
    let num_heads = 24usize;
    let num_kv_heads = 4usize;
    let head_dim = 256usize;
    let kv_dim = num_kv_heads * head_dim; // 1024
    let seq_len = 64usize;

    let q_h = det_vec(num_heads * head_dim, 501, 0.5);
    let k_h = det_vec(seq_len * kv_dim, 502, 0.5);
    let v_h = det_vec(seq_len * kv_dim, 503, 0.5);

    let u8_dt = DType {
        arith: grim_tensor::ArithType::U8,
        storage: grim_tensor::dtype::Storage::Native,
    };
    let q_dev = dev
        .from_cpu(&q_h, &Shape::new(vec![num_heads, head_dim]), DType::F32)
        .unwrap();
    let k_dev = dev
        .from_cpu(&k_h, &Shape::new(vec![seq_len, kv_dim]), DType::F32)
        .unwrap();
    let v_dev = dev
        .from_cpu(&v_h, &Shape::new(vec![seq_len, kv_dim]), DType::F32)
        .unwrap();

    let k_packed = dev
        .zeros(&Shape::new(vec![seq_len, kv_dim / 2]), u8_dt.clone())
        .unwrap();
    let k_scales = dev
        .zeros(&Shape::new(vec![seq_len, kv_dim / 16]), DType::F32)
        .unwrap();
    let v_packed = dev
        .zeros(&Shape::new(vec![seq_len, kv_dim / 2]), u8_dt)
        .unwrap();
    let v_scales = dev
        .zeros(&Shape::new(vec![seq_len, kv_dim / 16]), DType::F32)
        .unwrap();
    let out_dev = dev
        .zeros(&Shape::new(vec![num_heads, head_dim]), DType::F32)
        .unwrap();

    dev.kv_append_fp4(
        k_dev.as_ref(),
        k_packed.as_ref(),
        k_scales.as_ref(),
        seq_len,
        kv_dim,
        0,
    )
    .expect("kv_append_fp4 K");
    dev.kv_append_fp4(
        v_dev.as_ref(),
        v_packed.as_ref(),
        v_scales.as_ref(),
        seq_len,
        kv_dim,
        0,
    )
    .expect("kv_append_fp4 V");
    dev.kv_attend_fp4(
        q_dev.as_ref(),
        k_packed.as_ref(),
        k_scales.as_ref(),
        v_packed.as_ref(),
        v_scales.as_ref(),
        out_dev.as_ref(),
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
    )
    .expect("kv_attend_fp4");
    dev.synchronize();
    let out_gpu = copy_f32(out_dev.as_ref());

    // Exact FP32 GQA reference.
    let inv_sqrt_d = (head_dim as f32).sqrt().recip();
    let mut out_cpu = vec![0.0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let kvh = (h * num_kv_heads) / num_heads;
        let mut scores = vec![0.0f32; seq_len];
        let mut m = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_h[h * head_dim + d] * k_h[t * kv_dim + kvh * head_dim + d];
            }
            let s = dot * inv_sqrt_d;
            scores[t] = s;
            if s > m {
                m = s;
            }
        }
        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - m).exp();
            denom += *s;
        }
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for t in 0..seq_len {
                acc += (scores[t] / denom) * v_h[t * kv_dim + kvh * head_dim + d];
            }
            out_cpu[h * head_dim + d] = acc;
        }
    }

    let diff = max_abs_diff(&out_gpu, &out_cpu);
    let dot: f32 = out_gpu.iter().zip(out_cpu.iter()).map(|(a, b)| a * b).sum();
    let n_g: f32 = out_gpu.iter().map(|a| a * a).sum::<f32>().sqrt();
    let n_c: f32 = out_cpu.iter().map(|a| a * a).sum::<f32>().sqrt();
    let cos = dot / (n_g * n_c + 1e-12);
    eprintln!(
        "[phase5-kv-fp4] 27B geometry (24x4x256, T={seq_len}): cos={cos:.6}, max_diff={diff:.3e}"
    );
    assert!(cos > 0.985, "kv_fp4 cosine {cos} too low");
    assert!(diff < 0.05, "kv_fp4 max_diff {diff} too high");
}
