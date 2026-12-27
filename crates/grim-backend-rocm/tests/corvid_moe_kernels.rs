//! Kernel-level parity for the corvid MoE dispatch kernels (CR lane):
//! `grim_moe_fused_dispatch_whiteraven` (FP8 WMMA) and
//! `grim_moe_fused_dispatch_forest_raven` (int8 dot4).
//!
//! Each arm is fed expert-strided blobs in its resident format, a batch of
//! routed pairs and one activation row per token; the kernel's UNWEIGHTED
//! per-pair rows are compared against a host oracle built from the SAME
//! resident-format bytes and the SAME activation quantization the kernel does.
//! Geometry is NON-square (hidden != inter): a square expert hides a swapped
//! row stride, which is the exact defect the WhiteCrow lane found.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release -p grim-backend-rocm \
//!     --test corvid_moe_kernels -- --nocapture --test-threads=1

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::Result as GrimResult;
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::{Shape, Tensor};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    RocmDevice::try_new(0).ok()
}

const FORMATS: &[(KQuantScheme, usize)] = &[
    (KQuantScheme::IQ3S, 110),
    (KQuantScheme::Q4K, 144),
    (KQuantScheme::IQ2XXS, 66),
];

fn synth_bytes(scheme: KQuantScheme, n: usize, k: usize, seed: usize) -> Vec<u8> {
    let block = FORMATS
        .iter()
        .find(|(s, _)| *s == scheme)
        .map(|(_, b)| *b)
        .expect("known scheme");
    assert_eq!(k % 256, 0);
    let nb = k / 256;
    let mut out = vec![0u8; n * nb * block];
    for row in 0..n {
        for b in 0..nb {
            let off = (row * nb + b) * block;
            out[off..off + 2].copy_from_slice(&0x2100u16.to_le_bytes());
            for i in 2..block {
                out[off + i] = ((row * 13 + b * 7 + i * 5 + seed * 31) & 0xFF) as u8;
            }
            if matches!(scheme, KQuantScheme::Q4K | KQuantScheme::Q5K) {
                out[off + 2..off + 4].copy_from_slice(&0x2100u16.to_le_bytes());
            }
        }
    }
    out
}

fn host_dequant(scheme: KQuantScheme, bytes: &[u8], count: usize) -> Vec<f32> {
    let r = match scheme {
        KQuantScheme::IQ3S => grim_quant::dequant_iq3s(bytes, count),
        KQuantScheme::Q4K => grim_quant::dequant_q4k(bytes, count),
        KQuantScheme::IQ2XXS => grim_quant::dequant_iq2xxs(bytes, count),
        other => panic!("no host dequant for {other:?}"),
    };
    r.expect("host dequant")
}

fn upload_f32(dev: &RocmDevice, v: &[f32], shape: Vec<usize>) -> RocmStorage {
    RocmStorage::copy_from_host(
        v,
        &Shape::new(shape),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap()
}

fn upload_u32(dev: &RocmDevice, v: &[u32]) -> RocmStorage {
    let f: Vec<f32> = v.iter().map(|&x| f32::from_bits(x)).collect();
    RocmStorage::copy_from_host(
        &f,
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
        &dev.allocator_handle(),
        0,
    )
    .unwrap()
}

fn upload_u8(dev: &RocmDevice, v: &[u8]) -> RocmStorage {
    RocmStorage::copy_from_host_raw_bytes(
        v,
        &Shape::new(vec![v.len()]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &dev.allocator_handle(),
        0,
    )
    .unwrap()
}

fn lcg_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * 0.1);
    }
    out
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn max_rel(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let floor = 1e-2 * scale;
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        let rel = (a - b).abs() / b.abs().max(floor);
        if rel > worst {
            worst = rel;
        }
    }
    worst
}

/// Host mirror of `grim_charon_quant_q8_1_block`.
fn quant_q8_1_block(a: &[f32]) -> ([i8; 32], f32) {
    let amax = a[..32].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let inv = if amax > 1e-9 { 127.0 / amax } else { 0.0 };
    let mut q = [0i8; 32];
    for e in 0..32 {
        q[e] = (a[e] * inv).round() as i8;
    }
    (q, d)
}

/// WhiteRaven kernel vs the host oracle over the same blocked bytes.
#[test]
fn whiteraven_moe_kernel_matches_host_oracle() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, rows, top_k) = (512usize, 256usize, 2usize, 3usize, 2usize);
    let pairs = rows * top_k;
    let x_host = lcg_vec(7, rows * hidden);
    let toks: Vec<u32> = (0..pairs).map(|p| (p / top_k) as u32).collect();
    let exps: Vec<u32> = (0..pairs).map(|p| ((p * 7 + 1) % n_exp) as u32).collect();
    let wts: Vec<f32> = (0..pairs).map(|p| 0.25 + 0.1 * p as f32).collect();

    for (fi, &(scheme, _)) in FORMATS.iter().enumerate() {
        let seed_base = 50 + fi * 10;
        // Per-expert blocked weights, concatenated expert-strided.
        let mut g_blob = Vec::new();
        let mut u_blob = Vec::new();
        let mut d_blob = Vec::new();
        let mut oracle_w: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
        for e in 0..n_exp {
            let enc = |n: usize, k: usize, sd: usize| -> (Vec<u8>, Vec<f32>) {
                let f = host_dequant(scheme, &synth_bytes(scheme, n, k, sd), n * k);
                let codes: Vec<u8> = f.iter().map(|&v| grim_quant::f32_to_fp8_e4m3(v)).collect();
                let blocked = grim_quant::block_fp8_16x16(&codes, n, k).expect("block");
                let dec = grim_quant::dequant_fp8_blocked16(&blocked, n, k).expect("decode");
                (blocked, dec)
            };
            let (gb, gd) = enc(inter, hidden, seed_base + e * 3);
            let (ub, ud) = enc(inter, hidden, seed_base + e * 3 + 1);
            let (db, dd) = enc(hidden, inter, seed_base + e * 3 + 2);
            g_blob.extend_from_slice(&gb);
            u_blob.extend_from_slice(&ub);
            d_blob.extend_from_slice(&db);
            oracle_w.push((gd, ud, dd));
        }
        let gate_stride = (inter * hidden) as u64;
        let down_stride = (hidden * inter) as u64;

        let g_r = upload_u8(&dev, &g_blob);
        let u_r = upload_u8(&dev, &u_blob);
        let d_r = upload_u8(&dev, &d_blob);
        let x_r = upload_f32(&dev, &x_host, vec![rows, hidden]);
        let tok_r = upload_u32(&dev, &toks);
        let exp_r = upload_u32(&dev, &exps);
        let w_r = upload_f32(&dev, &wts, vec![pairs]);
        let out_r = upload_f32(&dev, &vec![0f32; pairs * hidden], vec![pairs, hidden]);
        dev.moe_fused_dispatch_whiteraven_into(
            &x_r,
            &g_r,
            &u_r,
            &d_r,
            &tok_r,
            &exp_r,
            &w_r,
            pairs,
            &out_r,
            hidden,
            inter,
            gate_stride,
            down_stride,
        )?;
        dev.synchronize();
        let got = f32s(&out_r.copy_to_host()?);

        // Oracle: same act encoding, same decoded weights, f32 dot.
        let mut want = vec![0f32; pairs * hidden];
        for p in 0..pairs {
            let s = toks[p] as usize;
            let e = exps[p] as usize;
            let x_row = &x_host[s * hidden..(s + 1) * hidden];
            let a_eff: Vec<f32> = x_row
                .iter()
                .map(|&v| grim_quant::fp8_e4m3_to_f32(grim_quant::f32_to_fp8_e4m3(v)))
                .collect();
            let (wg, wu, wd) = &oracle_w[e];
            let mut act = vec![0f32; inter];
            for j in 0..inter {
                let mut g = 0f32;
                let mut u = 0f32;
                for kk in 0..hidden {
                    g += wg[j * hidden + kk] * a_eff[kk];
                    u += wu[j * hidden + kk] * a_eff[kk];
                }
                act[j] = (g / (1.0 + (-g).exp())) * u;
            }
            let b_eff: Vec<f32> = act
                .iter()
                .map(|&v| grim_quant::fp8_e4m3_to_f32(grim_quant::f32_to_fp8_e4m3(v)))
                .collect();
            for h in 0..hidden {
                let mut acc = 0f32;
                for j in 0..inter {
                    acc += wd[h * inter + j] * b_eff[j];
                }
                want[p * hidden + h] = acc;
            }
        }
        let rel = max_rel(&got, &want);
        eprintln!("[whiteraven-kernel] {scheme:?} pairs={pairs} rel={rel:.3e}");
        assert!(
            rel < 1e-3,
            "{scheme:?}: WhiteRaven kernel vs oracle max rel {rel}"
        );
    }
    Ok(())
}

/// ForestRaven kernel vs the host oracle over the same framed bytes.
#[test]
fn forest_raven_moe_kernel_matches_host_oracle() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, rows, top_k) = (512usize, 256usize, 2usize, 3usize, 2usize);
    let pairs = rows * top_k;
    let x_host = lcg_vec(7, rows * hidden);
    let toks: Vec<u32> = (0..pairs).map(|p| (p / top_k) as u32).collect();
    let exps: Vec<u32> = (0..pairs).map(|p| ((p * 7 + 1) % n_exp) as u32).collect();
    let wts: Vec<f32> = (0..pairs).map(|p| 0.25 + 0.1 * p as f32).collect();

    for (fi, &(scheme, _)) in FORMATS.iter().enumerate() {
        let seed_base = 90 + fi * 10;
        let mut g_blob = Vec::new();
        let mut u_blob = Vec::new();
        let mut d_blob = Vec::new();
        let mut oracle_w: Vec<(
            (Vec<i8>, Vec<f32>),
            (Vec<i8>, Vec<f32>),
            (Vec<i8>, Vec<f32>),
        )> = Vec::new();
        for e in 0..n_exp {
            // (framed blob, int8 codes, per-row f32 scales): the oracle needs
            // the integer codes, not the decoded weights - the kernel dots codes
            // in i32 and applies the row scale afterwards.
            let enc = |n: usize, k: usize, sd: usize| -> (Vec<u8>, Vec<i8>, Vec<f32>) {
                let f = host_dequant(scheme, &synth_bytes(scheme, n, k, sd), n * k);
                let (codes, scales) = grim_quant::quant_forest_per_channel(&f, n, k).expect("q");
                let mut blob = Vec::new();
                blob.extend_from_slice(&(codes.len() as u64).to_le_bytes());
                blob.extend_from_slice(&codes);
                blob.extend_from_slice(&(scales.len() as u64).to_le_bytes());
                blob.extend_from_slice(&scales);
                let codes_i8: Vec<i8> = codes.iter().map(|&b| b as i8).collect();
                let scales_f32: Vec<f32> = scales
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                (blob, codes_i8, scales_f32)
            };
            let (gb, gc, gsc) = enc(inter, hidden, seed_base + e * 3);
            let (ub, uc, usc) = enc(inter, hidden, seed_base + e * 3 + 1);
            let (db, dc, dsc) = enc(hidden, inter, seed_base + e * 3 + 2);
            g_blob.extend_from_slice(&gb);
            u_blob.extend_from_slice(&ub);
            d_blob.extend_from_slice(&db);
            oracle_w.push(((gc, gsc), (uc, usc), (dc, dsc)));
        }
        let gate_stride = (16 + inter * hidden + 4 * inter) as u64;
        let down_stride = (16 + hidden * inter + 4 * hidden) as u64;

        let g_r = upload_u8(&dev, &g_blob);
        let u_r = upload_u8(&dev, &u_blob);
        let d_r = upload_u8(&dev, &d_blob);
        let x_r = upload_f32(&dev, &x_host, vec![rows, hidden]);
        let tok_r = upload_u32(&dev, &toks);
        let exp_r = upload_u32(&dev, &exps);
        let w_r = upload_f32(&dev, &wts, vec![pairs]);
        let out_r = upload_f32(&dev, &vec![0f32; pairs * hidden], vec![pairs, hidden]);
        dev.launch_moe_forest_raven_into(
            &x_r,
            &g_r,
            &u_r,
            &d_r,
            &tok_r,
            &exp_r,
            &w_r,
            pairs,
            &out_r,
            hidden,
            inter,
            gate_stride,
            down_stride,
        )?;
        dev.synchronize();
        let got = f32s(&out_r.copy_to_host()?);

        // Oracle mirrors the kernel: Q8_1 per 32-block, integer dot, then the
        // per-row weight scale.
        let mut want = vec![0f32; pairs * hidden];
        for p in 0..pairs {
            let s = toks[p] as usize;
            let e = exps[p] as usize;
            let x_row = &x_host[s * hidden..(s + 1) * hidden];
            let ((gc, gsc), (uc, usc), (dc, dsc)) = &oracle_w[e];
            let mut act = vec![0f32; inter];
            for j in 0..inter {
                let mut g = 0f32;
                let mut u = 0f32;
                for b in 0..hidden / 32 {
                    let (q, da) = quant_q8_1_block(&x_row[b * 32..]);
                    let mut gp = 0i32;
                    let mut up = 0i32;
                    for e2 in 0..32 {
                        gp += q[e2] as i32 * gc[j * hidden + b * 32 + e2] as i32;
                        up += q[e2] as i32 * uc[j * hidden + b * 32 + e2] as i32;
                    }
                    g += gp as f32 * da;
                    u += up as f32 * da;
                }
                g *= gsc[j];
                u *= usc[j];
                act[j] = (g / (1.0 + (-g).exp())) * u;
            }
            for h in 0..hidden {
                let mut acc = 0f32;
                for b in 0..inter / 32 {
                    let (q, da) = quant_q8_1_block(&act[b * 32..]);
                    let mut dp = 0i32;
                    for e2 in 0..32 {
                        dp += q[e2] as i32 * dc[h * inter + b * 32 + e2] as i32;
                    }
                    acc += dp as f32 * da;
                }
                want[p * hidden + h] = acc * dsc[h];
            }
        }
        let rel = max_rel(&got, &want);
        eprintln!("[forest-raven-kernel] {scheme:?} pairs={pairs} rel={rel:.3e}");
        assert!(
            rel < 1e-3,
            "{scheme:?}: ForestRaven kernel vs oracle max rel {rel}"
        );
    }
    Ok(())
}

// Silence the unused-import lint when the GPU-only helpers above are the only
// users (the file is compiled on CPU-only hosts too).
#[allow(dead_code)]
fn _tensor_marker(_: &Tensor) {}

// ─── production-shape layer bench ──────────────────────────────────────────

fn median_ms(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Layer-level A/B at Qwen4's production MoE shape (256 experts, top 8,
/// hidden 2048, inter 512): the grouped K-quant dot4 path (gate/up IQ3_S,
/// down Q4_K - the checkpoint's formats) against each corvid arm on the same
/// routing. Reports ms per layer; every arm does the same routing work.
#[ignore = "ROCm production-shape corvid vs grouped perf A/B (256 experts, release only)"]
#[test]
fn corvid_vs_grouped_layer_bench() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k) = (2048usize, 512usize, 256usize, 8usize);

    // K-quant banks: one expert-strided blob per projection + pointer tables.
    let g_stride = (inter * hidden / 256) * 110; // IQ3_S
    let d_stride = (hidden * inter / 256) * 144; // Q4_K
    let mut g_blob = Vec::with_capacity(n_exp * g_stride);
    let mut u_blob = Vec::with_capacity(n_exp * g_stride);
    let mut d_blob = Vec::with_capacity(n_exp * d_stride);
    for e in 0..n_exp {
        g_blob.extend_from_slice(&synth_bytes(KQuantScheme::IQ3S, inter, hidden, e * 3));
        u_blob.extend_from_slice(&synth_bytes(KQuantScheme::IQ3S, inter, hidden, e * 3 + 1));
        d_blob.extend_from_slice(&synth_bytes(KQuantScheme::Q4K, hidden, inter, e * 3 + 2));
    }
    let g_r = upload_u8(&dev, &g_blob);
    let u_r = upload_u8(&dev, &u_blob);
    let d_r = upload_u8(&dev, &d_blob);
    let ptr_table = |base: &RocmStorage, stride: usize| -> Vec<u32> {
        let b = base.device_ptr_checked().unwrap();
        let mut v = Vec::with_capacity(n_exp * 2);
        for e in 0..n_exp {
            let p = b + (e * stride) as u64;
            v.push(p as u32);
            v.push((p >> 32) as u32);
        }
        v
    };
    let g_ptrs = upload_u32(&dev, &ptr_table(&g_r, g_stride));
    let u_ptrs = upload_u32(&dev, &ptr_table(&u_r, g_stride));
    let d_ptrs = upload_u32(&dev, &ptr_table(&d_r, d_stride));

    // WhiteCrow framed expert banks: [u64][qw u32][u64][sc bf16][u64][zr u8]
    // per expert, random u4 codes/scales/zeros (this bench measures time, not
    // values - the exactness gate is tests/ice_raven_parity.rs).
    let wc_gate_stride: u64;
    let wc_down_stride: u64;
    let wc_g_s: RocmStorage;
    let wc_u_s: RocmStorage;
    let wc_d_s: RocmStorage;
    {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let frame = |cols: usize, k: usize, rng: &mut dyn FnMut() -> u32, dst: &mut Vec<u8>| {
            let ng = k / 128;
            let wpc = k / 8;
            let mut qw = vec![0u32; cols * wpc];
            for w in qw.iter_mut() {
                let mut word = 0u32;
                for e in 0..8 {
                    word |= (rng() & 0xF) << (4 * e);
                }
                *w = word;
            }
            dst.extend_from_slice(&((qw.len() * 4) as u64).to_le_bytes());
            for w in &qw {
                dst.extend_from_slice(&w.to_le_bytes());
            }
            dst.extend_from_slice(&((cols * ng * 2) as u64).to_le_bytes());
            for _ in 0..cols * ng {
                let sc = 0.01 + ((rng() >> 8) as f32 / (1u32 << 24) as f32) * 0.25;
                dst.extend_from_slice(&((sc.to_bits() >> 16) as u16).to_le_bytes());
            }
            dst.extend_from_slice(&((cols * ng) as u64).to_le_bytes());
            for _ in 0..cols * ng {
                dst.push((rng() % 16) as u8);
            }
        };
        let mut wc_g = Vec::new();
        let mut wc_u = Vec::new();
        let mut wc_d = Vec::new();
        for _ in 0..n_exp {
            frame(inter, hidden, &mut next, &mut wc_g);
            frame(inter, hidden, &mut next, &mut wc_u);
            frame(hidden, inter, &mut next, &mut wc_d);
        }
        wc_gate_stride = (wc_g.len() / n_exp) as u64;
        wc_down_stride = (wc_d.len() / n_exp) as u64;
        wc_g_s = upload_u8(&dev, &wc_g);
        wc_u_s = upload_u8(&dev, &wc_u);
        wc_d_s = upload_u8(&dev, &wc_d);
    }

    // Corvid resident stacks from the same K-quant sources.
    let mut wr_g = Vec::new();
    let mut wr_u = Vec::new();
    let mut wr_d = Vec::new();
    let mut fr_g = Vec::new();
    let mut fr_u = Vec::new();
    let mut fr_d = Vec::new();
    for e in 0..n_exp {
        wr_g.extend_from_slice(&grim_backend_rocm::RocmDevice::encode_whiteraven_blocked(
            &synth_bytes(KQuantScheme::IQ3S, inter, hidden, e * 3),
            inter,
            hidden,
            KQuantScheme::IQ3S,
        )?);
        wr_u.extend_from_slice(&grim_backend_rocm::RocmDevice::encode_whiteraven_blocked(
            &synth_bytes(KQuantScheme::IQ3S, inter, hidden, e * 3 + 1),
            inter,
            hidden,
            KQuantScheme::IQ3S,
        )?);
        wr_d.extend_from_slice(&grim_backend_rocm::RocmDevice::encode_whiteraven_blocked(
            &synth_bytes(KQuantScheme::Q4K, hidden, inter, e * 3 + 2),
            hidden,
            inter,
            KQuantScheme::Q4K,
        )?);
        let frame = |codes: Vec<u8>, scales: Vec<u8>, dst: &mut Vec<u8>| {
            dst.extend_from_slice(&(codes.len() as u64).to_le_bytes());
            dst.extend_from_slice(&codes);
            dst.extend_from_slice(&(scales.len() as u64).to_le_bytes());
            dst.extend_from_slice(&scales);
        };
        let (gc, gs) = grim_backend_rocm::RocmDevice::encode_forest_raven(
            &synth_bytes(KQuantScheme::IQ3S, inter, hidden, e * 3),
            inter,
            hidden,
            KQuantScheme::IQ3S,
        )?;
        frame(gc, gs, &mut fr_g);
        let (uc, us) = grim_backend_rocm::RocmDevice::encode_forest_raven(
            &synth_bytes(KQuantScheme::IQ3S, inter, hidden, e * 3 + 1),
            inter,
            hidden,
            KQuantScheme::IQ3S,
        )?;
        frame(uc, us, &mut fr_u);
        let (dc, ds) = grim_backend_rocm::RocmDevice::encode_forest_raven(
            &synth_bytes(KQuantScheme::Q4K, hidden, inter, e * 3 + 2),
            hidden,
            inter,
            KQuantScheme::Q4K,
        )?;
        frame(dc, ds, &mut fr_d);
    }
    let wr_g_s = upload_u8(&dev, &wr_g);
    let wr_u_s = upload_u8(&dev, &wr_u);
    let wr_d_s = upload_u8(&dev, &wr_d);
    let fr_g_s = upload_u8(&dev, &fr_g);
    let fr_u_s = upload_u8(&dev, &fr_u);
    let fr_d_s = upload_u8(&dev, &fr_d);
    let wr_gate_stride = (inter * hidden) as u64;
    let wr_down_stride = (hidden * inter) as u64;
    let fr_gate_stride = (16 + inter * hidden + 4 * inter) as u64;
    let fr_down_stride = (16 + hidden * inter + 4 * hidden) as u64;

    // GreyRook IQ3_XXS banks: random payload bytes (this bench times, it does
    // not check values - the exactness gate is tests/grey_rook_parity.rs), with
    // a sane f16 block scale so no operand is inf/NaN.
    let gr_gate_stride = (inter * hidden / 256) * 98;
    let gr_down_stride = (hidden * inter / 256) * 98;
    let fill = |n: usize, seed: u64| -> Vec<u8> {
        let mut s = seed;
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = if i % 98 < 2 {
                if i % 98 == 0 { 0x00 } else { 0x2C }
            } else {
                (s >> 33) as u8
            };
            v.push(b);
        }
        v
    };
    let gr3_gate_stride = (inter * hidden / 256) * 110;
    let gr3_down_stride = (hidden * inter / 256) * 110;
    let gr3_g_s = upload_u8(&dev, &fill(n_exp * gr3_gate_stride, 0x4444));
    let gr3_u_s = upload_u8(&dev, &fill(n_exp * gr3_gate_stride, 0x5555));
    let gr3_d_s = upload_u8(&dev, &fill(n_exp * gr3_down_stride, 0x6666));
    let gr_g_s = upload_u8(&dev, &fill(n_exp * gr_gate_stride, 0x1111));
    let gr_u_s = upload_u8(&dev, &fill(n_exp * gr_gate_stride, 0x2222));
    let gr_d_s = upload_u8(&dev, &fill(n_exp * gr_down_stride, 0x3333));

    let iters = |rows: usize| if rows <= 2 { 20 } else { 5 };
    for rows in [1usize, 2, 256] {
        let pairs = rows * top_k;
        let x_host = lcg_vec(9, rows * hidden);
        let x_r = upload_f32(&dev, &x_host, vec![rows, hidden]);
        let toks: Vec<u32> = (0..pairs).map(|p| (p / top_k) as u32).collect();
        let exps: Vec<u32> = (0..pairs).map(|p| ((p * 37 + 11) % n_exp) as u32).collect();
        let wts: Vec<f32> = (0..pairs).map(|p| 0.3 + 0.05 * (p % 7) as f32).collect();
        let tok_r = upload_u32(&dev, &toks);
        let exp_r = upload_u32(&dev, &exps);
        let w_r = upload_f32(&dev, &wts, vec![pairs]);

        // Grouped K-quant scratch.
        let x_q81 = upload_u8(&dev, &vec![0u8; rows * (hidden / 32) * 36]);
        let gate_out = upload_f32(&dev, &vec![0f32; pairs * inter], vec![pairs, inter]);
        let up_out = upload_f32(&dev, &vec![0f32; pairs * inter], vec![pairs, inter]);
        let act_q81 = upload_u8(&dev, &vec![0u8; pairs * (inter / 32) * 36]);
        let part = upload_f32(&dev, &vec![0f32; pairs * hidden], vec![pairs, hidden]);
        let out_r = upload_f32(&dev, &vec![0f32; rows * hidden], vec![rows, hidden]);

        let run_grouped = || -> GrimResult<()> {
            dev.launch_quantize_q8_1(&x_r, &x_q81, rows, hidden)?;
            if rows == 1 {
                dev.launch_dot4_moe_gate_up_grouped(
                    0, &x_q81, &g_ptrs, &u_ptrs, &exp_r, &gate_out, &up_out, top_k, inter, hidden,
                )?;
            } else {
                dev.launch_dot4_moe_gate_up_grouped_batched(
                    0, &x_q81, &g_ptrs, &u_ptrs, &exp_r, &gate_out, &up_out, rows, top_k, inter,
                    hidden,
                )?;
            }
            dev.launch_silu_mul_quantize_q8_1(&gate_out, &up_out, &act_q81, pairs, inter)?;
            if rows == 1 {
                dev.launch_dot4_moe_grouped(
                    1, &act_q81, &d_ptrs, &exp_r, &part, top_k, hidden, inter, false,
                )?;
            } else {
                dev.launch_dot4_moe_grouped_batched(
                    1, &act_q81, &d_ptrs, &exp_r, &part, rows, top_k, hidden, inter, false,
                )?;
            }
            dev.launch_dot4_moe_rows_reduce_w_batched(
                &part, &w_r, &out_r, rows, hidden, top_k, 1.0,
            )?;
            Ok(())
        };
        let run_wr = || -> GrimResult<()> {
            dev.moe_fused_dispatch_whiteraven_into(
                &x_r,
                &wr_g_s,
                &wr_u_s,
                &wr_d_s,
                &tok_r,
                &exp_r,
                &w_r,
                pairs,
                &part,
                hidden,
                inter,
                wr_gate_stride,
                wr_down_stride,
            )?;
            Ok(())
        };
        let run_fr = || -> GrimResult<()> {
            dev.launch_moe_forest_raven_into(
                &x_r,
                &fr_g_s,
                &fr_u_s,
                &fr_d_s,
                &tok_r,
                &exp_r,
                &w_r,
                pairs,
                &part,
                hidden,
                inter,
                fr_gate_stride,
                fr_down_stride,
            )?;
            Ok(())
        };
        let run_ice = || -> GrimResult<()> {
            dev.launch_ice_raven_moe_dispatch(
                &x_r,
                &wr_g_s,
                &wr_u_s,
                &wr_d_s,
                &tok_r,
                &exp_r,
                &w_r,
                pairs,
                &part,
                hidden,
                inter,
                wr_gate_stride,
                wr_down_stride,
            )?;
            Ok(())
        };
        let run_gr3 = || -> GrimResult<()> {
            dev.launch_grey_rook_moe_dispatch(
                &x_r,
                &gr3_g_s,
                &gr3_u_s,
                &gr3_d_s,
                &tok_r,
                &exp_r,
                &w_r,
                pairs,
                &part,
                hidden,
                inter,
                gr3_gate_stride as u64,
                gr3_down_stride as u64,
                1,
            )?;
            Ok(())
        };
        let run_gr = || -> GrimResult<()> {
            dev.launch_grey_rook_moe_dispatch(
                &x_r,
                &gr_g_s,
                &gr_u_s,
                &gr_d_s,
                &tok_r,
                &exp_r,
                &w_r,
                pairs,
                &part,
                hidden,
                inter,
                gr_gate_stride as u64,
                gr_down_stride as u64,
                0,
            )?;
            Ok(())
        };
        let run_ice4 = || -> GrimResult<()> {
            dev.launch_ice_raven_iu4_moe_dispatch(
                &x_r,
                &wc_g_s,
                &wc_u_s,
                &wc_d_s,
                &tok_r,
                &exp_r,
                &w_r,
                pairs,
                &part,
                hidden,
                inter,
                wc_gate_stride,
                wc_down_stride,
            )?;
            Ok(())
        };

        let measure = |f: &dyn Fn() -> GrimResult<()>| -> GrimResult<f64> {
            // warm-up (JIT + first-touch)
            f()?;
            dev.synchronize();
            let mut samples = Vec::new();
            for _ in 0..iters(rows) {
                let t = std::time::Instant::now();
                f()?;
                dev.synchronize();
                samples.push(t.elapsed().as_secs_f64() * 1e3);
            }
            Ok(median_ms(samples))
        };
        let grp = measure(&run_grouped)?;
        let wr = measure(&run_wr)?;
        let fr = measure(&run_fr)?;
        let ice = measure(&run_ice)?;
        let ice4 = measure(&run_ice4)?;
        let gr = measure(&run_gr)?;
        let gr3 = measure(&run_gr3)?;
        eprintln!(
            "[corvid-bench] rows={rows} pairs={pairs} grouped={grp:.3} ms whiteraven={wr:.3} ms ({:.2}x) forestraven={fr:.3} ms ({:.2}x) iceraven={ice:.3} ms ({:.2}x) iceraven_iu4={ice4:.3} ms ({:.2}x) greyrook={gr:.3} ms ({:.2}x) greyrook_iq3s={gr3:.3} ms ({:.2}x)",
            grp / wr,
            grp / fr,
            grp / ice,
            grp / ice4,
            grp / gr,
            grp / gr3
        );
    }
    Ok(())
}
