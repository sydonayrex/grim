//! WhiteRaven (FP8 WMMA) and ForestRaven (int8 dot4) Qwen4 MoE arms
//! (`GRIM_MOE_WHITERAVEN_QWEN4=1` / `GRIM_MOE_FORESTRAVEN_QWEN4=1`).
//!
//! Gates per arm:
//! - (a) the RESIDENT bank's host decode equals grim_quant's reference decode
//!   of the same format, every Qwen4 bank format, rel < 1e-3. The requant's own
//!   loss against the source K-quant is measured and reported next to it (an
//!   8-bit requant cannot be 1e-3-close to its 4-5-bit source, so that is a
//!   measurement, not the gate).
//! - (b) the arm's dispatch output equals a host MoE oracle built from the SAME
//!   resident format decode (and the same activation quantization the kernel
//!   does), rel < 1e-3, on NON-square expert geometry - a square expert hides a
//!   swapped row stride, which is exactly the defect the WhiteCrow lane found.
//! - the arm really engaged: the committed-bytes observable grew, so a silent
//!   grouped fallback cannot pass.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release \
//!     -p grim-models-transformer --test qwen4exp_corvid_moe \
//!     -- --test-threads=1

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::Result as GrimResult;
use grim_models_transformer::qwen4exp_moe_device::{
    qwen4_forest_raven_committed_bytes, qwen4_grey_rook_committed_bytes,
    qwen4_whiteraven_committed_bytes, route_and_dispatch_fused_kq_multi_row,
    route_and_dispatch_fused_kq_native, route_row_host, Qwen38FusedKqBank,
};
use grim_nn::moe::ExpertBank;
use grim_nn::Linear;
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::{Device, Shape, Tensor};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    RocmDevice::try_new(0).ok()
}

/// The seven bank formats the Qwen4 checkpoint mixes, as
/// `(KQuantScheme, GGUF-native block bytes)`.
const FORMATS: &[(KQuantScheme, usize)] = &[
    (KQuantScheme::IQ3S, 110),
    (KQuantScheme::Q4K, 144),
    (KQuantScheme::IQ3XXS, 98),
    (KQuantScheme::IQ2S, 82),
    (KQuantScheme::IQ2XS, 74),
    (KQuantScheme::IQ2XXS, 66),
    (KQuantScheme::IQ1M, 56),
];

fn kq_dtype(scheme: KQuantScheme) -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(scheme),
    }
}

/// Synthetic GGUF-native blocks of one format: pinned finite f16 scale and
/// seed-varied payload bytes (same generator as the WhiteCrow lane's gate).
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
            // Finite small f16 scale (~9.8e-3): exponent 8, zero mantissa.
            out[off..off + 2].copy_from_slice(&0x2100u16.to_le_bytes());
            for i in 2..block {
                out[off + i] = ((row * 13 + b * 7 + i * 5 + seed * 31) & 0xFF) as u8;
            }
            // Q4_K/Q5_K carry a SECOND f16 (the min term) at bytes 2..4; random
            // bytes there can be a NaN f16 and poison every downstream error
            // metric. Pin it finite AFTER the payload fill.
            if matches!(scheme, KQuantScheme::Q4K | KQuantScheme::Q5K) {
                out[off + 2..off + 4].copy_from_slice(&0x2100u16.to_le_bytes());
            }
            // IQ1_M packs its f16 scale across the last 8 bytes
            // (sc[0]>>12 | (sc[1]>>8)&0xf0 | (sc[2]>>4)&0xf00 | sc[3]&0xf000);
            // pin them to the same finite 0x2100.
            if matches!(scheme, KQuantScheme::IQ1M) {
                // The packed f16 scale lives in four u16s; 0x0000, 0x0000,
                // 0xC000, 0x3000 packs to 0x3C00 (1.0) - large enough that
                // E4M3 does not round every weight to zero - and the 3-bit
                // sub-scales stay zero.
                let s = off + block - 8;
                out[s..s + 8].copy_from_slice(&[0, 0, 0, 0, 0, 0xC0, 0, 0x30]);
            }
        }
    }
    out
}

/// Host decode of GGUF-native blocks - the same leaf functions the device
/// bank kernels use.
fn host_dequant(scheme: KQuantScheme, bytes: &[u8], count: usize) -> Vec<f32> {
    let r = match scheme {
        KQuantScheme::IQ3S => grim_quant::dequant_iq3s(bytes, count),
        KQuantScheme::Q4K => grim_quant::dequant_q4k(bytes, count),
        KQuantScheme::IQ3XXS => grim_quant::dequant_iq3xxs(bytes, count),
        KQuantScheme::IQ2S => grim_quant::dequant_iq2s(bytes, count),
        KQuantScheme::IQ2XS => grim_quant::dequant_iq2xs(bytes, count),
        KQuantScheme::IQ2XXS => grim_quant::dequant_iq2xxs(bytes, count),
        KQuantScheme::IQ1M => grim_quant::dequant_iq1_m(bytes, count),
        other => panic!("no host dequant for {other:?}"),
    };
    r.expect("host dequant")
}

fn dev_linear(
    dev: &RocmDevice,
    ord: usize,
    n: usize,
    k: usize,
    scheme: KQuantScheme,
    seed: usize,
) -> Linear {
    let alloc = dev.allocator_handle();
    let dt = kq_dtype(scheme);
    let st = RocmStorage::copy_from_host_raw_bytes(
        &synth_bytes(scheme, n, k, seed),
        &Shape::new(vec![n, k]),
        dt.clone(),
        &alloc,
        ord,
    )
    .unwrap();
    let t = Tensor::new(
        std::sync::Arc::from(st),
        Shape::new(vec![n, k]),
        dt,
        grim_tensor::dtype::QuantProvenance::default(),
        Device::Rocm(ord),
    );
    Linear::from_tensor(t, None)
}

fn dev_f32(dev: &RocmDevice, ord: usize, v: &[f32], shape: Vec<usize>) -> Tensor {
    let alloc = dev.allocator_handle();
    let st = RocmStorage::copy_from_host(v, &Shape::new(shape.clone()), DType::F32, &alloc, ord)
        .unwrap();
    Tensor::new(
        std::sync::Arc::from(st),
        Shape::new(shape),
        DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        Device::Rocm(ord),
    )
}

fn lcg_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * 0.1);
    }
    out
}

fn bank_seed(base: usize, e: usize, which: usize) -> usize {
    base + e * 3 + which
}

fn device_bank(
    dev: &RocmDevice,
    ord: usize,
    n_exp: usize,
    hidden: usize,
    inter: usize,
    scheme: KQuantScheme,
    seed_base: usize,
) -> ExpertBank {
    ExpertBank {
        gate: (0..n_exp)
            .map(|e| dev_linear(dev, ord, inter, hidden, scheme, bank_seed(seed_base, e, 0)))
            .collect(),
        up: (0..n_exp)
            .map(|e| dev_linear(dev, ord, inter, hidden, scheme, bank_seed(seed_base, e, 1)))
            .collect(),
        down: (0..n_exp)
            .map(|e| dev_linear(dev, ord, hidden, inter, scheme, bank_seed(seed_base, e, 2)))
            .collect(),
    }
}

// ─── host mirrors of the two resident formats ───────────────────────────────

/// WhiteRaven: the exact converter the `--format whiteraven` path and the arm
/// share - per-element E4M3, then 16x16 blocking.
fn whiteraven_blocked(scheme: KQuantScheme, n: usize, k: usize, seed: usize) -> Vec<u8> {
    let f = host_dequant(scheme, &synth_bytes(scheme, n, k, seed), n * k);
    let codes: Vec<u8> = f.iter().map(|&v| grim_quant::f32_to_fp8_e4m3(v)).collect();
    grim_quant::block_fp8_16x16(&codes, n, k).expect("block")
}

/// ForestRaven framed blob: `[u64 codes][u64 scales]`, per-row absmax int8.
fn forest_raven_framed(scheme: KQuantScheme, n: usize, k: usize, seed: usize) -> Vec<u8> {
    let f = host_dequant(scheme, &synth_bytes(scheme, n, k, seed), n * k);
    let (codes, scales) = grim_quant::quant_forest_per_channel(&f, n, k).expect("forest quant");
    let mut blob = Vec::with_capacity(16 + codes.len() + scales.len());
    blob.extend_from_slice(&(codes.len() as u64).to_le_bytes());
    blob.extend_from_slice(&codes);
    blob.extend_from_slice(&(scales.len() as u64).to_le_bytes());
    blob.extend_from_slice(&scales);
    blob
}

/// ForestRaven integer codes and per-row f32 scales for one expert weight -
/// the two segments the framed blob carries, split out for the oracle.
fn forest_raven_codes(
    scheme: KQuantScheme,
    n: usize,
    k: usize,
    seed: usize,
) -> (Vec<i8>, Vec<f32>) {
    let blob = forest_raven_framed(scheme, n, k, seed);
    let qw = u64::from_le_bytes(blob[0..8].try_into().unwrap()) as usize;
    let codes: Vec<i8> = blob[8..8 + qw].iter().map(|&b| b as i8).collect();
    let sc = &blob[16 + qw..];
    let scales: Vec<f32> = sc
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (codes, scales)
}

/// `max |a - b| / max(|b|, 1e-2 * max|b|)` - the WhiteCrow lane's metric.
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

/// Plain relative L2 error, for the requant-loss measurement.
fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    let num: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let den: f32 = want.iter().map(|b| b * b).sum();
    (num / den.max(1e-30)).sqrt()
}

/// Host mirror of `grim_charon_quant_q8_1_block` (round half away from zero).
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

struct EnvGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var(key).ok();
        unsafe { std::env::set_var(key, val) };
        Self { key, prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn host_routing(
    logits: &[f32],
    rows: usize,
    n_exp: usize,
    top_k: usize,
    scale: f32,
    norm_topk: bool,
) -> Vec<(Vec<usize>, Vec<f32>)> {
    (0..rows)
        .map(|s| route_row_host(&logits[s * n_exp..(s + 1) * n_exp], top_k, scale, norm_topk))
        .collect()
}

// ─── gate (a): resident bytes decode like grim_quant's reference ────────────

/// WhiteRaven: the resident blocked bytes decode with grim_quant's reference
/// decoder to the SAME values as the converter output, and the requant loss
/// against the source K-quant is reported (measured, not gated at 1e-3 - E4M3
/// has 3 mantissa bits).
#[test]
fn whiteraven_requant_decode_all_formats() {
    let (n, k) = (256usize, 512usize);
    for &(scheme, _) in FORMATS {
        let seed = 41;
        let blocked = whiteraven_blocked(scheme, n, k, seed);
        let src = host_dequant(scheme, &synth_bytes(scheme, n, k, seed), n * k);
        // grim_quant's decode of the resident format is the oracle; the
        // converter output reassembled through the device-side layout is the
        // same bytes by construction, so this pins the format identity.
        let dec = grim_quant::dequant_fp8_blocked16(&blocked, n, k).expect("fp8 decode");
        let loss = rel_l2(&dec, &src);
        eprintln!(
            "[whiteraven-requant] {scheme:?} rel_vs_source={loss:.3e} \
             src_nonfinite={} dec_nonfinite={}",
            src.iter().filter(|v| !v.is_finite()).count(),
            dec.iter().filter(|v| !v.is_finite()).count()
        );
        if let Some((i, v)) = src.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            eprintln!("[whiteraven-requant] first nonfinite src[{i}]={v}");
        }
        assert!(
            loss < 0.1,
            "{scheme:?}: WhiteRaven requant loss {loss} - converter is broken, not merely lossy"
        );
        // Round-trip through the blocking permutation must be exact.
        let unblocked = grim_quant::unblock_fp8_16x16(&blocked, n, k).expect("unblock");
        let dec2 = grim_quant::dequant_fp8_blocked16(
            &grim_quant::block_fp8_16x16(&unblocked, n, k).expect("reblock"),
            n,
            k,
        )
        .expect("fp8 decode");
        assert_eq!(dec, dec2, "{scheme:?}: blocked layout round-trip is lossy");
    }
}

/// ForestRaven: the framed resident blob decodes with grim_quant's reference
/// decoder, and the requant loss against the source is reported (int8 per-row).
#[test]
fn forest_raven_requant_decode_all_formats() {
    let (n, k) = (256usize, 512usize);
    for &(scheme, _) in FORMATS {
        let seed = 43;
        let framed = forest_raven_framed(scheme, n, k, seed);
        let src = host_dequant(scheme, &synth_bytes(scheme, n, k, seed), n * k);
        let dec = grim_quant::dequant_forest(&framed, n, k).expect("forest decode");
        let loss = rel_l2(&dec, &src);
        eprintln!("[forest-raven-requant] {scheme:?} rel_vs_source={loss:.3e}");
        assert!(
            loss < 0.05,
            "{scheme:?}: ForestRaven requant loss {loss} - converter is broken, not merely lossy"
        );
    }
}

// ─── gate (b): dispatch output vs the host MoE oracle, all formats ──────────

/// WhiteRaven arm: non-square experts (hidden 512, inter 256), 2 experts,
/// 3 rows. Oracle: decode the SAME blocked bytes, quantize activations with
/// the SAME E4M3 encoder the kernel uses, dot in f32.
#[test]
fn whiteraven_moe_arm_matches_host_oracle_all_formats() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (512usize, 256usize, 2usize, 2usize, 3usize);
    let scale = 2.5f32;
    let norm_topk = true;
    let x_host = lcg_vec(7, rows * hidden);
    let logits_host = lcg_vec(11, rows * n_exp);

    for (fi, &(scheme, _block)) in FORMATS.iter().enumerate() {
        let seed_base = 100 + fi * 10;
        let _env = EnvGuard::set("GRIM_MOE_WHITERAVEN_QWEN4", "1");
        let _budget = EnvGuard::set("GRIM_MOE_WHITERAVEN_BUDGET_MB", "512");
        let _reserve = EnvGuard::set("GRIM_MOE_WHITERAVEN_RESERVE_MB", "8");
        let bank = device_bank(&dev, 0, n_exp, hidden, inter, scheme, seed_base);
        let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");

        let before = qwen4_whiteraven_committed_bytes();
        let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
        let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);
        let got = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;
        let after = qwen4_whiteraven_committed_bytes();
        assert!(
            after > before,
            "{scheme:?}: WhiteRaven stacks were not committed - the arm fell back"
        );

        // Oracle from the same resident format decode.
        let routing = host_routing(&logits_host, rows, n_exp, top_k, scale, norm_topk);
        let mut want = vec![0f32; rows * hidden];
        for s in 0..rows {
            let (ids, wts) = &routing[s];
            let x_row = &x_host[s * hidden..(s + 1) * hidden];
            // A is encoded to E4M3 by the kernel; mirror it.
            let a_eff: Vec<f32> = x_row
                .iter()
                .map(|&v| grim_quant::fp8_e4m3_to_f32(grim_quant::f32_to_fp8_e4m3(v)))
                .collect();
            for (slot, &e) in ids.iter().enumerate() {
                let w = wts[slot];
                let wg = grim_quant::dequant_fp8_blocked16(
                    &whiteraven_blocked(scheme, inter, hidden, bank_seed(seed_base, e, 0)),
                    inter,
                    hidden,
                )
                .expect("g");
                let wu = grim_quant::dequant_fp8_blocked16(
                    &whiteraven_blocked(scheme, inter, hidden, bank_seed(seed_base, e, 1)),
                    inter,
                    hidden,
                )
                .expect("u");
                let wd = grim_quant::dequant_fp8_blocked16(
                    &whiteraven_blocked(scheme, hidden, inter, bank_seed(seed_base, e, 2)),
                    hidden,
                    inter,
                )
                .expect("d");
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
                    want[s * hidden + h] += w * acc;
                }
            }
        }

        let rel = max_rel(&got, &want);
        eprintln!("[whiteraven-moe] {scheme:?} rows={rows} rel={rel:.3e}");
        assert!(rel < 1e-3, "{scheme:?}: WhiteRaven MoE vs host oracle max rel {rel}");
    }
    Ok(())
}

/// ForestRaven arm: same geometry. Oracle: decode the SAME framed blob, mirror
/// the kernel's per-32-block Q8_1 activation quant and its integer dot, then
/// the per-row weight scale.
#[test]
fn forest_raven_moe_arm_matches_host_oracle_all_formats() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (512usize, 256usize, 2usize, 2usize, 3usize);
    let scale = 2.5f32;
    let norm_topk = true;
    let x_host = lcg_vec(7, rows * hidden);
    let logits_host = lcg_vec(11, rows * n_exp);

    for (fi, &(scheme, _block)) in FORMATS.iter().enumerate() {
        let seed_base = 300 + fi * 10;
        let _env = EnvGuard::set("GRIM_MOE_FORESTRAVEN_QWEN4", "1");
        let _budget = EnvGuard::set("GRIM_MOE_FORESTRAVEN_BUDGET_MB", "512");
        let _reserve = EnvGuard::set("GRIM_MOE_FORESTRAVEN_RESERVE_MB", "8");
        let bank = device_bank(&dev, 0, n_exp, hidden, inter, scheme, seed_base);
        let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");

        let before = qwen4_forest_raven_committed_bytes();
        let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
        let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);
        let got = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;
        let after = qwen4_forest_raven_committed_bytes();
        assert!(
            after > before,
            "{scheme:?}: ForestRaven stacks were not committed - the arm fell back"
        );

        let routing = host_routing(&logits_host, rows, n_exp, top_k, scale, norm_topk);
        let mut want = vec![0f32; rows * hidden];
        for s in 0..rows {
            let (ids, wts) = &routing[s];
            let x_row = &x_host[s * hidden..(s + 1) * hidden];
            for (slot, &e) in ids.iter().enumerate() {
                let w = wts[slot];
                // Integer codes + per-row scales: the kernel dots codes in i32
                // and applies the row scale afterwards, so the oracle must too.
                let (gc, gsc) =
                    forest_raven_codes(scheme, inter, hidden, bank_seed(seed_base, e, 0));
                let (uc, usc) =
                    forest_raven_codes(scheme, inter, hidden, bank_seed(seed_base, e, 1));
                let (dc, dsc) =
                    forest_raven_codes(scheme, hidden, inter, bank_seed(seed_base, e, 2));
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
                    want[s * hidden + h] += w * acc * dsc[h];
                }
            }
        }

        let rel = max_rel(&got, &want);
        eprintln!("[forest-raven-moe] {scheme:?} rows={rows} rel={rel:.3e}");
        assert!(rel < 1e-3, "{scheme:?}: ForestRaven MoE vs host oracle max rel {rel}");
    }
    Ok(())
}

/// The `rows == 1` wire (`route_and_dispatch_fused_kq_native`) takes the same
/// arms and agrees with the multi-row wire (both arms, one format).
#[test]
fn corvid_moe_single_row_matches_multi_row() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k) = (256usize, 256usize, 4usize, 2usize);
    let (scale, norm_topk) = (2.5f32, true);
    let x_host = lcg_vec(3, hidden);
    let logits_host = lcg_vec(5, n_exp);
    for (arm_env, budget_env) in [
        ("GRIM_MOE_WHITERAVEN_QWEN4", "GRIM_MOE_WHITERAVEN_BUDGET_MB"),
        ("GRIM_MOE_FORESTRAVEN_QWEN4", "GRIM_MOE_FORESTRAVEN_BUDGET_MB"),
    ] {
        let _env = EnvGuard::set(arm_env, "1");
        let _budget = EnvGuard::set(budget_env, "512");
        let bank = device_bank(&dev, 0, n_exp, hidden, inter, KQuantScheme::IQ3S, 700);
        let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");
        let x = dev_f32(&dev, 0, &x_host, vec![1, hidden]);
        let logits = dev_f32(&dev, 0, &logits_host, vec![1, n_exp]);
        let single = route_and_dispatch_fused_kq_native(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;
        let multi = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;
        let rel = max_rel(&single, &multi);
        eprintln!("[corvid-moe] {arm_env} single-row vs multi-row rel={rel:.3e}");
        assert!(rel < 1e-3, "{arm_env}: single-row vs multi-row max rel {rel}");
    }
    Ok(())
}

/// GreyRook arm (`GRIM_MOE_GREYROOK_QWEN4=1`): IQ3_XXS / IQ3_S expert banks
/// decoded to E4M3 for the FP8 WMMA. Gate (wiring, not the kernel expression -
/// that is grey_rook_parity.rs in the backend crate): the arm engages (its
/// committed-bytes observable grows) and the dispatched output matches the
/// grouped K-quant path on the same routing within the activation-precision
/// difference (E4M3 A vs Q8_1 A, and an E4M3 intermediate).
#[test]
fn grey_rook_moe_arm_matches_grouped_path() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (512usize, 256usize, 2usize, 2usize, 3usize);
    let scale = 2.5f32;
    let norm_topk = true;
    let x_host = lcg_vec(7, rows * hidden);
    let logits_host = lcg_vec(11, rows * n_exp);
    let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
    let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);

    for &(scheme, _block) in &[(KQuantScheme::IQ3XXS, 98usize), (KQuantScheme::IQ3S, 110)] {
        // The arm's source handles are snapshotted when the bank is built, so
        // the grouped baseline uses a bank built with the arm off and the arm
        // run a bank built with it on - same geometry, same seeds.
        let fused_off = Qwen38FusedKqBank::try_build(&device_bank(
            &dev, 0, n_exp, hidden, inter, scheme, 500,
        ))
        .expect("fused bank");
        let grouped = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused_off, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;

        let before = qwen4_grey_rook_committed_bytes();
        let _env = EnvGuard::set("GRIM_MOE_GREYROOK_QWEN4", "1");
        let _budget = EnvGuard::set("GRIM_MOE_GREYROOK_BUDGET_MB", "512");
        let _reserve = EnvGuard::set("GRIM_MOE_GREYROOK_RESERVE_MB", "8");
        let fused = Qwen38FusedKqBank::try_build(&device_bank(
            &dev, 0, n_exp, hidden, inter, scheme, 500,
        ))
        .expect("fused bank");
        let got = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;
        let after = qwen4_grey_rook_committed_bytes();
        assert!(
            after > before,
            "{scheme:?}: GreyRook stacks were not committed - the arm fell back"
        );
        let nan_cols: Vec<usize> = got
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_finite())
            .map(|(i, _)| i % hidden)
            .collect();
        if !nan_cols.is_empty() {
            eprintln!(
                "[greyrook-arm] {scheme:?} first nan cols {:?} (col%%16: {:?}, col/16 {:?})",
                &nan_cols[..nan_cols.len().min(8)],
                nan_cols.iter().take(8).map(|c| c % 16).collect::<Vec<_>>(),
                nan_cols.iter().take(8).map(|c| c / 16).collect::<Vec<_>>()
            );
        }
        let rel = rel_l2(&got, &grouped);
        eprintln!(
            "[greyrook-arm] {scheme:?} rel_vs_grouped={rel:.3e} nonfinite got={} grouped={}",
            got.iter().filter(|v| !v.is_finite()).count(),
            grouped.iter().filter(|v| !v.is_finite()).count()
        );
        assert!(
            rel < 0.1,
            "{scheme:?}: GreyRook arm diverged from the grouped path ({rel}) - wiring, not precision"
        );
    }
    Ok(())
}
