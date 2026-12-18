//! WhiteCrow u4-group128 Qwen4 MoE arm (`GRIM_MOE_WHITECROW_QWEN4=1`):
//! `route_and_dispatch_fused_kq_multi_row` / `_native` dispatch
//! `grim_moe_fused_dispatch_whitecrow` over the Qwen4 expert banks requantized
//! to WhiteCrow.
//!
//! Gate: the kernel output equals a host oracle built from grim_quant's own
//! WhiteCrow decode (`dequant_ostquant_w4a4` over the same
//! `quant_ostquant_w4_group128` lanes), every bank format, rel < 1e-3. The
//! arm's VRAM commitment is asserted through the committed-bytes observable,
//! so a silent fallback to the grouped path cannot pass this gate.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release \
//!     -p grim-models-transformer --test qwen4exp_whitecrow_moe \
//!     -- --test-threads=1

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::Result as GrimResult;
use grim_models_transformer::qwen4exp_moe_device::{
    qwen4_whitecrow_committed_bytes, route_and_dispatch_fused_kq_multi_row,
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
/// seed-varied payload bytes. Content is irrelevant to the parity claim; only
/// finiteness and per-expert variation matter.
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

/// Device bank Linear in one format (uploaded through the real uploader, so
/// IQ2_XXS gets its 80-byte repack).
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

/// Host mirror of one expert bank, decoded through the SAME WhiteCrow lanes the
/// device arm builds: dequantize the GGUF bytes, `quant_ostquant_w4_group128`,
/// then `dequant_ostquant_w4a4` (grim_quant's reference WhiteCrow decode).
struct HostWhiteCrowBank {
    n_exp: usize,
    hidden: usize,
    inter: usize,
    scheme: KQuantScheme,
    seed_base: usize,
    cache: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>, Vec<f32>)>,
}

impl HostWhiteCrowBank {
    fn new(n_exp: usize, hidden: usize, inter: usize, scheme: KQuantScheme, seed_base: usize) -> Self {
        Self {
            n_exp,
            hidden,
            inter,
            scheme,
            seed_base,
            cache: std::collections::HashMap::new(),
        }
    }

    fn decode(&self, n: usize, k: usize, seed: usize) -> Vec<f32> {
        let bytes = synth_bytes(self.scheme, n, k, seed);
        let f32w = host_dequant(self.scheme, &bytes, n * k);
        let (qw, sc, zr) = grim_quant::quant_ostquant_w4_group128(&f32w, n, k).expect("quant");
        grim_quant::dequant_ostquant_w4a4(&qw, &sc, &zr, &[n, k], 128).expect("whitecrow decode")
    }

    fn expert(&mut self, e: usize) -> &(Vec<f32>, Vec<f32>, Vec<f32>) {
        assert!(e < self.n_exp);
        if !self.cache.contains_key(&e) {
            let (h, i) = (self.hidden, self.inter);
            let g = self.decode(i, h, bank_seed(self.seed_base, e, 0));
            let u = self.decode(i, h, bank_seed(self.seed_base, e, 1));
            let d = self.decode(h, i, bank_seed(self.seed_base, e, 2));
            self.cache.insert(e, (g, u, d));
        }
        &self.cache[&e]
    }
}

/// Host MoE oracle over WhiteCrow-decoded expert weights.
fn host_moe_rows(
    x: &[f32],
    routing: &[(Vec<usize>, Vec<f32>)],
    rows: &[usize],
    banks: &mut HostWhiteCrowBank,
    out: &mut [f32],
) {
    let hidden = banks.hidden;
    let inter = banks.inter;
    for &s in rows {
        let (ids, wts) = &routing[s];
        for (slot, &e) in ids.iter().enumerate() {
            let w = wts[slot];
            let (wg, wu, wd) = banks.expert(e);
            let mut act = vec![0f32; inter];
            for j in 0..inter {
                let mut g = 0f32;
                let mut u = 0f32;
                for kk in 0..hidden {
                    let xv = x[s * hidden + kk];
                    g += wg[j * hidden + kk] * xv;
                    u += wu[j * hidden + kk] * xv;
                }
                act[j] = (g / (1.0 + (-g).exp())) * u;
            }
            for d in 0..hidden {
                let mut acc = 0f32;
                for j in 0..inter {
                    acc += wd[d * inter + j] * act[j];
                }
                out[s * hidden + d] += w * acc;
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

/// `max |a - b| / max(|b|, 1e-2 * max|b|)` with the worst element reported.
fn max_rel(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let floor = 1e-2 * scale;
    let mut worst = (0.0f32, 0usize, 0.0f32, 0.0f32);
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let rel = (a - b).abs() / b.abs().max(floor);
        if rel > worst.0 {
            worst = (rel, i, *a, *b);
        }
    }
    eprintln!(
        "[tol] scale={scale:.3e} worst rel={:.3e} at [{}] got={} want={} abs={:.3e}",
        worst.0,
        worst.1,
        worst.2,
        worst.3,
        (worst.2 - worst.3).abs()
    );
    worst.0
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

/// Every bank format: the WhiteCrow arm's output matches the host oracle built
/// from grim_quant's WhiteCrow decode, rel < 1e-3, and the arm really engaged
/// (committed VRAM grew - a silent grouped fallback cannot pass).
#[test]
fn whitecrow_moe_arm_matches_host_oracle_all_formats() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    // NON-square expert geometry (hidden != inter): the kernel's per-projection
    // group-row strides only coincide when they are equal, so a square bank
    // cannot catch a swapped stride.
    let (hidden, inter, n_exp, top_k, rows) = (512usize, 256usize, 2usize, 2usize, 3usize);
    let scale = 2.5f32;
    let norm_topk = false;
    let x_host = lcg_vec(7, rows * hidden);
    let logits_host = lcg_vec(11, rows * n_exp);

    for (fi, &(scheme, _block)) in FORMATS.iter().enumerate() {
        let seed_base = 100 + fi * 10;
        let _env = EnvGuard::set("GRIM_MOE_WHITECROW_QWEN4", "1");
        let _budget = EnvGuard::set("GRIM_MOE_WHITECROW_BUDGET_MB", "512");
        let bank = device_bank(&dev, 0, n_exp, hidden, inter, scheme, seed_base);
        let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");

        let before = qwen4_whitecrow_committed_bytes();
        let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
        let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);
        let got = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;
        let after = qwen4_whitecrow_committed_bytes();
        assert!(
            after > before,
            "{scheme:?}: WhiteCrow stacks were not committed - the arm fell back"
        );

        let routing = host_routing(&logits_host, rows, n_exp, top_k, scale, norm_topk);
        let mut banks = HostWhiteCrowBank::new(n_exp, hidden, inter, scheme, seed_base);
        let mut want = vec![0f32; rows * hidden];
        host_moe_rows(&x_host, &routing, &(0..rows).collect::<Vec<_>>(), &mut banks, &mut want);

        let rel = max_rel(&got, &want);
        eprintln!("[whitecrow-moe] {scheme:?} rows={rows} rel={rel:.3e}");
        assert!(rel < 1e-3, "{scheme:?}: WhiteCrow MoE vs host oracle max rel {rel}");
    }
    Ok(())
}

/// The `rows == 1` wire (`route_and_dispatch_fused_kq_native`) takes the same
/// arm and agrees with the multi-row wire.
#[test]
fn whitecrow_moe_single_row_matches_multi_row() -> GrimResult<()> {    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let _env = EnvGuard::set("GRIM_MOE_WHITECROW_QWEN4", "1");
    let _budget = EnvGuard::set("GRIM_MOE_WHITECROW_BUDGET_MB", "512");
    let (hidden, inter, n_exp, top_k) = (256usize, 256usize, 4usize, 2usize);
    let (scale, norm_topk) = (2.5f32, false);
    let bank = device_bank(&dev, 0, n_exp, hidden, inter, KQuantScheme::IQ3S, 700);
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");

    let x_host = lcg_vec(3, hidden);
    let logits_host = lcg_vec(5, n_exp);
    let x = dev_f32(&dev, 0, &x_host, vec![1, hidden]);
    let logits = dev_f32(&dev, 0, &logits_host, vec![1, n_exp]);
    let single = route_and_dispatch_fused_kq_native(&x, &logits, &fused, n_exp, top_k, scale, norm_topk)?
        .to_vec_f32()?;
    let multi = route_and_dispatch_fused_kq_multi_row(&x, &logits, &fused, n_exp, top_k, scale, norm_topk)?
        .to_vec_f32()?;

    let rel = max_rel(&single, &multi);
    eprintln!("[whitecrow-moe] single-row vs multi-row rel={rel:.3e}");
    assert!(rel < 1e-3, "single-row vs multi-row max rel {rel}");
    Ok(())
}

/// Production-shape per-layer A/B: the WhiteCrow per-pair kernel against the
/// grouped dot4 path on the same bank and routing, at decode (1-2 rows) and
/// prefill (256/2048 rows) shapes. Reports ms per layer; both arms run the
/// same routing kernel, so the delta is the expert math + weight traffic.
#[ignore = "ROCm production-shape WhiteCrow vs grouped perf A/B (256 experts, release only)"]
#[test]
fn whitecrow_vs_grouped_layer_bench() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k) = (2048usize, 512usize, 256usize, 8usize);
    // The arm is sampled when the fused bank is built: enable it for BOTH arms
    // so the same bank serves the grouped and the WhiteCrow column.
    let _env = EnvGuard::set("GRIM_MOE_WHITECROW_QWEN4", "1");
    let _budget = EnvGuard::set("GRIM_MOE_WHITECROW_BUDGET_MB", "4096");
    let _reserve = EnvGuard::set("GRIM_MOE_WHITECROW_RESERVE_MB", "256");
    let bank = device_bank(&dev, 0, n_exp, hidden, inter, KQuantScheme::IQ3S, 900);
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");
    let scale = 2.5f32;
    let norm_topk = false;
    let iters = |rows: usize| if rows <= 2 { 20 } else { 5 };
    for rows in [1usize, 2, 256, 2048] {
        let x_host = lcg_vec(7, rows * hidden);
        let logits_host = lcg_vec(11, rows * n_exp);
        let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
        let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);

        // Grouped arm (arm disabled for this column).
        unsafe { std::env::set_var("GRIM_MOE_WHITECROW_QWEN4", "0") };
        let mut grouped = Vec::new();
        for _ in 0..iters(rows) {
            let t = std::time::Instant::now();
            let _ = route_and_dispatch_fused_kq_multi_row(
                &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
            )?;
            dev.synchronize();
            grouped.push(t.elapsed().as_secs_f64() * 1e3);
        }
        grouped.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let g_ms = grouped[grouped.len() / 2];

        // WhiteCrow arm (enabled) - one warm-up call builds the stacks.
        unsafe { std::env::set_var("GRIM_MOE_WHITECROW_QWEN4", "1") };
        let _ = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?;
        dev.synchronize();
        assert!(
            qwen4_whitecrow_committed_bytes() > 0,
            "bench: WhiteCrow stacks were not committed - the whitecrow column would be grouped"
        );
        let mut wc = Vec::new();
        for _ in 0..iters(rows) {
            let t = std::time::Instant::now();
            let _ = route_and_dispatch_fused_kq_multi_row(
                &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
            )?;
            dev.synchronize();
            wc.push(t.elapsed().as_secs_f64() * 1e3);
        }
        wc.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let w_ms = wc[wc.len() / 2];
        eprintln!(
            "[whitecrow-bench] rows={rows} pairs={} grouped={g_ms:.3} ms whitecrow={w_ms:.3} ms ratio={:.2}x",
            rows * top_k,
            w_ms / g_ms
        );
    }
    Ok(())
}
