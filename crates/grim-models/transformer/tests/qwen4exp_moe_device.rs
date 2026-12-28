//! Qwen4 MoE multi-row parity: `route_and_dispatch_fused_kq_multi_row`
//! (rows >= 2) must reproduce per-row `route_and_dispatch_fused_kq_native`
//! calls, and a changed router row must change only that row.
//!
//! T6 extends this file with the prefill dequant-once GEMM arm
//! (`route_and_dispatch_prefill_gemm`): windowed execution over whole token
//! rows, the partial tail window, the router mutation, the production shape
//! and the `expert_major_prefill` A/B.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release \
//!     -p grim-models-transformer --test qwen4exp_moe_device \
//!     -- --include-ignored --test-threads=1

use std::collections::HashMap;
use std::time::Instant;

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::Result as GrimResult;
use grim_nn::moe::ExpertBank;
use grim_nn::Linear;
use grim_models_transformer::qwen4exp_moe_device::{
    expert_major_prefill, route_and_dispatch_fused_kq_multi_row, route_and_dispatch_fused_kq_native,
    route_and_dispatch_prefill_gemm, route_row_host, Qwen38FusedKqBank, QWEN4_KQ_FMT_IQ4NL,
    QWEN4_KQ_FMT_Q3K,
};
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::{CoreTensorOps, Device, Shape, Tensor};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    RocmDevice::try_new(0).ok()
}

fn iq2xxs_dtype() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::IQ2XXS),
    }
}

/// IQ2_XXS blocks with a finite f16 scale and patterned codes. Content is
/// irrelevant to the parity claim; only finiteness matters.
///
/// Seed-varied: different experts must have different weights, otherwise a
/// router mutation that swaps experts would be invisible.
fn iq2xxs_bytes_seeded(n: usize, k: usize, seed: usize) -> Vec<u8> {
    assert_eq!(k % 256, 0);
    let nb = k / 256;
    let mut out = vec![0u8; n * nb * 66];
    for row in 0..n {
        for b in 0..nb {
            let off = (row * nb + b) * 66;
            // Finite small f16 scale (~9.8e-3): exponent 8, zero mantissa.
            out[off..off + 2].copy_from_slice(&0x2100u16.to_le_bytes());
            for i in 2..66 {
                out[off + i] = ((row * 13 + b * 7 + i * 5 + seed * 31) & 0xFF) as u8;
            }
        }
    }
    out
}

/// IQ3_S dtype: the real Qwen4 gate/up bank format, and the one the bank
/// dequant kernel decodes natively (the ROCm upload repacks IQ2_XXS to its
/// 80-byte aligned layout, which the native bank decode does not read).
fn iq3s_dtype() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::IQ3S),
    }
}

/// IQ3_S blocks (110 B / 256 weights) with a pinned finite f16 scale and
/// patterned codes; different seeds give different experts.
fn iq3s_bytes_seeded(n: usize, k: usize, seed: usize) -> Vec<u8> {
    assert_eq!(k % 256, 0);
    let nb = k / 256;
    let mut out = vec![0u8; n * nb * 110];
    for row in 0..n {
        for b in 0..nb {
            let off = (row * nb + b) * 110;
            // Finite small f16 scale (~9.8e-3): exponent 8, zero mantissa.
            out[off..off + 2].copy_from_slice(&0x2100u16.to_le_bytes());
            for i in 2..110 {
                out[off + i] = ((row * 13 + b * 7 + i * 5 + seed * 31) & 0xFF) as u8;
            }
        }
    }
    out
}

/// Seed convention for an expert bank: expert `e`, 0 = gate, 1 = up, 2 = down.
fn bank_seed(base: usize, e: usize, which: usize) -> usize {
    base + e * 3 + which
}

/// Device IQ3_S bank Linear.
fn dev_linear_iq3s(dev: &RocmDevice, ord: usize, n: usize, k: usize, seed: usize) -> Linear {
    let alloc = dev.allocator_handle();
    let st = RocmStorage::copy_from_host_raw_bytes(
        &iq3s_bytes_seeded(n, k, seed),
        &Shape::new(vec![n, k]),
        iq3s_dtype(),
        &alloc,
        ord,
    )
    .unwrap();
    let t = Tensor::new(
        std::sync::Arc::from(st),
        Shape::new(vec![n, k]),
        iq3s_dtype(),
        grim_tensor::dtype::QuantProvenance::default(),
        Device::Rocm(ord),
    );
    Linear::from_tensor(t, None)
}

/// IQ4_XS dtype: the format the Qwen4 expert banks carry.
fn iq4xs_dtype() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::IQ4XS),
    }
}

/// Real IQ4_XS blocks from grim-quant's own encoder over the seeded LCG
/// vector (136 B per 256 weights; the ROCm uploader stores them verbatim).
fn iq4xs_bytes_seeded(n: usize, k: usize, seed: usize) -> Vec<u8> {
    assert_eq!(k % 256, 0);
    let w = lcg_vec(seed as u64, n * k);
    let b = grim_quant::quant_iq4xs(&w).expect("quant_iq4xs");
    assert_eq!(
        b.len(),
        n * k / 256 * 136,
        "IQ4_XS super-block is 136 B / 256 weights"
    );
    b
}

/// Device IQ4_XS bank Linear.
fn dev_linear_iq4xs(dev: &RocmDevice, ord: usize, n: usize, k: usize, seed: usize) -> Linear {
    let alloc = dev.allocator_handle();
    let st = RocmStorage::copy_from_host_raw_bytes(
        &iq4xs_bytes_seeded(n, k, seed),
        &Shape::new(vec![n, k]),
        iq4xs_dtype(),
        &alloc,
        ord,
    )
    .unwrap();
    let t = Tensor::new(
        std::sync::Arc::from(st),
        Shape::new(vec![n, k]),
        iq4xs_dtype(),
        grim_tensor::dtype::QuantProvenance::default(),
        Device::Rocm(ord),
    );
    Linear::from_tensor(t, None)
}

/// IQ4_XS expert bank, seeded like [`device_bank`].
fn device_bank_iq4xs(
    dev: &RocmDevice,
    ord: usize,
    n_exp: usize,
    hidden: usize,
    inter: usize,
    seed_base: usize,
) -> ExpertBank {
    ExpertBank {
        gate: (0..n_exp)
            .map(|e| dev_linear_iq4xs(dev, ord, inter, hidden, bank_seed(seed_base, e, 0)))
            .collect(),
        up: (0..n_exp)
            .map(|e| dev_linear_iq4xs(dev, ord, inter, hidden, bank_seed(seed_base, e, 1)))
            .collect(),
        down: (0..n_exp)
            .map(|e| dev_linear_iq4xs(dev, ord, hidden, inter, bank_seed(seed_base, e, 2)))
            .collect(),
    }
}

/// KQuant dtype for a Qwen4 GhostRaven-supported scheme.
fn kquant_dtype(scheme: KQuantScheme) -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(scheme),
    }
}

/// Device bank for IQ4_NL / Q3_K: real `grim_quant` encoded blocks, uploaded
/// verbatim (the ROCm uploader does not repack these two schemes).
fn dev_linear_qwen4_ghost(
    dev: &RocmDevice,
    ord: usize,
    n: usize,
    k: usize,
    seed: usize,
    scheme: KQuantScheme,
) -> Linear {
    let w = lcg_vec(seed as u64, n * k);
    let bytes = match scheme {
        KQuantScheme::IQ4NL => grim_quant::quant_iq4nl(&w).expect("quant_iq4nl"),
        KQuantScheme::Q3K => grim_quant::quant_q3k(&w).expect("quant_q3k"),
        other => panic!("unsupported Qwen4 GhostRaven scheme {other:?}"),
    };
    let dt = kquant_dtype(scheme);
    let st = RocmStorage::copy_from_host_raw_bytes(
        &bytes,
        &Shape::new(vec![n, k]),
        dt.clone(),
        &dev.allocator_handle(),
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

fn device_bank_qwen4_ghost(
    dev: &RocmDevice,
    ord: usize,
    n_exp: usize,
    hidden: usize,
    inter: usize,
    seed_base: usize,
    scheme: KQuantScheme,
) -> ExpertBank {
    ExpertBank {
        gate: (0..n_exp)
            .map(|e| {
                dev_linear_qwen4_ghost(
                    dev,
                    ord,
                    inter,
                    hidden,
                    bank_seed(seed_base, e, 0),
                    scheme,
                )
            })
            .collect(),
        up: (0..n_exp)
            .map(|e| {
                dev_linear_qwen4_ghost(
                    dev,
                    ord,
                    inter,
                    hidden,
                    bank_seed(seed_base, e, 1),
                    scheme,
                )
            })
            .collect(),
        down: (0..n_exp)
            .map(|e| {
                dev_linear_qwen4_ghost(
                    dev,
                    ord,
                    hidden,
                    inter,
                    bank_seed(seed_base, e, 2),
                    scheme,
                )
            })
            .collect(),
    }
}

fn dev_linear_with_seed(
    dev: &RocmDevice,
    ord: usize,
    n: usize,
    k: usize,
    seed: usize,
) -> Linear {
    let alloc = dev.allocator_handle();
    let st = RocmStorage::copy_from_host_raw_bytes(
        &iq2xxs_bytes_seeded(n, k, seed),
        &Shape::new(vec![n, k]),
        iq2xxs_dtype(),
        &alloc,
        ord,
    )
    .unwrap();
    let t = Tensor::new(
        std::sync::Arc::from(st),
        Shape::new(vec![n, k]),
        iq2xxs_dtype(),
        grim_tensor::dtype::QuantProvenance::default(),
        Device::Rocm(ord),
    );
    Linear::from_tensor(t, None)
}

fn dev_linear(
    dev: &RocmDevice,
    ord: usize,
    n: usize,
    k: usize,
) -> Linear {
    dev_linear_with_seed(dev, ord, n, k, 0)
}

fn dev_f32(dev: &RocmDevice, ord: usize, v: &[f32], shape: Vec<usize>) -> Tensor {
    let alloc = dev.allocator_handle();
    let st = RocmStorage::copy_from_host(
        v,
        &Shape::new(shape.clone()),
        DType::F32,
        &alloc,
        ord,
    )
    .unwrap();
    Tensor::new(
        std::sync::Arc::from(st),
        Shape::new(shape),
        DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        Device::Rocm(ord),
    )
}

/// Deterministic small values in [-0.1, 0.1] (same LCG as the other MoE tests).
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

/// Decode the packed Q8_1 activation layout: per 32-value block, an f16
/// scale, an f16 sum, then 32 i8 codes.
fn dequant_q81(packed: &[u8], len: usize) -> Vec<f32> {
    let f16 = |b: &[u8]| {
        let h = (b[0] as u16) | ((b[1] as u16) << 8);
        let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
        let e = ((h >> 10) & 0x1f) as i32;
        let m = (h & 0x3ff) as f32;
        s * if e == 0 {
            m / 1024.0 * 2f32.powi(-14)
        } else {
            (1.0 + m / 1024.0) * 2f32.powi(e - 15)
        }
    };
    let mut out = vec![0f32; len];
    for (bi, chunk) in out.chunks_mut(32).enumerate() {
        let base = bi * 36;
        let scale = f16(&packed[base..base + 2]);
        for (i, o) in chunk.iter_mut().enumerate() {
            *o = scale * (packed[base + 4 + i] as i8 as f32);
        }
    }
    out
}

/// Device expert bank with seed-varied IQ2_XXS weights.
fn device_bank(
    dev: &RocmDevice,
    ord: usize,
    n_exp: usize,
    hidden: usize,
    inter: usize,
    seed_base: usize,
) -> ExpertBank {
    ExpertBank {
        gate: (0..n_exp)
            .map(|e| dev_linear_iq3s(dev, ord, inter, hidden, bank_seed(seed_base, e, 0)))
            .collect(),
        up: (0..n_exp)
            .map(|e| dev_linear_iq3s(dev, ord, inter, hidden, bank_seed(seed_base, e, 1)))
            .collect(),
        down: (0..n_exp)
            .map(|e| dev_linear_iq3s(dev, ord, hidden, inter, bank_seed(seed_base, e, 2)))
            .collect(),
    }
}

/// Which K-quant the host oracle mirrors.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BankScheme {
    Iq3s,
    Iq4xs,
}

/// Host mirror of the expert banks: re-generates the same bytes from the seed
/// convention and dequantizes lazily (keeps the production-shape test from
/// holding 3x the bank in host f32).
struct HostBanks {
    n_exp: usize,
    hidden: usize,
    inter: usize,
    seed_base: usize,
    scheme: BankScheme,
    cache: HashMap<usize, (Vec<f32>, Vec<f32>, Vec<f32>)>,
}

impl HostBanks {
    fn new(n_exp: usize, hidden: usize, inter: usize, seed_base: usize) -> Self {
        Self {
            n_exp,
            hidden,
            inter,
            seed_base,
            scheme: BankScheme::Iq3s,
            cache: HashMap::new(),
        }
    }

    fn new_iq4xs(n_exp: usize, hidden: usize, inter: usize, seed_base: usize) -> Self {
        Self {
            scheme: BankScheme::Iq4xs,
            ..Self::new(n_exp, hidden, inter, seed_base)
        }
    }

    fn expert(&mut self, e: usize) -> &(Vec<f32>, Vec<f32>, Vec<f32>) {
        assert!(e < self.n_exp);
        if !self.cache.contains_key(&e) {
            let (h, i) = (self.hidden, self.inter);
            let (g, u, d) = match self.scheme {
                BankScheme::Iq3s => {
                    let gb = iq3s_bytes_seeded(i, h, bank_seed(self.seed_base, e, 0));
                    let ub = iq3s_bytes_seeded(i, h, bank_seed(self.seed_base, e, 1));
                    let db = iq3s_bytes_seeded(h, i, bank_seed(self.seed_base, e, 2));
                    (
                        grim_quant::dequant_iq3s(&gb, i * h).expect("gate dequant"),
                        grim_quant::dequant_iq3s(&ub, i * h).expect("up dequant"),
                        grim_quant::dequant_iq3s(&db, h * i).expect("down dequant"),
                    )
                }
                BankScheme::Iq4xs => {
                    let gb = iq4xs_bytes_seeded(i, h, bank_seed(self.seed_base, e, 0));
                    let ub = iq4xs_bytes_seeded(i, h, bank_seed(self.seed_base, e, 1));
                    let db = iq4xs_bytes_seeded(h, i, bank_seed(self.seed_base, e, 2));
                    (
                        grim_quant::dequant_iq4xs(&gb, i * h).expect("gate dequant"),
                        grim_quant::dequant_iq4xs(&ub, i * h).expect("up dequant"),
                        grim_quant::dequant_iq4xs(&db, h * i).expect("down dequant"),
                    )
                }
            };
            self.cache.insert(e, (g, u, d));
        }
        &self.cache[&e]
    }
}

/// Host expert MLP: `down(silu(gate x) * (up x))` for `n` rows.
fn host_expert_forward(
    wg: &[f32],
    wu: &[f32],
    wd: &[f32],
    x: &[f32],
    n: usize,
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; n * hidden];
    for r in 0..n {
        let mut act = vec![0f32; inter];
        for j in 0..inter {
            let mut g = 0f32;
            let mut u = 0f32;
            for kk in 0..hidden {
                let xv = x[r * hidden + kk];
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
            out[r * hidden + d] = acc;
        }
    }
    out
}

/// Host MoE oracle over selected rows given per-row `(ids, weights)`.
fn host_moe_rows(
    x: &[f32],
    routing: &[(Vec<usize>, Vec<f32>)],
    rows: &[usize],
    banks: &mut HostBanks,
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

/// `max |a - b| / max|b|` - the honest bound for the grouped `dot4` A/B: it
/// quantizes activations to Q8_1, so its error is ~1% of the tensor scale on
/// every element, not relative to each element's own magnitude.
fn max_err_over_scale(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    let mut worst = (0.0f32, 0usize, 0.0f32, 0.0f32);
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let rel = (a - b).abs() / scale;
        if rel > worst.0 {
            worst = (rel, i, *a, *b);
        }
    }
    eprintln!(
        "[tol-s] scale={scale:.3e} worst={:.3e} at [{}] got={} want={}",
        worst.0, worst.1, worst.2, worst.3
    );
    worst.0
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

/// `max |a - b| / max(|b|, 1e-2 * max|b|)` over the whole slice, with the
/// worst element reported.
///
/// A pure relative bound is meaningless on MoE outputs: rows cancel down to
/// ~1e-4 of the tensor scale, where f32 GEMM reordering alone moves an element
/// by ~1e-5 * scale. The floor is 1% of the tensor's max magnitude, so the
/// bound is relative on significant elements and absolute (1e-5 * scale per
/// 1e-3 of tolerance) on cancelled ones.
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
        worst.0, worst.1, worst.2, worst.3, (worst.2 - worst.3).abs()
    );
    worst.0
}

/// Scoped env override (tests run `--test-threads=1` in the gate command).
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

#[ignore = "ROCm Qwen4 MoE multi-row parity (m=2..4 vs per-row)"]
#[test]
fn moe_multi_row_matches_per_row() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let ord = 0usize;
    let (hidden, inter, n_exp, top_k) = (256usize, 256usize, 4usize, 2usize);
    let bank = ExpertBank {
        gate: (0..n_exp).map(|_| dev_linear(&dev, ord, inter, hidden)).collect(),
        up: (0..n_exp).map(|_| dev_linear(&dev, ord, inter, hidden)).collect(),
        down: (0..n_exp).map(|_| dev_linear(&dev, ord, hidden, inter)).collect(),
    };
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");
    let scale = 2.5f32;
    let norm_topk = true;

    for rows in [2usize, 3, 4] {
        let x_host: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect();
        let logits_host: Vec<f32> = (0..rows * n_exp)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.1)
            .collect();

        let x = dev_f32(&dev, ord, &x_host, vec![rows, hidden]);
        let logits = dev_f32(&dev, ord, &logits_host, vec![rows, n_exp]);
        let multi = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;

        let mut per_row: Vec<f32> = Vec::with_capacity(rows * hidden);
        for r in 0..rows {
            let xr = dev_f32(
                &dev,
                ord,
                &x_host[r * hidden..(r + 1) * hidden],
                vec![1, hidden],
            );
            let lr = dev_f32(
                &dev,
                ord,
                &logits_host[r * n_exp..(r + 1) * n_exp],
                vec![1, n_exp],
            );
            per_row.extend(
                route_and_dispatch_fused_kq_native(
                    &xr, &lr, &fused, n_exp, top_k, scale, norm_topk,
                )?
                .to_vec_f32()?,
            );
        }

        let maxd = multi
            .iter()
            .zip(per_row.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[moe-mrow] rows={rows} max_abs_diff={maxd:.3e}");
        assert!(maxd <= 1e-5, "rows={rows}: multi-row vs per-row {maxd}");

        // Mutation control: pushing one expert of row 1 to the top changes
        // the selected SET (a uniform shift would leave the renormalized
        // top-k weights unchanged) and must change only row 1.
        if rows > 1 {
            let mut mutated = logits_host.clone();
            mutated[n_exp] += 30.0;
            let logits_m = dev_f32(&dev, ord, &mutated, vec![rows, n_exp]);
            let after = route_and_dispatch_fused_kq_multi_row(
                &x, &logits_m, &fused, n_exp, top_k, scale, norm_topk,
            )?
            .to_vec_f32()?;
            let row0 = multi[..hidden]
                .iter()
                .zip(after[..hidden].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let row1 = multi[hidden..2 * hidden]
                .iter()
                .zip(after[hidden..2 * hidden].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(row0, 0.0, "rows={rows}: row 0 must be unchanged");
            assert!(row1 > 0.0, "rows={rows}: row 1 must change (router row changed)");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// IQ4_XS: production arm selection + grouped-vs-generic parity
// ---------------------------------------------------------------------------

fn u8_dtype() -> DType {
    DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    }
}

fn read_u32(st: &RocmStorage) -> Vec<u32> {
    st.copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_f32(st: &RocmStorage) -> Vec<f32> {
    st.copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// IQ4_XS experts ride the production fused arm: `Qwen38FusedKqBank::try_build`
/// accepts the bank (hidden/inter % 256 == 0), the packed fmt ids are 7/7, and
/// `route_and_dispatch_fused_kq_native` - the function `Qwen38MoeBlock::forward`
/// calls for decode-shaped dispatches - launches
/// `grim_dot4_iq4xs_q81_moe_grouped`, NOT the generic per-pair IQ4_XS GEMV.
///
/// Parity: the fused arm against the generic path built from the SAME device
/// routing and the SAME Q8_1 activation bytes, one IQ4_XS GEMV per routed pair
/// (the kernel the bench calls "generic"), with the host doing silu and the
/// weighted combine. `max_rel < 1e-3` is the file's tolerance helper.
#[test]
fn moe_iq4xs_fused_arm_routes_grouped_and_matches_generic() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let ord = 0usize;
    let (hidden, inter, n_exp, top_k) = (512usize, 256usize, 4usize, 2usize);
    let bank = device_bank_iq4xs(&dev, ord, n_exp, hidden, inter, 900);

    // Production arm selection: try_build accepts an IQ4_XS bank whose
    // dimensions satisfy the grouped kernel's 256-weight super-block walk.
    let fused = Qwen38FusedKqBank::try_build(&bank)
        .expect("try_build must accept IQ4_XS with hidden/inter % 256 == 0");
    assert_eq!(fused.gate_fmt(), 7, "gate fmt id for IQ4_XS");
    assert_eq!(fused.down_fmt(), 7, "down fmt id for IQ4_XS");

    let scale = 2.5f32;
    let norm_topk = true;
    let x_host = lcg_vec(71, hidden);
    let logits_host = lcg_vec(73, n_exp);
    let x = dev_f32(&dev, ord, &x_host, vec![1, hidden]);
    let logits = dev_f32(&dev, ord, &logits_host, vec![1, n_exp]);

    // Fused arm: what `Qwen38MoeBlock::forward` runs for decode.
    grim_backend_rocm::reset_kernel_route_counters();
    let got =
        route_and_dispatch_fused_kq_native(&x, &logits, &fused, n_exp, top_k, scale, norm_topk)?
            .to_vec_f32()?;
    dev.synchronize();
    let routes: Vec<String> = grim_backend_rocm::kernel_route_snapshot()
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert!(
        routes
            .iter()
            .any(|r| r == "grim_dot4_iq4xs_q81_moe_grouped"),
        "fused IQ4_XS arm must launch the grouped kernel; routes: {routes:?}"
    );
    assert!(
        !routes
            .iter()
            .any(|r| r.starts_with("grim_dot4_iq4xs_q81_gemv")),
        "fused IQ4_XS arm must not launch the generic per-pair IQ4_XS GEMV; routes: {routes:?}"
    );

    // Generic path: per-pair IQ4_XS GEMVs over the SAME device routing and the
    // SAME Q8_1 activation bytes the fused arm consumes; silu + weighted
    // combine on the host.
    let u32_dt = DType {
        arith: ArithType::U32,
        storage: Storage::Native,
    };
    let tok_st = dev.zeros(&Shape::new(vec![top_k]), u32_dt.clone())?;
    let exp_st = dev.zeros(&Shape::new(vec![top_k]), u32_dt)?;
    let w_st = dev.zeros(&Shape::new(vec![top_k]), DType::F32)?;
    let tok_r = tok_st.as_any().downcast_ref::<RocmStorage>().unwrap();
    let exp_r = exp_st.as_any().downcast_ref::<RocmStorage>().unwrap();
    let w_r = w_st.as_any().downcast_ref::<RocmStorage>().unwrap();
    let logits_r = logits.storage().as_any().downcast_ref::<RocmStorage>().unwrap();
    let x_r = x.storage().as_any().downcast_ref::<RocmStorage>().unwrap();
    dev.moe_route_topk_on_device(logits_r, None, tok_r, exp_r, w_r, 1, n_exp, top_k, 0, norm_topk)?;
    let x_q81 = dev.zeros(&Shape::new(vec![(hidden / 32) * 36]), u8_dtype())?;
    let x_q81_r = x_q81.as_any().downcast_ref::<RocmStorage>().unwrap();
    dev.launch_quantize_q8_1(x_r, x_q81_r, 1, hidden)?;
    dev.synchronize();
    let exps = read_u32(exp_r);
    let wts = read_f32(w_r);

    // Host oracle: IQ4_XS weights dequantized by grim-quant, dotted against
    // the EXACT Q8_1 activation bytes the kernels consumed.
    let mut hb = HostBanks::new_iq4xs(n_exp, hidden, inter, 900);
    let x_dq = dequant_q81(&x_q81_r.copy_to_host().unwrap(), hidden);
    let mut want_or = vec![0f32; hidden];

    let mut want = vec![0f32; hidden];
    let mut worst_gu = 0f32;
    for p in 0..top_k {
        let e = exps[p] as usize;
        let gate_st = bank.gate[e]
            .weight
            .storage()
            .as_any()
            .downcast_ref::<RocmStorage>()
            .unwrap();
        let up_st = bank.up[e]
            .weight
            .storage()
            .as_any()
            .downcast_ref::<RocmStorage>()
            .unwrap();
        let down_st = bank.down[e]
            .weight
            .storage()
            .as_any()
            .downcast_ref::<RocmStorage>()
            .unwrap();
        let g_out = dev.zeros(&Shape::new(vec![inter]), DType::F32)?;
        let u_out = dev.zeros(&Shape::new(vec![inter]), DType::F32)?;
        let g_r = g_out.as_any().downcast_ref::<RocmStorage>().unwrap();
        let u_r = u_out.as_any().downcast_ref::<RocmStorage>().unwrap();
        dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(x_q81_r, gate_st, g_r, 1, inter, hidden)?;
        dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(x_q81_r, up_st, u_r, 1, inter, hidden)?;
        dev.synchronize();
        let g = read_f32(g_r);
        let u = read_f32(u_r);
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let act_st = dev_f32(&dev, ord, &act, vec![1, inter]);
        let act_r = act_st.storage().as_any().downcast_ref::<RocmStorage>().unwrap();
        let act_q81 = dev.zeros(&Shape::new(vec![(inter / 32) * 36]), u8_dtype())?;
        let act_q81_r = act_q81.as_any().downcast_ref::<RocmStorage>().unwrap();
        dev.launch_quantize_q8_1(act_r, act_q81_r, 1, inter)?;
        let d_out = dev.zeros(&Shape::new(vec![hidden]), DType::F32)?;
        let d_r = d_out.as_any().downcast_ref::<RocmStorage>().unwrap();
        dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(act_q81_r, down_st, d_r, 1, hidden, inter)?;
        dev.synchronize();
        let d = read_f32(d_r);
        let w_eff = wts[p] * scale;
        for h in 0..hidden {
            want[h] += w_eff * d[h];
        }

        // Oracle leg: same x Q8_1 bytes, the exact act Q8_1 bytes the down
        // GEMV just decoded, weights from grim-quant.
        let (wg, wu, wd) = hb.expert(e);
        let g_or: Vec<f32> = (0..inter)
            .map(|j| (0..hidden).map(|kk| wg[j * hidden + kk] * x_dq[kk]).sum())
            .collect();
        let u_or: Vec<f32> = (0..inter)
            .map(|j| (0..hidden).map(|kk| wu[j * hidden + kk] * x_dq[kk]).sum())
            .collect();
        worst_gu = worst_gu.max(max_rel(&g, &g_or)).max(max_rel(&u, &u_or));
        let act_dq = dequant_q81(&act_q81_r.copy_to_host().unwrap(), inter);
        let d_or: Vec<f32> = (0..hidden)
            .map(|h| (0..inter).map(|j| wd[h * inter + j] * act_dq[j]).sum())
            .collect();
        for h in 0..hidden {
            want_or[h] += w_eff * d_or[h];
        }
    }

    let rel = max_rel(&got, &want);
    eprintln!(
        "[iq4xs-fused] hidden={hidden} inter={inter} experts={n_exp} top_k={top_k}: \
         grouped arm vs per-pair generic max_rel={rel:.3e}"
    );
    assert!(
        rel < 1e-3,
        "IQ4_XS fused arm vs generic per-pair path: max rel {rel}"
    );
    let rel_or = max_rel(&got, &want_or);
    eprintln!(
        "[iq4xs-fused] grouped arm vs dequant-weights host oracle max_rel={rel_or:.3e}; \
         generic gate/up GEMV vs oracle max_rel={worst_gu:.3e}"
    );
    assert!(
        rel_or < 1e-3,
        "IQ4_XS fused arm vs host oracle: max rel {rel_or}"
    );
    assert!(
        worst_gu < 1e-3,
        "IQ4_XS generic gate/up GEMV vs host oracle: max rel {worst_gu}"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// T6: prefill dequant-once GEMM arm
// ---------------------------------------------------------------------------

/// Fast filter: rows 250 / window 64 = 64/64/64/58 - three full windows and a
/// 58-row partial tail against the host oracle. `norm_topk = false` so the
/// device router (mode 0: global softmax, no top-k renormalization) and
/// `route_row_host` compute the same weights.
#[test]
fn moe_prefill_gemm_window_matches_oracle() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let _env = EnvGuard::set("GRIM_MOE_PREFILL_GEMM_WINDOW", "64");
    let (hidden, inter, n_exp, top_k, rows, seed_base) = (256usize, 256usize, 4usize, 2usize, 250usize, 100);
    let scale = 2.5f32;
    let bank = device_bank(&dev, 0, n_exp, hidden, inter, seed_base);
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");

    let x_host = lcg_vec(7, rows * hidden);
    let logits_host = lcg_vec(11, rows * n_exp);
    let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
    let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);

    let got = route_and_dispatch_prefill_gemm(&x, &logits, &fused, n_exp, top_k, scale, false)?
        .to_vec_f32()?;

    let routing = host_routing(&logits_host, rows, n_exp, top_k, scale, false);
    let mut banks = HostBanks::new(n_exp, hidden, inter, seed_base);
    let mut want = vec![0f32; rows * hidden];
    host_moe_rows(&x_host, &routing, &(0..rows).collect::<Vec<_>>(), &mut banks, &mut want);

    let rel = max_rel(&got, &want);
    eprintln!("[prefill-gemm] rows={rows} window=64 windows=4 max_rel={rel:.3e}");
    assert!(rel < 1e-3, "windowed prefill GEMM vs host oracle: max rel {rel}");
    Ok(())
}

/// The last window is one row: the tail window must write its row and must not
/// zero (or double-add) the rows of the full windows before it - the token
/// reduce runs with `skip_empty = 1`, so out-of-window token rows are untouched.
#[test]
fn moe_prefill_gemm_partial_tail() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let _env = EnvGuard::set("GRIM_MOE_PREFILL_GEMM_WINDOW", "64");
    let (hidden, inter, n_exp, top_k, rows, seed_base) = (256usize, 256usize, 4usize, 2usize, 65usize, 200);
    let scale = 2.5f32;
    let bank = device_bank(&dev, 0, n_exp, hidden, inter, seed_base);
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");

    let x_host = lcg_vec(21, rows * hidden);
    let logits_host = lcg_vec(23, rows * n_exp);
    let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
    let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);

    let got = route_and_dispatch_prefill_gemm(&x, &logits, &fused, n_exp, top_k, scale, false)?
        .to_vec_f32()?;

    let routing = host_routing(&logits_host, rows, n_exp, top_k, scale, false);
    let mut banks = HostBanks::new(n_exp, hidden, inter, seed_base);
    let mut want = vec![0f32; rows * hidden];
    host_moe_rows(&x_host, &routing, &(0..rows).collect::<Vec<_>>(), &mut banks, &mut want);

    let rel = max_rel(&got, &want);
    eprintln!("[prefill-gemm] partial tail rows={rows} window=64 tail=1 max_rel={rel:.3e}");
    assert!(rel < 1e-3, "partial tail vs host oracle: max rel {rel}");

    // The first window's rows must survive the tail window's reduce.
    let first_window_nonzero = got[..64 * hidden].iter().any(|&v| v != 0.0);
    assert!(first_window_nonzero, "tail window zeroed the full window's rows");
    let tail_row_nonzero = got[64 * hidden..].iter().any(|&v| v != 0.0);
    assert!(tail_row_nonzero, "the 1-row tail window wrote nothing");
    Ok(())
}

/// Row 1's routing changes (a count-preserving expert swap with row 2, so the
/// per-expert bucket shapes - and therefore every other row's GEMM tiling - are
/// unchanged): row 1 must change and row 0 must stay bit-identical.
#[test]
fn moe_prefill_gemm_router_mutation() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let _env = EnvGuard::set("GRIM_MOE_PREFILL_GEMM_WINDOW", "64");
    let (hidden, inter, n_exp, top_k, rows, seed_base) = (256usize, 256usize, 4usize, 2usize, 70usize, 300);
    let scale = 2.5f32;
    let bank = device_bank(&dev, 0, n_exp, hidden, inter, seed_base);
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");

    let x_host = lcg_vec(31, rows * hidden);
    let mut logits_host = lcg_vec(37, rows * n_exp);
    // Crafted rows: 0 -> {0,1}, 1 -> {0,1}, 2 -> {2,3}.
    logits_host[..n_exp].copy_from_slice(&[8.0, 7.0, 0.0, 0.0]);
    logits_host[n_exp..2 * n_exp].copy_from_slice(&[5.0, 4.0, 0.0, 0.0]);
    logits_host[2 * n_exp..3 * n_exp].copy_from_slice(&[0.0, 0.0, 5.0, 4.0]);
    for s in 3..rows {
        for e in 0..n_exp {
            logits_host[s * n_exp + e] = ((s * 7 + e * 13) % 17) as f32 * 0.1;
        }
    }
    let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
    let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);
    let before = route_and_dispatch_prefill_gemm(&x, &logits, &fused, n_exp, top_k, scale, false)?
        .to_vec_f32()?;

    // row 1 {0,1} -> {0,2}; row 2 {2,3} -> {1,3}: every expert keeps its count.
    let mut mutated = logits_host.clone();
    mutated[n_exp..2 * n_exp].copy_from_slice(&[5.0, 0.0, 4.5, 0.0]);
    mutated[2 * n_exp..3 * n_exp].copy_from_slice(&[0.0, 4.5, 5.0, 0.0]);
    let logits_m = dev_f32(&dev, 0, &mutated, vec![rows, n_exp]);
    let after = route_and_dispatch_prefill_gemm(&x, &logits_m, &fused, n_exp, top_k, scale, false)?
        .to_vec_f32()?;

    let row_diff = |r: usize| -> f32 {
        before[r * hidden..(r + 1) * hidden]
            .iter()
            .zip(&after[r * hidden..(r + 1) * hidden])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    };
    let row0_bits_equal = before[..hidden]
        .iter()
        .zip(&after[..hidden])
        .all(|(a, b)| a.to_bits() == b.to_bits());
    eprintln!(
        "[prefill-gemm] router mutation: row0_max_diff={:.3e} row1_max_diff={:.3e}",
        row_diff(0),
        row_diff(1)
    );
    assert!(row0_bits_equal, "row 0 must be bit-identical after row 1's router change");
    assert!(row_diff(1) > 0.0, "row 1 must change when its routing changes");
    Ok(())
}

/// Production shape (hidden 2048 / inter 512 / 256 experts / top 8 / rows 256,
/// routing read from device buffers) - needs ~210 MB of expert banks on the
/// device, hence `#[ignore]` + release-only.
///
/// Oracles: (a) the existing grouped `dot4` path A/B (it quantizes activations
/// to Q8_1, so the bound is loose and the measured value is printed), (b) the
/// host dequant+matmul oracle on 8 sampled rows at the T5-style
/// `|a-b|/max(|b|,1e-2) < 1e-3`.
#[ignore = "GPU: production-shape prefill GEMM (256 experts, ~210 MB banks, release-only)"]
#[test]
fn moe_prefill_gemm_production_shape() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows, seed_base) =
        (2048usize, 512usize, 256usize, 8usize, 256usize, 400);
    let scale = 2.5f32;
    let bank = device_bank(&dev, 0, n_exp, hidden, inter, seed_base);
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");

    let x_host = lcg_vec(41, rows * hidden);
    let logits_host = lcg_vec(43, rows * n_exp);
    let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
    let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);

    let t0 = Instant::now();
    let got = route_and_dispatch_prefill_gemm(&x, &logits, &fused, n_exp, top_k, scale, true)?
        .to_vec_f32()?;
    dev.synchronize();
    let dt = t0.elapsed();

    // (a) A/B against the grouped dot4 path (same device router, Q8_1 acts).
    let grouped = route_and_dispatch_fused_kq_multi_row(
        &x, &logits, &fused, n_exp, top_k, scale, true,
    )?
    .to_vec_f32()?;
    let ab_rel = max_err_over_scale(&got, &grouped);
    eprintln!(
        "[prefill-gemm] production shape rows={rows} hidden={hidden} inter={inter} experts={n_exp} top_k={top_k}: {dt:?} ago_vs_grouped_max_rel={ab_rel:.3e}"
    );

    // (b) Host oracle on sampled rows, routing READ FROM DEVICE BUFFERS.
    let pairs = rows * top_k;
    let u32_dt = DType { arith: ArithType::U32, storage: Storage::Native };
    let tok_st = dev.zeros(&Shape::new(vec![pairs]), u32_dt.clone())?;
    let exp_st = dev.zeros(&Shape::new(vec![pairs]), u32_dt)?;
    let w_st = dev.zeros(&Shape::new(vec![pairs]), DType::F32)?;
    let tok_r = tok_st.as_any().downcast_ref::<RocmStorage>().unwrap();
    let exp_r = exp_st.as_any().downcast_ref::<RocmStorage>().unwrap();
    let w_r = w_st.as_any().downcast_ref::<RocmStorage>().unwrap();
    let logits_r = logits.storage().as_any().downcast_ref::<RocmStorage>().unwrap();
    dev.moe_route_topk_on_device(logits_r, None, tok_r, exp_r, w_r, rows, n_exp, top_k, 0, true)?;
    dev.synchronize();
    let read_u32 = |st: &RocmStorage| -> Vec<u32> {
        st.copy_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let read_f32 = |st: &RocmStorage| -> Vec<f32> {
        st.copy_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let toks = read_u32(tok_r);
    let exps = read_u32(exp_r);
    let wts = read_f32(w_r);
    let mut routing: Vec<(Vec<usize>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); rows];
    for p in 0..pairs {
        let t = toks[p] as usize;
        routing[t].0.push(exps[p] as usize);
        routing[t].1.push(wts[p] * scale);
    }

    let sample: Vec<usize> = (0..8).map(|i| i * (rows / 8)).collect();
    let mut banks = HostBanks::new(n_exp, hidden, inter, seed_base);
    let mut want = vec![0f32; rows * hidden];
    host_moe_rows(&x_host, &routing, &sample, &mut banks, &mut want);
    let sampled_got: Vec<f32> = sample
        .iter()
        .flat_map(|&r| got[r * hidden..(r + 1) * hidden].to_vec())
        .collect();
    let sampled_want: Vec<f32> = sample
        .iter()
        .flat_map(|&r| want[r * hidden..(r + 1) * hidden].to_vec())
        .collect();
    let host_rel = max_rel(&sampled_got, &sampled_want);
    eprintln!("[prefill-gemm] production host oracle (8 rows): max_rel={host_rel:.3e}");
    assert!(host_rel < 1e-3, "production host oracle: max rel {host_rel}");
    // The grouped A/B is a DIAGNOSTIC, not a gate: the grouped dot4 path
    // quantizes activations to Q8_1 AND, at this shape, deviates from the host
    // oracle by up to one tensor-scale on isolated elements (W2 evidence: the
    // window arm matches the oracle on the same rows). Reported for B3's keep
    // decision; the oracle above is the gate.
    Ok(())
}

/// A/B of the two prefill strategies on one bank and one routing: the device
/// windowed GEMM arm vs the host `expert_major_prefill` grouping. Bit-level
/// equality is impossible (different accumulation orders), so the bound is the
/// same 1e-3 relative oracle bound.
#[test]
fn moe_prefill_gemm_matches_expert_major_prefill() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows, seed_base) = (256usize, 256usize, 4usize, 2usize, 130usize, 500);
    let scale = 2.5f32;
    let bank = device_bank(&dev, 0, n_exp, hidden, inter, seed_base);
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");
    let x_host = lcg_vec(51, rows * hidden);
    let logits_host = lcg_vec(53, rows * n_exp);

    let t_gemm = Instant::now();
    let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
    let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);
    let got = route_and_dispatch_prefill_gemm(&x, &logits, &fused, n_exp, top_k, scale, false)?
        .to_vec_f32()?;
    let gemm_ms = t_gemm.elapsed().as_secs_f64() * 1e3;

    let x_cpu = grim_backend_cpu::cpu_tensor(x_host.clone(), Shape::new(vec![rows, hidden]));
    let mut banks = HostBanks::new(n_exp, hidden, inter, seed_base);
    let t_host = Instant::now();
    let want = expert_major_prefill(
        &x_cpu,
        &x_host,
        &logits_host,
        rows,
        hidden,
        n_exp,
        top_k,
        scale,
        false,
        false,
        |e, batch_x| {
            let v = batch_x.to_vec_f32()?;
            let n = v.len() / hidden;
            let (wg, wu, wd) = banks.expert(e);
            let o = host_expert_forward(wg, wu, wd, &v, n, hidden, inter);
            Ok(grim_backend_cpu::cpu_tensor(o, Shape::new(vec![n, hidden])))
        },
        |_all_x| Err(grim_core::error::Error::Backend("no shared expert".into())),
    )?;
    let host_ms = t_host.elapsed().as_secs_f64() * 1e3;

    let rel = max_rel(&got, &want);
    eprintln!(
        "[prefill-gemm] A/B vs expert_major_prefill rows={rows}: max_rel={rel:.3e} gemm_ms={gemm_ms:.2} host_ms={host_ms:.2}"
    );
    assert!(rel < 1e-3, "prefill GEMM vs expert_major_prefill: max rel {rel}");
    Ok(())
}

/// Zero-fill invariant of `grim_moe_token_reduce`: `skip_empty = 0` keeps the
/// historical behavior (a token with no pairs gets zeros written), while
/// `skip_empty = 1` leaves those token rows untouched - which is what lets the
/// windowed prefill GEMM run a reduce over the whole token space per window.
#[test]
fn moe_token_reduce_skip_empty_invariant() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    use grim_backend_rocm::kernels::iq_gemm::launch_moe_token_reduce;
    let (hidden, tokens) = (8usize, 3usize);
    // Token 0 owns pairs 0..2; tokens 1 and 2 have no pairs.
    let full_host: Vec<f32> = (0..2 * hidden).map(|i| (i + 1) as f32).collect();
    let offs_host: Vec<i32> = vec![0, 2, 2, 2];
    let alloc = dev.allocator_handle();
    let full = RocmStorage::copy_from_host(&full_host, &Shape::new(vec![2, hidden]), DType::F32, &alloc, 0)?;
    let offs = RocmStorage::copy_from_host_raw_bytes(
        unsafe { std::slice::from_raw_parts(offs_host.as_ptr() as *const u8, offs_host.len() * 4) },
        &Shape::new(vec![offs_host.len()]),
        DType { arith: ArithType::U32, storage: Storage::Native },
        &alloc,
        0,
    )?;

    // skip_empty = 0: historical zero-fill.
    let out0 = RocmStorage::copy_from_host(&vec![99.0f32; 3 * hidden], &Shape::new(vec![tokens, hidden]), DType::F32, &alloc, 0)?;
    launch_moe_token_reduce(&dev, &full, &offs, &out0, hidden, tokens, false)?;
    dev.synchronize();
    let v0: Vec<f32> = out0
        .copy_to_host()?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for t in 1..tokens {
        assert!(
            v0[t * hidden..(t + 1) * hidden].iter().all(|&v| v == 0.0),
            "skip_empty=0 must zero-fill empty token rows"
        );
    }
    for i in 0..hidden {
        assert_eq!(v0[i], full_host[i] + full_host[hidden + i], "token 0 reduced");
    }

    // skip_empty = 1: empty token rows keep their prior contents.
    let out1 = RocmStorage::copy_from_host(&vec![99.0f32; 3 * hidden], &Shape::new(vec![tokens, hidden]), DType::F32, &alloc, 0)?;
    launch_moe_token_reduce(&dev, &full, &offs, &out1, hidden, tokens, true)?;
    dev.synchronize();
    let v1: Vec<f32> = out1
        .copy_to_host()?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for t in 1..tokens {
        assert!(
            v1[t * hidden..(t + 1) * hidden].iter().all(|&v| v == 99.0),
            "skip_empty=1 must leave empty token rows untouched"
        );
    }
    for i in 0..hidden {
        assert_eq!(v1[i], full_host[i] + full_host[hidden + i], "token 0 reduced");
    }
    Ok(())
}

/// Window sweep at the production shape (rows 4096 so 256/1024/2048/4096 are
/// all distinct): time per window and the arm's peak VRAM, accounted in a
/// `VramLedger` from the actual scratch allocation sizes and cross-checked
/// against the free-VRAM delta. The measured best becomes the default.
#[ignore = "GPU: production-shape window sweep (heavy, release-only)"]
#[test]
fn moe_prefill_gemm_window_sweep() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows, seed_base) =
        (2048usize, 512usize, 256usize, 8usize, 4096usize, 400);
    let scale = 2.5f32;
    let bank = device_bank(&dev, 0, n_exp, hidden, inter, seed_base);
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");
    let x_host = lcg_vec(61, rows * hidden);
    let logits_host = lcg_vec(67, rows * n_exp);
    let x = dev_f32(&dev, 0, &x_host, vec![rows, hidden]);
    let logits = dev_f32(&dev, 0, &logits_host, vec![rows, n_exp]);
    let (_, card_total) = grim_backend_rocm::vram_info(0);

    eprintln!(
        "[prefill-gemm-sweep] rows={rows} hidden={hidden} inter={inter} experts={n_exp} top_k={top_k}"
    );
    for window in [256usize, 1024, 2048, 4096] {
        let _env = EnvGuard::set("GRIM_MOE_PREFILL_GEMM_WINDOW", &window.to_string());
        // First run at this window builds the capacity-keyed scratch.
        let (free0, _) = grim_backend_rocm::vram_info(0);
        let t0 = Instant::now();
        let out = route_and_dispatch_prefill_gemm(&x, &logits, &fused, n_exp, top_k, scale, true)?;
        dev.synchronize();
        let dt = t0.elapsed();
        let (free1, _) = grim_backend_rocm::vram_info(0);
        drop(out);

        let mut ledger = grim_backend_rocm::memory::vram_ledger::VramLedger::new("gfx", card_total);
        let scratch = dev
            .moe_prefill_gemm_scratch_bytes()
            .unwrap_or(0);
        let routing = (rows * top_k * 12) as u64;
        let xout = 2 * (rows * hidden * 4) as u64;
        ledger.charge("prefill-gemm-scratch", scratch);
        ledger.charge("routing", routing);
        ledger.charge("x+out", xout);
        let peak = ledger.total();
        ledger.check().map_err(|e| grim_core::error::Error::Backend(e.to_string()))?;
        eprintln!(
            "[prefill-gemm-sweep] window={window} rows_per_window={window} ms={:.1} peak_ledger={} MiB free_delta={} MiB | {}",
            dt.as_secs_f64() * 1e3,
            peak / (1 << 20),
            free0.saturating_sub(free1) / (1 << 20),
            ledger.report(),
        );
    }
    Ok(())
}

/// Routing-level bitwise parity for `GRIM_QWEN4_GHOST_RAVEN=1` vs `0` around
/// `route_and_dispatch_fused_kq_multi_row` (rows > 1) on both Qwen4
/// GhostRaven formats (IQ4_NL and Q3_K). The only env difference between the
/// two calls is the GhostRaven toggle; every other overriding arm is pinned
/// off, and assertions are bitwise (`to_bits()`).
///
/// RUN (GPU):
///   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release \
///     -p grim-models-transformer --test qwen4exp_moe_device \
///     qwen4_ghost_raven_routing_matches_dot4_mirror_bitwise -- --ignored --nocapture
#[ignore = "GPU: Qwen4 GhostRaven env A/B routing parity"]
#[test]
fn qwen4_ghost_raven_routing_matches_dot4_mirror_bitwise() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = take_gpu_test_lock_logged();
    let ord = 0usize;
    let (hidden, inter, n_exp, top_k, rows) = (256usize, 256usize, 4usize, 2usize, 4usize);
    let (scale, norm_topk) = (2.5f32, true);
    // Keep other MoE arms out of the A/B so only GRIM_QWEN4_GHOST_RAVEN differs.
    let _pair = EnvGuard::set("GRIM_QWEN4_PAIR", "0");
    let _whitecrow = EnvGuard::set("GRIM_MOE_WHITECROW_QWEN4", "0");
    let _whiteraven = EnvGuard::set("GRIM_MOE_WHITERAVEN_QWEN4", "0");
    let _forestraven = EnvGuard::set("GRIM_MOE_FORESTRAVEN_QWEN4", "0");
    let _greyrook = EnvGuard::set("GRIM_MOE_GREYROOK_QWEN4", "0");

    let x = dev_f32(&dev, ord, &lcg_vec(101, rows * hidden), vec![rows, hidden]);
    let logits = dev_f32(&dev, ord, &lcg_vec(103, rows * n_exp), vec![rows, n_exp]);

    for (scheme, kq_fmt, name) in [
        (KQuantScheme::IQ4NL, QWEN4_KQ_FMT_IQ4NL, "IQ4_NL"),
        (KQuantScheme::Q3K, QWEN4_KQ_FMT_Q3K, "Q3_K"),
    ] {
        let bank = device_bank_qwen4_ghost(&dev, ord, n_exp, hidden, inter, 700, scheme);
        let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused Qwen4 GhostRaven bank");
        assert_eq!(fused.gate_fmt(), kq_fmt, "{name}: gate kq fmt");
        assert_eq!(fused.down_fmt(), kq_fmt, "{name}: down kq fmt");

        let dot4 = temp_env::with_var(
            "GRIM_QWEN4_GHOST_RAVEN",
            Some("0"),
            || -> GrimResult<Vec<f32>> {
                route_and_dispatch_fused_kq_multi_row(
                    &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
                )?
                .to_vec_f32()
                .map_err(Into::into)
            },
        )?;
        let ghost = temp_env::with_var(
            "GRIM_QWEN4_GHOST_RAVEN",
            Some("1"),
            || -> GrimResult<Vec<f32>> {
                route_and_dispatch_fused_kq_multi_row(
                    &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
                )?
                .to_vec_f32()
                .map_err(Into::into)
            },
        )?;
        assert_eq!(ghost.len(), dot4.len(), "{name}: length mismatch");
        let mismatch = ghost
            .iter()
            .zip(dot4.iter())
            .enumerate()
            .find(|(_, (a, b))| a.to_bits() != b.to_bits());
        assert!(
            mismatch.is_none(),
            "{name}: first bitwise mismatch at index {} ({:e} vs {:e}, bits {:08x} vs {:08x})",
            mismatch.unwrap().0,
            mismatch.unwrap().1 .0,
            mismatch.unwrap().1 .1,
            mismatch.unwrap().1 .0.to_bits(),
            mismatch.unwrap().1 .1.to_bits()
        );
        eprintln!("[qwen4-ghost-routing] {name}: bitwise parity green ({} elements)", ghost.len());
    }
    Ok(())
}
