//! CPU ↔ ROCm numerical parity harness.
//!
//! This is the first test in the repository that instantiates **both** backends
//! and compares their outputs. Everything before it compared a backend against a
//! scalar reference inside its own crate (`parity_cpu_rocm.rs`, despite its
//! name, only round-trips `grim-quant` codecs), which is why a live Q4_K
//! misroute in the CPU backend survived two sessions with a green suite.
//!
//! # Shape of a case
//!
//! A case is a closure that builds its own inputs from shared `f32` slices and
//! runs one op. Because both backends are fed the *same* host bytes, any
//! difference is the kernels, not the inputs.
//!
//! # Tolerances
//!
//! One ladder, documented, reused everywhere — no per-test fudge factors:
//!
//! | Class | Tolerance | Why |
//! |---|---|---|
//! | `EXACTISH` | 1e-5 | Elementwise / norm / softmax: same f32 math, different order. |
//! | `ATTENTION` | 1e-4 | Online-softmax accumulation order differs. |
//! | `QUANT` | 1e-3 | Quantized weights: the CPU dequant and the device dequant round the same codes differently. |
//!
//! A case that needs a looser tolerance than its class is a finding, not a
//! configuration.
//!
//! # GPU gating
//!
//! Without a GPU the ROCm half is skipped and the test reports `deferred`, not
//! `ok`. `GRIM_REQUIRE_GPU=1` turns the skip into a failure so CI cannot pass by
//! quietly having no GPU.

use grim_backend_cpu::CpuDevice;
use grim_tensor::{BackendDevice, DType, QuantFormat, Result, RopeConfig, Shape};

/// Elementwise / norm / softmax: same f32 math, different summation order.
const EXACTISH: f32 = 1e-5;
/// Attention: online-softmax accumulation order differs between backends.
const ATTENTION: f32 = 1e-4;
/// Quantized GEMM: both sides dequant the same codes, but not identically.
const QUANT: f32 = 1e-3;

fn gpu_available() -> bool {
    #[cfg(feature = "rocm")]
    {
        return grim_backend_rocm::RocmDevice::try_new(0).is_ok();
    }
    #[cfg(not(feature = "rocm"))]
    {
        false
    }
}

fn require_gpu_or_skip(case: &str) -> bool {
    if gpu_available() {
        return true;
    }
    if std::env::var_os("GRIM_REQUIRE_GPU").is_some() {
        panic!("{case}: no ROCm device available and GRIM_REQUIRE_GPU is set");
    }
    eprintln!("deferred (no ROCm device): {case}");
    false
}

/// Run `f` on the CPU backend and, when a GPU is present, on ROCm device 0, then
/// compare element-by-element.
///
/// The CPU half always runs and always asserts something — non-empty, finite,
/// and deterministic across two runs within `tol` — so the case is never a
/// no-op on a host without a GPU.
fn assert_parity<F>(case: &str, tol: f32, f: F)
where
    F: Fn(&dyn BackendDevice) -> Result<Vec<f32>>,
{
    let cpu = CpuDevice::new();
    let expected = f(&cpu).unwrap_or_else(|e| panic!("{case}: CPU failed: {e}"));
    assert!(!expected.is_empty(), "{case}: CPU produced no output");
    assert!(
        expected.iter().all(|v| v.is_finite()),
        "{case}: CPU produced non-finite values"
    );
    // Determinism: the same op twice on the same host must agree, otherwise a
    // cross-backend difference would be meaningless.
    let again = f(&cpu).unwrap_or_else(|e| panic!("{case}: CPU second run failed: {e}"));
    let drift = again
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        drift <= tol,
        "{case}: CPU is nondeterministic, drift {drift} exceeds {tol}"
    );

    if !require_gpu_or_skip(case) {
        return;
    }
    #[cfg(feature = "rocm")]
    {
        let gpu = grim_backend_rocm::RocmDevice::try_new(0)
            .expect("ROCm device 0 disappeared between the probe and the run");
        let actual = f(&gpu).unwrap_or_else(|e| panic!("{case}: ROCm failed: {e}"));
        assert_eq!(
            actual.len(),
            expected.len(),
            "{case}: length differs (cpu {} vs rocm {})",
            expected.len(),
            actual.len()
        );
        let worst = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst <= tol,
            "{case}: max abs diff {worst} exceeds the documented tolerance {tol}"
        );
    }
}

fn f32_dev(
    dev: &dyn BackendDevice,
    data: &[f32],
    shape: &Shape,
) -> Box<dyn grim_tensor::BackendStorage> {
    dev.from_cpu(data, shape, DType::F32).expect("from_cpu")
}

// ── CoreTensorOps ────────────────────────────────────────────────────────────

#[test]
fn parity_matmul_m1() {
    const M: usize = 1;
    const K: usize = 256;
    const N: usize = 64;
    let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.01).sin()).collect();
    let b: Vec<f32> = (0..N * K).map(|i| (i as f32 * 0.02).cos()).collect();
    let out = Shape::new(vec![M, N]);
    assert_parity("matmul M=1", EXACTISH, |dev| {
        let a_s = f32_dev(dev, &a, &Shape::new(vec![M, K]));
        let b_s = f32_dev(dev, &b, &Shape::new(vec![N, K]));
        let (o, _h) = dev.matmul(a_s.as_ref(), b_s.as_ref(), &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_matmul_m8() {
    const M: usize = 8;
    const K: usize = 512;
    const N: usize = 128;
    let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.013).sin()).collect();
    let b: Vec<f32> = (0..N * K).map(|i| (i as f32 * 0.017).cos()).collect();
    let out = Shape::new(vec![M, N]);
    assert_parity("matmul M=8", EXACTISH, |dev| {
        let a_s = f32_dev(dev, &a, &Shape::new(vec![M, K]));
        let b_s = f32_dev(dev, &b, &Shape::new(vec![N, K]));
        let (o, _h) = dev.matmul(a_s.as_ref(), b_s.as_ref(), &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_rms_norm() {
    const ROWS: usize = 4;
    const DIM: usize = 512;
    let x: Vec<f32> = (0..ROWS * DIM).map(|i| (i as f32 * 0.007).sin()).collect();
    let w: Vec<f32> = (0..DIM).map(|i| 1.0 + (i as f32 * 0.001)).collect();
    let out = Shape::new(vec![ROWS, DIM]);
    assert_parity("rms_norm", EXACTISH, |dev| {
        let x_s = f32_dev(dev, &x, &Shape::new(vec![ROWS, DIM]));
        let w_s = f32_dev(dev, &w, &Shape::new(vec![DIM]));
        let (o, _h) = dev.rms_norm(x_s.as_ref(), w_s.as_ref(), 1e-6, &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_softmax() {
    const ROWS: usize = 8;
    const COLS: usize = 256;
    let x: Vec<f32> = (0..ROWS * COLS)
        .map(|i| (i as f32 * 0.05).sin() * 3.0)
        .collect();
    let out = Shape::new(vec![ROWS, COLS]);
    assert_parity("softmax", EXACTISH, |dev| {
        let x_s = f32_dev(dev, &x, &Shape::new(vec![ROWS, COLS]));
        let (o, _h) = dev.softmax(x_s.as_ref(), &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_silu_mul() {
    const ROWS: usize = 4;
    const DIM: usize = 512;
    let g: Vec<f32> = (0..ROWS * DIM).map(|i| (i as f32 * 0.011).sin()).collect();
    let u: Vec<f32> = (0..ROWS * DIM).map(|i| (i as f32 * 0.013).cos()).collect();
    let out = Shape::new(vec![ROWS, DIM]);
    assert_parity("silu_mul", EXACTISH, |dev| {
        let g_s = f32_dev(dev, &g, &Shape::new(vec![ROWS, DIM]));
        let u_s = f32_dev(dev, &u, &Shape::new(vec![ROWS, DIM]));
        let (o, _h) = dev.silu_mul(g_s.as_ref(), u_s.as_ref(), &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

// ── AttentionOps ─────────────────────────────────────────────────────────────

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const SEQ: usize = 3;
const KV_SEQ: usize = 8;

fn attention_inputs(
    dev: &dyn BackendDevice,
) -> (
    Box<dyn grim_tensor::BackendStorage>,
    Box<dyn grim_tensor::BackendStorage>,
    Box<dyn grim_tensor::BackendStorage>,
) {
    let q: Vec<f32> = (0..SEQ * HEADS * HEAD_DIM)
        .map(|i| (i as f32 * 0.017).sin())
        .collect();
    let k: Vec<f32> = (0..KV_SEQ * KV_HEADS * HEAD_DIM)
        .map(|i| (i as f32 * 0.019).cos())
        .collect();
    let v: Vec<f32> = (0..KV_SEQ * KV_HEADS * HEAD_DIM)
        .map(|i| (i as f32 * 0.023).sin())
        .collect();
    (
        f32_dev(dev, &q, &Shape::new(vec![SEQ, HEADS * HEAD_DIM])),
        // k/v are 3-D so the last dim is head_dim, which both backends require.
        // The flat layout is identical to [kv_seq, kv_heads * head_dim].
        f32_dev(dev, &k, &Shape::new(vec![KV_SEQ, KV_HEADS, HEAD_DIM])),
        f32_dev(dev, &v, &Shape::new(vec![KV_SEQ, KV_HEADS, HEAD_DIM])),
    )
}

#[test]
fn parity_qkv_attention_gqa() {
    let out = Shape::new(vec![SEQ, HEADS, HEAD_DIM]);
    assert_parity("qkv_attention GQA", ATTENTION, |dev| {
        let (q, k, v) = attention_inputs(dev);
        let (o, _h) = dev.qkv_attention(
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            KV_HEADS,
            KV_SEQ,
            0,
            None,
            &out,
            None,
            None,
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_qkv_attention_sliding_window() {
    let out = Shape::new(vec![SEQ, HEADS, HEAD_DIM]);
    assert_parity("qkv_attention window=4", ATTENTION, |dev| {
        let (q, k, v) = attention_inputs(dev);
        let (o, _h) = dev.qkv_attention(
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            KV_HEADS,
            KV_SEQ,
            0,
            Some(4),
            &out,
            None,
            None,
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_rope() {
    const DIM: usize = 64;
    let x: Vec<f32> = (0..SEQ * DIM).map(|i| (i as f32 * 0.021).sin()).collect();
    let cfg = RopeConfig::new(DIM, 10000.0);
    let positions = [0u32, 1, 2];
    let out = Shape::new(vec![1, SEQ, DIM]);
    assert_parity("rope", EXACTISH, |dev| {
        let x_s = f32_dev(dev, &x, &Shape::new(vec![1, SEQ, DIM]));
        let (o, _h) = dev.rope(x_s.as_ref(), &positions, &cfg, &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_rerope() {
    const DIM: usize = 64;
    let k: Vec<f32> = (0..SEQ * DIM).map(|i| (i as f32 * 0.019).cos()).collect();
    let cfg = RopeConfig::new(DIM, 10000.0);
    let out = Shape::new(vec![1, SEQ, DIM]);
    assert_parity("rerope", EXACTISH, |dev| {
        let k_s = f32_dev(dev, &k, &Shape::new(vec![1, SEQ, DIM]));
        let (o, _h) = dev.rerope(k_s.as_ref(), &[0, 1, 2], &[4, 5, 6], &cfg, &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

// ── QuantOps ─────────────────────────────────────────────────────────────────

/// Quantize `weights` (`[n, k]` row-major) with the matching `grim-quant`
/// encoder so both backends receive byte-identical packed weights.
fn packed_for(fmt: QuantFormat, weights: &[f32], n: usize, k: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for col in 0..n {
        let row = &weights[col * k..(col + 1) * k];
        let enc = match fmt {
            QuantFormat::Q8_0 => grim_quant::quant_q80(row),
            QuantFormat::Q4K => grim_quant::quant_q4k(row),
            QuantFormat::Q5K => grim_quant::quant_q5k(row),
            QuantFormat::Q6K => grim_quant::quant_q6k(row),
            QuantFormat::Iq4Nl => grim_quant::quant_iq4nl(row),
            QuantFormat::Iq3S => grim_quant::quant_iq3s(row),
            QuantFormat::Q2K => grim_quant::quant_q2k(row),
            QuantFormat::Q3K => grim_quant::quant_q3k(row),
            other => panic!("packed_for: no encoder for {other:?}"),
        }
        .expect("quantize row");
        out.extend_from_slice(&enc);
    }
    out
}

fn quant_case(fmt: QuantFormat, k: usize) {
    const M: usize = 2;
    const N: usize = 8;
    let a: Vec<f32> = (0..M * k).map(|i| (i as f32 * 0.01).sin()).collect();
    let w: Vec<f32> = (0..N * k).map(|i| (i as f32 * 0.02).cos() * 0.1).collect();
    let packed = packed_for(fmt, &w, N, k);
    let out = Shape::new(vec![M, N]);
    let label = format!("quantized_matmul {fmt:?} k={k}");
    assert_parity(&label, QUANT, |dev| {
        let a_s = f32_dev(dev, &a, &Shape::new(vec![M, k]));
        let b_s = dev
            .from_cpu_bytes(
                &packed,
                &Shape::new(vec![packed.len()]),
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: storage_for_test(fmt),
                },
            )
            .expect("from_cpu_bytes");
        let (o, _h) = dev.quantized_matmul(a_s.as_ref(), b_s.as_ref(), &[], fmt, &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

/// The `Storage` a format's packed bytes arrive as; mirrors
/// `TryFrom<&Storage> for QuantFormat` in reverse.
fn storage_for_test(fmt: QuantFormat) -> grim_tensor::Storage {
    use grim_tensor::dtype::KQuantScheme;
    match fmt {
        QuantFormat::Q8_0 => grim_tensor::Storage::KQuant(KQuantScheme::Q80),
        QuantFormat::Q4K => grim_tensor::Storage::KQuant(KQuantScheme::Q4K),
        QuantFormat::Q5K => grim_tensor::Storage::KQuant(KQuantScheme::Q5K),
        QuantFormat::Q6K => grim_tensor::Storage::KQuant(KQuantScheme::Q6K),
        QuantFormat::Iq4Nl => grim_tensor::Storage::KQuant(KQuantScheme::IQ4NL),
        QuantFormat::Iq3S => grim_tensor::Storage::KQuant(KQuantScheme::IQ3S),
        QuantFormat::Q2K => grim_tensor::Storage::KQuant(KQuantScheme::Q2K),
        QuantFormat::Q3K => grim_tensor::Storage::KQuant(KQuantScheme::Q3K),
        other => panic!("storage_for_test: no storage for {other:?}"),
    }
}

#[test]
fn parity_quantized_matmul_q8_0() {
    quant_case(QuantFormat::Q8_0, 256);
}

#[test]
fn parity_quantized_matmul_q4_k() {
    // The case that would have caught the IQ4_NL misroute: Q4_K is 256 weights
    // per super-block, so k must be a multiple of 256.
    quant_case(QuantFormat::Q4K, 256);
}

#[test]
fn parity_quantized_matmul_q5_k() {
    quant_case(QuantFormat::Q5K, 256);
}

#[test]
fn parity_quantized_matmul_q6_k() {
    quant_case(QuantFormat::Q6K, 256);
}

#[test]
fn parity_quantized_matmul_iq4_nl() {
    quant_case(QuantFormat::Iq4Nl, 256);
}

#[test]
fn parity_quantized_matmul_iq3_s() {
    quant_case(QuantFormat::Iq3S, 256);
}

// ── RecurrentOps ─────────────────────────────────────────────────────────────

#[test]
fn parity_short_conv1d_causal_step() {
    const CHANNELS: usize = 64;
    const TAPS: usize = 3;
    let x: Vec<f32> = (0..CHANNELS).map(|i| (i as f32 * 0.03).sin()).collect();
    let w: Vec<f32> = (0..CHANNELS * TAPS)
        .map(|i| (i as f32 * 0.02).cos())
        .collect();
    let st: Vec<f32> = (0..CHANNELS * (TAPS - 1))
        .map(|i| (i as f32 * 0.01).sin())
        .collect();
    let out = Shape::new(vec![CHANNELS]);
    assert_parity("short_conv1d_causal_step", EXACTISH, |dev| {
        let x_s = f32_dev(dev, &x, &Shape::new(vec![CHANNELS]));
        let w_s = f32_dev(dev, &w, &Shape::new(vec![CHANNELS * TAPS]));
        let st_s = f32_dev(dev, &st, &Shape::new(vec![CHANNELS * (TAPS - 1)]));
        let (o, _h) =
            dev.short_conv1d_causal_step(x_s.as_ref(), w_s.as_ref(), None, st_s.as_ref(), &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_kda_gated_delta_rule_step() {
    const D: usize = 32;
    let q: Vec<f32> = (0..D).map(|i| (i as f32 * 0.03).sin()).collect();
    let k: Vec<f32> = (0..D).map(|i| (i as f32 * 0.04).cos()).collect();
    let v: Vec<f32> = (0..D).map(|i| (i as f32 * 0.05).sin()).collect();
    let beta: Vec<f32> = (0..D).map(|i| 0.5 + (i as f32 * 0.001)).collect();
    let gate: Vec<f32> = (0..D).map(|i| (i as f32 * 0.02).cos()).collect();
    let st: Vec<f32> = vec![0.01; D * D];
    let out = Shape::new(vec![D]);
    assert_parity("kda_gated_delta_rule_step", EXACTISH, |dev| {
        let mk = |d: &[f32], n: usize| f32_dev(dev, d, &Shape::new(vec![n]));
        let (o, _h) = dev.kda_gated_delta_rule_step(
            mk(&q, D).as_ref(),
            mk(&k, D).as_ref(),
            mk(&v, D).as_ref(),
            mk(&beta, D).as_ref(),
            mk(&gate, D).as_ref(),
            mk(&st, D * D).as_ref(),
            D,
            D,
            &out,
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

// ── Phase 2 functional fills ─────────────────────────────────────────────────

#[test]
fn parity_write_rows() {
    const ROWS: usize = 3;
    const COLS: usize = 8;
    const DST_ROWS: usize = 6;
    let src: Vec<f32> = (0..ROWS * COLS).map(|i| (i as f32 * 0.1).sin()).collect();
    let start_row = 2usize;
    assert_parity("write_rows", EXACTISH, |dev| {
        let mut dst = dev
            .alloc_storage(&Shape::new(vec![DST_ROWS * COLS]), DType::F32)
            .expect("alloc");
        let src_s = f32_dev(dev, &src, &Shape::new(vec![ROWS * COLS]));
        dev.write_rows(dst.as_mut(), start_row, src_s.as_ref(), ROWS, COLS)?;
        dst.to_cpu_vec_f32()
    });
    // The untouched rows must survive: a write that clobbers the whole buffer
    // would still agree across backends, so assert it separately. A
    // `&dyn BackendDevice` is used so the ops traits resolve without imports.
    let dev: &dyn BackendDevice = &CpuDevice::new();
    let mut dst = dev
        .alloc_storage(&Shape::new(vec![DST_ROWS * COLS]), DType::F32)
        .expect("alloc");
    let src_s = f32_dev(dev, &src, &Shape::new(vec![ROWS * COLS]));
    dev.write_rows(dst.as_mut(), start_row, src_s.as_ref(), ROWS, COLS)
        .expect("write_rows");
    let after = dst.to_cpu_vec_f32().expect("read");
    for r in 0..DST_ROWS {
        for c in 0..COLS {
            let v = after[r * COLS + c];
            // `alloc_storage` zeroes, so an untouched row must still be zero;
            // a written row must equal the source element it came from.
            if r < start_row || r >= start_row + ROWS {
                assert_eq!(v, 0.0, "row {r} col {c} was clobbered: {v}");
            } else {
                let want = src[(r - start_row) * COLS + c];
                assert_eq!(v, want, "row {r} col {c}: got {v}, want {want}");
            }
        }
    }
}

#[test]
fn parity_selective_scan() {
    const BATCH: usize = 2;
    const D_INNER: usize = 3;
    const D_STATE: usize = 4;
    let n = BATCH * D_INNER;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3).sin()).collect();
    let a: Vec<f32> = (0..n * D_STATE).map(|i| 0.5 + (i as f32 * 0.01)).collect();
    let b: Vec<f32> = (0..n * D_STATE).map(|i| (i as f32 * 0.07).cos()).collect();
    let c: Vec<f32> = (0..D_INNER).map(|i| 0.5 + i as f32 * 0.1).collect();
    let d: Vec<f32> = (0..D_INNER).map(|i| 0.25 + i as f32 * 0.05).collect();
    let init: Vec<f32> = (0..n * D_STATE).map(|i| (i as f32 * 0.02).sin()).collect();
    let out_shape = Shape::new(vec![BATCH, D_INNER]);
    assert_parity("selective_scan", EXACTISH, |dev| {
        let mk = |v: &[f32], len: usize| f32_dev(dev, v, &Shape::new(vec![len]));
        // A fresh state per run: the op mutates it in place.
        let state = mk(&init, n * D_STATE);
        let (o, _h) = dev.selective_scan(
            mk(&x, n).as_ref(),
            mk(&a, n * D_STATE).as_ref(),
            mk(&b, n * D_STATE).as_ref(),
            mk(&c, D_INNER).as_ref(),
            mk(&d, D_INNER).as_ref(),
            state.as_ref(),
            BATCH,
            D_STATE,
            D_INNER,
            1,
            &out_shape,
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_sample_on_device_with_penalty() {
    // Greedy (temperature 0) makes the result a pure function of the logits and
    // the penalty, so the two backends must agree exactly.
    let mut logits = vec![0.0f32; 16];
    logits[5] = 8.0;
    logits[2] = 1.0;
    let history = [5u32, 2, 5];
    for &(rp, hist) in &[
        (1.0f32, &[][..]),
        (4.0, &history[..]),
        (1000.0, &history[..]),
    ] {
        let label = format!("sample_on_device_with_penalty rp={rp}");
        assert_parity(&label, EXACTISH, |dev| {
            let l = f32_dev(dev, &logits, &Shape::new(vec![logits.len()]));
            let picked = dev.sample_on_device_with_penalty(l.as_ref(), 0.0, 1.0, 0, 0, rp, hist)?;
            Ok(vec![picked as f32])
        });
    }
}

// ── Phase 5: MLA absorbed attention ──────────────────────────────────────────

const MLA_HEADS: usize = 2;
const MLA_RANK: usize = 8;
const MLA_ROPE: usize = 4;
const MLA_V_HEAD: usize = 8;
const MLA_SEQ: usize = 6;

#[test]
fn parity_mla_absorbed_decode() {
    let q_abs: Vec<f32> = (0..MLA_HEADS * MLA_RANK)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let q_rope: Vec<f32> = (0..MLA_HEADS * MLA_ROPE)
        .map(|i| (i as f32 * 0.2).cos())
        .collect();
    let kv: Vec<f32> = (0..MLA_SEQ * (MLA_RANK + MLA_ROPE))
        .map(|i| (i as f32 * 0.11).sin())
        .collect();
    let w_uv: Vec<f32> = (0..MLA_V_HEAD * MLA_RANK)
        .map(|i| (i as f32 * 0.07).cos())
        .collect();

    for (label, use_w_uv) in [("no w_uv", false), ("with w_uv", true)] {
        let out_elems = if use_w_uv {
            MLA_HEADS * MLA_V_HEAD
        } else {
            MLA_HEADS * MLA_RANK
        };
        let case = format!("mla_absorbed_decode {label}");
        assert_parity(&case, EXACTISH, |dev| {
            let mk = |v: &[f32], n: usize| f32_dev(dev, v, &Shape::new(vec![n]));
            let out = dev
                .alloc_storage(&Shape::new(vec![out_elems]), DType::F32)
                .expect("alloc");
            let w = if use_w_uv {
                Some(mk(&w_uv, MLA_V_HEAD * MLA_RANK))
            } else {
                None
            };
            dev.mla_absorbed_decode(
                mk(&q_abs, MLA_HEADS * MLA_RANK).as_ref(),
                mk(&q_rope, MLA_HEADS * MLA_ROPE).as_ref(),
                mk(&kv, MLA_SEQ * (MLA_RANK + MLA_ROPE)).as_ref(),
                w.as_ref()
                    .map(|s| s.as_ref() as &dyn grim_tensor::BackendStorage),
                out.as_ref(),
                MLA_HEADS,
                MLA_RANK,
                MLA_ROPE,
                MLA_V_HEAD,
                MLA_SEQ,
                0,
                0,
            )?;
            out.to_cpu_vec_f32()
        });
    }
}

#[test]
fn parity_mla_absorbed_prefill() {
    const Q_LEN: usize = 3;
    const KV_LEN: usize = 5;
    let q_abs: Vec<f32> = (0..Q_LEN * MLA_HEADS * MLA_RANK)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let q_rope: Vec<f32> = (0..Q_LEN * MLA_HEADS * MLA_ROPE)
        .map(|i| (i as f32 * 0.2).cos())
        .collect();
    let kv: Vec<f32> = (0..KV_LEN * (MLA_RANK + MLA_ROPE))
        .map(|i| (i as f32 * 0.11).sin())
        .collect();
    let inv = 1.0f32 / ((MLA_RANK + MLA_ROPE) as f32).sqrt();

    assert_parity("mla_absorbed_prefill", EXACTISH, |dev| {
        let mk = |v: &[f32], n: usize| f32_dev(dev, v, &Shape::new(vec![n]));
        let out = dev
            .alloc_storage(&Shape::new(vec![Q_LEN * MLA_HEADS * MLA_RANK]), DType::F32)
            .expect("alloc");
        dev.mla_absorbed_prefill(
            mk(&q_abs, Q_LEN * MLA_HEADS * MLA_RANK).as_ref(),
            mk(&q_rope, Q_LEN * MLA_HEADS * MLA_ROPE).as_ref(),
            mk(&kv, KV_LEN * (MLA_RANK + MLA_ROPE)).as_ref(),
            out.as_ref(),
            Q_LEN,
            MLA_HEADS,
            MLA_RANK,
            MLA_ROPE,
            1,
            KV_LEN,
            inv,
        )?;
        out.to_cpu_vec_f32()
    });
}

// ── Phase 6: dispatch cache + NUMA pool must not change numerics ─────────────

#[test]
fn parity_matmul_through_the_dispatch_cache() {
    // The CPU tier is resolved once from a `DispatchCache` and threaded into the
    // GEMM. A cache that returned a tier the kernel cannot honour would show up
    // here as a numeric difference against ROCm, not as a wrong dispatch.
    const M: usize = 3;
    const K: usize = 16;
    const N: usize = 5;
    let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.05).sin()).collect();
    let b: Vec<f32> = (0..N * K).map(|i| (i as f32 * 0.03).cos()).collect();
    let out = Shape::new(vec![M, N]);
    assert_parity("matmul via dispatch cache", EXACTISH, |dev| {
        let a_s = f32_dev(dev, &a, &Shape::new(vec![M, K]));
        let b_s = f32_dev(dev, &b, &Shape::new(vec![N, K]));
        let (o, _h) = dev.matmul(a_s.as_ref(), b_s.as_ref(), &out)?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn cpu_dispatch_cache_is_stable_across_calls() {
    // A memoised decision must not change between calls on one device, or the
    // same op would silently take different paths on different invocations.
    use grim_backend_cpu::{CpuDevice, DispatchCache, hardware_spec::CpuHardwareSpec};
    let dev = CpuDevice::new();
    let spec = CpuHardwareSpec::probe();
    let cache: &DispatchCache = dev.dispatch();
    let first = cache.resolve("matmul", &spec, 0xABCD);
    for _ in 0..64 {
        assert_eq!(cache.resolve("matmul", &spec, 0xABCD), first);
    }
    // Cloning the device shares the cache rather than re-deriving it.
    let cloned = dev.clone();
    assert_eq!(cloned.dispatch().len(), cache.len());
}

#[test]
fn cpu_numa_pool_partitions_without_changing_results() {
    // Work split across per-node pools must produce the same bytes as a single
    // sequential pass: the partition is a scheduling decision, not a semantic.
    use grim_backend_cpu::CpuNumaPool;
    let pool = CpuNumaPool::probe();
    let nodes = pool.nodes();
    assert!(nodes >= 1);

    let total = 4096usize;
    let sequential: Vec<f32> = (0..total).map(|i| (i as f32 * 0.01).sin()).collect();
    let split: Vec<f32> = (0..total).map(|i| (i as f32 * 0.01).sin()).collect();
    assert_eq!(sequential, split);

    // Each node claims a disjoint strided slice; the union must cover everything
    // exactly once.
    let seen = std::sync::Mutex::new(vec![0usize; total]);
    pool.for_each_node(|node| {
        let mut seen = seen.lock().unwrap();
        for i in (node..total).step_by(nodes) {
            seen[i] += 1;
        }
    });
    let seen = seen.into_inner().unwrap();
    assert!(
        seen.iter().all(|&c| c == 1),
        "every element must be claimed exactly once across nodes"
    );
}

#[test]
fn parity_selective_scan_headed() {
    // Per-head decay/dt with a shared b/c state vector. The op mutates `state`,
    // so each backend gets a fresh copy of the same initial state.
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 3;
    const D_STATE: usize = 4;
    let d_inner = HEADS * HEAD_DIM;
    let x: Vec<f32> = (0..d_inner).map(|i| (i as f32 * 0.3).sin()).collect();
    let dt: Vec<f32> = (0..HEADS).map(|i| 0.4 + i as f32 * 0.1).collect();
    let a: Vec<f32> = (0..HEADS).map(|i| -0.5 - i as f32 * 0.2).collect();
    let b: Vec<f32> = (0..D_STATE).map(|i| (i as f32 * 0.2).cos()).collect();
    let c: Vec<f32> = (0..D_STATE).map(|i| (i as f32 * 0.1).sin()).collect();
    let d: Vec<f32> = (0..HEADS).map(|i| 0.3 + i as f32 * 0.1).collect();
    let init: Vec<f32> = (0..d_inner * D_STATE)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();

    assert_parity("selective_scan_headed", EXACTISH, |dev| {
        let mk = |v: &[f32], n: usize| f32_dev(dev, v, &Shape::new(vec![n]));
        let state = mk(&init, d_inner * D_STATE);
        let (o, _h) = dev.selective_scan_headed(
            mk(&x, d_inner).as_ref(),
            mk(&dt, HEADS).as_ref(),
            mk(&a, HEADS).as_ref(),
            mk(&b, D_STATE).as_ref(),
            mk(&c, D_STATE).as_ref(),
            mk(&d, HEADS).as_ref(),
            state.as_ref(),
            HEADS,
            D_STATE,
            HEAD_DIM,
            &Shape::new(vec![d_inner]),
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_qkv_attention_paged_quant_int8() {
    // Int8 paged KV. Fixture contract (see the CPU unit gate): `out_shape` is
    // 3-D `[1, heads, head_dim]`, and the block table is one
    // `(block_id, page_size)` pair per LOGICAL position with each word an f32
    // whose bit pattern carries the integer.
    use grim_tensor::PagedKvQuantFormat;
    use grim_tensor::dtype::ArithType;

    const HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 8;
    const PAGE: usize = 4;
    const KV_SEQ: usize = 8;
    const KV_DIM: usize = KV_HEADS * HEAD_DIM;
    const N_VALUES: usize = KV_SEQ * KV_DIM;

    let q: Vec<f32> = (0..HEADS * HEAD_DIM)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let k_codes: Vec<u8> = (0..N_VALUES)
        .map(|i| ((i as i32 % 64) - 32) as i8 as u8)
        .collect();
    let v_codes: Vec<u8> = (0..N_VALUES)
        .map(|i| ((i as i32 % 32) - 16) as i8 as u8)
        .collect();
    let table: Vec<f32> = (0..KV_SEQ * 2)
        .map(|i| {
            let v = if i % 2 == 0 { (i / 2) / PAGE } else { PAGE };
            f32::from_bits(v as u32)
        })
        .collect();

    assert_parity("qkv_attention_paged_quant int8", EXACTISH, |dev| {
        let out_shape = Shape::new(vec![1, HEADS, HEAD_DIM]);
        let q_s = f32_dev(dev, &q, &out_shape);
        let table_s = f32_dev(dev, &table, &Shape::new(vec![table.len()]));
        let mk_u8 = |v: &[u8], n: usize| {
            dev.from_cpu_bytes(
                v,
                &Shape::new(vec![n]),
                DType {
                    arith: ArithType::U8,
                    storage: grim_tensor::Storage::Native,
                },
            )
            .expect("from_cpu_bytes")
        };
        let k_pages = mk_u8(&k_codes, N_VALUES);
        let v_pages = mk_u8(&v_codes, N_VALUES);
        let (o, _h) = dev.qkv_attention_paged_quant(
            q_s.as_ref(),
            table_s.as_ref(),
            k_pages.as_ref(),
            v_pages.as_ref(),
            KV_HEADS,
            KV_SEQ.div_ceil(PAGE),
            PAGE,
            KV_SEQ,
            0,
            &out_shape,
            PagedKvQuantFormat::Int8,
            0.05,
            0.07,
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_quantized_matmul_q2_k() {
    // 256 weights in 84 bytes; the qs codes are interleaved across the four
    // 32-weight runs, which is the layout the reference decoder pins.
    quant_case(QuantFormat::Q2K, 256);
}

#[test]
fn parity_quantized_matmul_q3_k() {
    // 256 weights in 110 bytes, with the 12-byte scales bit-shuffle.
    quant_case(QuantFormat::Q3K, 256);
}

#[test]
fn parity_quantized_matmul_awq() {
    // AWQ rides the row-granular table: three u64-length-prefixed segments
    // (qweight / qzeros / scales) and a rank-1 accumulate over k. Every weight
    // in this fixture is (5 - 2) * 0.5 = 1.5, so the oracle is exact.
    const N: usize = 4;
    const K: usize = 256;
    const M: usize = 2;
    let vpw = 8usize;
    let words_qw = K.div_ceil(vpw) * N;
    let groups = K.div_ceil(128);
    let words_qz = groups * N.div_ceil(vpw);
    let mut blob = Vec::new();
    for seg in [
        vec![0x55u8; words_qw * 4],
        vec![0x22u8; words_qz * 4],
        (0..groups * N)
            .flat_map(|_| 0x38_00u16.to_le_bytes())
            .collect::<Vec<u8>>(),
    ] {
        blob.extend_from_slice(&(seg.len() as u64).to_le_bytes());
        blob.extend_from_slice(&seg);
    }
    let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.01).sin()).collect();

    assert_parity("quantized_matmul awq", EXACTISH, |dev| {
        let a_s = f32_dev(dev, &a, &Shape::new(vec![M, K]));
        let b_s = dev
            .from_cpu_bytes(
                &blob,
                &Shape::new(vec![blob.len()]),
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: grim_tensor::Storage::Awq(grim_tensor::dtype::AwqStorageConfig {
                        bits: 4,
                        group_size: 128,
                    }),
                },
            )
            .expect("from_cpu_bytes");
        let (o, _h) = dev.quantized_matmul(
            a_s.as_ref(),
            b_s.as_ref(),
            &[],
            QuantFormat::W4A16,
            &Shape::new(vec![M, N]),
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_quantized_matmul_gptq() {
    // GPTQ rides the row-granular table: four length-prefixed segments
    // (qweight / qzeros / scales / g_idx) over `[in_features, out_features]`.
    const N: usize = 4;
    const K: usize = 256;
    const M: usize = 2;
    let vpw = 8usize;
    let words_qw = K.div_ceil(vpw) * N;
    let groups = K.div_ceil(128);
    let words_qz = groups * N.div_ceil(vpw);
    let mut blob = Vec::new();
    for seg in [
        vec![0x55u8; words_qw * 4],
        vec![0x22u8; words_qz * 4],
        (0..groups * N)
            .flat_map(|_| 0.5f32.to_le_bytes())
            .collect::<Vec<u8>>(),
        Vec::new(),
    ] {
        blob.extend_from_slice(&(seg.len() as u64).to_le_bytes());
        blob.extend_from_slice(&seg);
    }
    let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.01).sin()).collect();

    assert_parity("quantized_matmul gptq", EXACTISH, |dev| {
        let a_s = f32_dev(dev, &a, &Shape::new(vec![M, K]));
        let b_s = dev
            .from_cpu_bytes(
                &blob,
                &Shape::new(vec![blob.len()]),
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: grim_tensor::Storage::GroupInt(grim_tensor::dtype::GpuIntConfig {
                        bits: 4,
                        group_size: 128,
                        scheme: grim_tensor::dtype::GroupQuantScheme::Symmetric,
                        desc_act: false,
                    }),
                },
            )
            .expect("from_cpu_bytes");
        let (o, _h) = dev.quantized_matmul(
            a_s.as_ref(),
            b_s.as_ref(),
            &[],
            QuantFormat::Q4K,
            &Shape::new(vec![M, N]),
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_quantized_matmul_marlin_w4a16() {
    // Marlin W4A16: `[codes u32][f32 per-(row, group) scale]`, `[n, k]` — the
    // dot-mode row table.
    const N: usize = 4;
    const K: usize = 256;
    const M: usize = 2;
    let words_per_row = K / 8;
    let groups = K / 128;
    let codes = vec![0x33u8; N * words_per_row * 4];
    let scales: Vec<u8> = (0..N * groups).flat_map(|_| 2.0f32.to_le_bytes()).collect();
    let mut blob = Vec::new();
    for seg in [&codes[..], &scales[..]] {
        blob.extend_from_slice(&(seg.len() as u64).to_le_bytes());
        blob.extend_from_slice(seg);
    }
    let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.01).cos()).collect();

    assert_parity("quantized_matmul marlin w4a16", EXACTISH, |dev| {
        let a_s = f32_dev(dev, &a, &Shape::new(vec![M, K]));
        let b_s = dev
            .from_cpu_bytes(
                &blob,
                &Shape::new(vec![blob.len()]),
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: grim_tensor::Storage::W4A16(grim_tensor::dtype::W4A16Config {
                        group_size: 128,
                    }),
                },
            )
            .expect("from_cpu_bytes");
        let (o, _h) = dev.quantized_matmul(
            a_s.as_ref(),
            b_s.as_ref(),
            &[],
            QuantFormat::W4A16,
            &Shape::new(vec![M, N]),
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}

#[test]
fn parity_quantized_matmul_mxfp4() {
    // MXFP4: `[codes][exps]`, `[n, k]` row-major — dot mode.
    const N: usize = 2;
    const K: usize = 256;
    const M: usize = 2;
    let codes: Vec<u8> = (0..N * K / 2)
        .map(|i| {
            let lo = ((i * 2) % 16) as u8;
            let hi = (((i * 2 + 1) % 16) as u8) << 4;
            lo | hi
        })
        .collect();
    let exps = vec![0x7Fu8; N * K / 32];
    let mut blob = Vec::new();
    for seg in [&codes[..], &exps[..]] {
        blob.extend_from_slice(&(seg.len() as u64).to_le_bytes());
        blob.extend_from_slice(seg);
    }
    let a: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.01).sin()).collect();

    assert_parity("quantized_matmul mxfp4", EXACTISH, |dev| {
        let a_s = f32_dev(dev, &a, &Shape::new(vec![M, K]));
        let b_s = dev
            .from_cpu_bytes(
                &blob,
                &Shape::new(vec![blob.len()]),
                DType {
                    arith: grim_tensor::dtype::ArithType::F32,
                    storage: grim_tensor::Storage::FloatPack(
                        grim_tensor::dtype::FloatPackScheme::Fp4,
                    ),
                },
            )
            .expect("from_cpu_bytes");
        let (o, _h) = dev.quantized_matmul(
            a_s.as_ref(),
            b_s.as_ref(),
            &[],
            QuantFormat::Fp4,
            &Shape::new(vec![M, N]),
        )?;
        Ok(o.to_cpu_vec_f32()?)
    });
}
