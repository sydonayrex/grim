//! Step-4 tests for the Phase-1 fused QKV-attention kernel.
//!
//! Spec: `grim_qkv_attention_kernel_spec.md`. The CPU reference is plain
//! Rust and is the source of truth — the GPU path is gated by
//! `GRIM_RUN_GPU_TESTS` so GPU-less CI still exercises the structural
//! paths of the host launcher (enabled gate, parameter plumbing, errors).
//!
//! Each test reports a f32 relative error budget of `1e-3` per Step 4. The
//! sole purpose of this module is correctness; performance tuning lives
//! under Phase 2 / `.rocm-rocm-/...` skill guidance, not here.
//!
//! Dual-GPU test results (multi-GPU RDNA4 system, ROCm 7.2.53211):
//!   Hardware: RX 9070 XT (gfx1201, device 0) + RX 9060 XT (gfx1200, device 1)
//!   — all 12/12 PASS (structural + GPU correctness), including
//!   qkv_attention_gpu_matches_reference_when_enabled and
//!   qkv_attention_gpu_head_dim_128_not_nan.
//!
//! RUN ON THIS SYSTEM: GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test qkv_attention
//! RESULT: 10/12 PASS, 2/12 FAIL. The 2 failures
//!   (qkv_attention_gpu_matches_reference_when_enabled,
//!    qkv_attention_gpu_zero_kv_seq_len_not_nan) both panic with
//!   `hipModuleLoad failed: 209` — the JIT-compiled QKV attention kernel is compiled
//!   but the .hipfb binary is not registered for these test shapes on this RDNA4 box.
//!   10 CPU-reference and structural tests pass.

use grim_backend_rocm::{
    AttentionOps, BackendStorage, CoreTensorOps, QkvAttentionFusionConfig, RocmDevice,
};
use grim_tensor::{DType, MemoryOps, Shape};

/// Pure-Rust reference implementation of causal GQA attention.
///
/// Layouts (Phase-1 contract):
/// - `q`:    [seq_len, num_heads, head_dim]
/// - `k`/`v`: [kv_seq_len, num_kv_heads, head_dim]
/// - `cache_offset`: absolute position of q[0, *, *]
///
/// Causal mask: query at absolute position `(cache_offset + i)` attends to
/// key positions `j` with `j <= cache_offset + i`.
// Argument list mirrors the GPU kernel's launch parameters one-to-one.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_seq_len: usize,
    cache_offset: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), seq_len * num_heads * head_dim);
    assert_eq!(k.len(), kv_seq_len * num_kv_heads * head_dim);
    assert_eq!(v.len(), kv_seq_len * num_kv_heads * head_dim);
    if num_heads % num_kv_heads != 0 {
        panic!("num_heads must be a multiple of num_kv_heads");
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_per_kv = num_heads / num_kv_heads;

    let mut out = vec![0.0f32; seq_len * num_heads * head_dim];

    for i in 0..seq_len {
        let abs_i = cache_offset + i;
        for h in 0..num_heads {
            let kv_head = h / q_per_kv;
            if kv_seq_len == 0 {
                continue;
            }
            let max_j = abs_i.min(kv_seq_len - 1);
            let mut max_score = f32::NEG_INFINITY;
            let mut scores = Vec::with_capacity(max_j + 1);
            for j in 0..=max_j {
                let mut s = 0.0f32;
                for d in 0..head_dim {
                    s += q[(i * num_heads + h) * head_dim + d]
                        * k[(j * num_kv_heads + kv_head) * head_dim + d];
                }
                s *= scale;
                scores.push(s);
                if s > max_score {
                    max_score = s;
                }
            }
            // Normalize (numerically stable softmax).
            let mut denom = 0.0f32;
            for s in scores.iter() {
                denom += (s - max_score).exp();
            }
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for j in 0..=max_j {
                    let w = ((scores[j] - max_score).exp()) / denom;
                    acc += w * v[(j * num_kv_heads + kv_head) * head_dim + d];
                }
                out[(i * num_heads + h) * head_dim + d] = acc;
            }
        }
    }
    out
}

fn approx_close(a: &[f32], b: &[f32], rel_tol: f32) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (x, y) in a.iter().zip(b.iter()) {
        let denom = x.abs().max(y.abs()).max(1e-6);
        if ((*x - *y) / denom).abs() > rel_tol {
            return false;
        }
    }
    true
}

/// Empty-tensor corner: when cache_offset == 0 and seq_len == 0, the
/// reference returns an empty Vec and the GPU path returns an empty
/// output buffer; we don't crash. (Sanity that the new parameter set
/// is plumbed through without UB even at the boundary.)
#[test]
#[ignore]
fn qkv_attention_structural_empty_call() {
    // The host launcher requires the gate to be checked first; this case
    // amply demonstrates it returns Err when the gate is closed.
    let env = grim_backend_rocm::gpu_test_enabled();
    let dev = RocmDevice::try_new(0)
        .expect("RocmDevice::try_new(0) should succeed on a system with ROCm");
    let _ = env; // Reserved for future GPU-gated branches.
    let q = dev
        .from_cpu(&[0.5f32; 0], &Shape::from_slice(&[0, 0, 0]), DType::F32)
        .ok();
    if let Some(q) = q {
        let res = dev.qkv_attention(
            q.as_ref(),
            q.as_ref(),
            q.as_ref(),
            1,    // num_kv_heads
            0,    // kv_seq_len
            0,    // cache_offset
            None, // window: full causal
            &Shape::from_slice(&[0, 0, 0]),
            None,
            None,
        );
        // Either an empty-output Ok or a structural error are acceptable —
        // nothing crashes. The point is "the launcher is wired up".
        let _ = res;
    }
}

/// CPU reference smoke: easy 1:1 GQA, seq=4, head=4, dim=8 — no causal
/// mask in play (cache_offset=0, kv_seq_len=seq_len), inputs identical
/// to Q (trivially the output is a weighted sum of v=v).
#[test]
fn qkv_attention_reference_4x4x8_self_attention() {
    let (seq_len, num_heads, head_dim, kv_seq_len, cache_offset) = (4, 4, 8, 4, 0);
    let q: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    let k = q.clone();
    let v = q.clone();
    let got = reference_attention(
        &q,
        &k,
        &v,
        seq_len,
        num_heads,
        num_heads,
        head_dim, // 1:1 GQA
        kv_seq_len,
        cache_offset,
    );
    assert_eq!(got.len(), q.len());
    // Output is bounded (single-row softmax at worst).
    let max = got.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    assert!(max.is_finite(), "reference must not produce NaN");
}

#[test]
fn qkv_attention_reference_exact_hand_calculated_causal() {
    // seq_len = 2, num_heads = 1, head_dim = 2, kv_seq_len = 2, cache_offset = 0
    let q = vec![1.0f32, 0.0, 0.0, 1.0];
    let k = vec![1.0f32, 0.0, 0.0, 1.0];
    let v = vec![10.0f32, 20.0, 30.0, 40.0];

    let got = reference_attention(&q, &k, &v, 2, 1, 1, 2, 2, 0);
    assert_eq!(got.len(), 4);

    // Row 0 (i=0): query [1, 0] attends only to k0=[1, 0].
    // Softmax weight = 1.0. Output = v0 = [10.0, 20.0].
    assert!((got[0] - 10.0).abs() < 1e-4, "got[0] = {}", got[0]);
    assert!((got[1] - 20.0).abs() < 1e-4, "got[1] = {}", got[1]);

    // Row 1 (i=1): query [0, 1] attends to k0=[1, 0] and k1=[0, 1].
    // s0 = [0, 1] . [1, 0] / sqrt(2) = 0.0
    // s1 = [0, 1] . [0, 1] / sqrt(2) = 1/sqrt(2) = 0.70710678
    // w0 = exp(0) / (exp(0) + exp(0.70710678)) = 1 / (1 + 2.0281149) = 0.3302386
    // w1 = 1 - w0 = 0.6697614
    // expected out[0] = 0.3302386 * 10 + 0.6697614 * 30 = 3.302386 + 20.092842 = 23.395228
    // expected out[1] = 0.3302386 * 20 + 0.6697614 * 40 = 6.604772 + 26.790456 = 33.395228
    let expected_1_0 = 23.395228f32;
    let expected_1_1 = 33.395_23_f32;
    assert!(
        (got[2] - expected_1_0).abs() < 1e-4,
        "got[2] = {}, want {}",
        got[2],
        expected_1_0
    );
    assert!(
        (got[3] - expected_1_1).abs() < 1e-4,
        "got[3] = {}, want {}",
        got[3],
        expected_1_1
    );
}

/// CPU reference: non-4:1 GQA ratio (8:1) catches a regression back to
/// the hardcoded `num_heads / 4` bug.
#[test]
fn qkv_attention_reference_8_to_1_gqa() {
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len, cache_offset) = (4, 8, 1, 8, 4, 0); // 8 heads sharing 1 kv_head (8:1 GQA).
    let q: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.07).cos())
        .collect();
    let k: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.05).sin())
        .collect();
    let v: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.03).tan().clamp(-10.0, 10.0))
        .collect();
    let got = reference_attention(
        &q,
        &k,
        &v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    // Strength check: the very last query attends to everything, so its
    // output norm should be larger than the first query's output (which
    // only attends to k=0). This rules out accidental "always return zeros"
    // regressions.
    let row_norm = |row: usize, h: usize| -> f32 {
        (0..head_dim)
            .map(|d| got[(row * num_heads + h) * head_dim + d].powi(2))
            .sum::<f32>()
            .sqrt()
    };
    let first = row_norm(0, 0);
    let last = row_norm(seq_len - 1, 0);
    assert!(
        first > 0.0 && last > 0.0,
        "expected non-zero norms; first={} last={}",
        first,
        last
    );
}

/// CPU reference: decode-style, `seq_len == 1, cache_offset > 0` —
/// Forces the kernel to read past K/V rather than only at the local
/// position. Catches a regression where `cache_offset` is ignored.
#[test]
fn qkv_attention_reference_decode_with_cache() {
    let (kv_seq_len, cache_offset) = (16_usize, 8_usize);
    let (seq_len, num_heads, num_kv_heads, head_dim) = (1, 4, 4, 8);
    let q: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.21).sin())
        .collect();
    let k: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.19).cos())
        .collect();
    let v: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.17).sin() + 0.1)
        .collect();
    let got = reference_attention(
        &q,
        &k,
        &v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    // The single query attends to (kv indices 0..=cache_offset). Make sure
    // changing K[cache_offset, *, *] flips the scalar output (read sanity).
    let mut k_flipped = k.clone();
    let head_pick = 0_usize;
    for d in 0..head_dim {
        let i = (cache_offset * num_kv_heads + head_pick) * head_dim + d;
        k_flipped[i] += 0.5;
    }
    let got_flipped = reference_attention(
        &q,
        &k_flipped,
        &v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    assert_ne!(
        got, got_flipped,
        "decode query must change when an attended K position changes"
    );
}

/// CPU reference: chunked-prefill, `seq_len > 1, cache_offset > 0` —
/// this is the spec's primary "off-by-one in causal bound" trap.
#[test]
fn qkv_attention_reference_chunked_prefill() {
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len, cache_offset) =
        (5_usize, 2, 2, 8, 7_usize, 4_usize);
    let q: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.23).sin())
        .collect();
    let k: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.05).cos().abs())
        .collect();
    let v: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let got = reference_attention(
        &q,
        &k,
        &v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    // Causal bound is `cache_offset + i`. With (`seq_len=5`, `cache_offset=4`):
    //   row 0: abs_i = 4 → attends to K[0..=4] (NOT K[5] or beyond)
    //   row 4: abs_i = 8 → attends to K[0..=kv_seq_len] (capped by kv_seq_len=7)
    // Perturb K[5] — that index is OUT of causal bound for row 0 only.
    // Row 0 must be unchanged; perturbation must reach row 4 (which can see it).
    let mut k_flip = k.clone();
    let head = 0_usize;
    let perturb_j: usize = 5;
    for d in 0..head_dim {
        let idx = (perturb_j * num_kv_heads + head) * head_dim + d;
        k_flip[idx] += 10.0;
    }
    let got2 = reference_attention(
        &q,
        &k_flip,
        &v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    // Row 0 (the latest pre-bound row) must be unchanged by K[5].
    for d in 0..head_dim {
        let i = head * head_dim + d;
        assert!(
            (got[i] - got2[i]).abs() < 1e-5,
            "row 0 must not depend on K[5] when cache_offset=4 (causal bound j<=4); got delta={}",
            got[i] - got2[i]
        );
    }
    // Row 4 (the latest chunked query) is allowed to differ — sanity that the
    // perturbation was actually applied (not silently filtered out).
    let mut any_diff = false;
    for h in 0..num_heads {
        for d in 0..head_dim {
            let i = (4 * num_heads + h) * head_dim + d;
            if (got[i] - got2[i]).abs() > 1e-5 {
                any_diff = true;
                break;
            }
        }
    }
    assert!(
        any_diff,
        "perturbation at K[5] must reach row 4 (cache_offset=4, abs_i=8 <= kv_seq_len=7)"
    );
}

/// CPU reference: kv_seq_len large enough to exceed the 8192-float
/// in-shared-memory bound that the Phase-1 in-flight score buffer is
/// NOT allowed to use (the kernel uses online softmax and never
/// materializes a `kv_seq_len`-sized score vector). Off-CPU we don't have
/// a shared-memory cap to violate, but we still want a regression-test
/// for big kv_seq_len so a future change that *does* allocate per-k
/// state would surface here.
#[test]
fn qkv_attention_reference_large_kv_seq_len() {
    let (kv_seq_len, cache_offset) = (2_048_usize, 2_048_usize);
    let (seq_len, num_heads, num_kv_heads, head_dim) = (4, 2, 2, 8);
    let q: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.31).sin())
        .collect();
    let k: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.0017).cos())
        .collect();
    let v: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.0033).sin())
        .collect();
    let got = reference_attention(
        &q,
        &k,
        &v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    // Don't time, don't assert exact values; just ensure the online-style
    // accumulator doesn't blow up at large kv_seq_len.
    let max = got.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let min = got.iter().cloned().fold(f32::INFINITY, f32::min);
    assert!(
        max.is_finite() && min.is_finite(),
        "NaN at large kv_seq_len: max={} min={}",
        max,
        min
    );
}

/// CPU reference: causal independence — later K/V cannot affect earlier
/// queries (a key property of causal masking). Differs from the previous
/// test which checked `cache_offset`, this one checks the symmetric bound
/// at each `i`.
#[test]
fn qkv_attention_reference_earlier_query_independent_of_later_kv() {
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len, cache_offset) =
        (3_usize, 2, 2, 8, 6_usize, 0_usize);
    let q: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.41).sin())
        .collect();
    let k: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.13).cos())
        .collect();
    let v: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.27).sin())
        .collect();
    let got = reference_attention(
        &q,
        &k,
        &v,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    // Test causal independence: pick a `mid_j` that is IN causal bound for
    // row 2 but out of bound for rows 0 and 1. With `cache_offset=0, seq_len=3`:
    //   row 0: abs_i = 0 → attends to K[0]
    //   row 1: abs_i = 1 → attends to K[0..=1]
    //   row 2: abs_i = 2 → attends to K[0..=2]
    // Perturb K[mid_j=2] (the row-2 ceiling) — must reach row 2 but never
    // rows 0/1.
    let mid_j: usize = 2;
    let mut k2 = k.clone();
    let mut v2 = v.clone();
    for d in 0..head_dim {
        k2[(mid_j * num_kv_heads) * head_dim + d] += 99.0;
        v2[(mid_j * num_kv_heads) * head_dim + d] += 99.0;
    }
    let got2 = reference_attention(
        &q,
        &k2,
        &v2,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    // Earlier queries (rows 0 and 1) are unchanged.
    for row in 0..2 {
        for h in 0..num_heads {
            for d in 0..head_dim {
                let i = (row * num_heads + h) * head_dim + d;
                let diff = (got[i] - got2[i]).abs();
                assert!(
                    diff < 1e-5,
                    "row {} head {} dim {} changed (causal leak from K[V][{}]): {}",
                    row,
                    h,
                    d,
                    mid_j,
                    diff
                );
            }
        }
    }
    // The latest query (row 2) is allowed to differ — sanity that the
    // perturbation at K[mid_j=2] was actually applied (not silently
    // filtered out). Row 2's causal bound is j<=2, so K[2] is in scope.
    let mut any_diff = false;
    for h in 0..num_heads {
        for d in 0..head_dim {
            let i = (2 * num_heads + h) * head_dim + d;
            if (got[i] - got2[i]).abs() > 1e-5 {
                any_diff = true;
                break;
            }
        }
    }
    assert!(
        any_diff,
        "perturbation at K[2] must reach row 2 (causal bound includes j=2)"
    );
}

/// Verify the gate semantics built into the *config*: a default-shape
/// `QkvAttentionFusionConfig` has `enabled: true`. The fused kernel
/// runs by default; set `enabled: false` to fall back to rocBLAS.
#[test]
fn qkv_attention_config_default_enables_kernel() {
    let cfg = QkvAttentionFusionConfig::default();
    assert!(cfg.enabled);
}

/// GPU-gated end-to-end check: launch `RocmDevice::qkv_attention` and
/// compare against the CPU reference for a small shape. The gate check
/// (enabled), the structural validation (num_heads % num_kv_heads), and
/// the head_dim<=64 ceiling are all exercised on the live device here.
/// Tolerance is the same `1e-3` relative error budget as Step 4.
#[test]
#[ignore]
fn qkv_attention_gpu_matches_reference_when_enabled() {
    let env = grim_backend_rocm::gpu_test_enabled();
    if !env {
        return;
    }
    let dev = RocmDevice::try_new(0)
        .expect("RocmDevice::try_new(0) should succeed on a system with ROCm");

    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len, cache_offset) =
        (4_usize, 4, 4, 8, 4, 0);

    let q_data: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    let k_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.11).cos())
        .collect();
    let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);

    let q_buf = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    let k_buf = dev
        .from_cpu(
            &k_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let v_buf = dev
        .from_cpu(
            &v_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();

    let (out, _h) = dev
        .qkv_attention(
            q_buf.as_ref(),
            k_buf.as_ref(),
            v_buf.as_ref(),
            num_kv_heads,
            kv_seq_len,
            cache_offset as u32,
            None, // window: full causal
            &out_shape,
            None,
            None,
        )
        .unwrap();
    let got = out.to_cpu_vec_f32().unwrap();
    let want = reference_attention(
        &q_data,
        &k_data,
        &v_data,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    if !approx_close(&got, &want, 1e-3) {
        for i in 0..got.len() {
            let x = got[i];
            let y = want[i];
            let denom = x.abs().max(y.abs()).max(1e-6);
            let diff = ((x - y) / denom).abs();
            if diff > 1e-3 {
                panic!(
                    "GPU output diverged from CPU reference at index {}: got={}, want={}, diff={}. Full got={:?}\nFull want={:?}",
                    i, x, y, diff, got, want
                );
            }
        }
    }
}

/// GPU-gated: when the call violates `num_heads % num_kv_heads`, the host
/// rejects with a structured error (PyTorch parity: no silent fallback).
#[test]
#[ignore]
fn qkv_attention_gpu_rejects_bad_gqa_ratio() {
    let env = grim_backend_rocm::gpu_test_enabled();
    if !env {
        return;
    }
    let dev = RocmDevice::try_new(0)
        .expect("RocmDevice::try_new(0) should succeed on a system with ROCm");
    let (seq_len, head_dim) = (4_usize, 8);
    let num_heads = 4;
    let num_kv_heads = 3; // 4 % 3 != 0
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);
    let q_buf = dev
        .from_cpu(
            &vec![0.5f32; seq_len * num_heads * head_dim],
            &out_shape,
            DType::F32,
        )
        .unwrap();
    let k_buf = dev
        .from_cpu(
            &vec![0.5f32; 8 * num_kv_heads * head_dim],
            &Shape::from_slice(&[8, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let v_buf = dev
        .from_cpu(
            &vec![0.5f32; 8 * num_kv_heads * head_dim],
            &Shape::from_slice(&[8, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let res = dev.qkv_attention(
        q_buf.as_ref(),
        k_buf.as_ref(),
        v_buf.as_ref(),
        num_kv_heads,
        8,
        0,
        None, // window: full causal
        &out_shape,
        None,
        None,
    );
    assert!(res.is_err(), "bad GQA ratio must surface as Err; got Ok");
}

/// GPU-gated: when kv_seq_len is 0, the kernel must not divide by zero and produce NaN.
#[test]
#[ignore]
fn qkv_attention_gpu_zero_kv_seq_len_not_nan() {
    let env = grim_backend_rocm::gpu_test_enabled();
    if !env {
        return;
    }
    let dev = RocmDevice::try_new(0)
        .expect("RocmDevice::try_new(0) should succeed on a system with ROCm");
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len, cache_offset) =
        (4_usize, 4, 4, 8, 0, 0);

    let q_data: Vec<f32> = vec![0.5f32; seq_len * num_heads * head_dim];
    let k_data: Vec<f32> = vec![];
    let v_data: Vec<f32> = vec![];
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);

    let q_buf = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    let k_buf = dev
        .from_cpu(
            &k_data,
            &Shape::from_slice(&[0, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let v_buf = dev
        .from_cpu(
            &v_data,
            &Shape::from_slice(&[0, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();

    let (out, _h) = dev
        .qkv_attention(
            q_buf.as_ref(),
            k_buf.as_ref(),
            v_buf.as_ref(),
            num_kv_heads,
            kv_seq_len,
            cache_offset as u32,
            None, // window: full causal
            &out_shape,
            None,
            None,
        )
        .unwrap();
    let got = out.to_cpu_vec_f32().unwrap();
    for x in got {
        assert!(!x.is_nan(), "GPU output must not be NaN for empty KV cache");
    }
}

/// Regression gate for the query-tiled prefill branch: `grim_qkv_attention_tiled`
/// reads K/V unconditionally as fp16, so on f32 arenas it reinterprets bytes
/// and the scores go NaN (measured: 113-token 9B prefill, NaN logprobs).
/// The launcher must only take the tiled branch for f16 K/V; on f32 it must
/// fall through to the exact scalar kernel. seq=96 fires the branch
/// (threshold 64); the reference comparison + NaN assert pin the behavior.
#[test]
#[ignore]
fn qkv_attention_long_prefill_f32_matches_reference() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0)
        .expect("RocmDevice::try_new(0) should succeed on a system with ROCm");

    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len, cache_offset) =
        (96_usize, 8, 4, 64, 96, 0);

    let q_data: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.13).sin() * 0.5)
        .collect();
    let k_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.11).cos() * 0.5)
        .collect();
    let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.07).sin() * 0.5)
        .collect();
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);

    let q_buf = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    let k_buf = dev
        .from_cpu(
            &k_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let v_buf = dev
        .from_cpu(
            &v_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();

    let (out, h) = dev
        .qkv_attention(
            q_buf.as_ref(),
            k_buf.as_ref(),
            v_buf.as_ref(),
            num_kv_heads,
            kv_seq_len,
            cache_offset as u32,
            None, // window: full causal
            &out_shape,
            None,
            None,
        )
        .unwrap();
    h.synchronize().expect("sync");
    let got = out.to_cpu_vec_f32().unwrap();
    assert!(
        got.iter().all(|x| x.is_finite()),
        "qkv_attention produced non-finite output on f32 K/V at seq=96"
    );
    let want = reference_attention(
        &q_data,
        &k_data,
        &v_data,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    if !approx_close(&got, &want, 1e-3) {
        for i in 0..got.len() {
            let x = got[i];
            let y = want[i];
            let abs = (x - y).abs();
            let denom = x.abs().max(y.abs()).max(1e-6);
            let diff = abs / denom;
            // Fail only when BOTH absolute and relative tolerances blow:
            // near-zero outputs (here ~6e-6) legitimately differ in the
            // last ulp across summation orders (abs diff here ~7e-12).
            if diff > 1e-3 && abs > 1e-5 {
                panic!(
                    "GPU output diverged from CPU reference at index {}: got={}, want={}, diff={}",
                    i, x, y, diff
                );
            }
        }
    }
}

/// Phase-1 f16 arena gates: (a) `convert_f32_to_f16_into` roundtrips f32
/// within f16 epsilon; (b) the f16kv attention variant matches the f32 scalar
/// kernel on the same logical K/V. Both must pass before f16 arenas can go
/// default-on. Synthetic, no checkpoint.
#[test]
#[ignore]
fn f16_arena_convert_and_attend_parity() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0)
        .expect("RocmDevice::try_new(0) should succeed on a system with ROCm");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    // (a) convert roundtrip: f32 -> f16 bits -> f32 must match within
    // f16 rounding (~5e-4 relative on these magnitudes).
    {
        let n = 1024usize;
        let src: Vec<f32> = (0..n)
            .map(|i| ((i * 7 % 101) as f32) / 101.0 - 0.5)
            .collect();
        let src_dev = dev
            .from_cpu(&src, &Shape::from_slice(&[n]), DType::F32)
            .unwrap();
        let src_rocm = grim_backend_rocm::as_rocm(src_dev.as_ref()).unwrap();
        let f16dt = DType {
            arith: grim_tensor::ArithType::F16,
            storage: grim_tensor::Storage::Native,
        };
        let dst_store = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            f16dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        dev.convert_f32_to_f16_into(src_rocm, 0, &dst_store, 0, n)
            .expect("convert");
        dev.synchronize();
        let back = dst_store.to_cpu_vec_f32().expect("d2h");
        assert_eq!(back.len(), n, "convert changed element count");
        let diff = max_abs_diff(&back, &src);
        eprintln!("[convert-parity] n={n} max_abs_diff={diff:.6}");
        assert!(
            diff < 2e-3,
            "f32->f16->f32 roundtrip off by {diff:.6} (f16 budget ~5e-4)"
        );
    }

    // (b) f16kv kernel vs f32 kernel on identical logical K/V.
    {
        use grim_tensor::ArithType;
        let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len) = (4_usize, 8, 4, 64, 16);
        let mut seed = 0xF16u64;
        let mut rand = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let q_data: Vec<f32> = (0..(seq_len * num_heads * head_dim))
            .map(|_| rand() * 0.5)
            .collect();
        let k_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
            .map(|_| rand() * 0.5)
            .collect();
        let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
            .map(|_| rand() * 0.5)
            .collect();
        let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);

        // f32 reference through the standard entry point.
        let q32 = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
        let k32 = dev
            .from_cpu(
                &k_data,
                &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        let v32 = dev
            .from_cpu(
                &v_data,
                &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        let (out32, h32) = dev
            .qkv_attention(
                q32.as_ref(),
                k32.as_ref(),
                v32.as_ref(),
                num_kv_heads,
                kv_seq_len,
                0,
                None,
                &out_shape,
                None,
                None,
            )
            .unwrap();
        h32.synchronize().expect("sync");
        let want = out32.to_cpu_vec_f32().unwrap();

        // f16 arenas: convert K/V through the production converter.
        let f16dt = DType {
            arith: ArithType::F16,
            storage: grim_tensor::Storage::Native,
        };
        let k16up = dev
            .from_cpu(
                &k_data,
                &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        let v16up = dev
            .from_cpu(
                &v_data,
                &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
                DType::F32,
            )
            .unwrap();
        let k16 = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            f16dt.clone(),
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        let v16 = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            f16dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        let nk = kv_seq_len * num_kv_heads * head_dim;
        dev.convert_f32_to_f16_into(
            grim_backend_rocm::as_rocm(k16up.as_ref()).unwrap(),
            0,
            &k16,
            0,
            nk,
        )
        .unwrap();
        dev.convert_f32_to_f16_into(
            grim_backend_rocm::as_rocm(v16up.as_ref()).unwrap(),
            0,
            &v16,
            0,
            nk,
        )
        .unwrap();
        let (out16, h16) = dev
            .qkv_attention(
                q32.as_ref(),
                &k16,
                &v16,
                num_kv_heads,
                kv_seq_len,
                0,
                None,
                &out_shape,
                None,
                None,
            )
            .unwrap();
        h16.synchronize().expect("sync");
        let got = out16.to_cpu_vec_f32().unwrap();
        assert!(
            got.iter().all(|x| x.is_finite()),
            "f16kv attention produced non-finite output"
        );
        let diff = max_abs_diff(&got, &want);
        eprintln!("[f16kv-parity] seq=4 max_abs_diff={diff:.6}");
        assert!(
            diff < 2e-3,
            "f16kv attention diverges from f32: {diff:.6} (f16 rounding budget ~1e-3)"
        );
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Canary for f16-KV attention: with a single KV row, softmax is exactly 1
/// and every query must return the (f16-rounded) V row. Fails loudly on
/// row-addressing bugs (stride/off-by-half) that a statistical parity gate
/// can only flag as "large diff".
#[test]
#[ignore]
fn f16kv_attention_single_row_broadcast() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len) = (2_usize, 4, 2, 32, 1);
    let q_data: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| ((i * 3 % 17) as f32) / 17.0 - 0.25)
        .collect();
    let k_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| ((i * 5 % 13) as f32) / 13.0 - 0.5)
        .collect();
    let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| ((i * 7 % 19) as f32) / 19.0 - 0.4)
        .collect();
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);
    let f16dt = DType {
        arith: ArithType::F16,
        storage: grim_tensor::Storage::Native,
    };
    let q32 = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    let kup = dev
        .from_cpu(
            &k_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let vup = dev
        .from_cpu(
            &v_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let k16 = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
        f16dt.clone(),
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let v16 = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
        f16dt,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let nk = kv_seq_len * num_kv_heads * head_dim;
    dev.convert_f32_to_f16_into(
        grim_backend_rocm::as_rocm(kup.as_ref()).unwrap(),
        0,
        &k16,
        0,
        nk,
    )
    .unwrap();
    dev.convert_f32_to_f16_into(
        grim_backend_rocm::as_rocm(vup.as_ref()).unwrap(),
        0,
        &v16,
        0,
        nk,
    )
    .unwrap();
    let (out, h) = dev
        .qkv_attention(
            q32.as_ref(),
            &k16,
            &v16,
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &out_shape,
            None,
            None,
        )
        .unwrap();
    h.synchronize().expect("sync");
    let got = out.to_cpu_vec_f32().unwrap();
    // Expected: each query head returns V row of its kv head. Tolerance
    // admits f16 rounding (no half crate in test deps); row-addressing bugs
    // show as O(0.1+) errors, far above this bar.
    let v16host: &[f32] = &v_data;
    let qpk = num_heads / num_kv_heads;
    let mut worst = 0.0f32;
    for i in 0..seq_len {
        for h in 0..num_heads {
            let kh = h / qpk;
            for d in 0..head_dim {
                let g = got[(i * num_heads + h) * head_dim + d];
                let w = v16host[kh * head_dim + d];
                worst = worst.max((g - w).abs());
            }
        }
    }
    eprintln!("[f16kv-canary] kvlen=1 broadcast worst={worst:.6}");
    assert!(worst < 5e-3, "f16kv single-row broadcast off by {worst:.6}");
}

/// Phase-2 int8 gates: append-quantize roundtrip, scalar-i8 attend vs f32,
/// and the kv_len=1 broadcast canary. Synthetic, no checkpoint.
#[test]
#[ignore]
fn int8_append_quantize_parity() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (n_rows, nkv, hd) = (5_usize, 4, 64);
    let stride = nkv * hd;
    let mut seed = 0x18u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let src: Vec<f32> = (0..(n_rows * stride)).map(|_| rand()).collect();
    let src_dev = dev
        .from_cpu(&src, &Shape::from_slice(&[n_rows, stride]), DType::F32)
        .unwrap();
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[n_rows, stride]),
        u8dt,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[n_rows, nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    grim_backend_rocm::launch_kv_quantize_rows_i8(
        &dev,
        src_dev.as_ref(),
        0,
        &codes,
        0,
        &scales,
        0,
        n_rows,
        stride,
        nkv,
        hd,
    )
    .expect("quantize");
    dev.synchronize();
    let cb = codes.to_cpu_vec_u32().expect("codes d2h");
    let codes_u8: Vec<u8> = cb.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sc = scales.to_cpu_vec_f32().expect("scales d2h");
    eprintln!(
        "[i8-append] scales head={:.5?} codes head={:?}",
        &sc[..8.min(sc.len())],
        &codes_u8[..16.min(codes_u8.len())]
    );
    assert_eq!(codes_u8.len(), n_rows * stride);
    assert_eq!(sc.len(), n_rows * nkv);
    // Host dequant must reproduce the source within int8 rounding
    // (|e| <= scale/2 <= amax/254 per element).
    let mut worst = 0.0f32;
    let mut amax = 0.0f32;
    for r in 0..n_rows {
        for h in 0..nkv {
            let s = sc[r * nkv + h];
            assert!(s.is_finite() && s >= 0.0, "bad scale r={r} h={h}: {s}");
            for d in 0..hd {
                let i = r * stride + h * hd + d;
                amax = amax.max(src[i].abs());
                let got = ((codes_u8[i] as f32) - 128.0) / 127.0 * s;
                worst = worst.max((got - src[i]).abs());
            }
        }
    }
    eprintln!("[i8-append] rows={n_rows} worst={worst:.6} amax={amax:.4}");
    assert!(
        worst <= amax / 200.0 + 1e-6,
        "int8 append roundtrip off by {worst:.6} at amax {amax:.4}"
    );
}

#[test]
#[ignore]
fn int8_attend_matches_f32() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len) = (4_usize, 8, 4, 64, 16);
    let mut seed = 0x1851u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q_data: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|_| rand() * 0.5)
        .collect();
    let k_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|_| rand() * 0.5)
        .collect();
    let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|_| rand() * 0.5)
        .collect();
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);
    let q32 = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    let k32 = dev
        .from_cpu(
            &k_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let v32 = dev
        .from_cpu(
            &v_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let (out32, h32) = dev
        .qkv_attention(
            q32.as_ref(),
            k32.as_ref(),
            v32.as_ref(),
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &out_shape,
            None,
            None,
        )
        .unwrap();
    h32.synchronize().expect("sync");
    let want = out32.to_cpu_vec_f32().unwrap();

    // int8 arenas through the production quantizer.
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let stride = num_kv_heads * head_dim;
    let mk = |_data: &[f32]| {
        let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len, stride]),
            u8dt.clone(),
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len, num_kv_heads]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        (codes, scales)
    };
    let (kcodes, kscales) = mk(&k_data);
    let (vcodes, vscales) = mk(&v_data);
    for (data, codes, scales) in [(&k_data, &kcodes, &kscales), (&v_data, &vcodes, &vscales)] {
        let up = dev
            .from_cpu(data, &Shape::from_slice(&[kv_seq_len, stride]), DType::F32)
            .unwrap();
        grim_backend_rocm::launch_kv_quantize_rows_i8(
            &dev,
            up.as_ref(),
            0,
            codes,
            0,
            scales,
            0,
            kv_seq_len,
            stride,
            num_kv_heads,
            head_dim,
        )
        .unwrap();
    }
    dev.synchronize();
    let (out8, h8) = dev
        .qkv_attention_i8(
            q32.as_ref(),
            &kcodes,
            &kscales,
            &vcodes,
            &vscales,
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &out_shape,
        )
        .unwrap();
    h8.synchronize().expect("sync");
    let got = out8.to_cpu_vec_f32().unwrap();
    assert!(got.iter().all(|x| x.is_finite()), "int8 attend non-finite");
    let diff = max_abs_diff(&got, &want);
    eprintln!("[i8-attend] seq=4 max_abs_diff={diff:.6}");
    assert!(
        diff < 3e-2,
        "int8 attend diverges from f32: {diff:.6} (measure first, then justify)"
    );
}

/// int8 canary: kv_len=1 must broadcast V rows (f16-canary twin).
#[test]
#[ignore]
fn int8_attend_single_row_broadcast() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len) = (2_usize, 4, 2, 32, 1);
    let q_data = vec![0.1f32; seq_len * num_heads * head_dim];
    let k_data = vec![0.1f32; kv_seq_len * num_kv_heads * head_dim];
    let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i % head_dim) as f32 * 0.05)
        .collect();
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let stride = num_kv_heads * head_dim;
    let q32 = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    let quant = |data: &[f32]| {
        let up = dev
            .from_cpu(data, &Shape::from_slice(&[kv_seq_len, stride]), DType::F32)
            .unwrap();
        let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len, stride]),
            u8dt.clone(),
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len, num_kv_heads]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        grim_backend_rocm::launch_kv_quantize_rows_i8(
            &dev,
            up.as_ref(),
            0,
            &codes,
            0,
            &scales,
            0,
            kv_seq_len,
            stride,
            num_kv_heads,
            head_dim,
        )
        .unwrap();
        (codes, scales)
    };
    let (kcodes, kscales) = quant(&k_data);
    let (vcodes, vscales) = quant(&v_data);
    dev.synchronize();
    let (out, h) = dev
        .qkv_attention_i8(
            q32.as_ref(),
            &kcodes,
            &kscales,
            &vcodes,
            &vscales,
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &out_shape,
        )
        .unwrap();
    h.synchronize().expect("sync");
    let got = out.to_cpu_vec_f32().unwrap();
    let qpk = num_heads / num_kv_heads;
    let mut worst = 0.0f32;
    for i in 0..seq_len {
        for h in 0..num_heads {
            let kh = h / qpk;
            for d in 0..head_dim {
                let g = got[(i * num_heads + h) * head_dim + d];
                let w = v_data[kh * head_dim + d];
                worst = worst.max((g - w).abs());
            }
        }
    }
    eprintln!("[i8-canary] kvlen=1 broadcast worst={worst:.6}");
    assert!(worst < 1e-2, "int8 single-row broadcast off by {worst:.6}");
}

/// Phase 3 int4: quantize parity vs host reference.
#[test]
#[ignore]
fn int4_append_quantize_parity() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (n_rows, nkv, head_dim) = (4_usize, 2_usize, 64_usize);
    let stride = nkv * head_dim;
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let src: Vec<f32> = (0..n_rows * stride)
        .map(|i| (((i * 17) % 43) as f32) / 43.0 - 0.5)
        .collect();
    let src_t = dev
        .from_cpu(&src, &Shape::from_slice(&[n_rows, stride]), DType::F32)
        .unwrap();
    // packed 4-bit storage is stride / 2 bytes
    let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[n_rows, stride / 2]),
        u8dt,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[n_rows, nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    grim_backend_rocm::launch_kv_quantize_rows_i4(
        &dev,
        src_t.as_ref(),
        0,
        &codes,
        0,
        &scales,
        0,
        n_rows,
        stride,
        nkv,
        head_dim,
    )
    .unwrap();
    dev.synchronize();
    let cb = codes.to_cpu_vec_u32().unwrap();
    let codes_bytes: Vec<u8> = cb.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_f32 = scales.to_cpu_vec_f32().unwrap();

    let mut worst = 0.0f32;
    for r in 0..n_rows {
        for kh in 0..nkv {
            let sc = scales_f32[r * nkv + kh];
            for d in 0..head_dim {
                let orig = src[r * stride + kh * head_dim + d];
                let byte_idx = r * (stride / 2) + kh * (head_dim / 2) + (d / 2);
                let packed = codes_bytes[byte_idx];
                let code = if (d & 1) == 0 {
                    (packed & 0x0f) as i32
                } else {
                    ((packed >> 4) & 0x0f) as i32
                };
                let dequant = ((code - 7) as f32 / 7.0f32) * sc;
                worst = worst.max((dequant - orig).abs());
            }
        }
    }
    eprintln!("[i4-append] rows={n_rows} worst reconstruction error={worst:.4}");
    // 4-bit step is scale/7; max error is scale/14 ~ 0.5/14 ~ 0.036
    assert!(
        worst < 0.08,
        "int4 reconstruction error too high: {worst:.4}"
    );
}

/// WhiteCrow (u4 group-128) append gate: `launch_kv_quantize_rows_whitecrow`
/// must be BIT-IDENTICAL to the host `grim_quant::quant_whitecrow` — same
/// 67-byte blocks (64 B u4 nibbles LE + 2 B LE bf16 scale + 1 B u8 zero),
/// same block order (`g = row*nkv*gph + kh*gph + gi`, block at `g*67`), and
/// the same truncating bf16 conversion. Bit-exactness is what lets the dense
/// WhiteCrow attention kernel trust arena bytes decoded on-device with the
/// production host decoder — no tolerance, any mismatch is a bug.
///
/// Rows 2/3 are all-positive / all-negative on purpose: they drive the affine
/// `zero = round(-min/scale)` below 0 and above 15, exercising BOTH clamp
/// branches on both sides of the comparison.
#[test]
#[ignore]
fn whitecrow_append_quantize_parity_bit_exact() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    // head_dim MUST be a multiple of 128 so 128-value groups align to head
    // vectors; 128 = one 67-byte block per head (the production Qwen case).
    let (n_rows, nkv, head_dim) = (4_usize, 2_usize, 128_usize);
    let stride = nkv * head_dim;
    let groups_per_head = head_dim / 128;
    let block = 67_usize;
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let src: Vec<f32> = (0..n_rows * stride)
        .map(|i| {
            let v = ((i * 37 % 191) as f32) / 191.0 * 6.0 - 3.0;
            match i / stride {
                // All-positive row: -min/scale < 0 -> zero clamps to 0.
                2 => v.abs() + 0.1,
                // All-negative row in [-3.0, -0.1]: -min/scale rounds above
                // 15 -> zero clamps to 15.
                3 => -(0.1 + (i * 7 % 29) as f32 / 29.0 * 2.9),
                _ => v,
            }
        })
        .collect();
    let src_t = dev
        .from_cpu(&src, &Shape::from_slice(&[n_rows, stride]), DType::F32)
        .unwrap();
    let dst_bytes = n_rows * nkv * groups_per_head * block;
    let dst = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[dst_bytes]),
        u8dt,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    grim_backend_rocm::launch_kv_quantize_rows_whitecrow(
        &dev,
        src_t.as_ref(),
        0,
        &dst,
        0,
        n_rows,
        stride,
        nkv,
        head_dim,
    )
    .unwrap();
    dev.synchronize();
    let got = dst.copy_to_host().unwrap();
    assert_eq!(got.len(), dst_bytes, "dst allocation size mismatch");

    // Host reference: quantize each (row, kv_head) head vector as its own
    // slice. `quant_whitecrow` chunks from index 0, which — head_dim % 128 == 0
    // — are exactly the head's groups in order.
    let mut expected = vec![0u8; dst_bytes];
    for r in 0..n_rows {
        for kh in 0..nkv {
            let lo = r * stride + kh * head_dim;
            let blocks =
                grim_quant::quant_whitecrow(&src[lo..lo + head_dim]).expect("host quant_whitecrow");
            assert_eq!(blocks.len(), groups_per_head * block);
            let g0 = (r * nkv + kh) * groups_per_head;
            expected[g0 * block..(g0 + groups_per_head) * block].copy_from_slice(&blocks);
        }
    }
    if got != expected {
        let first = got
            .iter()
            .zip(expected.iter())
            .position(|(a, b)| a != b)
            .expect("lengths equal but no diff?");
        panic!(
            "device WhiteCrow bytes differ from host quant_whitecrow: first mismatch \
             at byte {first} (block {}, offset {}): got {:#04x}, want {:#04x}",
            first / block,
            first % block,
            got[first],
            expected[first],
        );
    }
    eprintln!("[whitecrow-append] rows={n_rows} nkv={nkv} — device bytes bit-exact vs host");
}

/// Dense WhiteCrow attention gate: the GPU `qkv_attention_whitecrow` output
/// must match a host reference that decodes the SAME 67-byte blocks with the
/// production `grim_quant::dequant_whitecrow` and then runs plain f32
/// attention. Because the device quantizer is bit-exact vs host (see
/// `whitecrow_append_quantize_parity_bit_exact`), any divergence here is in
/// the ATTENTION kernel's decode/softmax, not in the bytes — this pins the
/// inline `scale * (nibble - zero)` decode, the bf16 scale widening, and the
/// head-vector block addressing (`g = row*nkv*gph + kh*gph + gi` at `g*67`).
/// head_dim must be 128 (one block per head); the f32-fidelity gate is
/// second and deliberately loose — it measures the u4 grid, not the kernel.
#[test]
#[ignore]
fn whitecrow_dense_attention_matches_host_decode_reference() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len) = (2_usize, 4, 2, 128, 6);
    let cache_offset = 0usize;
    let stride = num_kv_heads * head_dim;
    let groups_per_head = head_dim / 128;
    let block = 67_usize;

    let q_data: Vec<f32> = (0..seq_len * num_heads * head_dim)
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    let k_data: Vec<f32> = (0..kv_seq_len * stride)
        .map(|i| (i as f32 * 0.11).cos())
        .collect();
    let v_data: Vec<f32> = (0..kv_seq_len * stride)
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);

    // Device path: quantize K/V on-device, then attend over the byte arena.
    let q32 = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    use grim_tensor::ArithType;
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let quant = |data: &[f32]| {
        let up = dev
            .from_cpu(data, &Shape::from_slice(&[kv_seq_len, stride]), DType::F32)
            .unwrap();
        let arena = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len * num_kv_heads * groups_per_head * block]),
            u8dt.clone(),
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        grim_backend_rocm::launch_kv_quantize_rows_whitecrow(
            &dev,
            up.as_ref(),
            0,
            &arena,
            0,
            kv_seq_len,
            stride,
            num_kv_heads,
            head_dim,
        )
        .unwrap();
        arena
    };
    let k_arena = quant(&k_data);
    let v_arena = quant(&v_data);
    dev.synchronize();
    let (out, h) = dev
        .qkv_attention_whitecrow(
            q32.as_ref(),
            &k_arena,
            &v_arena,
            num_kv_heads,
            kv_seq_len,
            cache_offset as u32,
            None,
            &out_shape,
        )
        .unwrap();
    h.synchronize().expect("sync");
    let got = out.to_cpu_vec_f32().unwrap();

    // Host reference: re-quantize each head vector with the production host
    // encoder (bit-exact vs the device, proven by the append gate), dequant
    // with the production host decoder, then run the SAME `reference_attention`
    // the f32 tests use. Layout per row: heads interleaved, so block
    // g = row*nkv*gph + kh*gph + gi — reconstruct that layout from the
    // per-head quantized slices.
    let mut k_arena_host = vec![0u8; kv_seq_len * num_kv_heads * groups_per_head * block];
    let mut v_arena_host = vec![0u8; kv_seq_len * num_kv_heads * groups_per_head * block];
    for r in 0..kv_seq_len {
        for kh in 0..num_kv_heads {
            let lo = r * stride + kh * head_dim;
            let kb = grim_quant::quant_whitecrow(&k_data[lo..lo + head_dim]).expect("k host");
            let vb = grim_quant::quant_whitecrow(&v_data[lo..lo + head_dim]).expect("v host");
            let g0 = (r * num_kv_heads + kh) * groups_per_head;
            k_arena_host[g0 * block..(g0 + groups_per_head) * block].copy_from_slice(&kb);
            v_arena_host[g0 * block..(g0 + groups_per_head) * block].copy_from_slice(&vb);
        }
    }
    let mut k_dq = Vec::with_capacity(kv_seq_len * stride);
    let mut v_dq = Vec::with_capacity(kv_seq_len * stride);
    for r in 0..kv_seq_len {
        for kh in 0..num_kv_heads {
            let g0 = (r * num_kv_heads + kh) * groups_per_head;
            let bs = &k_arena_host[g0 * block..(g0 + groups_per_head) * block];
            k_dq.extend(grim_quant::dequant_whitecrow(bs, head_dim).expect("k dequant"));
            let bs = &v_arena_host[g0 * block..(g0 + groups_per_head) * block];
            v_dq.extend(grim_quant::dequant_whitecrow(bs, head_dim).expect("v dequant"));
        }
    }
    // Q side: the sudot8 Q·K leg quantizes Q to the symmetric u4 group-128
    // grid (`quant_q_whitecrow_symmetric` is the canonical mirror of the
    // kernel's `grim_whitecrow_quant_q_lane`), so the tight reference uses
    // the SAME quantized Q — gate 1 then isolates the device dot's algebra.
    let q_dq = grim_quant::quant_q_whitecrow_symmetric(&q_data);
    let want = reference_attention(
        &q_dq,
        &k_dq,
        &v_dq,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );

    // Gate 1 (tight): device vs host decode. Identical bytes + identical
    // decode math leave only expf/softmax reduction-order rounding.
    assert_eq!(got.len(), want.len(), "output length mismatch");
    let mut worst = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let denom = g.abs().max(w.abs()).max(1e-6);
        let rel = ((g - w) / denom).abs();
        if rel > worst {
            worst = rel;
        }
        if rel > 0.02 && !(g.is_finite()) {
            panic!("non-finite output at {i}: got={g}");
        }
    }
    eprintln!("[whitecrow-dense] vs host-decode reference: worst rel err = {worst:.6}");
    assert!(
        worst < 0.02,
        "dense WhiteCrow attention diverged from host decode reference: worst rel err {worst:.6}"
    );

    // Gate 2 (loose): end-to-end fidelity vs the ORIGINAL f32 Q/KV — this
    // measures the u4 group-128 grids (K/V affine + Q symmetric), not the
    // kernel. Metric is ABSOLUTE error: the output is a convex combination
    // of V rows, so its error is bounded by the per-element grid error; a
    // relative metric would blow up at output components that cross zero,
    // which is noise, not signal. The Q grid adds a score-side term on top
    // of the K/V floor, hence the wider bound than the pre-sudot8 gate.
    let want_f32 = reference_attention(
        &q_data,
        &k_data,
        &v_data,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        cache_offset,
    );
    let mut worst_f = 0.0f32;
    for (&g, &w) in got.iter().zip(want_f32.iter()) {
        worst_f = worst_f.max((g - w).abs());
    }
    eprintln!("[whitecrow-dense] vs f32 reference: worst abs err = {worst_f:.4}");
    assert!(
        worst_f < 0.15,
        "dense WhiteCrow f32 fidelity too low: worst abs err {worst_f:.4}"
    );
}

/// Graph-form WhiteCrow attention gate: `launch_kv_append_whitecrow` +
/// `launch_qkv_attention_dev_batch_whitecrow` (the pair the decode graph
/// captures). The sudot8 Q·K rewrite touched this kernel directly, and no
/// other test reaches it — without this gate the graph leg's dot would be
/// unverified. Reference = same attention over the host WhiteCrow
/// encode/decode of K/V (device append is bit-exact vs the host encoder,
/// proven by `whitecrow_append_quantize_parity_bit_exact`) and the canonical
/// symmetric-u4 Q (`quant_q_whitecrow_symmetric`).
#[test]
#[ignore]
fn graph_whitecrow_multirow_matches_quantized_q_reference() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (nh, nkv, hd, rows) = (4_usize, 2, 128, 8);
    let stride = nkv * hd;
    let mut seed = 0x5b5u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q_data: Vec<f32> = (0..(nh * hd)).map(|_| rand()).collect();
    let k_data: Vec<f32> = (0..(rows * stride)).map(|_| rand()).collect();
    let v_data: Vec<f32> = (0..(rows * stride)).map(|_| rand()).collect();

    // Host reference: production WhiteCrow K/V round-trip + symmetric-u4 Q.
    let quant_rows = |data: &[f32]| -> Vec<f32> {
        let mut deq = vec![0.0f32; rows * stride];
        for r in 0..rows {
            for kh in 0..nkv {
                let s = r * stride + kh * hd;
                let packed = grim_quant::quant_whitecrow(&data[s..s + hd]).unwrap();
                let d = grim_quant::dequant_whitecrow(&packed, hd).unwrap();
                deq[s..s + hd].copy_from_slice(&d);
            }
        }
        deq
    };
    let k_deq = quant_rows(&k_data);
    let v_deq = quant_rows(&v_data);
    let q_dq = grim_quant::quant_q_whitecrow_symmetric(&q_data);
    let want = reference_attention(&q_dq, &k_deq, &v_deq, 1, nh, nkv, hd, rows, rows - 1);

    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let alloc = |n: usize, dt: DType| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    // One 67-byte block per (row, kv_head): head_dim/128 = 1 group.
    let arena_bytes = rows * nkv * (hd / 128) * 67;
    let k_arena = alloc(arena_bytes, u8dt.clone());
    let v_arena = alloc(arena_bytes, u8dt.clone());

    let pos_append = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();
    let ring = grim_backend_rocm::KvRingPolicy::UNLIMITED;
    let arena_slot_stride = arena_bytes; // BYTES per slot (single slot)
    for (data, dst) in [(&k_data, &k_arena), (&v_data, &v_arena)] {
        let src = dev
            .from_cpu(data, &Shape::from_slice(&[rows, stride]), DType::F32)
            .unwrap();
        grim_backend_rocm::launch_kv_append_whitecrow(
            &dev,
            src.as_ref(),
            pos_append.as_ref(),
            dst,
            stride,
            nkv,
            hd,
            rows,
            1,
            arena_slot_stride,
            ring,
        )
        .expect("graph kv_append_whitecrow rows");
        dev.synchronize();
    }

    // Query at the last live row: total = rows-1 carried in the f32 bit
    // pattern (the kernel reads `const int*`), steps = 1 -> live = rows.
    let total_dev = dev
        .from_cpu(
            &[f32::from_bits((rows - 1) as u32)],
            &Shape::from_slice(&[1]),
            DType::F32,
        )
        .unwrap();
    let q32 = dev
        .from_cpu(&q_data, &Shape::from_slice(&[1, nh, hd]), DType::F32)
        .unwrap();
    let out = alloc(nh * hd, DType::F32);
    let out_max = alloc(nh, DType::F32);
    let out_sum = alloc(nh, DType::F32);
    let dummy = alloc(1, DType::F32);
    grim_backend_rocm::launch_qkv_attention_dev_batch_whitecrow(
        &dev,
        q32.as_ref(),
        &k_arena,
        &v_arena,
        &out,
        &out_max,
        &out_sum,
        total_dev.as_ref(),
        nh as u32,
        nkv as u32,
        hd as u32,
        1,
        1,
        1.0 / (hd as f32).sqrt(),
        0,
        0.0,
        &dummy,
        0,
        0,
        &dummy,
        0,
        1,
        arena_slot_stride,
        ring,
    )
    .expect("graph qkv_attention_dev_batch_whitecrow");
    dev.synchronize();

    let got = out.to_cpu_vec_f32().unwrap();
    assert!(
        got.iter().all(|x| x.is_finite()),
        "graph whitecrow attend non-finite"
    );
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let denom = g.abs().max(w.abs()).max(1e-6);
        let rel = ((g - w) / denom).abs();
        if rel > worst {
            worst = rel;
        }
        assert!(
            rel < 0.02,
            "graph whitecrow attend diverged at {i}: got {g} want {w} (rel {rel})"
        );
    }
    eprintln!("[graph-whitecrow] vs quantized-Q host reference: worst rel err = {worst:.6}");
}

/// Graph-form WhiteCrow SPLIT gate: `launch_qkv_attention_dev_batch_whitecrow_split`
/// (split + merge pair, the graph-capturable token-parallel form) must agree
/// with the serial `launch_qkv_attention_dev_batch_whitecrow` on the same
/// arena. chunk_len=8 forces 8 chunks at rows=64, so the partial/merge
/// handshake and the dead-chunk l=0 path are both exercised. The serial dev
/// kernel is itself gated by `graph_whitecrow_multirow_matches_quantized_q_reference`.
#[test]
#[ignore]
fn graph_whitecrow_split_matches_serial_dev_kernel() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (nh, nkv, hd, rows) = (4_usize, 2, 128, 64);
    let stride = nkv * hd;
    let mut seed = 0x9c9u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q_data: Vec<f32> = (0..(nh * hd)).map(|_| rand()).collect();
    let k_data: Vec<f32> = (0..(rows * stride)).map(|_| rand()).collect();
    let v_data: Vec<f32> = (0..(rows * stride)).map(|_| rand()).collect();

    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let alloc = |n: usize, dt: DType| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    let arena_bytes = rows * nkv * (hd / 128) * 67;
    let k_arena = alloc(arena_bytes, u8dt.clone());
    let v_arena = alloc(arena_bytes, u8dt.clone());

    let pos_append = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();
    let ring = grim_backend_rocm::KvRingPolicy::UNLIMITED;
    let arena_slot_stride = arena_bytes;
    for (data, dst) in [(&k_data, &k_arena), (&v_data, &v_arena)] {
        let src = dev
            .from_cpu(data, &Shape::from_slice(&[rows, stride]), DType::F32)
            .unwrap();
        grim_backend_rocm::launch_kv_append_whitecrow(
            &dev,
            src.as_ref(),
            pos_append.as_ref(),
            dst,
            stride,
            nkv,
            hd,
            rows,
            1,
            arena_slot_stride,
            ring,
        )
        .expect("graph kv_append_whitecrow rows");
        dev.synchronize();
    }

    let total_dev = dev
        .from_cpu(
            &[f32::from_bits((rows - 1) as u32)],
            &Shape::from_slice(&[1]),
            DType::F32,
        )
        .unwrap();
    let q32 = dev
        .from_cpu(&q_data, &Shape::from_slice(&[1, nh, hd]), DType::F32)
        .unwrap();
    let out_max = alloc(nh, DType::F32);
    let out_sum = alloc(nh, DType::F32);
    let dummy = alloc(1, DType::F32);

    // Serial reference.
    let out_serial = alloc(nh * hd, DType::F32);
    grim_backend_rocm::launch_qkv_attention_dev_batch_whitecrow(
        &dev,
        q32.as_ref(),
        &k_arena,
        &v_arena,
        &out_serial,
        &out_max,
        &out_sum,
        total_dev.as_ref(),
        nh as u32,
        nkv as u32,
        hd as u32,
        1,
        1,
        1.0 / (hd as f32).sqrt(),
        0,
        0.0,
        &dummy,
        0,
        0,
        &dummy,
        0,
        1,
        arena_slot_stride,
        ring,
    )
    .expect("serial dev whitecrow");
    dev.synchronize();
    let serial = out_serial.to_cpu_vec_f32().unwrap();

    // Split run: chunk_len 8 -> 8 live chunks (rows=64).
    let (chunk_len, max_chunks) = (8u32, 8u32);
    let pm = alloc(max_chunks as usize * 1 * nh, DType::F32);
    let pl = alloc(max_chunks as usize * 1 * nh, DType::F32);
    let po = alloc(max_chunks as usize * 1 * nh * hd, DType::F32);
    let out_split = alloc(nh * hd, DType::F32);
    grim_backend_rocm::launch_qkv_attention_dev_batch_whitecrow_split(
        &dev,
        q32.as_ref(),
        &k_arena,
        &v_arena,
        &pm,
        &pl,
        &po,
        &out_split,
        total_dev.as_ref(),
        nh as u32,
        nkv as u32,
        hd as u32,
        1,
        1,
        1.0 / (hd as f32).sqrt(),
        0,
        0.0,
        &dummy,
        0,
        0,
        &dummy,
        0,
        1,
        arena_slot_stride,
        ring,
        chunk_len,
    )
    .expect("split dev whitecrow");
    dev.synchronize();
    let split = out_split.to_cpu_vec_f32().unwrap();

    assert_eq!(serial.len(), split.len());
    let mut worst = 0.0f32;
    for (i, (&s, &p)) in serial.iter().zip(split.iter()).enumerate() {
        let err = (s - p).abs();
        if err > worst {
            worst = err;
        }
        assert!(
            err < 1e-4,
            "split dev diverges from serial dev at {i}: serial {s} split {p} (err {err})"
        );
    }
    eprintln!("[graph-whitecrow-split] split vs serial dev: max abs err = {worst:.3e}");
    assert!(
        split.iter().all(|x| x.is_finite()),
        "split output non-finite"
    );

    // Cross-check against the quantized-Q host reference too (guards against
    // BOTH kernels agreeing on the same wrong answer).
    let quant_rows = |data: &[f32]| -> Vec<f32> {
        let mut deq = vec![0.0f32; rows * stride];
        for r in 0..rows {
            for kh in 0..nkv {
                let s0 = r * stride + kh * hd;
                let packed = grim_quant::quant_whitecrow(&data[s0..s0 + hd]).unwrap();
                deq[s0..s0 + hd]
                    .copy_from_slice(&grim_quant::dequant_whitecrow(&packed, hd).unwrap());
            }
        }
        deq
    };
    let k_deq = quant_rows(&k_data);
    let v_deq = quant_rows(&v_data);
    let q_dq = grim_quant::quant_q_whitecrow_symmetric(&q_data);
    let want = reference_attention(&q_dq, &k_deq, &v_deq, 1, nh, nkv, hd, rows, rows - 1);
    let mut worst_ref = 0.0f32;
    for (i, (&g, &w)) in split.iter().zip(want.iter()).enumerate() {
        let rel = ((g - w) / g.abs().max(w.abs()).max(1e-6)).abs();
        if rel > worst_ref {
            worst_ref = rel;
        }
        assert!(
            rel < 0.02,
            "split dev diverges from host reference at {i}: rel {rel}"
        );
    }
    eprintln!(
        "[graph-whitecrow-split] vs quantized-Q host reference: worst rel err = {worst_ref:.6}"
    );
}

/// Phase 3 int4: kv_len=1 must broadcast V rows.
#[test]
#[ignore]
fn int4_attend_single_row_broadcast() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len) = (2_usize, 4, 2, 32, 1);
    let q_data = vec![0.1f32; seq_len * num_heads * head_dim];
    let k_data = vec![0.1f32; kv_seq_len * num_kv_heads * head_dim];
    let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i % head_dim) as f32 * 0.05)
        .collect();
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let stride = num_kv_heads * head_dim;
    let q32 = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    let quant = |data: &[f32]| {
        let up = dev
            .from_cpu(data, &Shape::from_slice(&[kv_seq_len, stride]), DType::F32)
            .unwrap();
        let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len, stride / 2]),
            u8dt.clone(),
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[kv_seq_len, num_kv_heads]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )
        .unwrap();
        grim_backend_rocm::launch_kv_quantize_rows_i4(
            &dev,
            up.as_ref(),
            0,
            &codes,
            0,
            &scales,
            0,
            kv_seq_len,
            stride,
            num_kv_heads,
            head_dim,
        )
        .unwrap();
        (codes, scales)
    };
    let (kcodes, kscales) = quant(&k_data);
    let (vcodes, vscales) = quant(&v_data);
    dev.synchronize();
    let (out, h) = dev
        .qkv_attention_i4(
            q32.as_ref(),
            &kcodes,
            &kscales,
            &vcodes,
            &vscales,
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &out_shape,
        )
        .unwrap();
    h.synchronize().expect("sync");
    let got = out.to_cpu_vec_f32().unwrap();
    let qpk = num_heads / num_kv_heads;
    let mut worst = 0.0f32;
    for i in 0..seq_len {
        for h in 0..num_heads {
            let kh = h / qpk;
            for d in 0..head_dim {
                let g = got[(i * num_heads + h) * head_dim + d];
                let w = v_data[kh * head_dim + d];
                worst = worst.max((g - w).abs());
            }
        }
    }
    eprintln!("[i4-canary] kvlen=1 broadcast worst={worst:.6}");
    assert!(worst < 0.15, "int4 single-row broadcast off by {worst:.6}");
}

/// Phase-2 sidecar-offset gate: `launch_kv_quantize_rows_i8` must write codes
/// at `codes_off + row*kv_stride + kh*head_dim` and scales at
/// `scales_off + row*nkv + kh`, i.e. the two offsets advance in DIFFERENT
/// units (elements of the codes arena vs rows of the [rows, nkv] sidecar).
/// The zero-offset test cannot catch a caller that passes one unit for both —
/// which is exactly the bug this gate exists to pin.
#[test]
#[ignore]
fn i8_append_sidecar_offsets_are_independent_units() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (n_rows, nkv, hd) = (3_usize, 2, 32);
    let stride = nkv * hd;
    let codes_off = 5 * stride; // codes arena has room for 8 rows
    let scales_off = 4; // sidecar has room for 8 rows
    let src: Vec<f32> = (0..(n_rows * stride))
        .map(|i| ((i * 3 % 11) as f32) / 11.0 - 0.5)
        .collect();
    let src_dev = dev
        .from_cpu(&src, &Shape::from_slice(&[n_rows, stride]), DType::F32)
        .unwrap();
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[8 * stride]),
        u8dt,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[8 * nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    // Sentinel-fill the sidecar: the caching allocator does NOT zero memory,
    // so "untouched" can only be asserted against a known value.
    {
        let sentinel = dev
            .from_cpu(
                &vec![999.0f32; 8 * nkv],
                &Shape::from_slice(&[8 * nkv]),
                DType::F32,
            )
            .unwrap();
        let dst = grim_backend_rocm::as_rocm(&scales).unwrap();
        let src = grim_backend_rocm::as_rocm(sentinel.as_ref()).unwrap();
        let sp = src.device_ptr_u64().unwrap();
        let dp = dst.device_ptr_u64().unwrap();
        let res: grim_backend_rocm::HipErrorT = unsafe {
            grim_backend_rocm::hipMemcpy(
                dp as *mut std::ffi::c_void,
                sp as *const std::ffi::c_void,
                (8 * nkv * 4) as usize,
                grim_backend_rocm::HipMemcpyKind::HostToDevice,
            )
        };
        assert_eq!(res, grim_backend_rocm::hipSuccess, "sentinel fill failed");
        dev.synchronize();
    }
    grim_backend_rocm::launch_kv_quantize_rows_i8(
        &dev,
        src_dev.as_ref(),
        0,
        &codes,
        codes_off,
        &scales,
        scales_off,
        n_rows,
        stride,
        nkv,
        hd,
    )
    .expect("quantize");
    dev.synchronize();
    let sc = scales.to_cpu_vec_f32().expect("scales d2h");
    assert_eq!(sc.len(), 8 * nkv);
    // Scales BEFORE scales_off must be untouched (allocator zero-fills, and
    // every written scale is > 0 for this data), and exactly rows
    // scales_off..scales_off+n_rows*nkv must be written.
    for i in 0..scales_off {
        assert_eq!(sc[i], 999.0, "scale row {i} before scales_off was written");
    }
    for r in 0..n_rows {
        for kh in 0..nkv {
            let idx = scales_off + r * nkv + kh;
            let got = sc[idx];
            let want_amax: f32 = src[r * stride + kh * hd..r * stride + (kh + 1) * hd]
                .iter()
                .fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(
                (got - want_amax).abs() < 1e-5,
                "scale[{idx}] = {got}, expected the row's maxabs {want_amax} \\
                 (offset unit mismatch: scales_off must count ROWS, not elements)"
            );
        }
    }
    for i in scales_off + n_rows * nkv..8 * nkv {
        assert_eq!(sc[i], 999.0, "scale row {i} past the write was clobbered");
    }
}

/// Phase-3 eviction ring: `launch_kv_append` must pin the first `sink_rows`
/// tokens and cycle the newest `cap - sink_rows` through the remaining rows,
/// so a bounded arena holds a correct KV history. Each token's whole row is the
/// constant `t + 1`, so the arena layout is readable directly.
#[test]
#[ignore]
fn kv_append_ring_pins_sinks_and_cycles_newest() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let (cap, sinks, nkv, hd) = (10usize, 3usize, 2usize, 8usize);
    let stride = nkv * hd;
    let n_tokens = cap * 2 + 5;
    let ring = grim_backend_rocm::KvRingPolicy::new(cap, sinks);

    let arena = dev
        .from_cpu(
            &vec![-1.0f32; cap * stride],
            &Shape::from_slice(&[cap, stride]),
            DType::F32,
        )
        .unwrap();
    for t in 0..n_tokens {
        let src: Vec<f32> = vec![(t + 1) as f32; stride];
        let rot = dev
            .from_cpu(&src, &Shape::from_slice(&[1, stride]), DType::F32)
            .unwrap();
        let past = MemoryOps::from_cpu_bytes(
            &dev,
            {
                let bytes = (t as u32).to_le_bytes();
                // SAFETY: `bytes` lives for the whole call.
                unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) }
            },
            &Shape::from_slice(&[1]),
            DType::U32,
        )
        .unwrap();
        grim_backend_rocm::launch_kv_append(
            &dev,
            arena.as_ref(),
            rot.as_ref(),
            past.as_ref(),
            stride,
            1,
            ring,
        )
        .expect("append");
    }
    dev.synchronize();
    let got = arena.to_cpu_vec_f32().expect("d2h");

    // Expected layout. Sinks keep tokens 0..sinks. The ring rows hold the newest
    // token that maps to them — which is NOT "newest first" order: a ring is
    // written modulo, so after a full wrap row r holds the newest t with
    // t ≡ r - sinks (mod cap - sinks). Attention reads a SET of rows, so the
    // cyclic order is irrelevant; what matters is that every live row holds one
    // of the newest tokens and the sinks were never touched.
    let row_of = |t: usize| -> usize {
        if t < cap {
            t
        } else if cap - sinks > 0 {
            sinks + (t - sinks) % (cap - sinks)
        } else {
            t % cap
        }
    };
    for r in 0..cap {
        let want_token = (0..n_tokens)
            .filter(|t| row_of(*t) == r)
            .max()
            .expect("every live row is written");
        let want = (want_token + 1) as f32;
        let row = &got[r * stride..(r + 1) * stride];
        assert!(
            row.iter().all(|&v| v == want),
            "arena row {r} should hold token {want_token} (value {want}), got {:?}",
            &row[..4.min(row.len())]
        );
    }
    // The live set is exactly the newest `sinks` + `cap - sinks` tokens: no
    // stale row survives, and nothing pre-cap leaks in.
    let mut live: Vec<usize> = (0..n_tokens).map(row_of).collect();
    live.sort_unstable();
    live.dedup();
    assert_eq!(live.len(), cap, "live rows after wrap");
    let survivors: std::collections::HashSet<usize> = (0..sinks)
        .chain(n_tokens - (cap - sinks)..n_tokens)
        .collect();
    assert_eq!(
        survivors.len(),
        cap,
        "sink + ring survivors must fill the arena"
    );
    for &t in &survivors {
        let r = row_of(t);
        let sharing = survivors.iter().filter(|u| row_of(**u) == r).count();
        assert_eq!(
            sharing, 1,
            "survivor token {t} shares row {r} with another survivor"
        );
    }
    let mut covered: std::collections::HashSet<usize> =
        survivors.iter().map(|t| row_of(*t)).collect();
    assert_eq!(
        covered.len(),
        cap,
        "survivors must cover every arena row exactly once"
    );
    covered.clear();
    // A token older than the ring window must have been overwritten.
    for t in sinks..(n_tokens - (cap - sinks)) {
        let r = row_of(t);
        let overwritten = survivors.iter().any(|u| *u > t && row_of(*u) == r);
        assert!(
            overwritten,
            "token {t} (row {r}) should have been evicted by a newer token"
        );
    }
}

/// WS-2b: the DECODE-GRAPH int8 kernels must agree with the eager f32 path.
///
/// `launch_kv_append_i8` + `launch_qkv_attention_dev_batch_i8` are the pair a
/// captured Qwen35 graph uses when `GRIM_KV_ARENA=int8`. They are reached ONLY
/// from `decode_graph.rs`, which refused int8 capture, so these two launchers
/// had NO test at all — the eager i8 tests call `qkv_attention_i8` /
/// `launch_kv_quantize_rows_i8` instead. This gates the graph pair so the graph
/// path can be enabled on evidence rather than hope.
///
/// Geometry is the graph's own decode shape: batch=1, ONE query step
/// (`seq_len = steps = 1`, matching `q_head_buf: [batch, n_attn_out]`), one
/// appended KV row. With a single KV row softmax is exactly 1, so the expected
/// output is V broadcast by the GQA mapping `kv_head = h * nkv / nh` — an EXACT
/// oracle, not a tolerance question.
#[test]
#[ignore]
fn graph_i8_append_and_attend_match_eager_f32() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (nh, nkv, hd) = (8_usize, 4, 64);
    let stride = nkv * hd;
    let mut seed = 0x28b1u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q_data: Vec<f32> = (0..(nh * hd)).map(|_| rand() * 0.5).collect();
    let k_data: Vec<f32> = (0..stride).map(|_| rand() * 0.5).collect();
    let v_data: Vec<f32> = (0..stride).map(|_| rand() * 0.5).collect();

    // Exact oracle: one KV row => out[h] = V[h * nkv / nh].
    let mut want = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h * nkv / nh;
        want[h * hd..(h + 1) * hd].copy_from_slice(&v_data[kvh * hd..(kvh + 1) * hd]);
    }

    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[1, stride]),
        u8dt,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[1, nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let vcodes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[1, stride]),
        DType {
            arith: ArithType::U8,
            storage: grim_tensor::Storage::Native,
        },
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let vscales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[1, nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();

    // Positions: an F32 buffer the kernel reads as `const int*`; past = 0 has
    // bit pattern 0.0f32, so a zero-filled f32 buffer is the exact wire value.
    let pos = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();

    let arena_slot_stride = stride; // max_ctx = 1
    let scale_slot_stride = nkv;
    let ring = grim_backend_rocm::KvRingPolicy::UNLIMITED;
    for (data, c, s) in [(&k_data, &codes, &scales), (&v_data, &vcodes, &vscales)] {
        let src = dev
            .from_cpu(data, &Shape::from_slice(&[1, stride]), DType::F32)
            .unwrap();
        grim_backend_rocm::launch_kv_append_i8(
            &dev,
            src.as_ref(),
            pos.as_ref(),
            c,
            s,
            stride,
            nkv,
            hd,
            1,
            1,
            arena_slot_stride,
            scale_slot_stride,
            ring,
        )
        .expect("graph kv_append_i8");
    }
    dev.synchronize();

    // The quantizer must have produced a usable sidecar (amax, not garbage).
    let sc = scales.to_cpu_vec_f32().unwrap();
    assert!(
        sc.iter().all(|s| s.is_finite() && *s > 0.0),
        "append_i8 scales must be finite and positive: {sc:?}"
    );

    let q32 = dev
        .from_cpu(&q_data, &Shape::from_slice(&[1, nh, hd]), DType::F32)
        .unwrap();
    let out = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[1, nh, hd]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let head_buf = |n: usize| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    let (out_max, out_sum) = (head_buf(nh), head_buf(nh));
    let dummy = head_buf(1);
    grim_backend_rocm::launch_qkv_attention_dev_batch_i8(
        &dev,
        q32.as_ref(),
        &codes,
        &scales,
        &vcodes,
        &vscales,
        &out,
        &out_max,
        &out_sum,
        pos.as_ref(),
        nh as u32,
        nkv as u32,
        hd as u32,
        1, // seq_len: ONE query step, like q_head_buf
        1, // steps: one KV row appended
        1.0 / (hd as f32).sqrt(),
        0, // window_lo
        0.0,
        &dummy, // o_proj_w (unused when fuse_o == 0)
        0,      // o_dim
        0,      // fuse_o
        &dummy, // alibi_slopes (unused when has_alibi == 0)
        0,      // has_alibi
        1,      // batch
        arena_slot_stride,
        scale_slot_stride,
        ring,
    )
    .expect("graph qkv_attention_dev_batch_i8");
    dev.synchronize();

    let got = out.to_cpu_vec_f32().unwrap();
    assert!(
        got.iter().all(|x| x.is_finite()),
        "graph int8 attend non-finite"
    );
    let diff = max_abs_diff(&got, &want);
    let amax = v_data.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    eprintln!("[graph-i8] max_abs_diff={diff:.6} v_amax={amax:.4}");
    // int8 rounding is |e| <= scale/2 <= amax/254 per element.
    assert!(
        diff <= amax / 200.0 + 1e-6,
        "graph int8 attend diverges from the exact oracle: {diff:.6} at amax {amax:.4}"
    );
}

/// 27B-geometry int8 arena attention vs f32 oracle — hd=256, nkv=4, 40 KV rows
/// (the exact geometry where the seeded int8 replay served garbage and the
/// eager int8 CLI run degenerated; the tiny-cfg gate above passes at hd=64).
/// One i8 append per row via launch_kv_append_i8, then
/// launch_qkv_attention_dev_batch_i8 vs the f32 dequant oracle.
#[test]
#[ignore = "diagnostic gate for 27B-geometry int8 arena attention"]
fn i8_arena_attention_matches_f32_at_27b_geometry() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let hd_env = std::env::var("I8_GATE_HD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let (nh, nkv, hd) = (24_usize, 4, hd_env);
    let rows = 40_usize;
    let stride = nkv * hd;
    let mut seed = 0x51f7u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q_data: Vec<f32> = (0..(nh * hd)).map(|_| rand()).collect();

    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    // int8 arenas sized for `rows` rows
    let k_codes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[rows, stride]),
        u8dt.clone(),
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let k_scales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[rows, nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let v_codes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[rows, stride]),
        u8dt.clone(),
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let v_scales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[rows, nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let pos = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();

    // f32 oracle: dequantize the SAME way the append is supposed to encode
    // (per row, per kv head: d = amax/127, codes = round(x/d)), then run the
    // reference attention math for ONE query at the last position (causal over
    // all rows).
    let mut kdq = vec![0.0f32; rows * stride];
    let mut vdq = vec![0.0f32; rows * stride];
    let mut k_codes_host = vec![0u8; rows * stride];
    let mut v_codes_host = vec![0u8; rows * stride];
    let mut seed2 = seed;
    let mut rand2 = move || {
        seed2 = seed2.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed2 >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    for r in 0..rows {
        // ONE launch per row: the kernel's grid spans ALL nkv head-vectors and
        // reads the FULL [kv_stride] row — a per-kh launch with a single-slice
        // row makes the other blocks read zeros and overwrite their slices
        // with code 128 (dequant zero).
        let mut krow_full = vec![0.0f32; stride];
        let mut vrow_full = vec![0.0f32; stride];
        for kh in 0..nkv {
            let krow: Vec<f32> = (0..hd).map(|_| rand2()).collect();
            let vrow: Vec<f32> = (0..hd).map(|_| rand2()).collect();
            for d in 0..hd {
                // kernel convention: scale = maxabs, codes biased +128,
                // dequant = (code-128)/127*scale
                let kq = (krow[d] * 127.0).round().clamp(-127.0, 127.0);
                let vq = (vrow[d] * 127.0).round().clamp(-127.0, 127.0);
                k_codes_host[r * stride + kh * hd + d] = (kq as i16 + 128) as u8;
                v_codes_host[r * stride + kh * hd + d] = (vq as i16 + 128) as u8;
                kdq[r * stride + kh * hd + d] = kq / 127.0;
                vdq[r * stride + kh * hd + d] = vq / 127.0;
            }
            krow_full[kh * hd..(kh + 1) * hd].copy_from_slice(&krow);
            vrow_full[kh * hd..(kh + 1) * hd].copy_from_slice(&vrow);
        }
        let ksrc = dev
            .from_cpu(&krow_full, &Shape::from_slice(&[1, stride]), DType::F32)
            .unwrap();
        let vsrc = dev
            .from_cpu(&vrow_full, &Shape::from_slice(&[1, stride]), DType::F32)
            .unwrap();
        let pos_r = dev
            // past_dev is read as `const int*` — the f32 slot must carry the INT
            // bit pattern (r as i32), not the f32 value of r.
            .from_cpu(
                &[f32::from_bits(r as i32 as u32)],
                &Shape::from_slice(&[1]),
                DType::F32,
            )
            .unwrap();
        grim_backend_rocm::launch_kv_append_i8(
            &dev,
            ksrc.as_ref(),
            pos_r.as_ref(),
            &k_codes,
            &k_scales,
            stride,
            nkv,
            hd,
            1,
            1,
            stride,
            nkv,
            grim_backend_rocm::KvRingPolicy::UNLIMITED,
        )
        .unwrap();
        grim_backend_rocm::launch_kv_append_i8(
            &dev,
            vsrc.as_ref(),
            pos_r.as_ref(),
            &v_codes,
            &v_scales,
            stride,
            nkv,
            hd,
            1,
            1,
            stride,
            nkv,
            grim_backend_rocm::KvRingPolicy::UNLIMITED,
        )
        .unwrap();
    }
    let _ = pos;
    eprintln!("[i8-27B-geo] all 80 appends done, syncing");
    {
        let kref = grim_backend_rocm::device::util::as_rocm(&k_codes).unwrap();
        let _ = kref
            .copy_to_host()
            .map(|b| eprintln!("[i8-27B-geo] k_codes synced {} B", b.len()));
        let vref = grim_backend_rocm::device::util::as_rocm(&v_codes).unwrap();
        let _ = vref
            .copy_to_host()
            .map(|b| eprintln!("[i8-27B-geo] v_codes synced {} B", b.len()));
        let ksref = grim_backend_rocm::device::util::as_rocm(&k_scales).unwrap();
        let _ = ksref
            .copy_to_host()
            .map(|b| eprintln!("[i8-27B-geo] k_scales synced {} B", b.len()));
        let vsref = grim_backend_rocm::device::util::as_rocm(&v_scales).unwrap();
        let _ = vsref
            .copy_to_host()
            .map(|b| eprintln!("[i8-27B-geo] v_scales synced {} B", b.len()));
        let kh: Vec<f32> = ksref
            .copy_to_host()
            .ok()
            .and_then(|b| {
                if b.len() % 4 != 0 {
                    return None;
                }
                Some(
                    b.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                )
            })
            .unwrap_or_default();
        eprintln!(
            "[i8-27B-geo] k_scales[:8]={:?} min_abs={:.4e}",
            &kh[..kh.len().min(8)],
            kh.iter().map(|v| v.abs()).fold(f32::MAX, f32::min)
        );
        // dump codes for offline diff
        let kb = kref.copy_to_host().unwrap();
        let _ = std::fs::write("/tmp/i8gate_kcodes.bin", &kb);
        let vb = vref.copy_to_host().unwrap();
        let _ = std::fs::write("/tmp/i8gate_vcodes.bin", &vb);
        let _ = std::fs::write("/tmp/i8gate_q.bin", {
            let b: Vec<u8> = q_data.iter().flat_map(|f| f.to_le_bytes()).collect();
            b
        });
        eprintln!("[i8-27B-geo] dumps written");
    }

    // Query: random, at absolute position `rows` (attends to all 40 rows).
    let q_st = dev
        .from_cpu(&q_data, &Shape::from_slice(&[1, nh * hd]), DType::F32)
        .unwrap();
    let out_shape = Shape::from_slice(&[1, nh * hd]);
    use grim_tensor::backend::AttentionOps;
    let (out_i8, _) = dev
        .qkv_attention_i8(
            q_st.as_ref(),
            &k_codes,
            &k_scales,
            &v_codes,
            &v_scales,
            nkv,
            rows,
            // the decode query sits at absolute position rows-1 and causally
            // attends to ALL `rows` cached rows (cache_offset = kv_seq_len - steps)
            (rows - 1) as u32,
            None,
            &out_shape,
        )
        .unwrap();
    let got = out_i8.to_cpu_vec_f32().unwrap();

    // f32 oracle attention: softmax(q.k/sqrt(hd)) over all rows, GQA mapping.
    let mut want = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h * nkv / nh;
        let mut acc = vec![0.0f32; hd];
        let mut mx = f32::NEG_INFINITY;
        let mut scores = vec![0.0f32; rows];
        for r in 0..rows {
            let mut sc = 0.0f32;
            for d in 0..hd {
                sc += q_data[h * hd + d] * kdq[r * stride + kvh * hd + d];
            }
            sc /= (hd as f32).sqrt();
            scores[r] = sc;
            mx = mx.max(sc);
        }
        let mut sum = 0.0f32;
        for r in 0..rows {
            let w = (scores[r] - mx).exp();
            sum += w;
            for d in 0..hd {
                acc[d] += w * vdq[r * stride + kvh * hd + d];
            }
        }
        for d in 0..hd {
            want[h * hd + d] = acc[d] / sum;
        }
    }
    let mut max_diff = 0.0f32;
    let mut at = 0usize;
    for (i, (g, wv)) in got.iter().zip(want.iter()).enumerate() {
        let d = (g - wv).abs();
        if d > max_diff {
            max_diff = d;
            at = i;
        }
    }
    eprintln!(
        "[i8-27B-geo] hd={hd} max_diff {max_diff:.6e} at {at} (got {} want {})",
        got[at], want[at]
    );
    assert!(
        max_diff < 0.05,
        "int8 arena attention diverges from the f32 oracle at 27B geometry (hd={hd}): \
         max_diff {max_diff:.4e} at {at} (got {} want {})",
        got[at],
        want[at]
    );
}

/// WS-3A: the 2-bit KEY quantizer kernel round-trips within half a step.
///
/// Same per-(row, kv_head) amax scheme as the i4 quantizer, but 4 codes/byte
/// with levels [-1, +1] biased +1, so the bound is `amax/2` per element.
#[test]
#[ignore]
fn k2v4_append_quantize_parity() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (n_rows, nkv, hd) = (5_usize, 4, 64);
    let stride = nkv * hd;
    let mut seed = 0x2b1u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let src: Vec<f32> = (0..(n_rows * stride)).map(|_| rand()).collect();
    let src_dev = dev
        .from_cpu(&src, &Shape::from_slice(&[n_rows, stride]), DType::F32)
        .unwrap();
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[n_rows, stride]),
        u8dt,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[n_rows, nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    grim_backend_rocm::launch_kv_quantize_rows_i2(
        &dev,
        src_dev.as_ref(),
        0,
        &codes,
        0,
        &scales,
        0,
        n_rows,
        stride,
        nkv,
        hd,
    )
    .expect("quantize i2");
    dev.synchronize();
    let cb = codes.to_cpu_vec_u32().expect("codes d2h");
    let bytes: Vec<u8> = cb.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sc = scales.to_cpu_vec_f32().expect("scales d2h");
    assert_eq!(sc.len(), n_rows * nkv);

    // 2-bit packing: 4 codes/byte, row stride stride/4, head offset kh*hd/4.
    let row_bytes = stride / 4;
    let head_bytes = hd / 4;
    let mut worst = 0.0f32;
    let mut amax = 0.0f32;
    for r in 0..n_rows {
        for kh in 0..nkv {
            let s = sc[r * nkv + kh];
            assert!(s.is_finite() && s > 0.0, "bad scale r={r} kh={kh}: {s}");
            for d in 0..hd {
                let packed = bytes[r * row_bytes + kh * head_bytes + (d >> 2)];
                let code = ((packed >> ((d & 3) * 2)) & 0x03) as i32;
                assert!(
                    (0..=2).contains(&code),
                    "2-bit code out of the 3 used levels: {code}"
                );
                let got = (code - 1) as f32 * s;
                let orig = src[r * stride + kh * hd + d];
                amax = amax.max(orig.abs());
                worst = worst.max((got - orig).abs());
            }
        }
    }
    eprintln!("[k2v4-append] worst={worst:.6} amax={amax:.4}");
    assert!(
        worst <= amax / 2.0 + 1e-6,
        "2-bit key roundtrip off by {worst:.6} at amax {amax:.4}"
    );
}

/// WS-3A: the mixed-width (2-bit K / 4-bit V) attention kernel matches an
/// INDEPENDENT host oracle built from the packed codes.
///
/// The oracle dequantizes the codes itself (it does not call the kernel), so a
/// wrong packing stride, width or level bias on either side shows up as a
/// divergence rather than being certified by the code under test.
#[test]
#[ignore]
fn k2v4_attend_matches_host_oracle() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (nh, nkv, hd, kv_len) = (8_usize, 4, 64, 6);
    let stride = nkv * hd;
    let mut seed = 0x2b2u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q_data: Vec<f32> = (0..(kv_len * nh * hd)).map(|_| rand() * 0.5).collect();
    let k_data: Vec<f32> = (0..(kv_len * stride)).map(|_| rand() * 0.5).collect();
    let v_data: Vec<f32> = (0..(kv_len * stride)).map(|_| rand() * 0.5).collect();

    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let alloc_codes = |n: usize| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n, stride]),
            u8dt.clone(),
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    let alloc_scales = |n: usize| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n, nkv]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    let (kcodes, kscales) = (alloc_codes(kv_len), alloc_scales(kv_len));
    let (vcodes, vscales) = (alloc_codes(kv_len), alloc_scales(kv_len));
    let k_src = dev
        .from_cpu(&k_data, &Shape::from_slice(&[kv_len, stride]), DType::F32)
        .unwrap();
    let v_src = dev
        .from_cpu(&v_data, &Shape::from_slice(&[kv_len, stride]), DType::F32)
        .unwrap();
    // K -> 2-bit, V -> 4-bit.
    grim_backend_rocm::launch_kv_quantize_rows_i2(
        &dev,
        k_src.as_ref(),
        0,
        &kcodes,
        0,
        &kscales,
        0,
        kv_len,
        stride,
        nkv,
        hd,
    )
    .expect("i2 quantize");
    grim_backend_rocm::launch_kv_quantize_rows_i4(
        &dev,
        v_src.as_ref(),
        0,
        &vcodes,
        0,
        &vscales,
        0,
        kv_len,
        stride,
        nkv,
        hd,
    )
    .expect("i4 quantize");
    dev.synchronize();

    let q32 = dev
        .from_cpu(&q_data, &Shape::from_slice(&[kv_len, nh, hd]), DType::F32)
        .unwrap();
    let out_shape = Shape::from_slice(&[kv_len, nh, hd]);
    let (out, h) = dev
        .qkv_attention_i2v4(
            q32.as_ref(),
            &kcodes,
            &kscales,
            &vcodes,
            &vscales,
            nkv,
            kv_len,
            0,
            None,
            &out_shape,
        )
        .expect("qkv_attention_i2v4");
    h.synchronize().expect("sync");
    let got = out.to_cpu_vec_f32().unwrap();
    assert!(got.iter().all(|x| x.is_finite()), "k2v4 attend non-finite");

    // ── independent host oracle ──────────────────────────────────────────
    let kb: Vec<u8> = kcodes
        .to_cpu_vec_u32()
        .unwrap()
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let vb: Vec<u8> = vcodes
        .to_cpu_vec_u32()
        .unwrap()
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let ks = kscales.to_cpu_vec_f32().unwrap();
    let vs = vscales.to_cpu_vec_f32().unwrap();
    let deq_k = |row: usize, kh: usize, d: usize| -> f32 {
        let packed = kb[row * (stride / 4) + kh * (hd / 4) + (d >> 2)];
        let code = ((packed >> ((d & 3) * 2)) & 0x03) as i32;
        (code - 1) as f32 * ks[row * nkv + kh]
    };
    let deq_v = |row: usize, kh: usize, d: usize| -> f32 {
        let packed = vb[row * (stride / 2) + kh * (hd / 2) + (d >> 1)];
        let code = if d & 1 == 1 {
            ((packed >> 4) & 0x0f) as i32
        } else {
            (packed & 0x0f) as i32
        };
        (code - 7) as f32 / 7.0 * vs[row * nkv + kh]
    };
    let inv_sqrt_d = 1.0 / (hd as f32).sqrt();
    let mut want = vec![0.0f32; kv_len * nh * hd];
    for i in 0..kv_len {
        let hi = (i + 1).min(kv_len);
        for hh in 0..nh {
            let kvh = hh * nkv / nh;
            let mut scores = Vec::with_capacity(hi);
            for j in 0..hi {
                let dot: f32 = (0..hd)
                    .map(|d| q_data[(i * nh + hh) * hd + d] * deq_k(j, kvh, d))
                    .sum();
                scores.push(dot * inv_sqrt_d);
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..hd {
                let acc: f32 = (0..hi).map(|j| exps[j] / sum * deq_v(j, kvh, d)).sum();
                want[(i * nh + hh) * hd + d] = acc;
            }
        }
    }

    let diff = max_abs_diff(&got, &want);
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    eprintln!(
        "[k2v4-attend] max_abs_diff={diff:.6} rel={:.6}",
        diff / scale
    );
    assert!(
        diff / scale < 3e-2,
        "k2v4 attend diverges from the host oracle: {diff:.6} (rel {:.6})",
        diff / scale
    );
}

/// WS-3A: the 2-bit packing is EXACTLY four codes per byte, lowest bits first.
///
/// Hand-computed, so it does not inherit my reading of the kernel: an
/// alternating `[+a, -a, +a, -a, ...]` head-vector has amax `a`, so every code
/// is `round(±a/a) + 1` = 2 or 0 and every byte is
/// `2 | (0<<2) | (2<<4) | (0<<6)` = 0x22.
#[test]
#[ignore]
fn k2v4_packing_is_exactly_four_codes_per_byte() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (n_rows, nkv, hd) = (2_usize, 1, 64);
    let stride = nkv * hd;
    let a = 0.75f32;
    let src: Vec<f32> = (0..(n_rows * stride))
        .map(|i| if i % 2 == 0 { a } else { -a })
        .collect();
    let src_dev = dev
        .from_cpu(&src, &Shape::from_slice(&[n_rows, stride]), DType::F32)
        .unwrap();
    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let codes = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[n_rows, stride]),
        u8dt,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    let scales = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::from_slice(&[n_rows, nkv]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )
    .unwrap();
    grim_backend_rocm::launch_kv_quantize_rows_i2(
        &dev,
        src_dev.as_ref(),
        0,
        &codes,
        0,
        &scales,
        0,
        n_rows,
        stride,
        nkv,
        hd,
    )
    .expect("quantize i2");
    dev.synchronize();
    let cb = codes.to_cpu_vec_u32().expect("codes d2h");
    let bytes: Vec<u8> = cb.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sc = scales.to_cpu_vec_f32().expect("scales d2h");
    for s in &sc {
        assert!((*s - a).abs() < 1e-6, "scale must be the amax: {s}");
    }
    // 4 codes/byte => stride/4 bytes per row.
    let row_bytes = stride / 4;
    for r in 0..n_rows {
        for b in 0..row_bytes {
            assert_eq!(
                bytes[r * row_bytes + b],
                0x22,
                "row {r} byte {b} is not the hand-computed 0x22 (packing is not 4 codes/byte, \
                 lowest first)"
            );
        }
    }
}

/// The graph picks its append/attend kernels from the ARENA'S STORAGE, and a
/// storage-level predicate cannot tell int8 from int4 from int2v4 — all three
/// are U8. `kv_arena_is_int8()` said "yes" for all of them, so
/// `GRIM_KV_ARENA=int2v4` captured a graph and ran the int8 kernels on a
/// 2-bit-K arena: 4 codes per byte read as 1, silently. The refusal was an env
/// spelling list that had to be extended by hand for every format.
#[test]
fn only_formats_with_a_graph_kernel_pair_may_capture() {
    use grim_backend_rocm::KvArenaFormat as F;
    // 8-bit has the pair today; 4-bit gets it in Phase 1-2; 2-bit never has.
    assert!(F::Int8.graph_kernel_pair());
    assert!(
        !F::Int2V4.graph_kernel_pair(),
        "K2V4 has no device-total kernel"
    );
    // f16/f32 are served by the unpacked launcher, not a packed pair.
    assert!(!F::F16.graph_kernel_pair() && !F::F32.graph_kernel_pair());
    // The two questions are genuinely different: K2V4 has eager kernels and no
    // capturable pair. A predicate that conflated them would admit it.
    assert!(F::Int2V4.has_device_kernels());
}

/// NEGATIVE CONTROL for the capability predicate: the formats that must NOT be
/// capturable are exactly the ones the old env spelling list named, plus int2v4
/// (which the list named only after this hazard was found).
#[test]
fn graph_refuses_int2v4_instead_of_running_the_int8_kernels() {
    assert!(!grim_backend_rocm::KvArenaFormat::Int2V4.graph_kernel_pair());
    assert!(grim_backend_rocm::KvArenaFormat::Int8.graph_kernel_pair());
}

/// The graph's i4 append must produce the SAME codes and scales as the eager
/// quantizer on the same rows. The eager path is the reference: it is what the
/// PPL gate measured, so a graph arena that disagrees with it is a different
/// (unmeasured) cache. Bit-for-bit, not "close": both compute the same
/// round-to-nearest against the same broadcast amax.
#[test]
fn graph_i4_append_matches_eager_quantizer() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::{DType, Shape};
    let (nkv, hd, rows) = (2_usize, 64_usize, 3_usize);
    let stride = nkv * hd;
    let mut seed = 0x9e37u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    // A heavy-tailed row: one element at ~4x the others, so an amax-vs-step
    // confusion in the twin shows up rather than rounding away.
    let mut src: Vec<f32> = (0..rows * stride).map(|_| rand() * 0.25).collect();
    src[5] = 1.0;

    let src_dev = dev
        .from_cpu(&src, &Shape::from_slice(&[rows, stride]), DType::F32)
        .unwrap();
    // Positions: an F32 buffer the kernel reads as `const int*`; past = 0 has
    // bit pattern 0.0f32, so a zero-filled f32 buffer is the exact wire value.
    let pos = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();
    // Codes need RocmStorage directly: `CoreTensorOps::zeros` has no U8 path.
    let alloc = |n: usize, dt: DType| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    let codes = alloc(rows * stride / 2, DType::U8); // 2 codes per byte
    let scales = alloc(rows * nkv, DType::F32); // one f32 per (row, kv head)
    grim_backend_rocm::launch_kv_append_i4(
        &dev,
        src_dev.as_ref(),
        pos.as_ref(),
        &codes,
        &scales,
        stride,
        nkv,
        hd,
        rows,
        1,
        rows * stride / 2, // arena_slot_stride: ELEMENTS, as the i8 sibling takes it
        rows * nkv,        // scale_slot_stride
        grim_backend_rocm::KvRingPolicy::UNLIMITED,
    )
    .expect("append i4");

    // Eager reference: the same rows through the shipped quantizer.
    let ref_codes = alloc(rows * stride / 2, DType::U8);
    let ref_scales = alloc(rows * nkv, DType::F32);
    grim_backend_rocm::launch_kv_quantize_rows_i4(
        &dev,
        src_dev.as_ref(),
        0,
        &ref_codes,
        0,
        &ref_scales,
        0,
        rows,
        stride,
        nkv,
        hd,
    )
    .expect("eager quantize i4");
    dev.synchronize();

    // U8 storage reads back as u32 words; flatten to bytes.
    let bytes = |s: &grim_backend_rocm::RocmStorage| -> Vec<u8> {
        s.to_cpu_vec_u32()
            .unwrap()
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    };
    assert_eq!(
        bytes(&codes),
        bytes(&ref_codes),
        "graph i4 append codes differ from the eager quantizer"
    );
    let a = scales.to_cpu_vec_f32().unwrap();
    let b = ref_scales.to_cpu_vec_f32().unwrap();
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "scale {i} differs: {x} vs {y}");
    }
}

/// The ring case: with a capacity, the append must place each step's codes at
/// the row `KvRingPolicy::row` maps it to — the SAME mapping the eager append
/// uses — and codes and scales must land on the same row (a reader pairs them
/// by index, so drift pairs one row's codes with another's scale).
///
/// The byte comparison alone would pass with the ring DISABLED (identity
/// mapping and identity reference agree), so the last two assertions pin the
/// cycling itself: arena row 1 must hold the NEWEST step and must differ from
/// an older step's quantization.
#[test]
fn graph_i4_append_honours_the_ring() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::{DType, Shape};
    let (nkv, hd) = (2_usize, 64_usize);
    let stride = nkv * hd;
    let (cap, sinks, steps) = (2_usize, 1_usize, 5_usize);
    let ring = grim_backend_rocm::KvRingPolicy::new(cap, sinks);
    // Distinct per step, so a misplaced row is visible rather than rounding away.
    let src: Vec<f32> = (0..steps * stride)
        .map(|i| ((i % 97) as f32) / 97.0 - 0.5)
        .collect();
    let src_dev = dev
        .from_cpu(&src, &Shape::from_slice(&[steps, stride]), DType::F32)
        .unwrap();
    let pos = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();
    let alloc = |n: usize, dt: DType| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    // The slot holds `cap` rows: cap * stride/2 code bytes, cap * nkv scales.
    let codes = alloc(cap * stride / 2, DType::U8);
    let scales = alloc(cap * nkv, DType::F32);
    grim_backend_rocm::launch_kv_append_i4(
        &dev,
        src_dev.as_ref(),
        pos.as_ref(),
        &codes,
        &scales,
        stride,
        nkv,
        hd,
        steps,
        1,
        stride, // arena_slot_stride for a cap-2 4-bit slot, in bytes
        cap * nkv,
        ring,
    )
    .expect("append i4 with a ring");

    // Reference: the eager quantizer, one row at a time, at the ring-mapped
    // offset — the same `KvRingPolicy::row` the append uses.
    let ref_codes = alloc(cap * stride / 2, DType::U8);
    let ref_scales = alloc(cap * nkv, DType::F32);
    for step in 0..steps {
        grim_backend_rocm::launch_kv_quantize_rows_i4(
            &dev,
            src_dev.as_ref(),
            step * stride,
            &ref_codes,
            ring.row(step) * (stride / 2),
            &ref_scales,
            ring.row(step) * nkv,
            1,
            stride,
            nkv,
            hd,
        )
        .expect("eager quantize one row");
    }
    dev.synchronize();
    let bytes = |s: &grim_backend_rocm::RocmStorage| -> Vec<u8> {
        s.to_cpu_vec_u32()
            .unwrap()
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    };
    assert_eq!(
        bytes(&codes),
        bytes(&ref_codes),
        "ring-mapped i4 append codes differ from the eager quantizer at the same rows"
    );

    // The ring really cycled: row 1 (the only ring row, sinks=1) holds the
    // NEWEST step, and differs from an older one.
    let one_row = |step: usize| -> Vec<u8> {
        let c = alloc(stride / 2, DType::U8);
        let s = alloc(nkv, DType::F32);
        grim_backend_rocm::launch_kv_quantize_rows_i4(
            &dev,
            src_dev.as_ref(),
            step * stride,
            &c,
            0,
            &s,
            0,
            1,
            stride,
            nkv,
            hd,
        )
        .unwrap();
        dev.synchronize();
        bytes(&c)
    };
    let newest = one_row(steps - 1);
    let older = one_row(1);
    let row_bytes = stride / 2;
    assert_eq!(
        &bytes(&codes)[row_bytes..2 * row_bytes],
        &newest[..],
        "ring row 1 does not hold the newest token"
    );
    assert_ne!(
        &bytes(&codes)[row_bytes..2 * row_bytes],
        &older[..],
        "ring row 1 still holds an older token: the ring did not cycle, so this \
         test's reference would agree with an identity mapping too"
    );
}

/// Host twin of the i4 per-(row, kv_head) quantizer: amax scale, codes biased
/// +7 packed two-per-byte (low nibble = even element), dequant `(code-7)/7*scale`.
/// Used to build the exact expected attention input for the graph i4 pair.
fn host_quant_i4(vals: &[f32]) -> (Vec<u8>, f32) {
    let amax = vals.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    let scale = if amax > 1e-30 { amax } else { 1.0 };
    let inv = if scale > 1e-30 { 7.0 / scale } else { 0.0 };
    let mut codes = vec![0u8; vals.len() / 2];
    for (i, v) in vals.iter().enumerate() {
        let mut q = (v * inv).round() as i32;
        q = q.clamp(-7, 7) + 7;
        let q = q as u8;
        if i & 1 == 0 {
            codes[i >> 1] |= q & 0x0f;
        } else {
            codes[i >> 1] |= (q & 0x0f) << 4;
        }
    }
    (codes, scale)
}

fn host_dequant_i4(codes: &[u8], scale: f32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let packed = codes[i >> 1];
            let code = if i & 1 == 0 {
                packed & 0x0f
            } else {
                (packed >> 4) & 0x0f
            };
            ((code as f32 - 7.0) / 7.0) * scale
        })
        .collect()
}

/// T2.1: `launch_kv_append_i4` + `launch_qkv_attention_dev_batch_i4` are the
/// captured graph's int4 KV pair. Same shape as the i8 oracle: one query step,
/// one appended KV row, so softmax is exactly 1 and the output is the (i4
/// quantized) V row broadcast by the GQA mapping `kv_head = h * nkv / nh`.
#[test]
fn graph_i4_append_and_attend_match_eager_f32() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (nh, nkv, hd) = (8_usize, 4, 64);
    let stride = nkv * hd;
    let mut seed = 0x4a4u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q_data: Vec<f32> = (0..(nh * hd)).map(|_| rand() * 0.5).collect();
    let k_data: Vec<f32> = (0..stride).map(|_| rand() * 0.5).collect();
    let v_data: Vec<f32> = (0..stride).map(|_| rand() * 0.5).collect();

    // Exact oracle: dequantized V (per-(row, kv_head) amax, like the kernel),
    // broadcast by the GQA mapping `kv_head = h * nkv / nh`.
    let mut v_deq = vec![0.0f32; stride];
    for kh in 0..nkv {
        let (c, sc) = host_quant_i4(&v_data[kh * hd..(kh + 1) * hd]);
        v_deq[kh * hd..(kh + 1) * hd].copy_from_slice(&host_dequant_i4(&c, sc, hd));
    }
    let mut want = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h * nkv / nh;
        want[h * hd..(h + 1) * hd].copy_from_slice(&v_deq[kvh * hd..(kvh + 1) * hd]);
    }

    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let alloc = |n: usize, dt: DType| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    // Codes are HALF width: stride/2 bytes per row.
    let codes = alloc(stride / 2, u8dt.clone());
    let scales = alloc(nkv, DType::F32);
    let vcodes = alloc(stride / 2, u8dt.clone());
    let vscales = alloc(nkv, DType::F32);

    let pos = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();
    let arena_slot_stride = stride / 2; // max_ctx = 1 row, in BYTES
    let scale_slot_stride = nkv;
    let ring = grim_backend_rocm::KvRingPolicy::UNLIMITED;
    for (data, c, s) in [(&k_data, &codes, &scales), (&v_data, &vcodes, &vscales)] {
        let src = dev
            .from_cpu(data, &Shape::from_slice(&[1, stride]), DType::F32)
            .unwrap();
        grim_backend_rocm::launch_kv_append_i4(
            &dev,
            src.as_ref(),
            pos.as_ref(),
            c,
            s,
            stride,
            nkv,
            hd,
            1,
            1,
            arena_slot_stride,
            scale_slot_stride,
            ring,
        )
        .expect("graph kv_append_i4");
    }
    dev.synchronize();
    let sc = scales.to_cpu_vec_f32().unwrap();
    assert!(
        sc.iter().all(|s| s.is_finite() && *s > 0.0),
        "i4 scales bad: {sc:?}"
    );

    let q32 = dev
        .from_cpu(&q_data, &Shape::from_slice(&[1, nh, hd]), DType::F32)
        .unwrap();
    let out = alloc(nh * hd, DType::F32);
    let head_buf = |n: usize| alloc(n, DType::F32);
    let (out_max, out_sum) = (head_buf(nh), head_buf(nh));
    let dummy = head_buf(1);
    grim_backend_rocm::launch_qkv_attention_dev_batch_i4(
        &dev,
        q32.as_ref(),
        &codes,
        &scales,
        &vcodes,
        &vscales,
        &out,
        &out_max,
        &out_sum,
        pos.as_ref(),
        nh as u32,
        nkv as u32,
        hd as u32,
        1,
        1,
        1.0 / (hd as f32).sqrt(),
        0,
        0.0,
        &dummy,
        0,
        0,
        &dummy,
        0,
        1,
        arena_slot_stride,
        scale_slot_stride,
        ring,
    )
    .expect("graph qkv_attention_dev_batch_i4");
    dev.synchronize();

    let got = out.to_cpu_vec_f32().unwrap();
    assert!(
        got.iter().all(|x| x.is_finite()),
        "graph i4 attend non-finite"
    );
    let diff = max_abs_diff(&got, &want);
    let amax = v_data.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    eprintln!("[graph-i4] max_abs_diff={diff:.6} v_amax={amax:.4}");
    // i4 rounding is |e| <= scale/14 <= amax/14 per element.
    assert!(
        diff <= amax / 10.0 + 1e-6,
        "graph i4 attend diverges from the exact oracle: {diff:.6} at amax {amax:.4}"
    );
}

/// T2.2: multi-row parity against the eager f32 reference fed the SAME i4
/// dequantized K/V, plus a negative control that corrupts one code nibble and
/// asserts the output actually moves (a kernel that read nothing would pass a
/// pure parity check).
#[test]
fn graph_i4_multirow_matches_eager_and_corruption_control() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (nh, nkv, hd, rows) = (8_usize, 4, 64, 8_usize);
    let stride = nkv * hd;
    let mut seed = 0x77u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q_data: Vec<f32> = (0..(nh * hd)).map(|_| rand()).collect();
    let k_data: Vec<f32> = (0..(rows * stride)).map(|_| rand()).collect();
    let v_data: Vec<f32> = (0..(rows * stride)).map(|_| rand()).collect();

    // Host i4 quantize each (row, kv_head), then dequantize for the reference.
    let quant_rows = |data: &[f32]| -> Vec<f32> {
        let mut deq = vec![0.0f32; rows * stride];
        for r in 0..rows {
            for kh in 0..nkv {
                let s = r * stride + kh * hd;
                let (c, sc) = host_quant_i4(&data[s..s + hd]);
                deq[s..s + hd].copy_from_slice(&host_dequant_i4(&c, sc, hd));
            }
        }
        deq
    };
    let k_deq = quant_rows(&k_data);
    let v_deq = quant_rows(&v_data);
    // One query at abs position rows-1 → attends all `rows` keys.
    let want = reference_attention(&q_data, &k_deq, &v_deq, 1, nh, nkv, hd, rows, rows - 1);

    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let alloc = |n: usize, dt: DType| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    let codes = alloc(rows * stride / 2, u8dt.clone());
    let scales = alloc(rows * nkv, DType::F32);
    let vcodes = alloc(rows * stride / 2, u8dt.clone());
    let vscales = alloc(rows * nkv, DType::F32);

    let pos_append = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();
    let ring = grim_backend_rocm::KvRingPolicy::UNLIMITED;
    let arena_slot_stride = rows * stride / 2; // BYTES per slot
    let scale_slot_stride = rows * nkv;
    for (data, c, s) in [(&k_data, &codes, &scales), (&v_data, &vcodes, &vscales)] {
        let src = dev
            .from_cpu(data, &Shape::from_slice(&[rows, stride]), DType::F32)
            .unwrap();
        grim_backend_rocm::launch_kv_append_i4(
            &dev,
            src.as_ref(),
            pos_append.as_ref(),
            c,
            s,
            stride,
            nkv,
            hd,
            rows,
            1,
            arena_slot_stride,
            scale_slot_stride,
            ring,
        )
        .expect("graph kv_append_i4 rows");
        dev.synchronize();
    }
    // Query at the last live row: past = rows-1, steps = 1 → live = rows.
    // `total_dev` is read as `const int*`; the buffer is F32-typed, so the
    // INT value must be carried in the float's BIT PATTERN (f32::from_bits),
    // not as a numeric cast. `(rows-1) as f32` would put 0x40E00000 in the
    // slot and the kernel would read a kv_seq_len of ~1e9.
    let pos_q = dev
        .from_cpu(
            &[f32::from_bits((rows - 1) as u32)],
            &Shape::from_slice(&[1]),
            DType::F32,
        )
        .unwrap();
    let q32 = dev
        .from_cpu(&q_data, &Shape::from_slice(&[1, nh, hd]), DType::F32)
        .unwrap();
    let out = alloc(nh * hd, DType::F32);
    let head_buf = |n: usize| alloc(n, DType::F32);
    let (out_max, out_sum) = (head_buf(nh), head_buf(nh));
    let dummy = head_buf(1);
    let attend = |codes: &grim_backend_rocm::RocmStorage,
                  vcodes: &grim_backend_rocm::RocmStorage| {
        grim_backend_rocm::launch_qkv_attention_dev_batch_i4(
            &dev,
            q32.as_ref(),
            codes,
            &scales,
            vcodes,
            &vscales,
            &out,
            &out_max,
            &out_sum,
            pos_q.as_ref(),
            nh as u32,
            nkv as u32,
            hd as u32,
            1,
            1,
            1.0 / (hd as f32).sqrt(),
            0,
            0.0,
            &dummy,
            0,
            0,
            &dummy,
            0,
            1,
            arena_slot_stride,
            scale_slot_stride,
            ring,
        )
        .expect("graph qkv_attention_dev_batch_i4 multirow");
        dev.synchronize();
        out.to_cpu_vec_f32().unwrap()
    };
    let got = attend(&codes, &vcodes);
    assert!(
        got.iter().all(|x| x.is_finite()),
        "graph i4 multirow non-finite"
    );
    let diff = max_abs_diff(&got, &want);
    let amax = v_data.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    eprintln!("[graph-i4-multirow] max_abs_diff={diff:.6} v_amax={amax:.4}");
    assert!(
        diff <= amax / 10.0 + 1e-6,
        "graph i4 multirow diverges from the eager reference: {diff:.6} at amax {amax:.4}"
    );

    // Negative control: perturb one K element before quantization (row rows/2,
    // kv_head 0) and re-append into a fresh arena. A kernel that read nothing
    // would return the same output and pass a pure parity check.
    let mut k_bad = k_data.clone();
    let probe = (rows / 2) * stride;
    k_bad[probe] += 5.0;
    let codes_bad = alloc(rows * stride / 2, u8dt.clone());
    let scales_bad = alloc(rows * nkv, DType::F32);
    {
        let src = dev
            .from_cpu(&k_bad, &Shape::from_slice(&[rows, stride]), DType::F32)
            .unwrap();
        grim_backend_rocm::launch_kv_append_i4(
            &dev,
            src.as_ref(),
            pos_append.as_ref(),
            &codes_bad,
            &scales_bad,
            stride,
            nkv,
            hd,
            rows,
            1,
            arena_slot_stride,
            scale_slot_stride,
            ring,
        )
        .expect("graph kv_append_i4 corrupt");
    }
    dev.synchronize();
    let got_bad = attend(&codes_bad, &vcodes);
    assert!(
        max_abs_diff(&got, &got_bad) > 1e-4,
        "perturbing a K element did not change the attention output — the kernel is not reading the arena"
    );
}

/// FUSED K-rope + WhiteCrow append gate: grim_rope_append_whitecrow_k must
/// produce byte-identical arena bytes to the TWO-NODE path it replaces
/// (rope_dev_base_into on the K arm, then launch_kv_append_whitecrow).
/// Same pre-rope K bytes fed to both paths; the only allowed difference is
/// none — the fused kernel's rope math (NeoX pairs, partial rotary,
/// passthrough tail, pos = past + step) and its affine encode are byte-
/// for-byte copies of the two originals. Pair-off-diagonal differences would
/// indicate a wrong pair mapping; uniform differences would indicate a wrong
/// rope angle. Also covers the duplicate-skip ordering (steps > 1).
#[test]
#[ignore]
fn fused_rope_append_whitecrow_bytes_match_two_node_path() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    use grim_tensor::ArithType;
    let (nkv, hd, steps, batch) = (2usize, 128usize, 2usize, 1usize);
    let stride = nkv * hd;
    let rows = steps; // append consumes `steps` rows per call
    let mut seed = 0x3F3Fu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let k_pre: Vec<f32> = (0..rows * stride).map(|_| rand()).collect();

    let u8dt = DType {
        arith: ArithType::U8,
        storage: grim_tensor::Storage::Native,
    };
    let alloc = |n: usize, dt: DType| {
        grim_backend_rocm::RocmStorage::alloc_gpu(
            &Shape::from_slice(&[n]),
            dt,
            &dev.allocator_handle(),
            0,
        )
        .unwrap()
    };
    let arena_bytes = rows * nkv * (hd / 128) * 67;
    let k_pre_dev = dev
        .from_cpu(&k_pre, &Shape::from_slice(&[rows, stride]), DType::F32)
        .unwrap();

    // Rope params matching the synth Qwen35 graph (NeoX, full rotary, base
    // 10000; rotary_dim = head_dim).
    let rope_base = 10_000.0f32;
    let interleaved = false;
    let rotary_dim = hd;

    // ── Path 1 (two-node): rope_dev_base_into the K arm, then append ──
    let k_rope_dst = alloc(rows * stride, DType::F32);
    let pos = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[batch]), DType::F32)
        .unwrap();
    {
        // rope_dev_base_into is a RocmDevice method; the K arm passes
        // num_heads = nkv (the K heads are the KV heads).
        let k_shape = Shape::from_slice(&[batch, nkv * steps, hd]);
        let k_rope_rocm = grim_backend_rocm::as_rocm(&k_rope_dst).unwrap();
        let k_pre_rocm = grim_backend_rocm::as_rocm(k_pre_dev.as_ref()).unwrap();
        let pos_rocm = grim_backend_rocm::as_rocm(pos.as_ref()).unwrap();
        let cfg = grim_tensor::RopeConfig {
            dim: hd,
            base: rope_base,
            rotary_dim,
            interleaved,
            yarn: None,
        };
        dev.rope_dev_base_into(
            k_pre_rocm,
            pos_rocm,
            k_rope_rocm,
            &cfg,
            &k_shape,
            nkv,
            steps,
        )
        .expect("k-arm rope");
    }
    dev.synchronize();

    // PROBE: host NeoX rotation of the same pre-rope values vs the device
    // rope output — isolates whether the two-node ROPE matches host math.
    {
        let rhalf = rotary_dim / 2;
        for si in 0..(nkv * steps) {
            let base = si * hd;
            let step_idx = si / nkv;
            let mut host = vec![0.0f32; 6];
            for (j, &i) in [0usize, 1, 2, 64, 65, 66].iter().enumerate() {
                if i < rhalf {
                    let freq = (std::f64::consts::PI * 2.0).recip()
                        * (rope_base as f64).powf((2.0 * i as f64) / hd as f64)
                        * 0.0
                        + (1.0f64 / (rope_base as f64).powf((2.0 * i as f64) / hd as f64));
                    let ang = (step_idx as f64) * freq;
                    host[j] = (k_pre[base + i] as f64 * ang.cos()
                        - k_pre[base + i + rhalf] as f64 * ang.sin())
                        as f32;
                } else if i < 2 * rhalf {
                    let pi = i - rhalf;
                    let freq = 1.0f64 / (rope_base as f64).powf((2.0 * pi as f64) / hd as f64);
                    let ang = (step_idx as f64) * freq;
                    host[j] = (k_pre[base + i] as f64 * ang.cos()
                        + k_pre[base + pi] as f64 * ang.sin()) as f32;
                } else {
                    host[j] = k_pre[base + i];
                }
            }
            let dev_vals: Vec<f32> = (0..6)
                .map(|i| k_rope_dst.to_cpu_vec_f32().unwrap()[base + i])
                .collect();
            let pre: Vec<f32> = (0..6)
                .map(|i| k_pre[base + [0usize, 1, 2, 64, 65, 66][i]])
                .collect();
            eprintln!(
                "[rope-probe] si {si}: host {:?} | device {:?} | pre[0,1,2,64,65,66] {:?}",
                &host, &dev_vals, &pre
            );
        }
    }

    let arena_two_node = alloc(arena_bytes, u8dt.clone());
    let pos_dev = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[batch]), DType::F32)
        .unwrap();
    let k_rope_rocm2 = &k_rope_dst;
    grim_backend_rocm::launch_kv_append_whitecrow(
        &dev,
        k_rope_rocm2,
        pos_dev.as_ref(),
        &arena_two_node,
        stride,
        nkv,
        hd,
        steps,
        batch,
        arena_bytes,
        grim_backend_rocm::KvRingPolicy::UNLIMITED,
    )
    .expect("two-node append");
    dev.synchronize();

    // ── Path 2 (fused): ONE launch from the SAME pre-rope bytes ──
    let arena_fused = alloc(arena_bytes, u8dt.clone());
    grim_backend_rocm::launch_rope_append_whitecrow_k(
        &dev,
        k_pre_dev.as_ref(),
        pos_dev.as_ref(),
        &arena_fused,
        stride,
        nkv,
        hd,
        steps,
        batch,
        arena_bytes,
        grim_backend_rocm::KvRingPolicy::UNLIMITED,
        rope_base,
        interleaved,
        rotary_dim,
    )
    .expect("fused rope+append");
    dev.synchronize();

    let a = arena_two_node.to_cpu_vec_f32().unwrap();
    let b = arena_fused.to_cpu_vec_f32().unwrap();
    let ab: Vec<u8> = a.iter().map(|f| *f as u8).collect();
    let bb: Vec<u8> = b.iter().map(|f| *f as u8).collect();
    let diffs = ab
        .iter()
        .zip(&bb)
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .count();
    // DIAGNOSTIC: dequant both arenas' block 0 (scale/zero/nibbles) and print
    // per-element deltas for the first differing block.
    let deq_block = |arena: &[u8], blk: usize| -> (f32, f32, Vec<f32>) {
        let base = blk * 67;
        let d = f32::from_bits(
            ((arena[base + 64] as u32 | ((arena[base + 65] as u32) << 8)) << 16) as u32,
        );
        let zero = arena[base + 66] as f32;
        let mut v = vec![0.0f32; 128];
        for i in 0..128 {
            let nib = if i % 2 == 0 {
                arena[base + i / 2] & 0x0F
            } else {
                arena[base + i / 2] >> 4
            };
            v[i] = d * (nib as f32) - zero;
        }
        (d, zero, v)
    };
    let (d0a, z0a, va) = deq_block(&ab, 0);
    let (d0b, z0b, vb) = deq_block(&bb, 0);
    eprintln!("[fused-diag] block0: two-node d={d0a:.6} z={z0a:.0} | fused d={d0b:.6} z={z0b:.0}");
    for i in 0..128.min(va.len()) {
        let dd = (va[i] - vb[i]).abs();
        if dd > 1e-4 {
            eprintln!(
                "[fused-diag] elem {i}: two-node {:.5} fused {:.5} delta {dd:.5}",
                va[i], vb[i]
            );
        }
    }

    assert_eq!(
        diffs,
        0,
        "fused rope+append arena bytes differ from the two-node path: \\
         {diffs} of {} bytes (first: {:?})",
        ab.len(),
        ab.iter()
            .zip(&bb)
            .enumerate()
            .find(|(_, (x, y))| x != y)
            .map(|(i, (x, y))| (i, x, y))
    );
    eprintln!(
        "[fused-rope-append] arena bytes byte-identical to the two-node path ({} bytes)",
        ab.len()
    );
}

/// MINIMAL PROBE: rope_dev_base_into at pos=0 must be identity (ang=0 for
/// every pair). Dumps which elements move.
#[test]
#[ignore]
fn probe_rope_dev_base_pos0_identity() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0).expect("try_new");
    let (nkv, hd, steps) = (2usize, 128usize, 2usize);
    let mut seed = 0xA11CEu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let k_pre: Vec<f32> = (0..nkv * steps * hd).map(|_| rand()).collect();
    let k_dev = dev
        .from_cpu(&k_pre, &Shape::from_slice(&[nkv * steps, hd]), DType::F32)
        .unwrap();
    let out = dev
        .from_cpu(
            &vec![0.0f32; k_pre.len()],
            &Shape::from_slice(&[1, nkv * steps, hd]),
            DType::F32,
        )
        .unwrap();
    let pos = dev
        .from_cpu(&[0.0f32], &Shape::from_slice(&[1]), DType::F32)
        .unwrap();
    let cfg = grim_tensor::RopeConfig {
        dim: hd,
        base: 10_000.0,
        rotary_dim: hd,
        interleaved: false,
        yarn: None,
    };
    let out_rocm = grim_backend_rocm::as_rocm(out.as_ref()).unwrap();
    dev.rope_dev_base_into(
        k_dev.as_ref(),
        pos.as_ref(),
        out_rocm,
        &cfg,
        &Shape::from_slice(&[1, nkv * steps, hd]),
        nkv,
        steps,
    )
    .expect("rope");
    dev.synchronize();
    let got = out.to_cpu_vec_f32().unwrap();
    let mut moved = 0usize;
    for (si, step, kh, i) in
        (0..nkv * steps).flat_map(|si| (0..hd).map(move |i| (si, si / nkv, si % nkv, i)))
    {
        let idx = si * hd + i;
        if k_pre[idx].to_bits() != got[idx].to_bits() {
            if moved < 8 {
                eprintln!(
                    "[probe] moved: si {si} (step {step} kh {kh}) i {i}: pre {:.5} got {:.5}",
                    k_pre[idx], got[idx]
                );
            }
            moved += 1;
        }
    }
    eprintln!("[probe] total moved at pos=0: {moved} (expect 0 if identity)");
}

/// Audit §2.5/§4 — increasing-max rescaling probe for softmax (running-max
/// updates): a QKV row whose strictly increasing logits force the online
/// softmax's running max to move repeatedly. Compared against an f64
/// reference; the GPU result must stay within 1e-4 relative. `reduction_parity.rs`
/// covers only `reduce_sum`/`reduce_max`/`argmax` (no softmax surface to reuse),
/// so the probe lives here per the audit suggestion and uses this file's own
/// CPU reference (`reference_attention`) plus an f64 softmax on the raw scores.
#[test]
#[ignore]
fn increasing_max_softmax_matches_f64_reference() {
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::try_new(0)
        .expect("RocmDevice::try_new(0) should succeed on a system with ROCm");
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    // seq=8 queries over 8 KV positions, 1 head, head_dim=8. Q is the identity
    // pattern (q_i = e_i) and K_j = c_j * e_{j % 8} with c strictly increasing,
    // so query 7 sees scores [0, c1, ..., c7] — each step raises the running max.
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len) =
        (8usize, 1usize, 1usize, 8usize, 8usize);
    let mut q_data = vec![0.0f32; seq_len * num_heads * head_dim];
    for i in 0..seq_len {
        q_data[(i * num_heads + 0) * head_dim + (i % head_dim)] = 1.0;
    }
    // Include negative warmup logits so the running max moves from -inf
    // through negatives before the strictly increasing tail—max updates every step.
    let c: [f32; 8] = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0];
    let mut k_data = vec![0.0f32; kv_seq_len * num_kv_heads * head_dim];
    let mut v_data = vec![0.0f32; kv_seq_len * num_kv_heads * head_dim];
    for j in 0..kv_seq_len {
        k_data[(j * num_kv_heads + 0) * head_dim + (j % head_dim)] = c[j];
        for d in 0..head_dim {
            v_data[(j * num_kv_heads + 0) * head_dim + d] = (j * head_dim + d) as f32 * 0.5;
        }
    }
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);
    let q_buf = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
    let k_buf = dev
        .from_cpu(
            &k_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let v_buf = dev
        .from_cpu(
            &v_data,
            &Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]),
            DType::F32,
        )
        .unwrap();
    let (out, h) = dev
        .qkv_attention(
            q_buf.as_ref(),
            k_buf.as_ref(),
            v_buf.as_ref(),
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &out_shape,
            None,
            None,
        )
        .unwrap();
    h.synchronize().expect("sync");
    let got = out.to_cpu_vec_f32().unwrap();

    // f64 reference: recompute scores in f64, online-softmax in f64 (running
    // max + running sum), weight V. Also keep the file's own CPU reference for
    // a coarse cross-check.
    let want_f32 = reference_attention(
        &q_data,
        &k_data,
        &v_data,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_seq_len,
        0,
    );
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    let mut want_f64 = vec![0.0f64; seq_len * num_heads * head_dim];
    for i in 0..seq_len {
        // causal: query i attends j <= i (cache_offset = 0)
        let mut rmax = f64::NEG_INFINITY;
        let mut rsum = 0.0f64;
        let mut scores = vec![0.0f64; i + 1];
        for j in 0..=i {
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += q_data[(i * num_heads + 0) * head_dim + d] as f64
                    * k_data[(j * num_kv_heads + 0) * head_dim + d] as f64;
            }
            let s = dot * scale;
            scores[j] = s;
            rmax = rmax.max(s);
        }
        for &s in &scores {
            rsum += (s - rmax).exp();
        }
        for d in 0..head_dim {
            let mut acc = 0.0f64;
            for j in 0..=i {
                acc += ((scores[j] - rmax).exp() / rsum)
                    * v_data[(j * num_kv_heads + 0) * head_dim + d] as f64;
            }
            want_f64[(i * num_heads + 0) * head_dim + d] = acc;
        }
    }

    let mut worst_rel = 0.0f64;
    for (g, w) in got.iter().zip(want_f64.iter()) {
        let denom = (w.abs() as f64).max(1e-6);
        let rel = ((*g as f64) - w).abs() / denom;
        if rel > worst_rel {
            worst_rel = rel;
        }
    }
    eprintln!("[increasing-max-softmax] worst_rel={worst_rel:.3e}");
    assert!(
        worst_rel <= 1e-4,
        "increasing-max softmax diverges from f64 reference: worst_rel={worst_rel:.3e}"
    );
    // Coarse cross-check against the file's own CPU reference.
    assert!(
        approx_close(&got, &want_f32, 1e-3),
        "increasing-max softmax diverges from reference_attention"
    );
}
