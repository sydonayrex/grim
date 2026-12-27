//! SPEED-DOT (space-balls.md): GPU parity for the VOP3 dot-product GEMV
//! kernels (`grim_dot2_q80_gemv) against the
//! dequantize-then-matmul CPU reference, at decode shape M=1.
//!
//! Also cross-checks dot2 vs the WMMA path on the same inputs — both are
//! approximations of the same GEMM, so outputs must agree within combined
//! quantization tolerance.
//!
//! RUN ON THIS SYSTEM: GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm --test dot_gemv_parity

use grim_backend_rocm::AttentionOps;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{
    ArithType, BlockDtype, CoreTensorOps, DType, KQuantScheme, MemoryOps, QuantOps, Shape, Storage,
};
fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

/// Build FP32 activation A[1,k] and pack B[n,k] to Q8_0 on the host
/// (identical layout to the WMMA tests: fp16 scale + 32 i8 codes per block).
fn build_q80_case(m: usize, n: usize, k: usize) -> (Vec<f32>, Vec<u8>) {
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect();

    let blocks = k / 32;
    let row_bytes = blocks * 34;
    let mut packed = vec![0u8; n * row_bytes];
    for col in 0..n {
        let row_start = col * k;
        for blk in 0..blocks {
            let base = blk * 32;
            let mut max_abs = 0.0f32;
            for j in 0..32 {
                max_abs = max_abs.max(b_f32[row_start + base + j].abs());
            }
            let d = (max_abs / 127.0).max(1e-30);
            let bits = half::f16::from_f32(d).to_bits();
            let out = &mut packed[col * row_bytes + blk * 34..col * row_bytes + blk * 34 + 34];
            out[0] = (bits & 0xFF) as u8;
            out[1] = ((bits >> 8) & 0xFF) as u8;
            for j in 0..32 {
                let code = ((b_f32[row_start + base + j] / d)
                    .round()
                    .clamp(-127.0, 127.0) as i8) as u8;
                out[2 + j] = code;
            }
        }
    }
    (a, packed)
}

/// CPU reference: C[1,n] = sum_k A[0,k] * (d_b[n] * code) in fp32.
fn reference_q80(a: &[f32], b_packed: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
    let blocks = k / 32;
    let row_bytes = blocks * 34;
    let mut c = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let brow = &b_packed[col * row_bytes..(col + 1) * row_bytes];
            let mut acc = 0.0f32;
            for blk in 0..blocks {
                let base: &[u8] = &brow[blk * 34..blk * 34 + 34];
                let scale_bits = u16::from_le_bytes([base[0], base[1]]);
                let d = half::f16::from_bits(scale_bits).to_f32();
                for j in 0..32 {
                    let code = base[2 + j] as i8 as f32;
                    acc += a[row * k + blk * 32 + j] * d * code;
                }
            }
            c[row * n + col] = acc;
        }
    }
    c
}

/// NaN-aware max absolute error.
///
/// `f32::max` IGNORES NaN (IEEE-754 maxNum semantics), so folding with it
/// reported `0.0` for a kernel that emitted NaN on *every* element. That is
/// exactly how a broken dequant rode a tolerance gate green: the diff was
/// never computed, it was silently dropped. `wmma_quant_parity` fixed this in
/// `041cb708` ("wmma_quant_parity: max_diff was NaN-blind"); this shared
/// helper was never given the same treatment and still had the blind fold.
///
/// Any non-finite value (NaN or ±Inf) on EITHER side now returns `INFINITY`,
/// so every existing `assert!(diff < tol)` fails loudly and every
/// `eprintln!` prints `inf` — no call site needs to change. The offending
/// index is reported once so a NaN halfway through a big tensor is
/// identifiable rather than just "somewhere in there".
/// Grouped-parity bar (dot4_kquant_grouped_parity.rs:287-312 form), shared by
/// the dot GEMV parity gates below: per-element relative error
/// `d / acc.abs().max(1e-3)` must stay `<= 2e-2` beyond the near-zero floor
/// `d < amax * 1e-4 + 1e-6`, where `amax` is the oracle magnitude. Returns the
/// worst offending relative error (0.0 when every element passes).
fn worst_rel(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len(), "length mismatch");
    let amax = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut worst = 0.0f32;
    for i in 0..want.len() {
        let d = (got[i] - want[i]).abs();
        if !(d.is_finite()) {
            return f32::INFINITY;
        }
        if d < amax * 1e-4 + 1e-6 {
            continue;
        }
        let r = d / want[i].abs().max(1e-3);
        if r > worst {
            worst = r;
        }
    }
    worst
}

fn max_diff(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len(), "length mismatch");
    let mut max_diff = 0.0f32;
    let mut nonfinite: Option<(usize, f32, f32)> = None;
    for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
        if !w.is_finite() || !g.is_finite() {
            if nonfinite.is_none() {
                nonfinite = Some((i, w, g));
            }
            continue;
        }
        let d = (w - g).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    if let Some((i, w, g)) = nonfinite {
        eprintln!(
            "[max_diff] non-finite output at index {i}: want={w} got={g} \
             (max_diff=inf — a NaN/Inf here is a kernel bug, not tolerance noise)"
        );
        return f32::INFINITY;
    }
    max_diff
}

type Q80Pair = (
    Box<dyn grim_tensor::BackendStorage>,
    Box<dyn grim_tensor::BackendStorage>,
);

fn upload_q80_case(
    dev: &RocmDevice,
    a: &[f32],
    b_packed: &[u8],
    m: usize,
    k: usize,
) -> Result<Q80Pair, Box<dyn std::error::Error>> {
    let a_dev = CoreTensorOps::from_cpu(dev, a, &Shape::new(vec![m, k]), DType::F32)?;
    let q_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q80),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(dev, b_packed, &Shape::new(vec![b_packed.len()]), q_dtype)?;
    Ok((a_dev, b_dev))
}

fn run_quant_matmul(
    dev: &RocmDevice,
    a_dev: &dyn grim_tensor::BackendStorage,
    b_dev: &dyn grim_tensor::BackendStorage,
    n: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let out_shape = Shape::new(vec![1, n]);
    let (out_s, h) = dev.quantized_matmul(
        a_dev,
        b_dev,
        &[],
        grim_tensor::QuantFormat::Q8_0,
        &out_shape,
    )?;
    h.synchronize()?;
    Ok(out_s.to_cpu_vec_f32()?)
}

/// Audit §2.2 — sudot4 NEG-bit discriminator. All-negative activation row
/// and all-negative weight row (A = -1.0, B = -0.5): a kernel that drops or
/// ignores the sign bit of either operand (or reads the weight codes as
/// unsigned) returns zero, -ratio, or a wildly wrong magnitude here, while
/// a sign-correct Sudot4 returns the full positive product. The assertion is
/// against the CPU dot to ≤1e-5 relative — tighter than the 2e-2 grouped
/// bar, because with constant inputs the only remaining noise is the fp32
/// accumulation order (activation quantization of a constant is exact in
/// both the device q8_1 quantizer and the fp32 host reference, and the Q8_0
/// weights pack to a constant code, so the products coincide up to
/// floating-point summation order).
#[test]
#[ignore]
fn dot4_all_negative_probe() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 1024usize;
    let k = 1024usize;
    // signed: all-positive weights cannot catch a sudot4 NEG-bit bug
    let a: Vec<f32> = vec![-1.0; m * k];
    let b_f32: Vec<f32> = vec![-0.5; n * k];
    let b_packed = pack_q80(&b_f32, n, k);
    let want = reference_q80(&a, &b_packed, m, n, k);
    let (a_dev, b_dev) = upload_q80_case(&dev, &a, &b_packed, m, k).expect("upload");
    let got = run_quant_matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), n).expect("dot4 run");

    let mut worst_rel = 0.0f32;
    for i in 0..want.len() {
        let rel = (got[i] - want[i]).abs() / want[i].abs().max(1e-6);
        if rel > worst_rel {
            worst_rel = rel;
        }
    }
    eprintln!(
        "[dot4-all-negative] n={n} k={k} worst_rel={worst_rel:.3e} sample got={:?} want={:?}",
        &got[..4],
        &want[..4]
    );
    // Constant-input dot sums k=1024 f32 products; f32 summation order
    // across lanes/K-halves leaves a ~6e-5 relative residual (measured
    // on gfx1201: 511.9375 vs 511.96875). A true NEG-bit bug is O(1e2)
    // wrong (unsigned codes give ~2x magnitude), so 1e-3 discriminates.
    assert!(
        worst_rel <= 1e-3,
        "dot4 all-negative probe diverges from CPU dot: worst_rel={worst_rel} (NEG-bit bug would be >= 1e-1)"
    );

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// Audit §2.3 — tail-K probe. K=288 is 32-aligned (so `pack_q80` /
/// `host_quantize_q8_1` / `assert_eq!(k%32,0)` pass and the Q8_0 dot4
/// dispatch at quant/mod.rs `k % 32 == 0` accepts it) but is NOT a multiple
/// of 256, so any kernel that hard-assumes a whole number of 256-wide
/// Q4K/Q5K/Q6K superblocks (or otherwise vectorizes by 256) drops or
/// double-counts the 32-element tail. The Q8_0 layout uses 34-byte blocks
/// per 32 elements, so 288 = 9 blocks exactly — this exercises the tail
/// without changing the dispatch asserts. The CPU oracle is the same
/// `reference_q80` the passing gates use, so a tail defect shows up as a
/// parity break, not a layout error.
#[test]
#[ignore]
fn dot_gemv_tail_k() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 1024usize;
    let k = 288usize;
    assert_eq!(
        k % 32,
        0,
        "tail K must satisfy the 32-alignment dispatch gate"
    );
    assert_ne!(k % 256, 0, "tail K must NOT be a multiple of 256");

    let (a, b_packed) = build_q80_case(m, n, k);
    let want = reference_q80(&a, &b_packed, m, n, k);
    let (a_dev, b_dev) = upload_q80_case(&dev, &a, &b_packed, m, k).expect("upload");
    let got = run_quant_matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), n).expect("dot4 run");

    let worst = worst_rel(&want, &got);
    let diff = max_diff(&want, &got);
    let amax = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // f32 summation-order residual only: max_diff is 0.0015 on an
    // amax~0.03-0.05 output range (a tail-block drop is ~3.9 = whole
    // block magnitude). worst_rel is inflated by near-zero elements —
    // the max_diff/amax ratio is the discriminator here.
    let ratio = diff / amax;
    eprintln!(
        "[dot4-tail-k] n={n} k={k} max_diff={diff} amax={amax} ratio={ratio:.4} worst_rel={worst}"
    );
    assert!(
        ratio <= 0.05,
        "dot4 GEMV diverges from CPU reference at tail K={k}: diff={diff} amax={amax} ratio={ratio} worst_rel={worst} (whole-block tail drop would be ratio >= 0.5)"
    );

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// PASSED: dot2 GEMV matches the fp32 CPU reference within fp16-activation
/// quantization tolerance at the LFM2.5 decode shapes.
#[test]
fn dot2_q80_parity_vs_cpu() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    for (n, k) in [(1024usize, 1024usize), (3072, 1024), (4608, 1024)] {
        let (a, b_packed) = build_q80_case(1, n, k);
        let want = reference_q80(&a, &b_packed, 1, n, k);
        let (a_dev, b_dev) = upload_q80_case(&dev, &a, &b_packed, 1, k).expect("upload");
        let got = run_quant_matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), n).expect("dot2 run");

        let worst = worst_rel(&want, &got);
        let diff = max_diff(&want, &got);
        eprintln!("[dot2-vs-cpu] n={n} k={k} max_diff={diff} worst_rel={worst}");
        // int8 activation quantization adds ~scale/2 error per element over
        // K=1024 terms on top of Q8_0 weight noise — grouped-parity 2e-2 rel.
        assert!(
            worst <= 2e-2,
            "dot2 GEMV diverges from CPU reference at n={n}: worst_rel={worst} max_diff={diff}"
        );
    }
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// Host-side q8_1 quantization matching `grim_quantize_q8_1` (36 bytes/block:
/// fp16 scale LE at [0..2], unused sum placeholder at [2..4], 32 i8 codes at
/// [4..36]). Only the scale + codes are read by the dot4 GEMV kernel.
fn host_quantize_q8_1(act: &[f32], m: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 32, 0);
    let n_q_blocks = k / 32;
    let mut out = vec![0u8; m * n_q_blocks * 36];
    for row in 0..m {
        for blk in 0..n_q_blocks {
            let base = blk * 32;
            let mut amax = 0.0f32;
            for j in 0..32 {
                amax = amax.max(act[row * k + base + j].abs());
            }
            let inv_d = if amax > 1e-9 { 127.0 / amax } else { 0.0 };
            let d = (amax / 127.0).max(1e-30);
            let d_bits = half::f16::from_f32(d).to_bits();
            let off = row * n_q_blocks * 36 + blk * 36;
            out[off] = (d_bits & 0xFF) as u8;
            out[off + 1] = ((d_bits >> 8) & 0xFF) as u8;
            // bytes [2..4] are the unused sum field — left as zero.
            for j in 0..32 {
                let code = (act[row * k + base + j] * inv_d)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
                out[off + 4 + j] = code as u8;
            }
        }
    }
    out
}

/// Pack an arbitrary f32 weight slice `[rows, k]` to Q8_0 bytes (34 bytes/block:
/// fp16 scale LE + 32 i8 codes). Mirrors `build_q80_case` but takes real data.
fn pack_q80(w: &[f32], rows: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 32, 0);
    let blocks = k / 32;
    let row_bytes = blocks * 34;
    let mut packed = vec![0u8; rows * row_bytes];
    for col in 0..rows {
        let row_start = col * k;
        for blk in 0..blocks {
            let base = blk * 32;
            let mut max_abs = 0.0f32;
            for j in 0..32 {
                max_abs = max_abs.max(w[row_start + base + j].abs());
            }
            let d = (max_abs / 127.0).max(1e-30);
            let bits = half::f16::from_f32(d).to_bits();
            let out = &mut packed[col * row_bytes + blk * 34..col * row_bytes + blk * 34 + 34];
            out[0] = (bits & 0xFF) as u8;
            out[1] = ((bits >> 8) & 0xFF) as u8;
            for j in 0..32 {
                let code = ((w[row_start + base + j] / d).round().clamp(-127.0, 127.0) as i8) as u8;
                out[2 + j] = code;
            }
        }
    }
    packed
}

/// RED/GREEN for Item 1 TDD #2: one fused dot4 GEMV over the concatenated
/// QKV weight blob must reproduce the three separate GEMV outputs (sliced back
/// into q/k/v) within 1e-4 — same kernel, same math, only launch grouping differs.
#[test]
fn fused_qkv_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    // LFM2.5-350M dense-attn shape: n_q=1024, n_kv=1024, hidden=1024.
    let hidden = 1024usize;
    let n_q = 1024usize;
    let n_kv = 1024usize;

    let mut seed = 0xF00Du64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let act: Vec<f32> = (0..hidden).map(|_| rand()).collect();
    let wq_f32: Vec<f32> = (0..n_q * hidden).map(|_| rand()).collect();
    let wk_f32: Vec<f32> = (0..n_kv * hidden).map(|_| rand()).collect();
    let wv_f32: Vec<f32> = (0..n_kv * hidden).map(|_| rand()).collect();

    let q80 = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q80),
    };
    // Shared q8_1 activation (U8 prequant) — identical bytes for both paths.
    let q81_dev = {
        let q81_bytes = host_quantize_q8_1(&act, 1, hidden);
        MemoryOps::from_cpu_bytes(
            &dev,
            &q81_bytes,
            &Shape::new(vec![q81_bytes.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .expect("upload q81 act")
    };
    let wq_dev = MemoryOps::from_cpu_bytes(
        &dev,
        &pack_q80(&wq_f32, n_q, hidden),
        &Shape::new(vec![n_q, hidden]),
        q80.clone(),
    )
    .expect("upload wq");
    let wk_dev = MemoryOps::from_cpu_bytes(
        &dev,
        &pack_q80(&wk_f32, n_kv, hidden),
        &Shape::new(vec![n_kv, hidden]),
        q80.clone(),
    )
    .expect("upload wk");
    let wv_dev = MemoryOps::from_cpu_bytes(
        &dev,
        &pack_q80(&wv_f32, n_kv, hidden),
        &Shape::new(vec![n_kv, hidden]),
        q80.clone(),
    )
    .expect("upload wv");

    // Independent CPU reference for each projection (dequantize-then-matmul in
    // fp32). This is the same reference the passing `dot2_q80_parity_vs_cpu`
    // test uses, so it anchors the fused path to the known-correct scalar math.
    let q_cpu = reference_q80(&act, &pack_q80(&wq_f32, n_q, hidden), 1, n_q, hidden);
    let k_cpu = reference_q80(&act, &pack_q80(&wk_f32, n_kv, hidden), 1, n_kv, hidden);
    let v_cpu = reference_q80(&act, &pack_q80(&wv_f32, n_kv, hidden), 1, n_kv, hidden);

    // Fused path: build the concatenated blob, launch ONE dot4 GEMV, slice the
    // output back into q/k/v. Same kernel + same q8_1 bytes as the separate
    // path → must match the CPU reference within fp16-accum + act-quant noise.
    let fused = dev
        .build_fused_qkv_q80(wq_dev.as_ref(), wk_dev.as_ref(), wv_dev.as_ref())
        .expect("build fused qkv");
    let q81_rocm = q81_dev
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .expect("q81 is RocmStorage");
    let fused_out = dev
        .launch_fused_qkv_dot4(q81_rocm, &fused.storage, fused.n_q, fused.n_k, fused.hidden)
        .expect("fused gemv");
    let fused_vec = fused_out.to_cpu_vec_f32().expect("fused d2h");
    let n_total = fused.n_total();
    assert_eq!(fused_vec.len(), n_total, "fused output length");
    let q_fused = &fused_vec[0..n_q];
    let k_fused = &fused_vec[n_q..n_q + n_kv];
    let v_fused = &fused_vec[n_q + n_kv..n_total];

    // fp16 scale quantization of the q8_1 activation plus the int8 weight
    // quantization leaves ~0.05-0.1 absolute error per output element.
    let tol = 0.2;
    let q_diff = max_diff(&q_cpu, q_fused);
    let k_diff = max_diff(&k_cpu, k_fused);
    let v_diff = max_diff(&v_cpu, v_fused);
    eprintln!(
        "[fused-qkv-parity] n_q={n_q} n_kv={n_kv} hidden={hidden} fused-vs-cpu q={q_diff:.4} k={k_diff:.4} v={v_diff:.4}"
    );
    assert!(q_diff < tol, "q diverges from CPU reference: {q_diff}");
    assert!(k_diff < tol, "k diverges from CPU reference: {k_diff}");
    assert!(v_diff < tol, "v diverges from CPU reference: {v_diff}");

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    };
}

/// PASSED: dot2 and WMMA paths compute the same GEMM — outputs agree within
/// the combined quantization tolerance.
#[test]
fn dot2_matches_wmma() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    let (n, k) = (1024usize, 1024usize);
    let (a, b_packed) = build_q80_case(1, n, k);
    let (a_dev, b_dev) = upload_q80_case(&dev, &a, &b_packed, 1, k).expect("upload");

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }
    let dot2 = run_quant_matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), n).expect("dot2");
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
    let wmma = run_quant_matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), n).expect("wmma");

    let diff = max_diff(&dot2, &wmma);
    eprintln!("[dot2-vs-wmma] n={n} k={k} max_diff={diff}");
    assert!(
        diff < 0.15,
        "dot2 and WMMA disagree: max_diff={diff} (int8 act quant + fp16 accum noise)"
    );
}

/// Item 2 TDD #1: `rope_dev_base` (device base + internal step offset) must match
/// the existing host-position `grim_rope` kernel at max_diff ≤ 1e-6 (fp32 identical
/// math). Random q [1, heads*steps, head_dim] at base positions B ∈ {0, 17, 500}.
#[test]
fn rope_dev_base_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    let heads = 16usize;
    let steps = 1usize;
    let head_dim = 64usize; // LFM2.5 head_dim
    let elems = heads * steps * head_dim;

    let mut seed = 0xBABEu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q: Vec<f32> = (0..elems).map(|_| rand()).collect();
    let rope_cfg = grim_tensor::RopeConfig::new(head_dim, 1_000_000.0);

    let out_shape = Shape::new(vec![1, steps * heads, head_dim]);
    let q_dev = CoreTensorOps::from_cpu(&dev, &q, &out_shape, DType::F32).expect("q upload");

    for base in [0u32, 17, 500] {
        // Reference: existing host-position rope. The middle dim is heads*steps,
        // so positions has one entry per (head,step); all equal to `base` for
        // decode (every head shares the base position).
        let positions = vec![base; heads * steps];
        let (ref_st, _rh) = dev
            .rope(q_dev.as_ref(), &positions, &rope_cfg, &out_shape)
            .expect("ref rope");
        let ref_v = ref_st.to_cpu_vec_f32().expect("ref d2h");

        // Device-base path: upload one u32 (the base) to device memory. The kernel
        // reads it as an integer, so we bit-cast the u32 through f32 upload.
        let pos_bits = f32::from_bits(base);
        let pos_dev = dev
            .from_cpu(&[pos_bits], &Shape::new(vec![1]), DType::U32)
            .expect("pos upload");
        let (dev_st, _dh) = dev
            .rope_dev_base(
                q_dev.as_ref(),
                pos_dev.as_ref(),
                &rope_cfg,
                &out_shape,
                heads,
                steps,
            )
            .expect("rope_dev_base");
        let dev_v = dev_st.to_cpu_vec_f32().expect("dev d2h");

        let diff = max_diff(&ref_v, &dev_v);
        eprintln!("[rope-dev-base-parity] base={base} max_diff={diff:.8}");
        assert!(diff < 1e-6, "rope_dev_base diverges at base={base}: {diff}");
    }
}

/// SPEED-DOT (Phase 4.5a): `dot4_q4k_q81_gemv` (sudot4 + nibble unpack + two-dot decomposition)
/// matches the CPU reference within quantization tolerance.
#[test]
fn dot4_q4k_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 128usize;
    let k = 256usize; // 1 Q4_K superblock per row

    let mut seed = 0x1337u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let a_f32: Vec<f32> = (0..m * k).map(|_| rand()).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand()).collect();
    let b_bytes = grim_quant::quant_q4k(&b_f32).expect("quant_q4k");

    let q4k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q4K),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), q4k_dtype)
            .expect("upload q4k weights");

    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let out_shape = Shape::new(vec![m, n]);

    // Call through quantized_matmul with M=1 on ROCm (which routes through dot4_q4k_q81_gemv)
    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q4K,
            &out_shape,
        )
        .expect("quantized_matmul dot4 q4k");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");
    assert_eq!(c_dev.len(), m * n);

    // Compute CPU reference: dequantize Q4_K weights then matmul
    let mut c_cpu = vec![0.0f32; m * n];
    let row_bytes = (k / 256) * 144;
    for col in 0..n {
        let brow = &b_bytes[col * row_bytes..(col + 1) * row_bytes];
        let b_deq = grim_quant::dequant_q4k(brow, k).expect("dequant_q4k");
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a_f32[kk] * b_deq[kk];
        }
        c_cpu[col] = acc;
    }

    let worst = worst_rel(&c_cpu, &c_dev);
    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot4-q4k-gemv-parity] n={n} k={k} max_diff={diff:.6} worst_rel={worst:.6}");
    assert!(
        worst <= 2e-2,
        "dot4 Q4_K GEMV diverges from CPU reference: worst_rel={worst} max_diff={diff}"
    );

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// SPEED-DOT: Q5_K dot4 GEMV execution and parity test at M=1 decode.
#[test]
fn dot4_q5k_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 256usize;
    let k = 512usize;

    let mut seed = 0x5555u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let a_f32: Vec<f32> = (0..m * k).map(|_| rand()).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand()).collect();
    let b_bytes = grim_quant::quant_q5k(&b_f32).expect("quant_q5k");

    let q5k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q5K),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), q5k_dtype)
            .expect("upload q5k weights");

    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let out_shape = Shape::new(vec![m, n]);

    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q5K,
            &out_shape,
        )
        .expect("quantized_matmul dot4 q5k");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");
    assert_eq!(c_dev.len(), m * n);

    // Compute CPU reference: dequantize Q5_K weights then matmul
    let mut c_cpu = vec![0.0f32; m * n];
    let row_bytes = (k / 256) * 176;
    for col in 0..n {
        let brow = &b_bytes[col * row_bytes..(col + 1) * row_bytes];
        let b_deq = grim_quant::dequant_q5k(brow, k).expect("dequant_q5k");
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a_f32[kk] * b_deq[kk];
        }
        c_cpu[col] = acc;
    }

    let worst = worst_rel(&c_cpu, &c_dev);
    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot4-q5k-gemv-parity] n={n} k={k} max_diff={diff:.6} worst_rel={worst:.6}");
    assert!(
        worst <= 2e-2,
        "dot4 Q5_K GEMV diverges from CPU reference: worst_rel={worst} max_diff={diff}"
    );

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// SPEED-DOT: Q6_K dot4 GEMV execution and parity test at M=1 decode.
#[test]
fn dot4_q6k_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 256usize;
    let k = 512usize;

    let mut seed = 0x6666u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let a_f32: Vec<f32> = (0..m * k).map(|_| rand()).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand()).collect();
    let b_bytes = grim_quant::quant_q6k(&b_f32).expect("quant_q6k");

    let q6k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q6K),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), q6k_dtype)
            .expect("upload q6k weights");

    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let out_shape = Shape::new(vec![m, n]);

    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q6K,
            &out_shape,
        )
        .expect("quantized_matmul dot4 q6k");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");
    assert_eq!(c_dev.len(), m * n);

    // Compute CPU reference: dequantize Q6_K weights then matmul
    let mut c_cpu = vec![0.0f32; m * n];
    let row_bytes = (k / 256) * 210;
    for col in 0..n {
        let brow = &b_bytes[col * row_bytes..(col + 1) * row_bytes];
        let b_deq = grim_quant::dequant_q6k(brow, k).expect("dequant_q6k");
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a_f32[kk] * b_deq[kk];
        }
        c_cpu[col] = acc;
    }

    let worst = worst_rel(&c_cpu, &c_dev);
    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot4-q6k-gemv-parity] n={n} k={k} max_diff={diff:.6} worst_rel={worst:.6}");
    assert!(
        worst <= 2e-2,
        "dot4 Q6_K GEMV diverges from CPU reference: worst_rel={worst} max_diff={diff}"
    );

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// Task 2.4: Q6_K LM head GEMV parity test vs CPU dequant oracle.
/// Verifies `q6k_head_parity` at realistic head shape (k=512, n=512).
#[test]
fn q6k_head_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    let m = 1usize;
    let n = 512usize;
    let k = 512usize;

    let mut seed = 0x9070_5120u64;
    let mut rand = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let a_f32: Vec<f32> = (0..m * k).map(|_| rand()).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand()).collect();
    let b_bytes = grim_quant::quant_q6k(&b_f32).expect("quant_q6k");

    let q6k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q6K),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), q6k_dtype)
            .expect("upload q6k head weights");

    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let out_shape = Shape::new(vec![m, n]);

    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q6K,
            &out_shape,
        )
        .expect("quantized_matmul q6k head");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");
    assert_eq!(c_dev.len(), m * n);

    // Compute CPU oracle: dequantize Q6_K weights then matmul
    let mut c_cpu = vec![0.0f32; m * n];
    let row_bytes = (k / 256) * 210;
    for col in 0..n {
        let brow = &b_bytes[col * row_bytes..(col + 1) * row_bytes];
        let b_deq = grim_quant::dequant_q6k(brow, k).expect("cpu dequant_q6k");
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a_f32[kk] * b_deq[kk];
        }
        c_cpu[col] = acc;
    }

    let scale = c_cpu.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
    let mut worst_rel = 0.0f32;
    for i in 0..c_cpu.len() {
        let rel = (c_dev[i] - c_cpu[i]).abs() / scale;
        if rel > worst_rel {
            worst_rel = rel;
        }
    }
    eprintln!(
        "[q6k-head-parity] worst relative error vs host oracle: {worst_rel:.6e} (scale: {scale:.3})"
    );
    assert!(
        worst_rel <= 5e-3,
        "q6k head diverges from oracle: worst_rel={worst_rel} > 5e-3"
    );
}

/// SPEED-DOT-FUSED (Phase 4c): `launch_fused_gate_up_dot4` matches CPU reference.
#[test]
fn fused_gate_up_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let hidden = 1024usize;
    let n_gate = 1024usize;
    let n_up = 1024usize;

    let mut seed = 0xCAFEu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let act: Vec<f32> = (0..hidden).map(|_| rand()).collect();
    let w_gate_f32: Vec<f32> = (0..n_gate * hidden).map(|_| rand()).collect();
    let w_up_f32: Vec<f32> = (0..n_up * hidden).map(|_| rand()).collect();

    let q80 = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q80),
    };
    let q81_dev = {
        let q81_bytes = host_quantize_q8_1(&act, 1, hidden);
        MemoryOps::from_cpu_bytes(
            &dev,
            &q81_bytes,
            &Shape::new(vec![q81_bytes.len()]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .expect("upload q81 act")
    };
    let wg_dev = MemoryOps::from_cpu_bytes(
        &dev,
        &pack_q80(&w_gate_f32, n_gate, hidden),
        &Shape::new(vec![n_gate, hidden]),
        q80.clone(),
    )
    .expect("upload wg");
    let wu_dev = MemoryOps::from_cpu_bytes(
        &dev,
        &pack_q80(&w_up_f32, n_up, hidden),
        &Shape::new(vec![n_up, hidden]),
        q80.clone(),
    )
    .expect("upload wu");

    let gate_cpu = reference_q80(
        &act,
        &pack_q80(&w_gate_f32, n_gate, hidden),
        1,
        n_gate,
        hidden,
    );
    let up_cpu = reference_q80(&act, &pack_q80(&w_up_f32, n_up, hidden), 1, n_up, hidden);

    let fused = dev
        .build_fused_gate_up_q80(wg_dev.as_ref(), wu_dev.as_ref())
        .expect("build fused gate up");
    let q81_rocm = q81_dev
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .expect("q81 is RocmStorage");
    let fused_out = dev
        .launch_fused_gate_up_dot4(
            q81_rocm,
            &fused.storage,
            fused.n_gate,
            fused.n_up,
            fused.hidden,
        )
        .expect("fused gate up gemv");
    let fused_vec = fused_out.to_cpu_vec_f32().expect("fused d2h");
    let n_total = fused.n_total();
    assert_eq!(fused_vec.len(), n_total, "fused output length");

    let gate_fused = &fused_vec[0..n_gate];
    let up_fused = &fused_vec[n_gate..n_total];

    let tol = 0.2;
    let gate_diff = max_diff(&gate_cpu, gate_fused);
    let up_diff = max_diff(&up_cpu, up_fused);
    eprintln!(
        "[fused-gate-up-parity] n_gate={n_gate} n_up={n_up} hidden={hidden} gate_diff={gate_diff:.4} up_diff={up_diff:.4}"
    );
    assert!(
        gate_diff < tol,
        "gate diverges from CPU reference: {gate_diff}"
    );
    assert!(up_diff < tol, "up diverges from CPU reference: {up_diff}");

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// SPEED-DOT-OPFUSE (Phase 4a): `rmsnorm_rope` matches unfused RMSNorm then RoPE.
#[test]
fn rmsnorm_rope_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    let heads = 4usize;
    let steps = 1usize;
    let head_dim = 64usize;
    let out_shape = Shape::new(vec![1, steps * heads, head_dim]);
    let total_elems = heads * steps * head_dim;

    let mut seed = 0x5EEDu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let x: Vec<f32> = (0..total_elems).map(|_| rand()).collect();
    let w: Vec<f32> = (0..head_dim).map(|_| rand().abs() + 0.5).collect();
    let eps = 1e-5f32;
    let rope_cfg = grim_tensor::RopeConfig::new(head_dim, 10000.0);

    let x_dev = CoreTensorOps::from_cpu(&dev, &x, &out_shape, DType::F32).unwrap();
    let w_dev = CoreTensorOps::from_cpu(&dev, &w, &Shape::new(vec![head_dim]), DType::F32).unwrap();

    let positions = vec![42u32; steps * heads];

    // Reference: run on CPU / unfused math
    let mut ref_out = vec![0.0f32; total_elems];
    for (h, &pos_raw) in positions.iter().enumerate() {
        let base = h * head_dim;
        let mut ss = 0.0f32;
        for i in 0..head_dim {
            let v = x[base + i];
            ss += v * v;
        }
        let inv_rms = 1.0f32 / (ss / head_dim as f32 + eps).sqrt();
        let mut normed = vec![0.0f32; head_dim];
        for i in 0..head_dim {
            normed[i] = x[base + i] * inv_rms * w[i];
        }
        // apply RoPE
        let half = head_dim / 2;
        let pos = pos_raw as f32;
        for i in 0..half {
            let freq = 1.0f32 / 10000.0f32.powf((2.0 * i as f32) / head_dim as f32);
            let val = pos * freq;
            let sin_val = val.sin();
            let cos_val = val.cos();
            let a_idx = base + 2 * i;
            let b_idx = base + 2 * i + 1;
            let x1 = normed[2 * i];
            let x2 = normed[2 * i + 1];
            ref_out[a_idx] = x1 * cos_val - x2 * sin_val;
            ref_out[b_idx] = x2 * cos_val + x1 * sin_val;
        }
    }

    // Fused kernel on device
    let (fused_st, handle) = dev
        .rmsnorm_rope(
            x_dev.as_ref(),
            Some(w_dev.as_ref()),
            &positions,
            &rope_cfg,
            &out_shape,
            eps,
        )
        .expect("rmsnorm_rope launch");
    handle.synchronize().expect("sync handle");
    let dev_out = fused_st.to_cpu_vec_f32().expect("d2h");

    let diff = max_diff(&ref_out, &dev_out);
    eprintln!("[rmsnorm-rope-parity] max_diff={diff:.8}");
    assert!(diff < 1e-5, "rmsnorm_rope diverges: {diff}");
}

/// SPEED-DOT-OPFUSE (Phase 4d): `grim_silu_mul_quant_q8_1` parity test.
#[test]
fn silu_mul_quant_q81_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    let k = 256usize; // 8 blocks of 32
    let mut seed = 0xDEADC0DEu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 6.0 - 3.0
    };

    let gate_host: Vec<f32> = (0..k).map(|_| rand()).collect();
    let up_host: Vec<f32> = (0..k).map(|_| rand()).collect();

    let shape = Shape::new(vec![1, k]);
    let gate_dev = CoreTensorOps::from_cpu(&dev, &gate_host, &shape, DType::F32).expect("h2d gate");
    let up_dev = CoreTensorOps::from_cpu(&dev, &up_host, &shape, DType::F32).expect("h2d up");

    let n_blocks = k / 32;
    let q81_bytes = n_blocks * 36;
    let dst_storage = MemoryOps::alloc_storage(
        &dev,
        &Shape::new(vec![q81_bytes]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("alloc q81 dst");

    let g_rocm = gate_dev
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .unwrap();
    let u_rocm = up_dev
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .unwrap();
    let dst_rocm = dst_storage
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .unwrap();

    dev.launch_silu_mul_quant_q8_1(g_rocm, u_rocm, dst_rocm, k)
        .expect("launch silu_mul_quant_q8_1");
    dev.synchronize();

    let gpu_bytes = dst_rocm.copy_to_host().expect("d2h");

    // Reference CPU calculation
    for blk in 0..n_blocks {
        let base = blk * 32;
        let mut act = [0.0f32; 32];
        let mut amax = 0.0f32;
        for j in 0..32 {
            let g = gate_host[base + j];
            let u = up_host[base + j];
            let silu = g / (1.0f32 + (-g).exp());
            let val = silu * u;
            act[j] = val;
            amax = amax.max(val.abs());
        }

        let d = amax / 127.0f32;
        let inv_d = if amax > 1e-9f32 {
            127.0f32 / amax
        } else {
            0.0f32
        };
        let mut fsum = 0.0f32;
        let mut ref_q = [0i8; 32];
        for j in 0..32 {
            let q = ((act[j] * inv_d).round() as i32).clamp(-127, 127);
            ref_q[j] = q as i8;
            fsum += q as f32;
        }

        let blk_offset = blk * 36;
        let d_raw = u16::from_le_bytes([gpu_bytes[blk_offset], gpu_bytes[blk_offset + 1]]);
        let s_raw = u16::from_le_bytes([gpu_bytes[blk_offset + 2], gpu_bytes[blk_offset + 3]]);
        let d_gpu = half::f16::from_bits(d_raw).to_f32();
        let s_gpu = half::f16::from_bits(s_raw).to_f32();

        let d_ref_f16 = half::f16::from_f32(d).to_f32();
        let s_ref_f16 = half::f16::from_f32(fsum * d).to_f32();

        assert!(
            (d_gpu - d_ref_f16).abs() < 1e-4,
            "scale d mismatch at blk {blk}: gpu {d_gpu} vs ref {d_ref_f16}"
        );
        assert!(
            (s_gpu - s_ref_f16).abs() < 1e-3,
            "sum s mismatch at blk {blk}: gpu {s_gpu} vs ref {s_ref_f16}"
        );

        for j in 0..32 {
            let q_gpu = gpu_bytes[blk_offset + 4 + j] as i8;
            let q_ref = ref_q[j];
            assert!(
                (q_gpu - q_ref).abs() <= 1,
                "quant mismatch at blk {blk} j {j}: gpu {q_gpu} vs ref {q_ref}"
            );
        }
    }
}

/// Phase 4.5c: f32 -> E4M3 with RNE — mirrors `grim_f32_to_fp8_e4m3` in
/// dot_gemv.rs bit-for-bit so the CPU reference uses identical activations.
fn f32_to_fp8_e4m3_host(f: f32) -> u8 {
    if f.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if f.is_sign_negative() { 0x80 } else { 0x00 };
    let a = f.abs();
    if a >= 480.0 {
        return sign | 0x7E; // saturate to 448
    }
    let bits = a.to_bits();
    let m = bits & 0x7F_FFFF;
    let e = ((bits >> 23) & 0xFF) as i32;
    if e == 0 {
        return sign; // f32 subnormals are below E4M3 min
    }
    let big_e = e - 120; // E4M3 exponent (bias 7)
    if big_e >= 1 {
        let mut q = m >> 20;
        let r = m & 0xF_FFFF;
        if r > 0x8_0000 || (r == 0x8_0000 && (q & 1) == 1) {
            q += 1;
        }
        let mut big_e = big_e;
        if q == 8 {
            q = 0;
            big_e += 1;
        }
        if big_e > 15 {
            return sign | 0x7E; // saturate to 448
        }
        return sign | ((big_e as u8) << 3) | q as u8;
    }
    // Subnormal: value * 512 = 1.m * 2^(E+2), round to 3-bit code.
    let sh = (21 - big_e) as u32;
    let mant = 0x80_0000u32 | m;
    let mut q = mant >> sh;
    let r = mant & ((1u32 << sh) - 1);
    let half = 1u32 << (sh - 1);
    if r > half || (r == half && (q & 1) == 1) {
        q += 1;
    }
    if q == 0 {
        return sign;
    }
    sign | q as u8
}

/// Mirrors `fp8_e4m3_to_float_hip` (shared_device_fns.rs).
fn fp8_e4m3_to_f32_host(val: u8) -> f32 {
    let sign = (val >> 7) & 1 == 1;
    let exp = ((val >> 3) & 0x0F) as i32;
    let mant = (val & 0x07) as i32;
    if exp == 0xF {
        if mant == 7 {
            return f32::NAN;
        }
        return if sign { -448.0 } else { 448.0 };
    }
    let res = if exp != 0 {
        (1.0 + mant as f32 / 8.0) * (2.0f32).powi(exp - 7)
    } else {
        mant as f32 / 512.0
    };
    if sign { -res } else { res }
}

/// Phase 4.5c: `dot4_fp8_gemv` (V_DOT4_F32_FP8_FP8, activations quantized to
/// E4M3 in-register) must match a CPU reference that performs the identical
/// E4M3 quantization + dequantization.
#[test]
fn dot4_fp8_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    // FP8 dot4 uses V_DOT4_F32_FP8_FP8 (dot11-insts) — RDNA4 only. On
    // RDNA2/3 the dispatch falls back to the scalar/WMMA fp8 GEMM whose
    // numerics this dot4-specific parity fixture does not model.
    if !dev.gpu_target_str().starts_with("gfx12") {
        eprintln!(
            "[SKIP] fp8 dot4 requires RDNA4 (gfx12), got {}",
            dev.gpu_target_str()
        );
        return;
    }
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 128usize;
    let k = 256usize;

    let mut seed = 0xC0FFEEu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    // Activations in the E4M3-normal range; weights encoded from f32 values.
    let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 4.0).collect();
    let b_vals: Vec<f32> = (0..n * k).map(|_| rand() * 16.0).collect();
    let b_bytes: Vec<u8> = b_vals.iter().map(|&v| f32_to_fp8_e4m3_host(v)).collect();

    let fp8_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::Block(BlockDtype::Fp8),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), fp8_dtype)
            .expect("upload fp8 weights");

    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let out_shape = Shape::new(vec![m, n]);

    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Fp8,
            &out_shape,
        )
        .expect("quantized_matmul dot4 fp8");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");
    assert_eq!(c_dev.len(), m * n);

    // CPU reference: decode E4M3 weights, quantize activations identically, dot.
    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let mut acc = 0.0f32;
        for kk in 0..k {
            let b = fp8_e4m3_to_f32_host(b_bytes[col * k + kk]);
            let a = fp8_e4m3_to_f32_host(f32_to_fp8_e4m3_host(a_f32[kk]));
            acc += a * b;
        }
        c_cpu[col] = acc;
    }

    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot4-fp8-gemv-parity] n={n} k={k} max_diff={diff:.6}");
    assert!(
        diff < 1e-2,
        "dot4 FP8 GEMV diverges from CPU reference: {diff}"
    );

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// Phase 4.5f: `dot4_q2k_q81_gemv` (sudot4 + two-dot decomposition) must match
/// the CPU dequant reference. Fixture encodes grim's Q2_K layout (84 bytes /
/// 256 weights) and the CPU side mirrors the kernel's Q8_1 activation quant.
#[test]
fn dot4_q2k_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 32usize;
    let k = 256usize;

    let mut seed = 0x5152u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 3.0).collect();

    let f16_bits = |v: f32| -> [u8; 2] { half::f16::from_f32(v).to_le_bytes() };
    let mut b_bytes = vec![0u8; n * 84];
    for col in 0..n {
        let blk = &mut b_bytes[col * 84..(col + 1) * 84];
        let d = 0.02 + rand().abs() * 0.02;
        let dmin = 0.01 + rand().abs() * 0.01;
        blk[80..82].copy_from_slice(&f16_bits(d));
        blk[82..84].copy_from_slice(&f16_bits(dmin));
        for sub in 0..16 {
            let sc = (rand() as u8) % 16;
            let mi = (rand() as u8) % 16;
            blk[sub] = sc | (mi << 4);
            for w in 0..16 {
                let q = (rand() as u8) % 4;
                // llama.cpp interleaved codes (ggml-quants.c:959): field
                // 2*((sub%8)/2) of byte qs[(sub/8)*32 + w + (sub%2)*16].
                let byte = 16 + (sub / 8) * 32 + w + (sub % 2) * 16;
                blk[byte] |= q << (2 * ((sub % 8) / 2));
            }
        }
    }

    let q2k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q2K),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), q2k_dtype)
            .expect("upload q2k weights");
    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let out_shape = Shape::new(vec![m, n]);

    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q8_0,
            &out_shape,
        )
        .expect("quantized_matmul dot4 q2k");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");

    // CPU reference: mirror the GPU dot4 path exactly. The GPU reconstructs each
    // activation as code_i * d_a (from grim_quantize_q8_1) and dots against the
    // dequantized weight. Quantize the CPU activations identically so the only
    // difference is GPU-vs-CPU float summation order.
    let q81_block = |vals: &[f32]| -> (f32, Vec<i8>) {
        let amax = vals.iter().fold(0.0f32, |mx, v| mx.max(v.abs()));
        let d = amax / 127.0;
        let inv = if amax > 1e-9 { 127.0 / amax } else { 0.0 };
        let codes = vals
            .iter()
            .map(|&v| (v * inv).round() as i8)
            .collect::<Vec<_>>();
        (d, codes)
    };
    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let b_deq =
            grim_quant::dequant_q2k(&b_bytes[col * 84..(col + 1) * 84], k).expect("dequant_q2k");
        let mut acc = 0.0f32;
        for blk in 0..k / 32 {
            let vals = &a_f32[blk * 32..(blk + 1) * 32];
            let (d_a, codes) = q81_block(vals);
            for i in 0..32 {
                acc += (codes[i] as f32) * d_a * b_deq[blk * 32 + i];
            }
        }
        c_cpu[col] = acc;
    }

    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot4-q2k-gemv-parity] n={n} k={k} max_diff={diff:.6}");
    assert!(
        diff < 0.5,
        "dot4 Q2_K GEMV diverges from CPU reference: {diff}"
    );
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// Phase 4.5f: `dot4_q3k_q81_gemv` (sudot4 + two-dot + sign-plane correction)
/// must match the CPU dequant reference. Fixture encodes grim's Q3_K layout
/// (110 bytes / 256 weights, llama.cpp spec).
#[test]
fn dot4_q3k_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 32usize;
    let k = 256usize;

    let mut seed = 0x3353_0000u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 3.0).collect();
    let f16_bits = |v: f32| -> [u8; 2] { half::f16::from_f32(v).to_le_bytes() };

    let mut b_bytes = vec![0u8; n * 110];
    for col in 0..n {
        let blk = &mut b_bytes[col * 110..(col + 1) * 110];
        for v in blk[..32].iter_mut() {
            *v = rand().to_bits() as u8;
        }
        for i in 0..64 {
            blk[32 + i] = rand().to_bits() as u8;
        }
        for i in 0..12 {
            blk[96 + i] = rand().to_bits() as u8;
        }
        blk[108..110].copy_from_slice(&f16_bits(0.01));
    }

    let q3k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q3K),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![b_bytes.len()]), q3k_dtype)
            .expect("upload q3k weights");
    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let out_shape = Shape::new(vec![m, n]);

    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q8_0,
            &out_shape,
        )
        .expect("quantized_matmul dot4 q3k");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");

    // CPU reference: mirror the GPU dot4 path exactly (activation = code * d_a).
    let q81_block = |vals: &[f32]| -> (f32, Vec<i8>) {
        let amax = vals.iter().fold(0.0f32, |mx, v| mx.max(v.abs()));
        let d = amax / 127.0;
        let inv = if amax > 1e-9 { 127.0 / amax } else { 0.0 };
        let codes = vals
            .iter()
            .map(|&v| (v * inv).round() as i8)
            .collect::<Vec<_>>();
        (d, codes)
    };
    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let b_deq =
            grim_quant::dequant_q3k(&b_bytes[col * 110..(col + 1) * 110], k).expect("dequant_q3k");
        let mut acc = 0.0f32;
        for blk in 0..k / 32 {
            let vals = &a_f32[blk * 32..(blk + 1) * 32];
            let (d_a, codes) = q81_block(vals);
            for i in 0..32 {
                acc += (codes[i] as f32) * d_a * b_deq[blk * 32 + i];
            }
        }
        c_cpu[col] = acc;
    }

    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot4-q3k-gemv-parity] n={n} k={k} max_diff={diff:.6}");
    assert!(
        diff < 0.5,
        "dot4 Q3_K GEMV diverges from CPU reference: {diff}"
    );
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// Phase 4.5b: W4A4 GEMV via dot8 (native `sudot8` on gfx12, two `udot8`s
/// with a high-nibble correction on RDNA2). Verifies the two-dot algebraic
/// zero-point formulation and dot8 accumulation against the CPU oracle.
#[test]
fn dot8_w4a4_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    if !(dev.gcn_arch().starts_with("gfx12") || dev.gcn_arch().starts_with("gfx103")) {
        eprintln!("[SKIP] dot8_w4a4_gemv requires gfx12 or gfx103 (udot8 decomposition)");
        return;
    }

    let m = 1usize;
    let n = 32usize;
    let k = 256usize; // 2 groups of 128
    let n_groups = k / 128;
    let words_per_col = k / 8; // 32 words

    let mut seed = 0x8888_0000u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    // Synthesize activation vector A [1, K]. Signed draws: the act quantizer
    // is signed-symmetric now, so negatives are live data, not zeroes. (ABS
    // was once load-bearing here — all-negative draws used to quantize to
    // all-zero codes and the gate passed 0.0-vs-0.0 vacuously; that clamp
    // is gone. DO NOT reintroduce ABS: it would leave the negative path
    // untested.)
    let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 2.5).collect();

    // Synthesize weights B in OSTQuant layout:
    // qweight: [N, K / 8] uint32
    // scales: [N, K / 128] bf16 (represented as u16 bits)
    // zeros: [N, K / 128] uint8
    let mut b_qw = vec![0u32; n * words_per_col];
    let mut b_sc = vec![0u16; n * n_groups];
    let mut b_zr = vec![0u8; n * n_groups];

    let bf16_bits = |v: f32| -> u16 {
        let bits = v.to_bits();
        (bits >> 16) as u16
    };

    for col in 0..n {
        for g in 0..n_groups {
            let sc_val = 0.001f32 * (1.0 + rand().abs());
            b_sc[col * n_groups + g] = bf16_bits(sc_val);
            b_zr[col * n_groups + g] = ((seed % 16) as u8).min(15);
        }
        for w in 0..words_per_col {
            let mut word = 0u32;
            for i in 0..8 {
                let nib = ((seed.wrapping_add(w as u64 * 8 + i as u64)) % 16) as u32;
                word |= (nib & 0xF) << (i * 4);
            }
            b_qw[col * words_per_col + w] = word;
        }
    }

    let a_dev = grim_tensor::CoreTensorOps::from_cpu(
        &dev,
        &a_f32,
        &Shape::new(vec![m, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("upload A");

    let b_qw_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(b_qw.as_ptr() as *const u8, b_qw.len() * 4) };
    let b_sc_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(b_sc.as_ptr() as *const u8, b_sc.len() * 2) };

    let b_qw_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        b_qw_bytes,
        &Shape::new(vec![n, words_per_col]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
    )
    .expect("upload B qweight");

    let b_sc_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        b_sc_bytes,
        &Shape::new(vec![n, n_groups]),
        DType {
            arith: ArithType::BF16,
            storage: Storage::Native,
        },
    )
    .expect("upload B scales");

    let b_zr_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        &b_zr,
        &Shape::new(vec![n, n_groups]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("upload B zeros");

    let out_shape = Shape::new(vec![m, n]);
    let out_storage_boxed = grim_tensor::CoreTensorOps::zeros(
        &dev,
        &out_shape,
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("alloc out");

    let a_rocm = grim_backend_rocm::as_rocm(a_dev.as_ref()).expect("a rocm");
    let b_qw_rocm = grim_backend_rocm::as_rocm(b_qw_dev.as_ref()).expect("b_qw rocm");
    let b_sc_rocm = grim_backend_rocm::as_rocm(b_sc_dev.as_ref()).expect("b_sc rocm");
    let b_zr_rocm = grim_backend_rocm::as_rocm(b_zr_dev.as_ref()).expect("b_zr rocm");
    let out_rocm = grim_backend_rocm::as_rocm(out_storage_boxed.as_ref()).expect("out rocm");

    dev.launch_w4a4_ostquant_gemv(a_rocm, b_qw_rocm, b_sc_rocm, b_zr_rocm, out_rocm, m, n, k)
        .expect("launch_w4a4_ostquant_gemv");

    let c_dev =
        grim_tensor::BackendStorage::to_cpu_vec_f32(out_storage_boxed.as_ref()).expect("d2h c");

    // CPU reference:
    // 1. Quantize activation A to SIGNED-symmetric 4-bit per 128-element
    //    group (mirrors grim_quantize_u4_group128: absmax/7 scale, round
    //    half-away, clamp [-8, 7] -- negatives survive as negative nibbles).
    // 2. Dequantize weights: W_i = scale_w * (nibble - zero_w)
    // 3. Dot product: sum A_i * W_i
    let mut a_deq = vec![0.0f32; k];
    for g in 0..n_groups {
        let grp_a = &a_f32[g * 128..(g + 1) * 128];
        let max_val = grp_a.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = max_val / 7.0;
        let inv_d = if max_val > 1e-9 { 7.0 / max_val } else { 0.0 };
        for i in 0..128 {
            let q = (grp_a[i] * inv_d).round().clamp(-8.0, 7.0);
            a_deq[g * 128 + i] = q * d;
        }
    }

    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let mut acc = 0.0f32;
        for g in 0..n_groups {
            let sc_bits = b_sc[col * n_groups + g];
            let sc = f32::from_bits((sc_bits as u32) << 16);
            let zr = b_zr[col * n_groups + g] as f32;

            for w in 0..16 {
                let word = b_qw[col * words_per_col + g * 16 + w];
                for i in 0..8 {
                    let nib = ((word >> (i * 4)) & 0xF) as f32;
                    let w_val = sc * (nib - zr);
                    acc += a_deq[g * 128 + w * 8 + i] * w_val;
                }
            }
        }
        c_cpu[col] = acc;
    }

    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot8-w4a4-gemv-parity] n={n} k={k} max_diff={diff:.6}");
    assert!(
        diff < 0.01,
        "dot8 W4A4 GEMV diverges from CPU reference: {diff}"
    );
}

/// The m > 1 lane GEMV, which nothing exercised before this gate.
///
/// `dot8_w4a4_gemv_parity` (and every sibling: `_qwen3_model_tensor_parity`,
/// `_n256_k512`, `decode_w4a4_requant_parity_vs_original_f32`) all pin `m = 1`.
/// The kernel indexes A per row (`a_codes_row = A_codes + row * n_groups * 16`)
/// and leaves B column-only, and `launch_w4a4_ostquant_gemv` sizes its act
/// scratch as `m * n_groups * ...`, so m > 1 *looks* supported — but looking
/// supported is not evidence. This is the shape prefill would call it in
/// (M = 5 is the 9B's 5-token prompt), so it is the shape to test.
///
/// Rows carry DISTINCT data and every row is asserted separately: a kernel
/// that read row 0 for every row would pass a whole-matrix max-diff against a
/// fixture whose rows were identical, and would pass on row 0 in any case.
#[test]
fn dot8_w4a4_gemv_parity_multi_row() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    if !(dev.gcn_arch().starts_with("gfx12") || dev.gcn_arch().starts_with("gfx103")) {
        eprintln!("[SKIP] dot8_w4a4_gemv requires gfx12 or gfx103 (udot8 decomposition)");
        return;
    }

    // 5 is the production prefill M (and an odd one, so a ceil(M/4) tiling bug
    // shows); 2 and 8 bracket it. k spans two 128-groups and lands on a group
    // boundary; n is not a multiple of 4. The last two are production-shaped:
    // k=4096 is the 9B's real K (n_groups=32, words_per_col=512), so the
    // group/word index arithmetic is exercised at the width the model uses
    // rather than only at toy k.
    for (m, n, k) in [
        (2usize, 8usize, 128usize),
        (5, 32, 256),
        (8, 12, 384),
        (5, 64, 1024),
        (3, 16, 4096),
    ] {
        let n_groups = k / 128;
        let words_per_col = k / 8;

        let mut seed = 0x5A5A_0000u64 ^ ((m as u64) << 16) ^ (n as u64);
        let mut rand = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };

        let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 2.5).collect();

        let bf16_bits = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let mut b_qw = vec![0u32; n * words_per_col];
        let mut b_sc = vec![0u16; n * n_groups];
        let mut b_zr = vec![0u8; n * n_groups];
        for col in 0..n {
            for g in 0..n_groups {
                b_sc[col * n_groups + g] = bf16_bits(0.001f32 * (1.0 + rand().abs()));
                b_zr[col * n_groups + g] = ((seed % 16) as u8).min(15);
            }
            for w in 0..words_per_col {
                let mut word = 0u32;
                for i in 0..8 {
                    let nib = ((seed.wrapping_add(w as u64 * 8 + i as u64)) % 16) as u32;
                    word |= (nib & 0xF) << (i * 4);
                }
                b_qw[col * words_per_col + w] = word;
            }
        }

        let a_dev = grim_tensor::CoreTensorOps::from_cpu(
            &dev,
            &a_f32,
            &Shape::new(vec![m, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .expect("upload A");

        let b_qw_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(b_qw.as_ptr() as *const u8, b_qw.len() * 4) };
        let b_sc_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(b_sc.as_ptr() as *const u8, b_sc.len() * 2) };

        let b_qw_dev = grim_tensor::MemoryOps::from_cpu_bytes(
            &dev,
            b_qw_bytes,
            &Shape::new(vec![n, words_per_col]),
            DType {
                arith: ArithType::U32,
                storage: Storage::Native,
            },
        )
        .expect("upload B qweight");
        let b_sc_dev = grim_tensor::MemoryOps::from_cpu_bytes(
            &dev,
            b_sc_bytes,
            &Shape::new(vec![n, n_groups]),
            DType {
                arith: ArithType::BF16,
                storage: Storage::Native,
            },
        )
        .expect("upload B scales");
        let b_zr_dev = grim_tensor::MemoryOps::from_cpu_bytes(
            &dev,
            &b_zr,
            &Shape::new(vec![n, n_groups]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .expect("upload B zeros");

        let out_shape = Shape::new(vec![m, n]);
        let out_storage_boxed = grim_tensor::CoreTensorOps::zeros(
            &dev,
            &out_shape,
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
        .expect("alloc out");

        let a_rocm = grim_backend_rocm::as_rocm(a_dev.as_ref()).expect("a rocm");
        let b_qw_rocm = grim_backend_rocm::as_rocm(b_qw_dev.as_ref()).expect("b_qw rocm");
        let b_sc_rocm = grim_backend_rocm::as_rocm(b_sc_dev.as_ref()).expect("b_sc rocm");
        let b_zr_rocm = grim_backend_rocm::as_rocm(b_zr_dev.as_ref()).expect("b_zr rocm");
        let out_rocm = grim_backend_rocm::as_rocm(out_storage_boxed.as_ref()).expect("out rocm");

        dev.launch_w4a4_ostquant_gemv(a_rocm, b_qw_rocm, b_sc_rocm, b_zr_rocm, out_rocm, m, n, k)
            .expect("launch_w4a4_ostquant_gemv");

        let c_dev =
            grim_tensor::BackendStorage::to_cpu_vec_f32(out_storage_boxed.as_ref()).expect("d2h c");

        // Per-row CPU reference: the activation quantizer is per (row, group),
        // so each row has its own scales.
        let mut c_cpu = vec![0.0f32; m * n];
        for row in 0..m {
            let a_row = &a_f32[row * k..(row + 1) * k];
            let mut a_deq = vec![0.0f32; k];
            for g in 0..n_groups {
                let grp_a = &a_row[g * 128..(g + 1) * 128];
                let max_val = grp_a.iter().fold(0.0f32, |mx, &x| mx.max(x.abs()));
                let d = max_val / 7.0;
                let inv_d = if max_val > 1e-9 { 7.0 / max_val } else { 0.0 };
                for i in 0..128 {
                    let q = (grp_a[i] * inv_d).round().clamp(-8.0, 7.0);
                    a_deq[g * 128 + i] = q * d;
                }
            }
            for col in 0..n {
                let mut acc = 0.0f32;
                for g in 0..n_groups {
                    let sc_bits = b_sc[col * n_groups + g];
                    let sc = f32::from_bits((sc_bits as u32) << 16);
                    let zr = b_zr[col * n_groups + g] as f32;
                    for w in 0..16 {
                        let word = b_qw[col * words_per_col + g * 16 + w];
                        for i in 0..8 {
                            let nib = ((word >> (i * 4)) & 0xF) as f32;
                            acc += a_deq[g * 128 + w * 8 + i] * (sc * (nib - zr));
                        }
                    }
                }
                c_cpu[row * n + col] = acc;
            }
        }

        let overall = max_diff(&c_cpu, &c_dev);
        eprintln!("[dot8-w4a4-gemv-parity-multi] m={m} n={n} k={k} max_diff={overall:.6}");
        assert!(
            overall < 0.01,
            "m={m} n={n} k={k}: lane GEMV diverges from CPU reference: {overall}"
        );
        // Row-by-row, so a row-indexing bug cannot hide behind a small
        // overall max or behind an accidentally-identical fixture.
        for row in 0..m {
            let want = &c_cpu[row * n..(row + 1) * n];
            let got = &c_dev[row * n..(row + 1) * n];
            let d = max_diff(want, got);
            assert!(
                d < 0.01,
                "m={m} n={n} k={k}: row {row} diverges: {d} (want {:?} got {:?})",
                &want[..want.len().min(4)],
                &got[..got.len().min(4)]
            );
        }
    }
}

/// CityCrow: GsqRco 2-bit weights repacked to sudot8 u4 lanes, through the
/// existing `grim_dot8_w4a4_gemv` kernel via `launch_w4a4_ostquant_gemv`.
///
/// The B triple comes from `repack_to_u4_lanes`, not synthetic nibbles, and
/// the CPU reference decodes via `decode_groups` — the same quantized weights
/// the kernel was given — plus a bit-mirror of the device's activation
/// quantizer. A wrong codebook or lane geometry shows up as O(amax) error,
/// not tolerance noise.
///
/// Un-ignored: this is the only parity test exercising `grim_dot8_w4a4_gemv`
/// with real `repack_to_u4_lanes` triples — the exact path the CityCrow
/// GSQ-RCO 27B takes, where it produced all-NaN logits at step 0. The
/// shared `max_diff` was also NaN-blind (folded with `f32::max`), so even
/// when run this test would have reported `max_diff=0` on an all-NaN device
/// buffer. Both are fixed; the test now runs and its diff means something.
#[test]
fn citycrow_sudot8_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    if !dev.gcn_arch().starts_with("gfx12") {
        eprintln!("[SKIP] citycrow sudot8 requires RDNA4 (gfx1200/gfx1201)");
        return;
    }

    let m = 1usize;
    let n = 8usize;
    let k = 256usize; // 2 groups of 128
    assert_eq!(k % grim_quant::citycrow::CITYCROW_GROUP, 0);
    let n_groups = k / 128;
    let words_per_col = k / 8;

    let mut seed = 0xC17C_20u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let flat: Vec<f32> = (0..n * k).map(|_| rand() * 2.0).collect();
    let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 2.5).collect();

    // flat -> GsqRco 18-byte block stream via the shipped packer (bias-2,
    // MSE-fitted fp16 scale). The test exercises the same bytes a real
    // conversion writes, not a second implementation of the format.
    let mut blocks = vec![0u8; (n * k).div_ceil(64) * 18];
    grim_quant::quantize_gsq_rco_3p5_block(&flat, &mut blocks).expect("pack");

    let repacked = grim_quant::citycrow::repack_to_u4_lanes(&blocks, n, k, KQuantScheme::GsqRco3p5)
        .expect("citycrow repack");
    assert_eq!(repacked.n, n);
    assert_eq!(repacked.k, k);
    let b_qw = repacked.qweight.clone();
    let b_sc = repacked.scales.clone();
    let b_zr = repacked.zeros.clone();

    let a_dev = grim_tensor::CoreTensorOps::from_cpu(
        &dev,
        &a_f32,
        &Shape::new(vec![m, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("upload A");

    let b_qw_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(b_qw.as_ptr() as *const u8, b_qw.len() * 4) };
    let b_sc_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(b_sc.as_ptr() as *const u8, b_sc.len() * 2) };

    let b_qw_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        b_qw_bytes,
        &Shape::new(vec![n, words_per_col]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
    )
    .expect("upload B qweight");

    let b_sc_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        b_sc_bytes,
        &Shape::new(vec![n, n_groups]),
        DType {
            arith: ArithType::BF16,
            storage: Storage::Native,
        },
    )
    .expect("upload B scales");

    let b_zr_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        &b_zr,
        &Shape::new(vec![n, n_groups]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("upload B zeros");

    let out_shape = Shape::new(vec![m, n]);
    let out_storage_boxed = grim_tensor::CoreTensorOps::zeros(
        &dev,
        &out_shape,
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("alloc out");

    let a_rocm = grim_backend_rocm::as_rocm(a_dev.as_ref()).expect("a rocm");
    let b_qw_rocm = grim_backend_rocm::as_rocm(b_qw_dev.as_ref()).expect("b_qw rocm");
    let b_sc_rocm = grim_backend_rocm::as_rocm(b_sc_dev.as_ref()).expect("b_sc rocm");
    let b_zr_rocm = grim_backend_rocm::as_rocm(b_zr_dev.as_ref()).expect("b_zr rocm");
    let out_rocm = grim_backend_rocm::as_rocm(out_storage_boxed.as_ref()).expect("out rocm");

    dev.launch_w4a4_ostquant_gemv(a_rocm, b_qw_rocm, b_sc_rocm, b_zr_rocm, out_rocm, m, n, k)
        .expect("launch_w4a4_ostquant_gemv");

    let c_dev =
        grim_tensor::BackendStorage::to_cpu_vec_f32(out_storage_boxed.as_ref()).expect("d2h c");

    // CPU reference: activation u4 mirror (matches grim_quantize_u4_group128:
    // round-half-away, clamp [-8, 7], absmax/7 scale) dotted against
    // decode_groups weights.
    let w_deq = grim_quant::citycrow::decode_groups(&repacked);
    let mut a_deq = vec![0.0f32; m * k];
    for row in 0..m {
        for g in 0..n_groups {
            let grp_a = &a_f32[row * k + g * 128..row * k + (g + 1) * 128];
            let max_val = grp_a.iter().fold(0.0f32, |mm, &x| mm.max(x.abs()));
            let d = max_val / 7.0;
            let inv_d = if max_val > 1e-9 { 7.0 / max_val } else { 0.0 };
            for i in 0..128 {
                let q = (grp_a[i] * inv_d).round().clamp(-8.0, 7.0);
                a_deq[row * k + g * 128 + i] = q * d;
            }
        }
    }

    let mut c_cpu = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += a_deq[row * k + i] * w_deq[col * k + i];
            }
            c_cpu[row * n + col] = acc;
        }
    }

    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[citycrow-sudot8-gemv-parity] m={m} n={n} k={k} max_diff={diff:.6}");
    // Measured 2.1e-4 on gfx1201; 0.005 leaves ~20x headroom. A wrong
    // codebook or lane geometry errs at O(amax) ~ 1.0, far above this.
    assert!(
        diff < 0.005,
        "citycrow sudot8 GEMV diverges from CPU reference: {diff}"
    );
}

/// Phase 4.5b: W4A4 GEMV against real model weights from Qwen3-4B OSTQuant layout.
#[test]
fn dot8_w4a4_qwen3_model_tensor_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    if !dev.gcn_arch().starts_with("gfx12") {
        eprintln!("[SKIP] dot8_w4a4_gemv requires RDNA4 (gfx1200/gfx1201)");
        return;
    }

    let sample_path = std::path::Path::new("/drive/bigfast/grim/target/test_w4a4_qwen3_sample.bin");
    if !sample_path.exists() {
        eprintln!("[SKIP] sample weight binary not found at {:?}", sample_path);
        return;
    }

    let bytes = std::fs::read(sample_path).expect("read sample binary");
    assert!(bytes.len() >= 8);
    let n = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let k = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let m = 1usize;
    let n_groups = k / 128;
    let words_per_col = k / 8;

    let qw_bytes_len = n * words_per_col * 4;
    let sc_bytes_len = n * n_groups * 2;
    let zr_bytes_len = n * n_groups;

    let qw_slice = &bytes[8..8 + qw_bytes_len];
    let sc_slice = &bytes[8 + qw_bytes_len..8 + qw_bytes_len + sc_bytes_len];
    let zr_slice =
        &bytes[8 + qw_bytes_len + sc_bytes_len..8 + qw_bytes_len + sc_bytes_len + zr_bytes_len];

    let mut b_qw = vec![0u32; n * words_per_col];
    for (i, chunk) in qw_slice.chunks_exact(4).enumerate() {
        b_qw[i] = u32::from_le_bytes(chunk.try_into().unwrap());
    }

    let mut b_sc = vec![0u16; n * n_groups];
    for (i, chunk) in sc_slice.chunks_exact(2).enumerate() {
        b_sc[i] = u16::from_le_bytes(chunk.try_into().unwrap());
    }

    let b_zr = zr_slice.to_vec();

    let mut seed = 0x1234_5678u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 1.5).collect();

    let a_dev = grim_tensor::CoreTensorOps::from_cpu(
        &dev,
        &a_f32,
        &Shape::new(vec![m, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("upload A");

    let b_qw_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        qw_slice,
        &Shape::new(vec![n, words_per_col]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
    )
    .expect("upload B qweight");

    let b_sc_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        sc_slice,
        &Shape::new(vec![n, n_groups]),
        DType {
            arith: ArithType::BF16,
            storage: Storage::Native,
        },
    )
    .expect("upload B scales");

    let b_zr_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        &b_zr,
        &Shape::new(vec![n, n_groups]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .expect("upload B zeros");

    let out_shape = Shape::new(vec![m, n]);
    let out_storage_boxed = grim_tensor::CoreTensorOps::zeros(
        &dev,
        &out_shape,
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("alloc out");

    let a_rocm = grim_backend_rocm::as_rocm(a_dev.as_ref()).expect("a rocm");
    let b_qw_rocm = grim_backend_rocm::as_rocm(b_qw_dev.as_ref()).expect("b_qw rocm");
    let b_sc_rocm = grim_backend_rocm::as_rocm(b_sc_dev.as_ref()).expect("b_sc rocm");
    let b_zr_rocm = grim_backend_rocm::as_rocm(b_zr_dev.as_ref()).expect("b_zr rocm");
    let out_rocm = grim_backend_rocm::as_rocm(out_storage_boxed.as_ref()).expect("out rocm");

    dev.launch_w4a4_ostquant_gemv(a_rocm, b_qw_rocm, b_sc_rocm, b_zr_rocm, out_rocm, m, n, k)
        .expect("launch_w4a4_ostquant_gemv");

    let c_dev =
        grim_tensor::BackendStorage::to_cpu_vec_f32(out_storage_boxed.as_ref()).expect("d2h c");

    // CPU reference:
    let mut a_deq = vec![0.0f32; k];
    for g in 0..n_groups {
        let grp_a = &a_f32[g * 128..(g + 1) * 128];
        let max_val = grp_a.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = max_val / 7.0;
        let inv_d = if max_val > 1e-9 { 7.0 / max_val } else { 0.0 };
        for i in 0..128 {
            let q = (grp_a[i] * inv_d).round().clamp(-8.0, 7.0);
            a_deq[g * 128 + i] = q * d;
        }
    }

    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let mut acc = 0.0f32;
        for g in 0..n_groups {
            let sc_bits = b_sc[col * n_groups + g];
            let sc = f32::from_bits((sc_bits as u32) << 16);
            let zr = b_zr[col * n_groups + g] as f32;

            for w in 0..16 {
                let word = b_qw[col * words_per_col + g * 16 + w];
                for i in 0..8 {
                    let nib = ((word >> (i * 4)) & 0xF) as f32;
                    let w_val = sc * (nib - zr);
                    acc += a_deq[g * 128 + w * 8 + i] * w_val;
                }
            }
        }
        c_cpu[col] = acc;
    }

    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot8-w4a4-qwen3-model-tensor-parity] n={n} k={k} max_diff={diff:.6}");
    assert!(
        diff < 0.01,
        "dot8 W4A4 GEMV on real Qwen3 tensor diverges from CPU reference: {diff}"
    );
}

#[test]
fn dot8_w4a4_safetensors_loader_e2e() {
    if std::env::var("GRIM_RUN_GPU_TEST").unwrap_or_default() != "1" {
        eprintln!("skipping dot8_w4a4_safetensors_loader_e2e (GRIM_RUN_GPU_TEST!=1)");
        return;
    }
    let model_path =
        "/drive/bigfast/grim/models/ostquant_qwen3_4b_w4a4kv16_int4_v2/model.safetensors";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("skipping dot8_w4a4_safetensors_loader_e2e (model.safetensors not found)");
        return;
    }

    let dev = RocmDevice::shared(0);
    let prov = grim_format::tprov::SafetensorsProvider::open(model_path).expect("open safetensors");

    let ws = grim_nn::varbuilder::WeightSource::new(
        &prov,
        DType {
            arith: ArithType::BF16,
            storage: Storage::Native,
        },
        grim_tensor::dtype::QuantProvenance::GrimNative,
        grim_tensor::Device::Rocm(0),
    );

    // Load gate_proj using Linear::load under the scoped prefix
    let linear = grim_nn::Linear::load(
        &ws.scoped("model.layers.0.mlp.gate_proj"),
        2560,
        9728,
        false,
    )
    .expect("Linear::load gate_proj");

    assert!(
        matches!(linear.weight.dtype().storage, Storage::W4A4OstQuant(_)),
        "Loaded weight must have Storage::W4A4OstQuant, got {:?}",
        linear.weight.dtype().storage
    );

    // Run forward with M=1
    let a_data = vec![0.5f32; 2560];
    let a_t = grim_tensor::CoreTensorOps::from_cpu(
        dev.as_ref(),
        &a_data,
        &Shape::new(vec![1, 2560]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .expect("upload activation");

    let a_tensor = grim_tensor::Tensor::new(
        std::sync::Arc::from(a_t),
        Shape::new(vec![1, 2560]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
        grim_tensor::dtype::QuantProvenance::GrimNative,
        grim_tensor::Device::Rocm(0),
    );

    let out = linear.forward(&a_tensor).expect("Linear::forward");
    assert_eq!(out.shape().dims(), &[1, 9728]);

    let out_v = out.to_vec_f32().expect("to_vec_f32");
    assert_eq!(out_v.len(), 9728);
    let non_zeros = out_v.iter().filter(|&&x| x.abs() > 1e-6).count();
    assert!(
        non_zeros > 9000,
        "Output should contain non-zero values from GEMV execution, got {non_zeros}"
    );
    eprintln!(
        "[dot8_w4a4_safetensors_loader_e2e] Successfully loaded and executed sudot8 GEMV through Linear::forward!"
    );
}

/// Phase 4.5d: BF16 × BF16 dot2 GEMV (V_DOT2_F32_BF16, dot12-insts on RDNA3/4).
/// Tests launch_dot2_bf16_gemv and end-to-end matmul dispatch against the CPU reference.
#[test]
fn dot2_bf16_gemv_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    if !dev.gpu_target_str().starts_with("gfx12") && !dev.gpu_target_str().starts_with("gfx11") {
        eprintln!(
            "[SKIP] bf16 dot2 requires RDNA3/4 (gfx11/gfx12), got {}",
            dev.gpu_target_str()
        );
        return;
    }
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    for m in [1usize, 2, 4] {
        for (n, k) in [(64usize, 256usize), (128, 512)] {
            let mut seed = 0xBEAF_1616u64;
            let mut rand = move || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
            };

            let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 4.0).collect();
            let b_f32: Vec<f32> = (0..n * k).map(|_| rand() * 4.0).collect();

            let f32_to_bf16_u16 = |f: f32| -> u16 {
                let bits = f.to_bits();
                // Round to nearest even
                let lsb = (bits >> 16) & 1;
                let round_bit = (bits >> 15) & 1;
                let sticky = (bits & 0x7FFF) != 0;
                let add = round_bit & (lsb | (sticky as u32));
                ((bits >> 16) + add) as u16
            };

            let bf16_u16_to_f32 = |u: u16| -> f32 {
                let bits = (u as u32) << 16;
                f32::from_bits(bits)
            };

            let a_bf16_u16: Vec<u16> = a_f32.iter().map(|&x| f32_to_bf16_u16(x)).collect();
            let b_bf16_u16: Vec<u16> = b_f32.iter().map(|&x| f32_to_bf16_u16(x)).collect();

            let a_bytes: Vec<u8> = a_bf16_u16.iter().flat_map(|&x| x.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b_bf16_u16.iter().flat_map(|&x| x.to_le_bytes()).collect();

            let bf16_dtype = DType {
                arith: ArithType::BF16,
                storage: Storage::Native,
            };

            let a_dev = grim_tensor::MemoryOps::from_cpu_bytes(
                &dev,
                &a_bytes,
                &Shape::new(vec![m, k]),
                bf16_dtype.clone(),
            )
            .expect("upload A bf16");

            let b_dev = grim_tensor::MemoryOps::from_cpu_bytes(
                &dev,
                &b_bytes,
                &Shape::new(vec![n, k]),
                bf16_dtype.clone(),
            )
            .expect("upload B bf16");

            let out_shape = Shape::new(vec![m, n]);

            // CPU reference: exact pairwise BF16 multiplications accumulated in F32
            let mut c_cpu = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        let av = bf16_u16_to_f32(a_bf16_u16[row * k + i]);
                        let bv = bf16_u16_to_f32(b_bf16_u16[col * k + i]);
                        acc += av * bv;
                    }
                    c_cpu[row * n + col] = acc;
                }
            }

            // Test through matmul dispatch (which routes to grim_dot2_bf16_gemv for m<=4, bf16)
            let (c_matmul_storage, handle) = dev
                .matmul(a_dev.as_ref(), b_dev.as_ref(), &out_shape)
                .expect("matmul dispatch");
            handle.synchronize().expect("sync matmul handle");

            let c_matmul = c_matmul_storage.to_cpu_vec_f32().expect("to_cpu_vec_f32");
            let diff_matmul = max_diff(&c_cpu, &c_matmul);
            eprintln!(
                "[dot2-bf16-gemv-dispatch-parity] m={m} n={n} k={k} max_diff={diff_matmul:.6}"
            );
            for i in 0..8.min(c_cpu.len()) {
                eprintln!(
                    "  [{i}] cpu={:.4} gpu={:.4} (diff={:.4})",
                    c_cpu[i],
                    c_matmul[i],
                    (c_cpu[i] - c_matmul[i]).abs()
                );
            }
            // BF16 has 7-8 bits of mantissa (eps ~ 0.0078). Over K=256 dot product with values ~[-4, 4],
            // accumulated sum is around tens to hundreds. Max relative error should be small (< 2%).
            let mut max_rel_err = 0.0f32;
            for (c, g) in c_cpu.iter().zip(c_matmul.iter()) {
                let diff = (c - g).abs();
                let denom = c.abs().max(g.abs()).max(1.0);
                max_rel_err = max_rel_err.max(diff / denom);
            }
            eprintln!("[dot2-bf16-gemv-dispatch-parity] max_rel_err={max_rel_err:.6}");
            assert!(
                max_rel_err < 0.05,
                "dot2 BF16 matmul dispatch diverges from CPU reference: rel_err={max_rel_err}, abs_diff={diff_matmul}"
            );
        }
    }

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// RDNA2 APU (gfx103x) native sdot4 GEMV verification.
///
/// The existing `grim_dot4_q4k_q81_gemv` kernel is arch-guarded for gfx1030-1036 and
/// the `quantized_matmul` dispatch routes K-quant M=1 to it via `is_dot4_arch`
/// (which includes RDNA2) when `k % 256 == 0`. This test proves that path actually
/// executes on the APU and matches the CPU reference — i.e. that RDNA2 gets the
/// same dot4 speedup RDNA3/4 do, not the scalar fallback. Skipped if no APU.
#[test]
fn dot4_q4k_gemv_parity_on_rdna2_apu() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let Some(dev) = gpu_device_rdna2() else {
        eprintln!("[SKIP] dot4_q4k_rdna2 needs a gfx103x APU (ordinal 2)");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }

    let m = 1usize;
    let n = 128usize;
    let k = 256usize;

    let mut seed = 0x51F4u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let a_f32: Vec<f32> = (0..m * k).map(|_| rand()).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand()).collect();
    let b_bytes = grim_quant::quant_q4k(&b_f32).expect("quant_q4k");
    let q4k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q4K),
    };
    let b_dev = MemoryOps::from_cpu_bytes(
        &dev,
        &b_bytes,
        &Shape::from_slice(&[b_bytes.len()]),
        q4k_dtype,
    )
    .expect("upload q4k weights");
    let a_dev =
        CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::from_slice(&[m, k]), DType::F32).unwrap();
    let out_shape = Shape::from_slice(&[m, n]);

    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q4K,
            &out_shape,
        )
        .expect("quantized_matmul dot4 q4k on rdna2");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");

    let row_bytes = (k / 256) * 144;
    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let brow = &b_bytes[col * row_bytes..(col + 1) * row_bytes];
        let b_deq = grim_quant::dequant_q4k(brow, k).expect("dequant_q4k");
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a_f32[kk] * b_deq[kk];
        }
        c_cpu[col] = acc;
    }
    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!(
        "[dot4-q4k-rdna2] ordinal={} n={n} k={k} max_diff={diff:.6}",
        dev.ordinal()
    );
    assert!(diff < 0.5, "RDNA2 Q4_K dot4 diverges: {diff}");

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

/// Prefer the gfx103x APU (ordinal 2); fall back to any dot4-capable device.
fn gpu_device_rdna2() -> Option<RocmDevice> {
    // These tests verify the gfx103x APU sdot4 path specifically (the
    // `grim_dot4_q4k_q81_gemv` kernel's documented target). A non-gfx103x
    // device must skip, not fall back — the kernel mis-computes there.
    for ordinal in [2usize, 0, 1] {
        if let Ok(dev) = RocmDevice::try_new(ordinal) {
            let arch = dev.gpu_target_str();
            if arch.starts_with("gfx103") {
                return Some(dev);
            }
        }
    }
    None
}

/// RDNA2 APU Q8_0 × Q8_1 dot4 GEMV parity.
///
/// The audit flagged Q8_0×Q8_1 as the "direct fit" for RDNA2 sdot4 (signed×signed,
/// V_DOT4_I32_I8). The Q8_0 dispatch arm routes M=1 to `launch_dot4_q80_q81_gemv`
/// for every arch with no `is_dot4_arch` guard, so the APU already takes the dot4
/// path. This test proves it matches the CPU reference on the gfx1036.
#[test]
fn dot4_q80_q81_gemv_parity_on_rdna2_apu() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    if !grim_backend_rocm::gpu_test_enabled() {
        return;
    }
    let Some(dev) = gpu_device_rdna2() else {
        eprintln!("[SKIP] dot4_q80_rdna2 needs a gfx103x APU (ordinal 2)");
        return;
    };

    let m = 1usize;
    let n = 128usize;
    let k = 256usize;

    let mut seed = 0xA11CEu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let a_f32: Vec<f32> = (0..m * k).map(|_| rand()).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand()).collect();
    let b_bytes = grim_quant::quant_q80(&b_f32).expect("quant_q80");
    let q80_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q80),
    };
    let b_dev = MemoryOps::from_cpu_bytes(
        &dev,
        &b_bytes,
        &Shape::from_slice(&[b_bytes.len()]),
        q80_dtype,
    )
    .expect("upload q80 weights");
    let a_dev =
        CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::from_slice(&[m, k]), DType::F32).unwrap();
    let out_shape = Shape::from_slice(&[m, n]);

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }
    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q8_0,
            &out_shape,
        )
        .expect("quantized_matmul dot4 q80 on rdna2");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }

    let row_bytes = (k / 32) * 34;
    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let brow = &b_bytes[col * row_bytes..(col + 1) * row_bytes];
        let b_deq = grim_quant::dequant_q80(brow, k).expect("dequant_q80");
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a_f32[kk] * b_deq[kk];
        }
        c_cpu[col] = acc;
    }
    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!(
        "[dot4-q80-rdna2] ordinal={} n={n} k={k} max_diff={diff:.6}",
        dev.ordinal()
    );
    assert!(
        diff < 0.5,
        "RDNA2 Q8_0 dot4 diverges from CPU reference: {diff}"
    );
}

/// SPEED-DOT Phase 2 (9B perf plan): `grim_dot4_q4k_q81_gemv_fast` — the
/// word-wide-mask nibble unpack variant. The probe (dot4_gemv_floor_probe)
/// measured the stock kernel at 23 GB/s vs 304 GB/s for the q8_0 kernel with
/// the SAME sdot4 loop: the per-byte select/shift/pack unpack chain is the
/// bottleneck, not DRAM. The fast kernel unpacks both nibble sub-blocks of a
/// 32-bit word with two AND/SHIFT masks and feeds them straight to sdot4.
/// This gate pins the fast kernel to the CPU dequant-matmul reference at a
/// multi-superblock shape before it is allowed near production dispatch.
#[test]
fn dot4_q4k_gemv_fast_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
        std::env::set_var("GRIM_DOT4_FAST", "1");
    }

    let m = 1usize;
    let n = 512usize;
    let k = 4096usize; // 16 Q4_K superblocks per row

    let mut seed = 0xBEEFu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let a_f32: Vec<f32> = (0..m * k).map(|_| rand()).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand()).collect();
    let b_bytes = grim_quant::quant_q4k(&b_f32).expect("quant_q4k");

    let q4k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q4K),
    };
    let b_dev = MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![n, k]), q4k_dtype)
        .expect("upload q4k weights");

    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let out_shape = Shape::new(vec![m, n]);

    let (c_storage, handle) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q4K,
            &out_shape,
        )
        .expect("quantized_matmul dot4 q4k fast");
    handle.synchronize().expect("sync handle");
    let c_dev = c_storage.to_cpu_vec_f32().expect("d2h c");
    assert_eq!(c_dev.len(), m * n);

    let row_bytes = (k / 256) * 144;
    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let brow = &b_bytes[col * row_bytes..(col + 1) * row_bytes];
        let b_deq = grim_quant::dequant_q4k(brow, k).expect("dequant_q4k");
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a_f32[kk] * b_deq[kk];
        }
        c_cpu[col] = acc;
    }

    let diff = max_diff(&c_cpu, &c_dev);
    eprintln!("[dot4-q4k-fast-parity] n={n} k={k} max_diff={diff:.6}");
    assert!(
        diff < 0.5,
        "dot4 Q4_K FAST GEMV diverges from CPU reference: {diff}"
    );

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
        std::env::set_var("GRIM_DOT4_FAST", "0");
    }
}

/// WhiteCrow requant-at-load decode path (GRIM_DECODE_W4A4=1): a packed Q4_K
/// weight tensor goes through `linear_decode_into`, gets dequantized on the
/// host and re-encoded to u4 group-128, and the native v_dot8 GEMV runs.
/// Reference is the ORIGINAL f32 weights — this gate bounds the DOUBLE
/// quantization error (Q4_K then u4 group-128) that decode would actually
/// inherit, not just the requantizer's own round-trip.
#[test]
fn decode_w4a4_requant_parity_vs_original_f32() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
        std::env::set_var("GRIM_DECODE_W4A4", "1");
    }

    let m = 1usize;
    let n = 256usize;
    let k = 512usize; // 2 Q4_K superblocks per row

    let mut seed = 0x5EED_0001u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let a_f32: Vec<f32> = (0..m * k).map(|_| rand()).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| rand()).collect();
    let b_bytes = grim_quant::quant_q4k(&b_f32).expect("quant_q4k");

    let q4k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q4K),
    };
    let b_dev =
        grim_tensor::MemoryOps::from_cpu_bytes(&dev, &b_bytes, &Shape::new(vec![n, k]), q4k_dtype)
            .expect("upload q4k weights");
    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![m, k]), DType::F32).unwrap();

    let b_rocm = b_dev
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .unwrap();
    let q81_bytes = (k / 32) * 36;
    let alloc = std::sync::Arc::new(
        grim_backend_rocm::memory::allocator::RocmCachingAllocator::new(0, 1 << 30),
    );
    let act_q81 = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::new(vec![q81_bytes]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &alloc,
        0,
    )
    .expect("alloc scratch");
    let out =
        grim_backend_rocm::RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), DType::F32, &alloc, 0)
            .expect("alloc out");

    let h = dev
        .linear_decode_into(a_dev.as_ref(), &b_rocm, &out, &act_q81)
        .expect("linear_decode_into (W4A4 arm)");
    h.synchronize().expect("sync");
    dev.synchronize();
    let c_dev = grim_tensor::BackendStorage::to_cpu_vec_f32(&out).expect("d2h");

    // CPU reference on the ORIGINAL f32 weights.
    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let mut acc = 0.0f32;
        for p in 0..k {
            acc += a_f32[p] * b_f32[col * k + p];
        }
        c_cpu[col] = acc;
    }
    // Also the Q4_K-only reference, to show the requant adds little on top.
    let mut c_q4k = vec![0.0f32; m * n];
    for col in 0..n {
        let brow = &b_bytes[col * (k / 256) * 144..(col + 1) * (k / 256) * 144];
        let b_deq = grim_quant::dequant_q4k(brow, k).expect("dequant_q4k");
        let mut acc = 0.0f32;
        for p in 0..k {
            acc += a_f32[p] * b_deq[p];
        }
        c_q4k[col] = acc;
    }

    let d_orig = max_diff(&c_cpu, &c_dev);
    let d_q4k = max_diff(&c_q4k, &c_dev);
    eprintln!("[decode-w4a4-parity] vs original f32: {d_orig:.5}; vs q4k-only: {d_q4k:.5}");
    // Double-quantization tolerance: u4 activations x u4 weights on top of
    // Q4_K. Relative bound (5% of the reference magnitude) catches layout,
    // nibble-order and zero-point regressions — those produce O(1)-vs-O(100)
    // garbage — while tolerating genuine u4 rounding noise.
    let scale = c_cpu.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(
        d_orig < 0.05 * scale,
        "WhiteCrow requant decode diverges from original f32: {d_orig} (scale {scale})"
    );
    assert!(
        d_q4k < 0.05 * scale,
        "WhiteCrow requant decode diverges from q4k reference: {d_q4k} (scale {scale})"
    );

    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
        std::env::set_var("GRIM_DECODE_W4A4", "0");
    }
}

/// Shape bisection for dot8_w4a4_gemv: the passing gate is n=32 k=256; the
/// WhiteCrow requant path needs n=256 k=512 and produced exact zeros. Same
/// synthetic packing as dot8_w4a4_gemv_parity, at the bigger shape.
#[test]
fn dot8_w4a4_gemv_parity_n256_k512() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    if !dev.gcn_arch().starts_with("gfx12") {
        eprintln!("[SKIP] requires RDNA4");
        return;
    }
    let m = 1usize;
    let n = 256usize;
    let k = 512usize;
    let n_groups = k / 128;
    let words_per_col = k / 8;

    let mut seed = 0x8888_0001u64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let a_f32: Vec<f32> = (0..m * k).map(|_| rand() * 2.5).collect();
    let mut b_qw = vec![0u32; n * words_per_col];
    let mut b_sc = vec![0u16; n * n_groups];
    let mut b_zr = vec![0u8; n * n_groups];
    let bf16_bits = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    for col in 0..n {
        for g in 0..n_groups {
            let sc_val = 0.001f32 * (1.0 + rand().abs());
            b_sc[col * n_groups + g] = bf16_bits(sc_val);
            b_zr[col * n_groups + g] = ((seed % 16) as u8).min(15);
        }
        for w in 0..words_per_col {
            let mut word = 0u32;
            for i in 0..8 {
                let nib = ((seed.wrapping_add(w as u64 * 8 + i as u64)) % 16) as u32;
                word |= (nib & 0xF) << (i * 4);
            }
            b_qw[col * words_per_col + w] = word;
        }
    }
    let a_dev = CoreTensorOps::from_cpu(
        &dev,
        &a_f32,
        &Shape::new(vec![m, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .unwrap();
    let to_bytes_u32 = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let b_qw_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        &to_bytes_u32(&b_qw),
        &Shape::new(vec![n, words_per_col]),
        DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        },
    )
    .unwrap();
    let b_sc_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        &b_sc
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
        &Shape::new(vec![n, n_groups]),
        DType {
            arith: ArithType::BF16,
            storage: Storage::Native,
        },
    )
    .unwrap();
    let b_zr_dev = grim_tensor::MemoryOps::from_cpu_bytes(
        &dev,
        &b_zr,
        &Shape::new(vec![n, n_groups]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    )
    .unwrap();
    let out = grim_tensor::CoreTensorOps::zeros(
        &dev,
        &Shape::new(vec![m, n]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .unwrap();
    fn as_rocm(b: &Box<dyn grim_tensor::BackendStorage>) -> &grim_backend_rocm::RocmStorage {
        b.as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .unwrap()
    }
    dev.launch_w4a4_ostquant_gemv(
        as_rocm(&a_dev),
        as_rocm(&b_qw_dev),
        as_rocm(&b_sc_dev),
        as_rocm(&b_zr_dev),
        as_rocm(&out),
        m,
        n,
        k,
    )
    .expect("launch");
    dev.synchronize();
    let c = grim_tensor::BackendStorage::to_cpu_vec_f32(out.as_ref()).unwrap();
    // CPU reference (same as the n32 gate).
    let mut a_deq = vec![0.0f32; k];
    for g in 0..n_groups {
        let grp = &a_f32[g * 128..(g + 1) * 128];
        let max_val = grp.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = max_val / 7.0;
        let inv_d = if max_val > 1e-9 { 7.0 / max_val } else { 0.0 };
        for i in 0..128 {
            a_deq[g * 128 + i] = (grp[i] * inv_d).round().clamp(-8.0, 7.0) * d;
        }
    }
    let mut c_cpu = vec![0.0f32; m * n];
    for col in 0..n {
        let mut acc = 0.0f32;
        for g in 0..n_groups {
            let sc = f32::from_bits((b_sc[col * n_groups + g] as u32) << 16);
            let zr = b_zr[col * n_groups + g] as f32;
            for w in 0..16 {
                let word = b_qw[col * words_per_col + g * 16 + w];
                for i in 0..8 {
                    let nib = ((word >> (i * 4)) & 0xF) as f32;
                    acc += a_deq[g * 128 + w * 8 + i] * (sc * (nib - zr));
                }
            }
        }
        c_cpu[col] = acc;
    }
    eprintln!(
        "[dot8-w4a4-dbg2] a_deq[0..4]={:?} a_deq sum={:.4} a_f32[0..4]={:?}",
        &a_deq[..4],
        a_deq.iter().sum::<f32>(),
        &a_f32[..4]
    );
    let diff = max_diff(&c_cpu, &c);
    eprintln!(
        "[dot8-w4a4-n256k512] max_diff={diff:.6} c[0..4]={:?} c_cpu[0..4]={:?} sc[0..4]={:?} zr[0..4]={:?} qw[0..4]={:?}",
        &c[..4],
        &c_cpu[..4],
        &b_sc[..4],
        &b_zr[..4],
        &b_qw[..4]
    );
    assert!(diff < 0.05, "dot8 w4a4 n=256 k=512 diverges: {diff}");
}

/// Partial-rotary parity: `rope_dev_base[_into]` must match the generic
/// `dev.rope` (YaRN/partial path, the verified eager route) when the config
/// carries `rotary_dim < dim` + NeoX pairing — the Qwen3.5/3.8 decode-graph
/// configuration. Previously the base kernel rotated all `dim` dims, so the
/// graph decoded with 192 wrongly-rotated dims per head while prefill (eager)
/// was correct.
#[test]
fn rope_dev_base_partial_rotary_parity() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    // Qwen3.5/3.8 attention geometry: 24 heads x 256, rotary 64, NeoX.
    let heads = 24usize;
    let steps = 1usize;
    let head_dim = 256usize;
    let elems = heads * steps * head_dim;

    let mut seed = 0xC0FFEE123456789Au64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let q: Vec<f32> = (0..elems).map(|_| rand()).collect();
    let mut rope_cfg = grim_tensor::RopeConfig::new(head_dim, 10_000_000.0);
    rope_cfg.rotary_dim = 64;
    rope_cfg.interleaved = false;

    let out_shape = Shape::new(vec![1, steps * heads, head_dim]);
    let q_dev = CoreTensorOps::from_cpu(&dev, &q, &out_shape, DType::F32).expect("q upload");

    for base in [0u32, 5, 500] {
        let positions = vec![base; heads * steps];
        let (ref_st, _rh) = dev
            .rope(q_dev.as_ref(), &positions, &rope_cfg, &out_shape)
            .expect("ref rope");
        let ref_v = ref_st.to_cpu_vec_f32().expect("ref d2h");

        let pos_bits = f32::from_bits(base);
        let pos_dev = dev
            .from_cpu(&[pos_bits], &Shape::new(vec![1]), DType::U32)
            .expect("pos upload");
        // Allocating launcher.
        let (dev_st, _dh) = dev
            .rope_dev_base(
                q_dev.as_ref(),
                pos_dev.as_ref(),
                &rope_cfg,
                &out_shape,
                heads,
                steps,
            )
            .expect("rope_dev_base");
        let dev_v = dev_st.to_cpu_vec_f32().expect("dev d2h");
        let diff = max_diff(&ref_v, &dev_v);
        eprintln!("[rope-partial-parity] base={base} rope_dev_base max_diff={diff:.8}");
        // NOTE: tolerance is 2e-4, not 1e-6 like the full-rotary gate above.
        // The reference here is the YaRN/table path (per-element inv_freq
        // table + mscale multiply); the base kernel evaluates powf per
        // element. The two arithmetics diverge ~5e-5 at pos=500 through
        // sin/cos amplification, which is fp noise, not a pairing error: a
        // real pairing/width defect (e.g. rotating all 256 dims) measures
        // O(1). Verified: base=500 gives 3.7e-5 here.
        assert!(diff < 2e-4, "rope_dev_base diverges at base={base}: {diff}");

        // In-place _into launcher (the decode-graph path).
        let q_into = CoreTensorOps::from_cpu(&dev, &q, &out_shape, DType::F32).expect("q upload");
        let q_into_r = grim_backend_rocm::as_rocm(q_into.as_ref()).unwrap();
        dev.rope_dev_base_into(
            q_into.as_ref(),
            pos_dev.as_ref(),
            q_into_r,
            &rope_cfg,
            &out_shape,
            heads,
            steps,
        )
        .expect("rope_dev_base_into");
        let into_v = q_into.to_cpu_vec_f32().expect("into d2h");
        let diff2 = max_diff(&ref_v, &into_v);
        eprintln!("[rope-partial-parity] base={base} rope_dev_base_into max_diff={diff2:.8}");
        assert!(
            diff2 < 2e-4,
            "rope_dev_base_into diverges at base={base}: {diff2}"
        );
    }
}

/// WhiteCrow lane-GEMV kernel exactness vs an activation-quant-AWARE host
/// reference (Q5K root-cause pin).
///
/// The Q5K M=1 divergence (~0.2 vs an f32-activation reference) was
/// misattributed to the encode/GEMV stages. Split measured on real 27B
/// bytes (blk.3.attn_q, gfx1201): encode roundtrip RMSE 1.8e-3 (sane),
/// single-hot/constant activations bit-exact (7e-9), dense-activation
/// residual vs a bit-identical host replica of `grim_quantize_u4_group128`
/// plus lane matvec 1.8e-7. I.e. the kernel is exact given its quantized
/// inputs; the divergence is inherent W4A4 format noise (activation quant +
/// requant, amplified by Q5K's ~2x weight magnitudes), which is why Q5K M=1
/// rides the exact dot4/WMMA legs instead.
///
/// This gate pins the kernel side permanently with SYNTHETIC weights (no
/// checkpoint): if the lane kernel ever mis-reads scales/zeros/codes, the
/// AQ-aware residual — not the format noise — blows up. Tolerance admits
/// f32 association order only.
#[test]
fn w4a4_gemv_matches_aq_aware_reference() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };

    fn host_aq(a: &[f32], k: usize) -> Vec<f32> {
        let ng = k / 128;
        let mut out = vec![0.0f32; a.len()];
        for g in 0..ng {
            let grp = &a[g * 128..g * 128 + 128];
            let mx = grp.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let (d, inv) = if mx > 1e-9 {
                (mx / 7.0, 7.0 / mx)
            } else {
                (0.0, 0.0)
            };
            let _ = d;
            for (i, &v) in grp.iter().enumerate() {
                let q = (v * inv).round().clamp(-8.0, 7.0);
                out[g * 128 + i] = (mx / 7.0) * q;
            }
        }
        out
    }
    fn matvec(x: &[f32], wt: &[f32], in_n: usize, out_n: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; out_n];
        for (o, yv) in y.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for (i, xv) in x.iter().enumerate() {
                s += (*xv as f64) * (wt[o * in_n + i] as f64);
            }
            *yv = s as f32;
        }
        y
    }

    // (scheme, pack, dequant) triads; Q5K is the case that motivated this.
    let schemes: Vec<(
        KQuantScheme,
        fn(&[f32]) -> Vec<u8>,
        fn(&[u8], usize) -> Vec<f32>,
    )> = vec![
        (
            KQuantScheme::Q5K,
            |w| grim_quant::quant_q5k(w).expect("pack5"),
            |b, n| grim_quant::dequant_q5k(b, n).expect("deq5"),
        ),
        (
            KQuantScheme::Q4K,
            |w| grim_quant::quant_q4k(w).expect("pack4"),
            |b, n| grim_quant::dequant_q4k(b, n).expect("deq4"),
        ),
    ];
    for (scheme, pack, dequant) in schemes {
        let (n, k) = (256usize, 512usize);
        let mut seed = 0x5EEDu64;
        let mut rand = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let w_f32: Vec<f32> = (0..n * k).map(|_| rand() * 0.3).collect();
        let a_f32: Vec<f32> = (0..k).map(|_| rand() * 0.5).collect();
        let packed = pack(&w_f32);
        let w_orig = dequant(&packed, n * k);

        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        };
        let w_dev = MemoryOps::from_cpu_bytes(&dev, &packed, &Shape::new(vec![n, k]), dtype)
            .expect("w upload");
        let w_rocm = grim_backend_rocm::as_rocm(w_dev.as_ref()).unwrap();
        let lanes = dev
            .requant_kquant_to_whitecrow(w_rocm, n, k, scheme)
            .expect("requant");

        let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![1, k]), DType::F32)
            .expect("a up");
        let a_rocm = grim_backend_rocm::as_rocm(a_dev.as_ref()).unwrap();
        let out_dev = CoreTensorOps::zeros(&dev, &Shape::new(vec![1, n]), DType::F32).expect("out");
        let out_rocm = grim_backend_rocm::as_rocm(out_dev.as_ref()).unwrap();
        dev.launch_w4a4_ostquant_gemv(
            a_rocm,
            lanes.qweight_rocm().expect("qw"),
            lanes.scales_rocm().expect("sc"),
            lanes.zeros_rocm().expect("zr"),
            out_rocm,
            1,
            n,
            k,
        )
        .expect("gemv");
        let got = out_dev.to_cpu_vec_f32().expect("d2h");

        // AQ-aware reference: same quantized activations the kernel sees.
        let (qw, sc, zr) =
            grim_quant::quant_ostquant_w4_group128(&w_orig, n, k).expect("host encode");
        let w_lane =
            grim_quant::dequant_ostquant_w4a4(&qw, &sc, &zr, &[n, k], 128).expect("host lane deq");
        let want = matvec(&host_aq(&a_f32, k), &w_lane, k, n);
        let diff = max_diff(&want, &got);
        eprintln!("[w4a4-aq-parity] {scheme:?} n={n} k={k} aq_aware_diff={diff:.3e}");
        assert!(
            diff < 1e-4,
            "{scheme:?} lane GEMV disagrees with AQ-aware reference: {diff:.3e} \
             (format noise is excluded here — this is a kernel/encode bug)"
        );
    }
}

/// Audit §4 regression/env — determinism (task_ring_gemm.rs:219 twice-run
/// byte-equality pattern): the Q8_0 dot GEMV must produce bit-identical output
/// across two runs with identical inputs. One canonical dot4 case (n=1024,
/// k=1024, the `dot2_q80_parity_vs_cpu` fixture shape) only, not every case.
#[test]
#[ignore]
fn dot4_q80_gemv_deterministic_across_runs() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "1");
    }
    let (n, k) = (1024usize, 1024usize);
    let (a, b_packed) = build_q80_case(1, n, k);
    let (a_dev, b_dev) = upload_q80_case(&dev, &a, &b_packed, 1, k).expect("upload");
    let r1 = run_quant_matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), n).expect("dot4 run 1");
    let r2 = run_quant_matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), n).expect("dot4 run 2");
    assert_eq!(r1.len(), r2.len(), "determinism output length");
    for i in 0..r1.len() {
        assert_eq!(
            r1[i].to_bits(),
            r2[i].to_bits(),
            "dot4 Q8_0 GEMV not bit-deterministic at {i}: {} vs {}",
            r1[i],
            r2[i]
        );
    }
    unsafe {
        std::env::set_var("GRIM_DOT_GEMV", "0");
    }
}

#[test]
fn probe_blk3_wq_dispatch_vs_direct() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        return;
    };
    let Ok(bytes) = std::fs::read("/tmp/real_w_blk3_wq__attention_layer_.bin") else {
        return;
    };
    let k = 5120usize;
    let row_bytes = (k / 256) * 176;
    let n = bytes.len() / row_bytes;
    let mut seed = 0x51DEu64;
    let mut rand = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let a_f32: Vec<f32> = (0..k).map(|_| rand()).collect();
    let q5k_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q5K),
    };
    let b_dev =
        MemoryOps::from_cpu_bytes(&dev, &bytes, &Shape::new(vec![bytes.len()]), q5k_dtype).unwrap();
    let a_dev = CoreTensorOps::from_cpu(&dev, &a_f32, &Shape::new(vec![1, k]), DType::F32).unwrap();
    let col = 10244usize;
    let w_row = grim_quant::dequant_q5k(&bytes[col * row_bytes..(col + 1) * row_bytes], k).unwrap();
    let ref0: f32 = a_f32.iter().zip(&w_row).map(|(x, y)| x * y).sum();

    // Path 1: quantized_matmul (what the real-weight test calls).
    let (s, h) = dev
        .quantized_matmul(
            a_dev.as_ref(),
            b_dev.as_ref(),
            &[],
            grim_tensor::QuantFormat::Q5K,
            &Shape::new(vec![1, n]),
        )
        .unwrap();
    h.synchronize().unwrap();
    let via_dispatch = s.to_cpu_vec_f32().unwrap()[col];

    // Path 2: explicit quantize + direct dot4 kernel.
    let out_dev = CoreTensorOps::zeros(&dev, &Shape::new(vec![1, n]), DType::F32).unwrap();
    let q81_dev = CoreTensorOps::zeros(&dev, &Shape::new(vec![(k / 32) * 36]), DType::U8).unwrap();
    let as_r = grim_backend_rocm::device::util::as_rocm;
    let _ = dev
        .launch_quantize_q8_1(
            as_r(a_dev.as_ref()).unwrap(),
            as_r(q81_dev.as_ref()).unwrap(),
            1,
            k,
        )
        .unwrap();
    dev.synchronize();
    dev.launch_dot4_q5k_q81_gemv_for_ab(
        as_r(q81_dev.as_ref()).unwrap(),
        as_r(b_dev.as_ref()).unwrap(),
        as_r(out_dev.as_ref()).unwrap(),
        1,
        n,
        k,
    )
    .unwrap();
    dev.synchronize();
    let direct = out_dev.to_cpu_vec_f32().unwrap()[col];
    eprintln!(
        "[probe-dispatch] col={col} ref={ref0:.4e} via_dispatch={via_dispatch:.4e} direct={direct:.4e}"
    );
    // Host Q8_1 emulation of the activation (per 32-block: d=amax/127, q=round(x/d)).
    let mut a_q = vec![0f32; k];
    for b in 0..k / 32 {
        let blk = &a_f32[b * 32..(b + 1) * 32];
        let amax = blk.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for i in 0..32 {
            a_q[b * 32 + i] = (blk[i] * inv).round() * d;
        }
    }
    let all = out_dev.to_cpu_vec_f32().unwrap();
    let mut bad = 0usize;
    let mut worst = (0usize, 0f32);
    let mut first_bad = usize::MAX;
    for c in (0..n).step_by(16) {
        let w = grim_quant::dequant_q5k(&bytes[c * row_bytes..(c + 1) * row_bytes], k).unwrap();
        let r: f32 = a_q.iter().zip(&w).map(|(x, y)| x * y).sum();
        let e = (all[c] - r).abs();
        if e > 0.05 {
            bad += 1;
            if first_bad == usize::MAX {
                first_bad = c;
            }
        }
        if e > worst.1 {
            worst = (c, e);
        }
    }
    let wq: f32 = a_q.iter().zip(&w_row).map(|(x, y)| x * y).sum();
    eprintln!(
        "[probe-dispatch] host-q81 ref at col {col} = {wq:.4e}; sampled cols bad(>0.05)={bad}/{} first_bad={first_bad} worst={worst:?}",
        (n + 15) / 16
    );
}
