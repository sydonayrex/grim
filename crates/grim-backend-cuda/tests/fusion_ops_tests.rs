//! GPU parity tests for the CUDA `FusionOps` implementations.
//!
//! Each fused entry point is diffed against an independent CPU reference that
//! spells out the composition it is allowed to replace - never against itself.

use grim_backend_cuda::CudaDevice;
use grim_tensor::dtype::{ArithType, DType, FloatPackScheme, Storage};
use grim_tensor::{CoreTensorOps, FusionOps, MemoryOps, QuantOps, Shape};

fn device_or_skip() -> Option<CudaDevice> {
    CudaDevice::new(0).ok()
}

fn as_u8_slice<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

/// MXFP4 E2M1 code -> value; identical to the kernel's constant LUT.
const MXFP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// A deterministic MXFP4 code in `0..16`.
fn code_for(i: usize) -> u8 {
    ((i * 7 + i / 3) % 16) as u8
}

/// A deterministic E8M0 shared exponent around 127 (scale near 1).
fn exp_for(col: usize, blk: usize) -> u8 {
    (120 + (col + blk) % 8) as u8
}

/// CPU oracle for the fused MXFP4 GEMM -> QK-Norm -> RoPE kernel.
///
/// Mirrors `grim_qk_norm_rope`: RMS over `head_dim`, gamma applied before the
/// rotation, interleaved or half-split pair layout, optional YaRN `inv_freq`
/// and `mscale` on sin/cos. Returns `(q_out, k_cache, v_cache)`.
#[allow(clippy::too_many_arguments)]
fn cpu_reference(
    x: &[f32],
    w: &[f32],
    gamma_q: &[f32],
    gamma_k: &[f32],
    positions: &[u32],
    inv_freq: Option<&[f32]>,
    m: usize,
    k: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    mscale: f32,
    eps: f32,
    max_seq_len: usize,
    interleaved: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_q = num_q_heads * head_dim;
    let n_k = num_kv_heads * head_dim;
    let n_total = n_q + 2 * n_k;
    let rotary_half = rotary_dim / 2;

    let mut q_out = vec![0.0f32; m * n_q];
    let mut k_cache = vec![0.0f32; max_seq_len * n_k];
    let mut v_cache = vec![0.0f32; max_seq_len * n_k];

    for row in 0..m {
        // Raw QKV projection: gemm_out[row, col] = sum_kk x[row, kk] * W[col, kk].
        let mut gemm = vec![0.0f32; n_total];
        for col in 0..n_total {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += x[row * k + kk] * w[col * k + kk];
            }
            gemm[col] = sum;
        }
        let pos = positions[row] as usize;

        for h in 0..num_q_heads {
            let base = h * head_dim;
            let ss: f32 = (0..head_dim).map(|d| gemm[base + d] * gemm[base + d]).sum();
            let rms = 1.0 / (ss / head_dim as f32 + eps).sqrt();
            for i in 0..rotary_half {
                let (d0, d1) = if interleaved {
                    (2 * i, 2 * i + 1)
                } else {
                    (i, i + rotary_half)
                };
                let v0 = gemm[base + d0] * rms * gamma_q[d0];
                let v1 = gemm[base + d1] * rms * gamma_q[d1];
                let freq = match inv_freq {
                    Some(f) => f[i],
                    None => 1.0 / rope_theta.powf((2 * i) as f32 / rotary_dim as f32),
                };
                let angle = pos as f32 * freq;
                let (s, c) = angle.sin_cos();
                let (c, s) = (c * mscale, s * mscale);
                let o = row * n_q + h * head_dim;
                q_out[o + d0] = v0 * c - v1 * s;
                q_out[o + d1] = v0 * s + v1 * c;
            }
            for d in rotary_dim..head_dim {
                let o = row * n_q + h * head_dim + d;
                q_out[o] = gemm[base + d] * rms * gamma_q[d];
            }
        }

        for h in 0..num_kv_heads {
            let base = n_q + h * head_dim;
            let ss: f32 = (0..head_dim).map(|d| gemm[base + d] * gemm[base + d]).sum();
            let rms = 1.0 / (ss / head_dim as f32 + eps).sqrt();
            for i in 0..rotary_half {
                let (d0, d1) = if interleaved {
                    (2 * i, 2 * i + 1)
                } else {
                    (i, i + rotary_half)
                };
                let v0 = gemm[base + d0] * rms * gamma_k[d0];
                let v1 = gemm[base + d1] * rms * gamma_k[d1];
                let freq = match inv_freq {
                    Some(f) => f[i],
                    None => 1.0 / rope_theta.powf((2 * i) as f32 / rotary_dim as f32),
                };
                let angle = pos as f32 * freq;
                let (s, c) = angle.sin_cos();
                let (c, s) = (c * mscale, s * mscale);
                if pos < max_seq_len {
                    let o = pos * n_k + h * head_dim;
                    k_cache[o + d0] = v0 * c - v1 * s;
                    k_cache[o + d1] = v0 * s + v1 * c;
                }
            }
            for d in rotary_dim..head_dim {
                if pos < max_seq_len {
                    k_cache[pos * n_k + h * head_dim + d] = gemm[base + d] * rms * gamma_k[d];
                }
            }
        }

        if pos < max_seq_len {
            for h in 0..num_kv_heads {
                let src = n_q + n_k + h * head_dim;
                let dst = pos * n_k + h * head_dim;
                v_cache[dst..dst + head_dim].copy_from_slice(&gemm[src..src + head_dim]);
            }
        }
    }

    (q_out, k_cache, v_cache)
}

/// Device-side harness shared by the two parity tests: packs the MXFP4
/// weights, runs the fused op, and returns the three output tensors.
type FusedOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

#[allow(clippy::too_many_arguments)]
fn run_fused(
    dev: &CudaDevice,
    x_data: &[f32],
    gamma_qk: &[f32],
    positions: Option<&[u32]>,
    inv_freq: Option<&[f32]>,
    m: usize,
    k: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    mscale: f32,
    eps: f32,
    max_seq_len: usize,
    interleaved: bool,
    stage_out_all: bool,
) -> FusedOut {
    let n_q = num_q_heads * head_dim;
    let n_k = num_kv_heads * head_dim;
    let n_total = n_q + 2 * n_k;

    // One code per weight, packed two per byte, one E8M0 exponent per 32.
    let mut w_codes = vec![0u8; n_total * k / 2];
    let mut w_dequant = vec![0.0f32; n_total * k];
    for j in 0..n_total * k {
        let code = code_for(j);
        w_codes[j / 2] |= code << (4 * (j % 2));
        let exp = exp_for(j / k, (j % k) / 32);
        w_dequant[j] = MXFP4_LUT[code as usize] * 2f32.powi(exp as i32 - 127);
    }
    let w_exps: Vec<u8> = (0..n_total * (k / 32))
        .map(|i| exp_for(i / (k / 32), i % (k / 32)))
        .collect();

    let x_shape = Shape::from_slice(&[m, k]);
    let gamma_shape = Shape::from_slice(&[head_dim]);
    let w_shape = Shape::from_slice(&[n_total, k]);
    let exps_shape = Shape::from_slice(&[w_exps.len()]);
    let q_shape = Shape::from_slice(&[m, n_q]);
    let kv_shape = Shape::from_slice(&[max_seq_len, n_k]);

    let x_dev = dev.from_cpu(x_data, &x_shape, DType::F32).unwrap();
    let gamma_dev = dev.from_cpu(gamma_qk, &gamma_shape, DType::F32).unwrap();
    let w_dev = dev
        .from_cpu_bytes(
            &w_codes,
            &w_shape,
            DType {
                arith: ArithType::F32,
                storage: Storage::FloatPack(FloatPackScheme::MxFp4),
            },
        )
        .unwrap();
    let exps_dev = dev
        .from_cpu_bytes(
            &w_exps,
            &exps_shape,
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )
        .unwrap();
    let pos_dev = positions.map(|p| {
        dev.from_cpu_bytes(as_u8_slice(p), &Shape::from_slice(&[p.len()]), DType::U32)
            .unwrap()
    });
    let inv_freq_dev = inv_freq.map(|f| {
        dev.from_cpu(f, &Shape::from_slice(&[f.len()]), DType::F32)
            .unwrap()
    });

    let q_out = dev.zeros(&q_shape, DType::F32).unwrap();
    let k_cache = dev.zeros(&kv_shape, DType::F32).unwrap();
    let v_cache = dev.zeros(&kv_shape, DType::F32).unwrap();
    let out_all = if stage_out_all {
        Some(dev.zeros(&Shape::from_slice(&[m, n_total]), DType::F32).unwrap())
    } else {
        None
    };

    let handle = dev
        .fused_mxfp4_gemm_qk_norm_rope_kv(
            x_dev.as_ref(),
            gamma_dev.as_ref(),
            gamma_dev.as_ref(),
            w_dev.as_ref(),
            exps_dev.as_ref(),
            Some(q_out.as_ref()),
            Some(k_cache.as_ref()),
            Some(v_cache.as_ref()),
            out_all.as_deref(),
            pos_dev.as_deref(),
            m,
            k,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            inv_freq_dev.as_deref(),
            mscale,
            eps,
            max_seq_len,
            interleaved,
        )
        .unwrap();
    handle.synchronize().unwrap();

    let gemm_staged = out_all
        .as_ref()
        .map(|s| s.to_cpu_vec_f32().unwrap())
        .unwrap_or_default();
    (
        q_out.to_cpu_vec_f32().unwrap(),
        k_cache.to_cpu_vec_f32().unwrap(),
        v_cache.to_cpu_vec_f32().unwrap(),
        gemm_staged,
        w_dequant,
    )
}

#[allow(clippy::too_many_arguments)]
fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let err = (a - e).abs();
        assert!(
            err <= tol * e.abs().max(1.0),
            "{label} mismatch at {i}: actual={a}, expected={e}, err={err}"
        );
    }
}

/// Full-rotary, interleaved pairs, explicit positions: the LFM2 default.
#[test]
fn test_fused_mxfp4_gemm_qk_norm_rope_kv_parity() {
    let Some(dev) = device_or_skip() else {
        return;
    };
    let (m, k) = (2usize, 64usize);
    let (num_q_heads, num_kv_heads) = (2usize, 1usize);
    let (head_dim, rotary_dim) = (16usize, 16usize);
    let (theta, eps, max_seq_len) = (10000.0f32, 1e-5f32, 16usize);
    let positions: Vec<u32> = vec![3, 1];

    let x_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.08).sin()).collect();
    let gamma_qk: Vec<f32> = (0..head_dim).map(|i| 1.0 + i as f32 * 0.01).collect();

    let (q_actual, k_actual, v_actual, _, w_dequant) = run_fused(
        &dev, &x_data, &gamma_qk, Some(&positions), None, m, k, num_q_heads, num_kv_heads,
        head_dim, rotary_dim, theta, 1.0, eps, max_seq_len, true, false,
    );

    let (q_expected, k_expected, v_expected) = cpu_reference(
        &x_data,
        &w_dequant,
        &gamma_qk,
        &gamma_qk,
        &positions,
        None,
        m,
        k,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        theta,
        1.0,
        eps,
        max_seq_len,
        true,
    );

    assert_close("Q", &q_actual, &q_expected, 1e-3);
    assert_close("K", &k_actual, &k_expected, 1e-3);
    assert_close("V", &v_actual, &v_expected, 1e-3);
}

/// Partial rotary, half-split pairs, YaRN `inv_freq` + `mscale`, null
/// positions (the kernel then uses the row index), and the GEMM staged
/// through `out_all`.
#[test]
fn test_fused_mxfp4_gemm_qk_norm_rope_kv_yarn_parity() {
    let Some(dev) = device_or_skip() else {
        return;
    };
    let (m, k) = (3usize, 32usize);
    let (num_q_heads, num_kv_heads) = (2usize, 2usize);
    let (head_dim, rotary_dim) = (8usize, 4usize);
    let (theta, eps, max_seq_len) = (500000.0f32, 1e-6f32, 8usize);
    // A null positions tensor makes the kernel use the row index; the CPU
    // oracle takes the same values explicitly.
    let positions: Vec<u32> = vec![0, 1, 2];
    let inv_freq: Vec<f32> = vec![1.0, 0.25];
    let mscale = 1.3f32;

    let x_data: Vec<f32> = (0..m * k).map(|i| ((i * 3) as f32 * 0.05).cos()).collect();
    let gamma_qk: Vec<f32> = (0..head_dim).map(|i| 0.9 + i as f32 * 0.02).collect();

    let (q_actual, k_actual, v_actual, gemm_staged, w_dequant) = run_fused(
        &dev,
        &x_data,
        &gamma_qk,
        None,
        Some(&inv_freq),
        m,
        k,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        theta,
        mscale,
        eps,
        max_seq_len,
        false,
        true,
    );

    let (q_expected, k_expected, v_expected) = cpu_reference(
        &x_data,
        &w_dequant,
        &gamma_qk,
        &gamma_qk,
        &positions,
        Some(&inv_freq),
        m,
        k,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        theta,
        mscale,
        eps,
        max_seq_len,
        false,
    );

    // out_all holds the raw [m, n_total] QKV projection.
    let n_total = (num_q_heads + 2 * num_kv_heads) * head_dim;
    let mut gemm_expected = vec![0.0f32; m * n_total];
    for row in 0..m {
        for col in 0..n_total {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += x_data[row * k + kk] * w_dequant[col * k + kk];
            }
            gemm_expected[row * n_total + col] = sum;
        }
    }

    assert_close("Q", &q_actual, &q_expected, 1e-3);
    assert_close("K", &k_actual, &k_expected, 1e-3);
    assert_close("V", &v_actual, &v_expected, 1e-3);
    assert_close("out_all", &gemm_staged, &gemm_expected, 1e-3);
}

/// IEEE half -> f32 without the `half` crate (a library dependency, not a
/// dev-dependency, so the integration test cannot import it).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x3FF) as u32;
    if exp == 0 {
        let v = frac as f32 * 2f32.powi(-24);
        return if sign == 1 { -v } else { v };
    }
    if exp == 31 {
        return if frac == 0 { f32::INFINITY } else { f32::NAN }
            * if sign == 1 { -1.0 } else { 1.0 };
    }
    f32::from_bits((sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13))
}

/// Fused SwiGLU + Q8_0 must be byte-identical to `silu_mul` followed by
/// `quantize(Q8_0)`, and each emitted block must reconstruct silu(gate)*up.
#[test]
fn test_silu_mul_quantize_matches_unfused_q8_0() {
    use grim_tensor::QuantFormat;

    let Some(dev) = device_or_skip() else {
        return;
    };
    let n = 128usize;
    let shape = Shape::new(vec![n]);
    let gate_data: Vec<f32> = (0..n).map(|i| (i as f32 - 64.0) * 0.11).collect();
    let up_data: Vec<f32> = (0..n).map(|i| ((i * 5) as f32 * 0.07).sin()).collect();

    let gate = dev.from_cpu(&gate_data, &shape, DType::F32).unwrap();
    let up = dev.from_cpu(&up_data, &shape, DType::F32).unwrap();

    let (q_fused, scales, handle) = dev
        .silu_mul_quantize(gate.as_ref(), up.as_ref(), QuantFormat::Q8_0, &shape)
        .unwrap();
    handle.synchronize().unwrap();

    // Unfused composition: grim_silu_mul then grim_quant_q8_0.
    let (y, h1) = dev.silu_mul(gate.as_ref(), up.as_ref(), &shape).unwrap();
    h1.synchronize().unwrap();
    let q_unfused = dev.quantize(y.as_ref(), QuantFormat::Q8_0).unwrap();
    let y_data = y.to_cpu_vec_f32().unwrap();

    let fused_bytes = q_fused
        .as_any()
        .downcast_ref::<grim_backend_cuda::CudaStorage>()
        .unwrap()
        .copy_to_host_raw_bytes()
        .unwrap();
    let unfused_bytes = q_unfused
        .as_any()
        .downcast_ref::<grim_backend_cuda::CudaStorage>()
        .unwrap()
        .copy_to_host_raw_bytes()
        .unwrap();
    assert_eq!(fused_bytes.len(), n / 32 * 34, "Q8_0 block byte count");
    assert_eq!(fused_bytes, unfused_bytes, "fused Q8_0 differs from silu_mul + quantize");
    assert_eq!(scales.to_cpu_vec_f32().unwrap().len(), 1);

    // Independent decode: q * block_scale must reproduce silu(gate)*up.
    for blk in 0..n / 32 {
        let block = &fused_bytes[blk * 34..(blk + 1) * 34];
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for lane in 0..32 {
            let q = block[2 + lane] as i8 as f32;
            let got = q * scale;
            let want = y_data[blk * 32 + lane];
            assert!(
                (got - want).abs() <= 0.51 * scale + 1e-4,
                "block {blk} lane {lane}: decoded {got} vs {want} (scale {scale})"
            );
        }
    }

    // Non-Q8_0 formats keep the unfused composition: FP8 must match too.
    let (q_fp8, _s, h8) = dev
        .silu_mul_quantize(gate.as_ref(), up.as_ref(), QuantFormat::Fp8, &shape)
        .unwrap();
    h8.synchronize().unwrap();
    let q_fp8_ref = dev.quantize(y.as_ref(), QuantFormat::Fp8).unwrap();
    assert_eq!(
        q_fp8
            .as_any()
            .downcast_ref::<grim_backend_cuda::CudaStorage>()
            .unwrap()
            .copy_to_host_raw_bytes()
            .unwrap(),
        q_fp8_ref
            .as_any()
            .downcast_ref::<grim_backend_cuda::CudaStorage>()
            .unwrap()
            .copy_to_host_raw_bytes()
            .unwrap(),
    );
}
