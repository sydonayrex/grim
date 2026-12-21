//! Unit tests for Metal quantize_on_device launchers.
//!
//! Validates that the device-side quantize kernels produce numerically
//! correct results via a quantize → dequantize round-trip, compared against
//! the CPU `grim_quant` reference.

use grim_backend_metal::MetalDevice;
use grim_tensor::dtype::{ArithType, DType, FloatPackScheme, KQuantScheme, QuantFormat, Storage};
use grim_tensor::{CoreTensorOps, MemoryOps, QuantOps, Shape};

#[test]
fn test_metal_quantize_q8_0_and_fp8() {
    let dev = MetalDevice::new(0).unwrap();

    let shape = Shape::new(vec![32]);
    let x_data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 4.0).collect();
    let x_storage = dev.from_cpu(&x_data, &shape, DType::F32).unwrap();

    // Quantize to Q8_0
    let (q8_storage, h1) = dev
        .quantize_on_device(x_storage.as_ref(), QuantFormat::Q8_0)
        .unwrap();
    h1.synchronize().unwrap();
    assert_eq!(
        q8_storage.dtype().storage,
        Storage::KQuant(KQuantScheme::Q80)
    );

    // Quantize to FP8
    let (fp8_storage, h2) = dev
        .quantize_on_device(x_storage.as_ref(), QuantFormat::Fp8)
        .unwrap();
    h2.synchronize().unwrap();
    assert_eq!(
        fp8_storage.dtype().storage,
        Storage::FloatPack(FloatPackScheme::Fp8)
    );
}

#[test]
fn test_metal_quantize_q8_0_roundtrip() {
    let dev = MetalDevice::new(0).unwrap();

    let n = 64;
    let input: Vec<f32> = (0..n)
        .map(|i| {
            let x = (i as f32 + 1.0) * 0.1;
            if i % 2 == 0 { x } else { -x }
        })
        .collect();
    let shape = Shape::new(vec![n]);
    let x = dev.from_cpu(&input, &shape, DType::F32).unwrap();

    let (q, h) = dev
        .quantize_on_device(x.as_ref(), QuantFormat::Q8_0)
        .unwrap();
    h.synchronize().unwrap();

    // to_cpu_vec_f32 dequantizes the packed Q8_0 bytes back to F32.
    let deq = q.to_cpu_vec_f32().unwrap();

    let max_abs = input.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let tolerance = (max_abs / 127.0).max(1e-6);
    let max_err = input
        .iter()
        .zip(deq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert!(
        max_err <= tolerance,
        "Metal Q8_0 roundtrip max error {max_err} exceeds tolerance {tolerance}"
    );
}

#[test]
fn test_metal_quantize_fp8_roundtrip() {
    let dev = MetalDevice::new(0).unwrap();

    let n = 64;
    let input: Vec<f32> = (0..n)
        .map(|i| ((i as f32 - 32.0) / 10.0).cos() * 2.0)
        .collect();
    let shape = Shape::new(vec![n]);
    let x = dev.from_cpu(&input, &shape, DType::F32).unwrap();

    let (q, h) = dev
        .quantize_on_device(x.as_ref(), QuantFormat::Fp8)
        .unwrap();
    h.synchronize().unwrap();

    let deq = q.to_cpu_vec_f32().unwrap();

    let max_err = input
        .iter()
        .zip(deq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert!(
        max_err < 0.5,
        "Metal FP8 roundtrip max error {max_err} exceeds 0.5"
    );
}

#[test]
fn test_metal_fused_iq2xxs_gemm_covers_full_output() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 64usize, 256usize);

    let a = dev
        .from_cpu(&vec![1.0f32; m * k], &Shape::new(vec![m, k]), DType::F32)
        .unwrap();

    // One 66-byte IQ2XXS block per output column: fp16 scale 1.0 + code bytes.
    let mut bytes = Vec::with_capacity(n * 66);
    for _ in 0..n {
        bytes.extend_from_slice(&[0x00, 0x3C]); // half 1.0
        bytes.extend_from_slice(&[0xFFu8; 64]);
    }
    let b_dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::IQ2XXS),
    };
    let b = dev
        .from_cpu_bytes(&bytes, &Shape::new(vec![n * k]), b_dtype)
        .unwrap();

    let (out, handle) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    handle.synchronize().unwrap();
    let v = out.to_cpu_vec_f32().unwrap();
    assert_eq!(v.len(), m * n);

    // Exact-decode parity: all blocks are identical, so column j of the
    // output is sum over the oracle's dequantized weights for that column.
    let w = grim_quant::dequant_iq2xxs(&bytes, n * k).unwrap();
    for j in 0..n {
        let want: f32 = w[j * k..(j + 1) * k].iter().sum();
        assert!(
            (v[j] - want).abs() < 1e-2 * want.abs().max(1.0),
            "column {j}: got {} want {want}",
            v[j]
        );
        assert!(
            (v[j] - v[0]).abs() < 1e-3,
            "column {j} = {} differs from column 0 = {}",
            v[j],
            v[0]
        );
        assert!(
            (v[n + j] - v[0]).abs() < 1e-3,
            "row 1 column {j} = {} differs from row 0",
            v[n + j]
        );
    }
}

#[test]
fn test_metal_quantize_is_ready_on_return() {
    let dev = MetalDevice::new(0).unwrap();
    let n = 64;
    let input: Vec<f32> = (0..n).map(|i| (i as f32 - 32.0) / 8.0).collect();
    let x = dev.from_cpu(&input, &Shape::new(vec![n]), DType::F32).unwrap();

    // `quantize` returns storage without a handle: the GPU work must already
    // be committed and finished, or this readback races it.
    let q = dev.quantize(x.as_ref(), QuantFormat::Q8_0).unwrap();
    let deq = q.to_cpu_vec_f32().unwrap();

    let max_abs = input.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let tolerance = (max_abs / 127.0).max(1e-6) * 1.01;
    let max_err = input
        .iter()
        .zip(deq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= tolerance,
        "quantize readback raced the GPU: max error {max_err} > {tolerance}"
    );
}

fn pack_mxfp4(weights: &[Vec<f32>]) -> Vec<u8> {
    // Inverse of mxfp4_row for weights drawn from the E2M1 set with exp 127.
    let code = |v: f32| -> u8 {
        let table = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let idx = table.iter().position(|t| (*t - v.abs()).abs() < 1e-6).unwrap();
        idx as u8 | if v < 0.0 { 8 } else { 0 }
    };
    let k = weights[0].len();
    let mut out = Vec::new();
    for row in weights {
        for i in (0..k).step_by(2) {
            out.push(code(row[i]) | (code(row[i + 1]) << 4));
        }
        out.extend(std::iter::repeat_n(127u8, k / 32));
    }
    out
}

fn fused_reference(
    x: &[f32],
    gamma: &[f32],
    q_w: &[Vec<f32>],
    k_w: &[Vec<f32>],
    v_w: &[Vec<f32>],
    pos: f32,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    interleaved: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let kdim = x.len();
    let rms = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / kdim as f32 + 1e-5).sqrt();
    let proj = |w: &[Vec<f32>], col: usize| -> f32 {
        let mut acc = 0.0f32;
        for i in 0..kdim {
            acc += x[i] * gamma[i] * w[col][i];
        }
        acc * rms
    };
    let rope = |w: &[Vec<f32>], head_base: usize, d: usize, acc: f32| -> f32 {
        if d >= rotary_dim {
            return acc;
        }
        let rot_half = rotary_dim / 2;
        let pair_idx = if interleaved { d / 2 } else { d % rot_half };
        let is_second = if interleaved { d % 2 == 1 } else { d >= rot_half };
        let freq = 1.0 / theta.powf(2.0 * pair_idx as f32 / rotary_dim as f32);
        let angle = pos * freq;
        let (s, c) = angle.sin_cos();
        let partner_d = if interleaved {
            d ^ 1
        } else if d < rot_half {
            d + rot_half
        } else {
            d - rot_half
        };
        let partner = proj(w, head_base + partner_d);
        if is_second {
            partner * s + acc * c
        } else {
            acc * c - partner * s
        }
    };
    let q = (0..q_w.len())
        .map(|j| rope(q_w, (j / head_dim) * head_dim, j % head_dim, proj(q_w, j)))
        .collect();
    let k = (0..k_w.len())
        .map(|j| rope(k_w, (j / head_dim) * head_dim, j % head_dim, proj(k_w, j)))
        .collect();
    let v = (0..v_w.len()).map(|j| proj(v_w, j)).collect();
    (q, k, v)
}

#[test]
fn test_metal_fused_rmsnorm_mxfp4_gemm_rope_kv() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, k, head_dim, n_kv_heads, rotary, theta) = (1usize, 32usize, 4usize, 1usize, 4usize, 10000.0f32);
    let q_dim = 2 * head_dim; // two query heads
    let kv_dim = n_kv_heads * head_dim;
    let x: Vec<f32> = (0..k).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let gamma: Vec<f32> = (0..k).map(|i| 1.0 + (i % 3) as f32 * 0.25).collect();

    // Non-uniform weights so per-head RoPE and partner exchange are observable.
    let e2m1 = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let make_w = |cols: usize, seed: usize| -> Vec<Vec<f32>> {
        (0..cols)
            .map(|c| (0..k).map(|i| e2m1[(c + i + seed) % 8]).collect())
            .collect()
    };
    let q_w = make_w(q_dim, 0);
    let k_w = make_w(kv_dim, 3);
    let v_w = make_w(kv_dim, 5);

    for interleaved in [false, true] {
        let x_s = dev.from_cpu(&x, &Shape::new(vec![m, k]), DType::F32).unwrap();
        let gamma_s = dev.from_cpu(&gamma, &Shape::new(vec![k]), DType::F32).unwrap();
        let wq = dev.from_cpu_bytes(&pack_mxfp4(&q_w), &Shape::new(vec![q_dim * (k / 2 + k / 32)]), DType::F32).unwrap();
        let wk = dev.from_cpu_bytes(&pack_mxfp4(&k_w), &Shape::new(vec![kv_dim * (k / 2 + k / 32)]), DType::F32).unwrap();
        let wv = dev.from_cpu_bytes(&pack_mxfp4(&v_w), &Shape::new(vec![kv_dim * (k / 2 + k / 32)]), DType::F32).unwrap();
        let q_out = dev.zeros(&Shape::new(vec![m, q_dim]), DType::F32).unwrap();
        let seq = 8usize;
        let k_cache = dev.zeros(&Shape::new(vec![seq, kv_dim]), DType::F32).unwrap();
        let v_cache = dev.zeros(&Shape::new(vec![seq, kv_dim]), DType::F32).unwrap();
        let pos = 3.0f32;
        let positions = dev.from_cpu(&[pos], &Shape::new(vec![m]), DType::F32).unwrap();

        let handle = dev
            .fused_rmsnorm_mxfp4_gemm_rope_kv(
                x_s.as_ref(), gamma_s.as_ref(), wq.as_ref(), wk.as_ref(), wv.as_ref(),
                Some(q_out.as_ref()), Some(k_cache.as_ref()), Some(v_cache.as_ref()),
                Some(positions.as_ref()),
                m, k, q_dim, kv_dim, rotary, theta, n_kv_heads, head_dim, interleaved,
            )
            .unwrap();
        handle.synchronize().unwrap();

        let (q_ref, k_ref, v_ref) =
            fused_reference(&x, &gamma, &q_w, &k_w, &v_w, pos, head_dim, rotary, theta, interleaved);
        let q_got = q_out.to_cpu_vec_f32().unwrap();
        let k_got = k_cache.to_cpu_vec_f32().unwrap();
        let v_got = v_cache.to_cpu_vec_f32().unwrap();
        let ctx = if interleaved { "interleaved" } else { "half-split" };

        for j in 0..q_dim {
            assert!((q_got[j] - q_ref[j]).abs() < 1e-3, "{ctx} q[{j}]: got {} want {}", q_got[j], q_ref[j]);
        }
        // KV caches are indexed by position, and V must not be offset by kv_dim.
        let p = pos as usize;
        for j in 0..kv_dim {
            assert!((k_got[p * kv_dim + j] - k_ref[j]).abs() < 1e-3, "{ctx} k[{j}]");
            assert_eq!(k_got[j], 0.0, "{ctx} k cache wrote at the wrong position");
            assert!((v_got[p * kv_dim + j] - v_ref[j]).abs() < 1e-3, "{ctx} v[{j}]");
            assert_eq!(v_got[j], 0.0, "{ctx} v cache wrote at the wrong position");
        }
    }
}

fn quant_roundtrip_err(dev: &MetalDevice, input: &[f32], format: QuantFormat) -> f32 {
    let x = dev
        .from_cpu(input, &Shape::new(vec![input.len()]), DType::F32)
        .unwrap();
    let (q, h) = dev.quantize_on_device(x.as_ref(), format).unwrap();
    h.synchronize().unwrap();
    let deq = q.to_cpu_vec_f32().unwrap();
    input
        .iter()
        .zip(deq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_metal_quantize_mxfp4_mxfp8_q4k_roundtrip() {
    let dev = MetalDevice::new(0).unwrap();
    let input: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin() * 2.0).collect();
    let max_abs = input.iter().map(|v| v.abs()).fold(0.0f32, f32::max);

    let mx4 = quant_roundtrip_err(&dev, &input, QuantFormat::Fp4Block16);
    assert!(
        mx4 <= max_abs * 0.30,
        "MXFP4 roundtrip error {mx4} too large (max_abs {max_abs})"
    );

    let mx8 = quant_roundtrip_err(&dev, &input, QuantFormat::Fp8Block16);
    assert!(
        mx8 <= max_abs * 0.10,
        "MXFP8 roundtrip error {mx8} too large (max_abs {max_abs})"
    );

    let q4k = quant_roundtrip_err(&dev, &input, QuantFormat::Q4K);
    assert!(
        q4k <= max_abs * 0.15,
        "Q4K roundtrip error {q4k} too large (max_abs {max_abs})"
    );
}

#[test]
fn test_metal_gptq_dequant_gemm() {
    use grim_tensor::dtype::{GroupQuantScheme, GpuIntConfig};
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k, group_size, bits) = (2usize, 2usize, 8usize, 4usize, 4u8);
    let vpw = 8usize;

    // qweight: one u32 per (k/vpw, col); qzeros: one u32 per (group, col/vpw).
    let qw: [u32; 2] = [0x8765_4321, 0xFEDC_BA98];
    let qz: [u32; 2] = [0x21, 0x43];
    let sc: [f32; 4] = [0.5, 1.0, 2.0, 0.25];
    let mut blob = Vec::new();
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qw { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qz { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for v in sc { blob.extend_from_slice(&v.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());

    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &blob,
            &Shape::new(vec![blob.len()]),
            DType {
                arith: ArithType::F32,
                storage: Storage::GroupInt(GpuIntConfig {
                    bits,
                    group_size,
                    scheme: GroupQuantScheme::Symmetric,
                    desc_act: false,
                }),
            },
        )
        .unwrap();

    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let group = kk / group_size;
                let code = ((qw[col] >> ((kk % vpw) * bits as usize)) & 0xF) as f32;
                let zero = ((qz[group] >> (col * bits as usize)) & 0xF) as f32;
                acc += a_data[row * k + kk] * (code - zero) * sc[group * n + col];
            }
            want[row * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_awq_dequant_gemm() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k, group_size, bits, vpw) = (2usize, 2usize, 8usize, 4usize, 4u8, 8usize);
    let qw: [u32; 2] = [0x8765_4321, 0xFEDC_BA98];
    let qz: [u32; 2] = [0x21, 0x43];
    let sc: [f32; 4] = [0.5, 2.0, 1.0, 0.25];

    let mut blob = Vec::new();
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qw { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qz { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for v in sc { blob.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes()); }

    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &blob,
            &Shape::new(vec![blob.len()]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Awq(grim_tensor::dtype::AwqStorageConfig { bits, group_size }),
            },
        )
        .unwrap();

    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let groups_per_row = k.div_ceil(group_size);
    let mut want = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let group = kk / group_size;
                let code = ((qw[col] >> ((kk % vpw) * bits as usize)) & 0xF) as f32;
                let zero = ((qz[group] >> (col * bits as usize)) & 0xF) as f32;
                acc += a_data[row * k + kk]
                    * (code - zero)
                    * sc[col * groups_per_row + group];
            }
            want[row * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_marlin_w4a16_gemm() {
    use grim_tensor::dtype::W4A16Config;
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k, group_size) = (2usize, 2usize, 8usize, 8usize);
    let qw: [u32; 2] = [0x7654_3210, 0xFEDC_BA98];
    let sc: [f32; 2] = [0.5, 2.0];

    let mut blob = Vec::new();
    for w in qw { blob.extend_from_slice(&w.to_le_bytes()); }
    for v in sc { blob.extend_from_slice(&v.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());

    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &blob,
            &Shape::new(vec![blob.len()]),
            DType {
                arith: ArithType::F32,
                storage: Storage::W4A16(W4A16Config { group_size }),
            },
        )
        .unwrap();

    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let nib = ((qw[col] >> (kk * 4)) & 0xF) as i32;
                acc += a_data[row * k + kk] * ((nib - 8) as f32) * sc[col];
            }
            want[row * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_gemm_iq4nl() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    // One 18-byte IQ4_NL block per column (k = 32).
    let b_bytes: Vec<u8> = (0..n * 18).map(|i| ((i * 37 + 11) % 256) as u8).collect();

    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ4NL) },
        )
        .unwrap();
    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq4nl(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * w[col * k + ki];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_gemm_iq4xs() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    // One 136-byte IQ4_XS block per column (k = 256).
    let b_bytes: Vec<u8> = (0..n * 136).map(|i| ((i * 37 + 11) % 256) as u8).collect();

    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ4XS) },
        )
        .unwrap();
    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq4xs(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for ki in 0..k {
                acc += a_data[i * k + ki] * w[col * k + ki];
            }
            want[i * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_mxfp8() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 3usize, 32usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25, 1.5, -0.5];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();

    let mut b_bytes = Vec::new();
    let mut codes = vec![vec![0u8; k]; n];
    let mut exps = vec![0u8; n];
    for col in 0..n {
        let exp = 124u8 + (col as u8 % 4);
        exps[col] = exp;
        b_bytes.push(exp);
        for ig in 0..32 {
            let code = ((col * 17 + ig * 5 + 3) % 0x70) as u8;
            codes[col][ig] = code;
            b_bytes.push(code);
        }
    }
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::MxFp8) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let e4m3 = |c: u8| -> f32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((c >> 3) & 0x0F) as i32;
        let mant = (c & 0x07) as f32;
        if exp == 0 { sign * mant * 2.0f32.powi(-9) } else { sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
    };
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                let blk_scale = 2.0f32.powi(exps[col] as i32 - 127);
                acc += dy_data[row * n + col] * e4m3(codes[col][kk % 32]) * blk_scale;
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_q4k() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let b_bytes: Vec<u8> = (0..n * 144).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::Q4K) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_q4k(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * w[col * k + kk];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_fp8() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 3usize, 16usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25, 1.5, -0.5];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    // Normal E4M3 codes only.
    let b_bytes: Vec<u8> = (0..n * k).map(|i| ((i * 13 + 5) % 0x70) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::Fp8) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let e4m3 = |c: u8| -> f32 {
        let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((c >> 3) & 0x0F) as i32;
        let mant = (c & 0x07) as f32;
        if exp == 0 { sign * mant * 2.0f32.powi(-9) } else { sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
    };
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * e4m3(b_bytes[col * k + kk]);
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_iq4nl() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    // One 18-byte IQ4_NL block per column (k = 32).
    let b_bytes: Vec<u8> = (0..n * 18).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ4NL) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq4nl(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * w[col * k + kk];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_iq4xs() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    // One 136-byte IQ4_XS block per column (k = 256).
    let b_bytes: Vec<u8> = (0..n * 136).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ4XS) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq4xs(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * w[col * k + kk];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_iq2xxs() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let b_bytes: Vec<u8> = (0..n * 66).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ2XXS) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq2xxs(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * w[col * k + kk];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_iq2xs() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let b_bytes: Vec<u8> = (0..n * 74).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ2XS) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq2xs(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * w[col * k + kk];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_iq2s() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let b_bytes: Vec<u8> = (0..n * 82).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ2S) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq2s(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * w[col * k + kk];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_iq3xxs() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let b_bytes: Vec<u8> = (0..n * 98).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ3XXS) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq3xxs(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * w[col * k + kk];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_iq3s() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 256usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let b_bytes: Vec<u8> = (0..n * 110).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ3S) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let w = grim_quant::dequant_iq3s(&b_bytes, n * k).unwrap();
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * w[col * k + kk];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_awq() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k, group_size, bits, vpw) = (2usize, 2usize, 8usize, 4usize, 4u8, 8usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();

    let qw: [u32; 2] = [0x8765_4321, 0xFEDC_BA98];
    let qz: [u32; 2] = [0x21, 0x43];
    let sc: [f32; 4] = [0.5, 2.0, 1.0, 0.25];
    let mut blob = Vec::new();
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qw { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qz { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for v in sc { blob.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes()); }

    let b = dev
        .from_cpu_bytes(
            &blob,
            &Shape::new(vec![blob.len()]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Awq(grim_tensor::dtype::AwqStorageConfig { bits, group_size }),
            },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let groups_per_row = k.div_ceil(group_size);
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                let group = kk / group_size;
                let code = ((qw[col] >> ((kk % vpw) * bits as usize)) & 0xF) as f32;
                let zero = ((qz[group] >> (col * bits as usize)) & 0xF) as f32;
                acc += dy_data[row * n + col]
                    * (code - zero)
                    * sc[col * groups_per_row + group];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_marlin() {
    use grim_tensor::dtype::W4A16Config;
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k, group_size) = (2usize, 2usize, 8usize, 4usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let qw: [u32; 2] = [0x7654_3210, 0xFEDC_BA98];
    let sc: [f32; 4] = [0.5, 2.0, 1.0, 0.25];
    let mut blob = Vec::new();
    for w in qw { blob.extend_from_slice(&w.to_le_bytes()); }
    for v in sc { blob.extend_from_slice(&v.to_le_bytes()); }
    let b = dev
        .from_cpu_bytes(
            &blob,
            &Shape::new(vec![blob.len()]),
            DType { arith: ArithType::F32, storage: Storage::W4A16(W4A16Config { group_size }) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                let nib = ((qw[col] >> ((kk % 8) * 4)) & 0xF) as i32 - 8;
                acc += dy_data[row * n + col] * (nib as f32) * sc[(kk / group_size) * n + col];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_mxfp4() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let mut b_bytes = Vec::new();
    let mut codes = vec![vec![0i32; k]; n];
    let mut exps = vec![0u8; n];
    for col in 0..n {
        let exp = 125u8 + col as u8;
        exps[col] = exp;
        b_bytes.push(exp);
        for j in 0..16 {
            let lo = ((col * 3 + j) % 8) as u8;
            let hi = ((col * 5 + j * 2) % 8) as u8;
            b_bytes.push(lo | (hi << 4));
            codes[col][j * 2] = lo as i32;
            codes[col][j * 2 + 1] = hi as i32;
        }
    }
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::MxFp4) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let e2m1 = |c: i32| -> f32 {
        let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
        if c & 8 != 0 { -mag } else { mag }
    };
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                let blk_scale = 2.0f32.powi(exps[col] as i32 - 127);
                acc += dy_data[row * n + col] * e2m1(codes[col][kk]) * blk_scale;
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_silu_mul_quant_q8_0() {
    let dev = MetalDevice::new(0).unwrap();
    let n = 64usize;
    let x_data: Vec<f32> = (0..n).map(|i| (i as f32 - 32.0) / 8.0).collect();
    let gate_data: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();
    let shape = Shape::new(vec![n]);
    let x = dev.from_cpu(&x_data, &shape, DType::F32).unwrap();
    let gate = dev.from_cpu(&gate_data, &shape, DType::F32).unwrap();

    let (packed, h) = dev.silu_mul_quant_q8_0(x.as_ref(), gate.as_ref(), &shape).unwrap();
    h.synchronize().unwrap();
    let got = packed.to_cpu_vec_f32().unwrap();

    // CPU reference: per 32-block, scale = f16(amax/127), q = round(v/scale).
    let mut want = Vec::with_capacity(n);
    for blk in 0..n / 32 {
        let vals: Vec<f32> = (0..32)
            .map(|j| {
                let i = blk * 32 + j;
                let xv = x_data[i];
                (xv / (1.0 + (-xv).exp())) * gate_data[i]
            })
            .collect();
        let amax = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = half::f16::from_f32(amax / 127.0).to_f32();
        for v in &vals {
            let q = if d > 0.0 { (v / d).round().clamp(-128.0, 127.0) } else { 0.0 };
            want.push(d * q);
        }
    }
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_nvfp4() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let subs = k / 16;
    let mut b_bytes = Vec::new();
    let mut codes = vec![vec![0i32; k]; n];
    let mut scales = vec![vec![0f32; subs]; n];
    for col in 0..n {
        for sub in 0..subs {
            let sc = 0x38 + (((col + sub) % 4) as u8) * 2;
            b_bytes.push(sc);
            for j in 0..8 {
                let lo = (((col * 13 + sub * 7 + j * 3) % 8) as u8) & 0x7;
                let hi = (((col * 5 + sub * 11 + j * 9) % 8) as u8) & 0x7;
                b_bytes.push(lo | (hi << 4));
                codes[col][sub * 16 + j * 2] = lo as i32;
                codes[col][sub * 16 + j * 2 + 1] = hi as i32;
            }
            // E4M3 decode of the scale byte for the reference.
            let c = sc;
            let sign = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
            let e = ((c >> 3) & 0x0F) as i32;
            let mt = (c & 0x07) as f32;
            scales[col][sub] = if e == 0 { sign * mt * 2.0f32.powi(-9) } else { sign * (1.0 + mt / 8.0) * 2.0f32.powi(e - 7) };
        }
    }
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::NvFp4) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let e2m1 = |c: i32| -> f32 { [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] };
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * e2m1(codes[col][kk]) * scales[col][kk / 16];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_fused_dequant_backward_gemm_nutfp4() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k) = (2usize, 2usize, 32usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let subs = k / 16;
    let mut b_bytes = Vec::new();
    let mut codes = vec![vec![0i32; k]; n];
    let mut scales = vec![vec![0f32; subs]; n];
    for col in 0..n {
        for sub in 0..subs {
            let sc = ((33 + ((col + sub) % 3)) as u8) << 2;
            b_bytes.push(sc);
            for j in 0..8 {
                let lo = (((col * 13 + sub * 7 + j * 3) % 7) + 1) as u8;
                let hi = (((col * 5 + sub * 11 + j * 9) % 7) + 1) as u8;
                b_bytes.push(lo | (hi << 4));
                codes[col][sub * 16 + j * 2] = lo as i32;
                codes[col][sub * 16 + j * 2 + 1] = hi as i32;
            }
            scales[col][sub] = 2.0f32.powi(((sc >> 2) as i32) - 31);
        }
    }
    let b = dev
        .from_cpu_bytes(
            &b_bytes,
            &Shape::new(vec![b_bytes.len()]),
            DType { arith: ArithType::F32, storage: Storage::FloatPack(FloatPackScheme::NutFp4) },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let e2m1 = |c: i32| -> f32 { [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] };
    let mut want = vec![0.0f32; m * k];
    for row in 0..m {
        for kk in 0..k {
            let mut acc = 0.0f32;
            for col in 0..n {
                acc += dy_data[row * n + col] * e2m1(codes[col][kk]) * scales[col][kk / 16];
            }
            want[row * k + kk] = acc;
        }
    }
    let got = dx.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "dx[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_gptq_3bit_dequant_gemm() {
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k, group_size) = (2usize, 2usize, 32usize, 32usize);
    let qw: [u32; 6] = [
        0xAAAA_AAAA, 0xBBBB_BBBB, 0xCCCC_CCCC, 0xDDDD_DDDD, 0xEEEE_EEEE, 0xFFFF_FFFF,
    ];
    let qz: [u32; 3] = [0x1234_5678, 0x9ABC_DEF0, 0x0F1E_2D3C];
    let sc: [f32; 2] = [0.5, 2.0];

    let mut blob = Vec::new();
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qw { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qz { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for v in sc { blob.extend_from_slice(&v.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());

    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
    let a = dev.from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let b = dev
        .from_cpu_bytes(
            &blob,
            &Shape::new(vec![blob.len()]),
            DType {
                arith: ArithType::F32,
                storage: Storage::GroupInt(grim_tensor::dtype::GpuIntConfig {
                    bits: 3,
                    group_size,
                    scheme: grim_tensor::dtype::GroupQuantScheme::Symmetric,
                    desc_act: false,
                }),
            },
        )
        .unwrap();

    let (out, h) = dev
        .quantized_matmul(a.as_ref(), b.as_ref(), &[], QuantFormat::Q8_0, &Shape::new(vec![m, n]))
        .unwrap();
    h.synchronize().unwrap();

    // Reference mirrors grim_gptq_read_code3's indexing.
    let extract3 = |w0: u32, w1: u32, w2: u32, bit: i32| -> u32 {
        match bit {
            0..=31 => (w0 >> bit) & 7,
            32..=63 => (w1 >> (bit - 32)) & 7,
            _ => (w2 >> (bit - 64)) & 7,
        }
    };
    let mut want = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let group = kk / group_size;
                let lane = (kk % 32) as i32;
                let code = extract3(qw[col], qw[col + 1], qw[col + 2], lane * 3);
                let zbase = col / 32 * 3;
                let zero = extract3(qz[zbase], qz[zbase + 1], qz[zbase + 2], (col % 32) as i32 * 3) + 1;
                acc += a_data[row * k + kk] * (code as f32 - zero as f32) * sc[group * n + col];
            }
            want[row * n + col] = acc;
        }
    }
    let got = out.to_cpu_vec_f32().unwrap();
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "out[{i}]: got {g} want {w}");
    }
}

#[test]
fn test_metal_gptq_backward_gemm() {
    use grim_tensor::dtype::{GroupQuantScheme, GpuIntConfig};
    let dev = MetalDevice::new(0).unwrap();
    let (m, n, k, group_size, bits, vpw) = (2usize, 2usize, 8usize, 4usize, 4u8, 8usize);
    let dy_data = [0.5f32, -1.0, 2.0, 0.25];
    let dy = dev.from_cpu(&dy_data, &Shape::new(vec![m, n]), DType::F32).unwrap();

    let qw: [u32; 2] = [0x8765_4321, 0xFEDC_BA98];
    let qz: [u32; 2] = [0x21, 0x43];
    let sc: [f32; 4] = [0.5, 1.0, 2.0, 0.25];
    let mut blob = Vec::new();
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qw { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for w in qz { blob.extend_from_slice(&w.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());
    for v in sc { blob.extend_from_slice(&v.to_le_bytes()); }
    blob.extend_from_slice(&0u64.to_le_bytes());

    let b = dev
        .from_cpu_bytes(
            &blob,
            &Shape::new(vec![blob.len()]),
            DType {
                arith: ArithType::F32,
                storage: Storage::GroupInt(GpuIntConfig {
                    bits,
                    group_size,
                    scheme: GroupQuantScheme::Symmetric,
                    desc_act: false,
                }),
            },
        )
        .unwrap();

    let (dx, h) = dev
        .quantized_matmul_backward_dx(dy.as_ref(), b.as_ref(), &[], 8, m, n, k, &Shape::new(vec![m, k]), None)
        .unwrap();
    h.synchronize().unwrap();

    let got = dx.to_cpu_vec_f32().unwrap();
    for row in 0..m {
        for kk in 0..k {
            let group = kk / group_size;
            let mut want = 0.0f32;
            for col in 0..n {
                let code = ((qw[col] >> ((kk % vpw) * bits as usize)) & 0xF) as f32;
                let zero = ((qz[group] >> (col * bits as usize)) & 0xF) as f32;
                want += dy_data[row * n + col] * (code - zero) * sc[group * n + col];
            }
            let idx = row * k + kk;
            assert!((got[idx] - want).abs() < 1e-4, "dx[{idx}]: got {} want {want}", got[idx]);
        }
    }
}
