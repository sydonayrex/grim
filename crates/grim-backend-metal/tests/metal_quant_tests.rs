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

    // Identical blocks mean every output element must be the same positive
    // value. The old row/col swap only wrote the first few entries under the
    // wrong guard, so unwritten zeros expose it.
    for (idx, got) in v.iter().enumerate() {
        assert!(*got > 0.0, "output[{idx}] was not computed: {got}");
        assert!(
            (got - v[0]).abs() < 1e-3,
            "output[{idx}] = {got} differs from output[0] = {}",
            v[0]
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
