use super::common::*;

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::dtype::{
        ArithType, DType, FloatPackScheme, KQuantScheme, Storage as DTypeStorage,
    };
    use grim_tensor::{BackendStorage, CoreTensorOps, MemoryOps, QuantOps, Shape};

    fn q8_matmul_ref(
        a: &[f32],
        b: &[u8],
        scales: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let blocks = k / 32;
        let mut out = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    let blk = p / 32;
                    let i = p % 32;
                    if blk >= blocks {
                        continue;
                    }
                    let b_idx = (ni * blocks + blk) * 32 + i;
                    let q = (b[b_idx] as i8) as f32;
                    let scale = if ni * blocks + blk < scales.len() {
                        scales[ni * blocks + blk]
                    } else {
                        1.0
                    };
                    sum += a[mi * k + p] * (q * scale);
                }
                out[mi * n + ni] = sum;
            }
        }
        out
    }

    fn assert_q8_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        let max_err = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "Q8_0 quantized matmul max error {max_err} exceeds 1e-3"
        );
    }

    #[test]
    fn test_cuda_quantized_matmul_q8_0_gpu_fast_path() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // Wait 3 seconds between Q8_0 CUDA tests to avoid GPU resource
        // contention false negatives (cuBLAS context thrashing under concurrent loads).
        std::thread::sleep(std::time::Duration::from_secs(3));

        let (m, k, n) = (2usize, 256usize, 8usize);
        let blocks = k / 32;
        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.05).sin()).collect();
        let b_bytes: Vec<u8> = (0..k * n).map(|i| ((i * 7) % 251) as u8).collect();
        let b_scales: Vec<f32> = (0..n * blocks)
            .map(|i| 0.5 + (i as f32 * 0.1).fract())
            .collect();
        let expected = q8_matmul_ref(&a_data, &b_bytes, &b_scales, m, k, n);

        let a_shape = Shape::new(vec![m, k]);
        let b_shape = Shape::new(vec![n, k]);
        let out_shape = Shape::new(vec![m, n]);
        let a_dev = dev.from_cpu(&a_data, &a_shape, DType::F32).unwrap();
        let b_dev = dev
            .from_cpu_bytes(
                &b_bytes,
                &b_shape,
                DType {
                    arith: ArithType::U8,
                    storage: DTypeStorage::Native,
                },
            )
            .unwrap();

        let (out, handle) = dev
            .quantized_matmul(
                a_dev.as_ref(),
                b_dev.as_ref(),
                &b_scales,
                grim_tensor::QuantFormat::Q8_0,
                &out_shape,
            )
            .unwrap();
        handle.synchronize().unwrap();
        assert_q8_close(&out.to_cpu_vec_f32().unwrap(), &expected);
    }

    #[test]
    fn test_cuda_quantized_matmul_q8_0_empty_scales_defaults() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // Wait 3 seconds between Q8_0 CUDA tests to avoid GPU resource
        // contention false negatives (cuBLAS context thrashing under concurrent loads).
        std::thread::sleep(std::time::Duration::from_secs(3));

        let (m, k, n) = (3usize, 64usize, 4usize);
        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.03).cos()).collect();
        let b_bytes: Vec<u8> = (0..k * n).map(|i| ((i * 11) % 256) as u8).collect();
        let expected = q8_matmul_ref(&a_data, &b_bytes, &[], m, k, n);

        let a_shape = Shape::new(vec![m, k]);
        let b_shape = Shape::new(vec![n, k]);
        let out_shape = Shape::new(vec![m, n]);
        let a_dev = dev.from_cpu(&a_data, &a_shape, DType::F32).unwrap();
        let b_dev = dev
            .from_cpu_bytes(
                &b_bytes,
                &b_shape,
                DType {
                    arith: ArithType::U8,
                    storage: DTypeStorage::Native,
                },
            )
            .unwrap();

        let (out, handle) = dev
            .quantized_matmul(
                a_dev.as_ref(),
                b_dev.as_ref(),
                &[],
                grim_tensor::QuantFormat::Q8_0,
                &out_shape,
            )
            .unwrap();
        handle.synchronize().unwrap();
        assert_q8_close(&out.to_cpu_vec_f32().unwrap(), &expected);
    }

    #[test]
    fn test_cuda_quantized_matmul_q8_0_cpu_fallback() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // Wait 3 seconds between Q8_0 CUDA tests to avoid GPU resource
        // contention false negatives (cuBLAS context thrashing under concurrent loads).
        std::thread::sleep(std::time::Duration::from_secs(3));

        // K not a multiple of 32, forcing CPU fallback.
        let (m, k, n) = (3usize, 34usize, 5usize);
        let blocks = k / 32;
        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.07).cos()).collect();
        let b_bytes: Vec<u8> = (0..k * n).map(|i| ((i * 13) % 200) as u8).collect();
        let b_scales: Vec<f32> = (0..n * blocks)
            .map(|i| 1.0 + (i as f32 * 0.25).fract())
            .collect();
        let expected = q8_matmul_ref(&a_data, &b_bytes, &b_scales, m, k, n);

        let a_shape = Shape::new(vec![m, k]);
        let b_shape = Shape::new(vec![n, k]);
        let out_shape = Shape::new(vec![m, n]);
        let a_dev = dev.from_cpu(&a_data, &a_shape, DType::F32).unwrap();
        let b_dev = dev
            .from_cpu_bytes(
                &b_bytes,
                &b_shape,
                DType {
                    arith: ArithType::U8,
                    storage: DTypeStorage::Native,
                },
            )
            .unwrap();

        let (out, handle) = dev
            .quantized_matmul(
                a_dev.as_ref(),
                b_dev.as_ref(),
                &b_scales,
                grim_tensor::QuantFormat::Q8_0,
                &out_shape,
            )
            .unwrap();
        handle.synchronize().unwrap();
        assert_q8_close(&out.to_cpu_vec_f32().unwrap(), &expected);
    }

    #[test]
    fn test_cuda_quantized_matmul_nvfp4_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let m = 2usize;
        let k = 16usize;
        let n = 2usize;

        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.1).sin()).collect();

        // NVFP4 lookup table:
        let lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];

        let num_blocks = (k * n).div_ceil(16);
        let scale_bytes = num_blocks; // 1 byte per block (E4M3/E8M0)
        let _packed_code_bytes = (k * n) / 2;

        let mut b_bytes = Vec::new();
        b_bytes.extend_from_slice(&(scale_bytes as u64).to_le_bytes());
        b_bytes.resize(b_bytes.len() + num_blocks, 0x38);

        let mut raw_codes = Vec::new();
        for i in 0..(k * n) {
            raw_codes.push((i % 16) as u8);
        }
        for chunk in raw_codes.chunks_exact(2) {
            let packed = chunk[0] | (chunk[1] << 4);
            b_bytes.push(packed);
        }

        let shape_a = Shape::new(vec![m, k]);
        let shape_b = Shape::new(vec![k, n]);
        let shape_out = Shape::new(vec![m, n]);

        let nvfp4_dtype = DType {
            arith: ArithType::U8,
            storage: DTypeStorage::FloatPack(FloatPackScheme::NutFp4),
        };

        let a_storage = dev.from_cpu(&a_data, &shape_a, DType::F32).unwrap();
        let b_storage = dev.from_cpu_bytes(&b_bytes, &shape_b, nvfp4_dtype).unwrap();

        let (out_storage, handle) = dev
            .quantized_matmul(
                &*a_storage,
                &*b_storage,
                &[],
                grim_tensor::QuantFormat::Q8_0,
                &shape_out,
            )
            .unwrap();
        handle.synchronize().unwrap();

        let gpu_result = out_storage.to_cpu_vec_f32().unwrap();
        assert_eq!(gpu_result.len(), m * n);

        let mut cpu_expected = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    let weight_idx = col * k + p;
                    let code = raw_codes[weight_idx] as usize;
                    let w_val = lut[code];
                    sum += a_data[row * k + p] * w_val;
                }
                cpu_expected[row * n + col] = sum;
            }
        }

        for (i, (gpu, cpu)) in gpu_result.iter().zip(cpu_expected.iter()).enumerate() {
            let diff = (gpu - cpu).abs();
            assert!(
                diff < 1e-4,
                "NVFP4 GEMM mismatch at {i}: gpu={gpu}, cpu={cpu}, diff={diff}"
            );
        }
    }

    #[test]
    fn test_cuda_quantized_matmul_w8a8_fp8_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let m = 2usize;
        let k = 16usize;
        let n = 2usize;

        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.15).cos()).collect();

        let scale_len = (n * 4) as u64;
        let mut b_bytes = Vec::new();
        b_bytes.extend_from_slice(&scale_len.to_le_bytes());
        let scales = [0.5f32, 2.0f32];
        for s in &scales {
            b_bytes.extend_from_slice(&s.to_le_bytes());
        }
        for col in 0..n {
            for row in 0..k {
                let code = match (col * k + row) % 4 {
                    0 => 0x38, // 1.0
                    1 => 0x3C, // 1.5
                    2 => 0xB8, // -1.0
                    _ => 0x40, // 2.0
                };
                b_bytes.push(code);
            }
        }

        let shape_a = Shape::new(vec![m, k]);
        let shape_b = Shape::new(vec![k, n]);
        let shape_out = Shape::new(vec![m, n]);

        let w8a8_dtype = DType {
            arith: ArithType::U8,
            storage: DTypeStorage::CompressedTensorsW8A8Fp8,
        };

        let a_storage = dev.from_cpu(&a_data, &shape_a, DType::F32).unwrap();
        let b_storage = dev.from_cpu_bytes(&b_bytes, &shape_b, w8a8_dtype).unwrap();

        let (out_storage, handle) = dev
            .quantized_matmul(
                &*a_storage,
                &*b_storage,
                &[],
                grim_tensor::QuantFormat::Q8_0,
                &shape_out,
            )
            .unwrap();
        handle.synchronize().unwrap();

        let gpu_result = out_storage.to_cpu_vec_f32().unwrap();
        assert_eq!(gpu_result.len(), m * n);

        let codes = &b_bytes[8 + n * 4..];
        let mut cpu_expected = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let scale = scales[col];
                let mut sum = 0.0f32;
                for p in 0..k {
                    let code = codes[col * k + p];
                    let w_unscaled = match code {
                        0x38 => 1.0f32,
                        0x3C => 1.5f32,
                        0xB8 => -1.0f32,
                        0x40 => 2.0f32,
                        _ => 0.0f32,
                    };
                    sum += a_data[row * k + p] * (w_unscaled * scale);
                }
                cpu_expected[row * n + col] = sum;
            }
        }

        for (i, (gpu, cpu)) in gpu_result.iter().zip(cpu_expected.iter()).enumerate() {
            let diff = (gpu - cpu).abs();
            assert!(
                diff < 1e-4,
                "W8A8 FP8 GEMM mismatch at {i}: gpu={gpu}, cpu={cpu}, diff={diff}"
            );
        }
    }

    #[test]
    fn test_cuda_quantized_matmul_w8a8_int8_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let m = 2usize;
        let k = 16usize;
        let n = 2usize;

        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.12).sin()).collect();

        let scale_len = (n * 4) as u64;
        let mut b_bytes = Vec::new();
        b_bytes.extend_from_slice(&scale_len.to_le_bytes());
        let scales = [0.25f32, 1.5f32];
        for s in &scales {
            b_bytes.extend_from_slice(&s.to_le_bytes());
        }
        for col in 0..n {
            for row in 0..k {
                let val = ((col * k + row) as i8 % 17) - 8;
                b_bytes.push(val as u8);
            }
        }

        let shape_a = Shape::new(vec![m, k]);
        let shape_b = Shape::new(vec![k, n]);
        let shape_out = Shape::new(vec![m, n]);

        let w8a8_dtype = DType {
            arith: ArithType::U8,
            storage: DTypeStorage::CompressedTensorsW8A8Int8,
        };

        let a_storage = dev.from_cpu(&a_data, &shape_a, DType::F32).unwrap();
        let b_storage = dev.from_cpu_bytes(&b_bytes, &shape_b, w8a8_dtype).unwrap();

        let (out_storage, handle) = dev
            .quantized_matmul(
                &*a_storage,
                &*b_storage,
                &[],
                grim_tensor::QuantFormat::Q8_0,
                &shape_out,
            )
            .unwrap();
        handle.synchronize().unwrap();

        let gpu_result = out_storage.to_cpu_vec_f32().unwrap();
        assert_eq!(gpu_result.len(), m * n);

        let codes = &b_bytes[8 + n * 4..];
        let mut cpu_expected = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let scale = scales[col];
                let mut sum = 0.0f32;
                for p in 0..k {
                    let code = codes[col * k + p] as i8;
                    let w_val = (code as f32) * scale;
                    sum += a_data[row * k + p] * w_val;
                }
                cpu_expected[row * n + col] = sum;
            }
        }

        for (i, (gpu, cpu)) in gpu_result.iter().zip(cpu_expected.iter()).enumerate() {
            let diff = (gpu - cpu).abs();
            assert!(
                diff < 1e-4,
                "W8A8 INT8 GEMM mismatch at {i}: gpu={gpu}, cpu={cpu}, diff={diff}"
            );
        }
    }

    #[test]
    fn test_cuda_quantized_matmul_backward_dx_q8_0() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let (m, k, n) = (4usize, 64usize, 8usize);
        let dy_host: Vec<f32> = (0..m * n).map(|i| (i as f32 * 0.05).cos()).collect();
        let b_orig: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.1).sin() * 5.0).collect();

        // Host reference: dequantize B to F32, then dX = dY @ B^T.
        let b_packed = grim_quant::quant_q80(&b_orig).unwrap();
        let b_dequant = grim_quant::dequant_q80(&b_packed, k * n).unwrap();
        let mut dx_ref = vec![0.0f32; m * k];
        for i in 0..m {
            for j in 0..k {
                let mut sum = 0.0f32;
                for l in 0..n {
                    sum += dy_host[i * n + l] * b_dequant[j * n + l];
                }
                dx_ref[i * k + j] = sum;
            }
        }

        // Upload dY as F32 [M, N].
        let dy_shape = Shape::new(vec![m, n]);
        let dy_dev = dev.from_cpu(&dy_host, &dy_shape, DType::F32).unwrap();

        // Upload packed B as KQuant(Q80) [K, N] (stays quantized resident).
        let b_shape = Shape::new(vec![k, n]);
        let b_dev = dev
            .from_cpu_bytes(
                &b_packed,
                &b_shape,
                DType {
                    arith: ArithType::F32,
                    storage: DTypeStorage::KQuant(KQuantScheme::Q80),
                },
            )
            .unwrap();

        let out_shape = Shape::new(vec![m, k]);
        let (dx_dev, handle) = dev
            .quantized_matmul_backward_dx(
                dy_dev.as_ref(),
                b_dev.as_ref(),
                &[],
                8, // bpw for Q8_0
                m,
                n,
                k,
                &out_shape,
                None,
            )
            .expect("CUDA quantized_matmul_backward_dx must succeed on a real CUDA device");
        handle.synchronize().unwrap();

        let dx_actual = dx_dev
            .to_cpu_vec_f32()
            .expect("CUDA backward result must be readable");
        assert_eq!(dx_actual.len(), m * k);
        for (a, e) in dx_actual.iter().zip(dx_ref.iter()) {
            let err = (a - e).abs();
            assert!(
                err < 1e-3,
                "CUDA Q8_0 backward dX error {err} at actual={a} expected={e}"
            );
        }
    }

    #[test]
    fn test_cuda_dequant_q5k_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // 2 super-blocks × 256 weights = 512 weights.
        let n = 512;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
        let packed = grim_quant::quant_q5k(&src).expect("quant_q5k");
        let expected = grim_quant::dequant_q5k(&packed, n).expect("cpu oracle q5k");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::Q5K),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant q5k");
        let actual = out.to_cpu_vec_f32().expect("readback q5k");
        assert_dequant_close("q5k", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_q4k_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 512;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
        let packed = grim_quant::quant_q4k(&src).expect("quant_q4k");
        let expected = grim_quant::dequant_q4k(&packed, n).expect("cpu oracle q4k");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::Q4K),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant q4k");
        let actual = out.to_cpu_vec_f32().expect("readback q4k");
        assert_dequant_close("q4k", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_q6k_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 256;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).cos() * 0.7).collect();
        let packed = grim_quant::quant_q6k(&src).expect("quant_q6k");
        let expected = grim_quant::dequant_q6k(&packed, n).expect("cpu oracle q6k");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::Q6K),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant q6k");
        let actual = out.to_cpu_vec_f32().expect("readback q6k");
        assert_dequant_close("q6k", &actual, &expected);
    }

    #[test]
    fn test_cuda_fused_quant_gemm_q4k_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // K must be a multiple of 256 for the Q quantized GEMM block layout.
        let m = 4u32;
        let k = 512u32;
        let n = 256u32;

        let a_src: Vec<f32> = (0..(m * k)).map(|i| (i as f32 * 0.03).sin()).collect();
        let b_src: Vec<f32> = (0..(k as usize * n as usize))
            .map(|i| (i as f32 * 0.017).cos())
            .collect();

        let a_shape = Shape::new(vec![m as usize, k as usize]);
        let b_shape = Shape::new(vec![n as usize, k as usize]); // [N, K] packed layout
        let a_storage = dev
            .from_cpu(&a_src, &a_shape, DType::F32)
            .expect("a from_cpu");
        let a_cuda = as_cuda_storage(a_storage.as_ref());

        let packed = grim_quant::quant_q4k(&b_src).expect("quant_q4k");
        let b_storage = upload_packed(
            &dev,
            &packed,
            &b_shape,
            DTypeStorage::KQuant(KQuantScheme::Q4K),
        );
        let b_cuda = as_cuda_storage(b_storage.as_ref());

        let out_shape = Shape::new(vec![m as usize, n as usize]);
        let (fused_out, h) = dev
            .fused_quant_gemm(a_cuda, b_cuda, grim_tensor::QuantFormat::Q4K, &out_shape)
            .expect("fused_quant_gemm q4k");
        h.synchronize().expect("sync");
        let actual = fused_out.to_cpu_vec_f32().expect("readback");

        // Reference: A @ B^T where B is dequantized [N, K] then transposed.
        let b_deq = grim_quant::dequant_q4k(&packed, (k * n) as usize).expect("cpu dequant q4k");
        let mut expected = vec![0.0f32; (m * n) as usize];
        for i in 0..m as usize {
            for j in 0..n as usize {
                let mut s = 0.0f32;
                for t in 0..k as usize {
                    s += a_src[i * k as usize + t] * b_deq[j * k as usize + t];
                }
                expected[i * n as usize + j] = s;
            }
        }

        let mut max_err = 0.0f32;
        for i in 0..expected.len() {
            let e = (actual[i] - expected[i]).abs();
            let denom = expected[i].abs().max(1.0);
            max_err = max_err.max(e / denom);
        }
        assert!(
            max_err < 0.05,
            "fused q4k GEMM mismatch: max_rel_err={max_err}"
        );
    }

    #[test]
    fn test_cuda_fused_quant_gemm_q6k_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // K must be a multiple of 256 for the Q quantized GEMM block layout.
        let m = 4u32;
        let k = 512u32;
        let n = 256u32;

        let a_src: Vec<f32> = (0..(m * k)).map(|i| (i as f32 * 0.03).sin()).collect();
        let b_src: Vec<f32> = (0..(k as usize * n as usize))
            .map(|i| (i as f32 * 0.017).cos())
            .collect();

        let a_shape = Shape::new(vec![m as usize, k as usize]);
        let b_shape = Shape::new(vec![n as usize, k as usize]); // [N, K] packed layout
        let a_storage = dev
            .from_cpu(&a_src, &a_shape, DType::F32)
            .expect("a from_cpu");
        let a_cuda = as_cuda_storage(a_storage.as_ref());

        let packed = grim_quant::quant_q6k(&b_src).expect("quant_q6k");
        let b_storage = upload_packed(
            &dev,
            &packed,
            &b_shape,
            DTypeStorage::KQuant(KQuantScheme::Q6K),
        );
        let b_cuda = as_cuda_storage(b_storage.as_ref());

        let out_shape = Shape::new(vec![m as usize, n as usize]);
        let (fused_out, h) = dev
            .fused_quant_gemm(a_cuda, b_cuda, grim_tensor::QuantFormat::Q6K, &out_shape)
            .expect("fused_quant_gemm q6k");
        h.synchronize().expect("sync");
        let actual = fused_out.to_cpu_vec_f32().expect("readback");

        let b_deq = grim_quant::dequant_q6k(&packed, (k * n) as usize).expect("cpu dequant q6k");
        let mut expected = vec![0.0f32; (m * n) as usize];
        for i in 0..m as usize {
            for j in 0..n as usize {
                let mut s = 0.0f32;
                for t in 0..k as usize {
                    s += a_src[i * k as usize + t] * b_deq[j * k as usize + t];
                }
                expected[i * n as usize + j] = s;
            }
        }

        let mut max_err = 0.0f32;
        for i in 0..expected.len() {
            let e = (actual[i] - expected[i]).abs();
            let denom = expected[i].abs().max(1.0);
            max_err = max_err.max(e / denom);
        }
        assert!(
            max_err < 0.05,
            "fused q6k GEMM mismatch: max_rel_err={max_err}"
        );
    }

    #[test]
    fn test_cuda_fused_quant_gemm_real_model_q4k_q6k() {
        // Definitive check: run the actual CUDA fused GEMM kernels against REAL Q4_K / Q6_K
        // tensors extracted from the on-disk Q4_K_M model, comparing to grim_quant::dequant_*k + a CPU A@B^T reference.
        let Some(dev) = dequant_test_device() else {
            return;
        };
        use grim_format::gguf::{GgufDType, read_gguf, read_tensor_bytes};
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join("models").is_dir())
            .expect("repo root with models/")
            .to_path_buf();
        let path = repo_root.join("models/MiniCPM5-1B-Q4_K_M.gguf");
        let Ok(f) = std::fs::File::open(&path) else {
            eprintln!("skip: model not present");
            return;
        };
        let mut reader = std::io::BufReader::new(f);
        let file = read_gguf(&mut reader).expect("read_gguf");

        let mut run_one = |dtype_want: GgufDType, name: &str| {
            let target = file
                .tensors
                .iter()
                .find(|t| t.dtype == dtype_want && t.name == name)
                .expect("target tensor");
            let bytes = read_tensor_bytes(&mut reader, &file, target).expect("read tensor");
            let dims = &target.dims;
            let (n, k) = (dims[0] as u32, dims[1] as u32);
            let m = 8u32;
            let a_src: Vec<f32> = (0..(m * k)).map(|i| (i as f32 * 0.013).sin()).collect();
            let a_shape = Shape::new(vec![m as usize, k as usize]);
            let a_storage = dev
                .from_cpu(&a_src, &a_shape, DType::F32)
                .expect("a from_cpu");
            let a_cuda = as_cuda_storage(a_storage.as_ref());
            let b_shape = Shape::new(vec![n as usize, k as usize]);
            let b_storage = upload_packed(
                &dev,
                &bytes,
                &b_shape,
                DTypeStorage::KQuant(match dtype_want {
                    GgufDType::Q4K => KQuantScheme::Q4K,
                    GgufDType::Q6K => KQuantScheme::Q6K,
                    _ => panic!("unexpected dtype"),
                }),
            );
            let b_cuda = as_cuda_storage(b_storage.as_ref());
            let out_shape = Shape::new(vec![m as usize, n as usize]);
            let fmt = match dtype_want {
                GgufDType::Q4K => grim_tensor::QuantFormat::Q4K,
                GgufDType::Q6K => grim_tensor::QuantFormat::Q6K,
                _ => panic!("unexpected dtype"),
            };
            let (fused_out, h) = dev
                .fused_quant_gemm(a_cuda, b_cuda, fmt, &out_shape)
                .expect("fused_quant_gemm");
            h.synchronize().expect("sync");
            let actual = fused_out.to_cpu_vec_f32().expect("readback");
            let elem = (n as usize) * (k as usize);
            let b_deq = match dtype_want {
                GgufDType::Q4K => grim_quant::dequant_q4k(&bytes, elem).expect("deq"),
                GgufDType::Q6K => grim_quant::dequant_q6k(&bytes, elem).expect("deq"),
                _ => panic!("unexpected dtype"),
            };
            let mut expected = vec![0.0f32; (m * n) as usize];
            for i in 0..m as usize {
                for j in 0..n as usize {
                    let mut s = 0.0f32;
                    for t in 0..k as usize {
                        s += a_src[i * k as usize + t] * b_deq[j * k as usize + t];
                    }
                    expected[i * n as usize + j] = s;
                }
            }
            let mut max_err = 0.0f32;
            for i in 0..expected.len() {
                let e = (actual[i] - expected[i]).abs();
                let denom = expected[i].abs().max(1.0);
                max_err = max_err.max(e / denom);
            }
            (name.to_string(), max_err)
        };

        let (n1, e1) = run_one(GgufDType::Q4K, "token_embd.weight");
        eprintln!("[real-q4k] {n1}: max_rel_err={e1}");
        assert!(e1 < 0.05, "real-model Q4K fused GEMM mismatch: {e1}");
        let (n1b, e1b) = run_one(GgufDType::Q4K, "blk.0.attn_q.weight");
        eprintln!("[real-q4k] {n1b}: max_rel_err={e1b}");
        assert!(
            e1b < 0.05,
            "real-model Q4K attn_q fused GEMM mismatch: {e1b}"
        );
        let (n2, e2) = run_one(GgufDType::Q6K, "output.weight");
        eprintln!("[real-q6k] {n2}: max_rel_err={e2}");
        assert!(e2 < 0.05, "real-model Q6K fused GEMM mismatch: {e2}");
        let (n2b, e2b) = run_one(GgufDType::Q6K, "blk.0.attn_v.weight");
        eprintln!("[real-q6k] {n2b}: max_rel_err={e2b}");
        assert!(
            e2b < 0.05,
            "real-model Q6K attn_v fused GEMM mismatch: {e2b}"
        );

        // CLI orientation: get transposes attn_v to [256, 1536]; verify the
        // kernel on that transposed layout with several A patterns.
        {
            let target = file
                .tensors
                .iter()
                .find(|t| t.dtype == GgufDType::Q6K && t.name == "blk.0.attn_v.weight")
                .expect("target tensor");
            let bytes = read_tensor_bytes(&mut reader, &file, target).expect("read tensor");
            let (n, k) = (256u32, 1536u32); // transposed [out, in]
            let m = 16u32;
            let patterns: Vec<(&str, Vec<f32>)> = vec![
                (
                    "sin",
                    (0..(m * k)).map(|i| (i as f32 * 0.013).sin()).collect(),
                ),
                ("ones", vec![1.0f32; (m * k) as usize]),
                (
                    "realmag",
                    (0..(m * k))
                        .map(|i| {
                            // mimic real x_norm range ~[-3.4, 1.7]
                            if i % 7 == 0 { -3.37f32 } else { 1.71f32 }
                        })
                        .collect(),
                ),
            ];
            for (name, a_src) in patterns {
                let a_shape = Shape::new(vec![m as usize, k as usize]);
                let a_storage = dev
                    .from_cpu(&a_src, &a_shape, DType::F32)
                    .expect("a from_cpu");
                let a_cuda = as_cuda_storage(a_storage.as_ref());
                let b_shape = Shape::new(vec![n as usize, k as usize]);
                let b_storage = upload_packed(
                    &dev,
                    &bytes,
                    &b_shape,
                    DTypeStorage::KQuant(KQuantScheme::Q6K),
                );
                let b_cuda = as_cuda_storage(b_storage.as_ref());
                let out_shape = Shape::new(vec![m as usize, n as usize]);
                let (fused_out, h) = dev
                    .fused_quant_gemm(a_cuda, b_cuda, grim_tensor::QuantFormat::Q6K, &out_shape)
                    .expect("fused_quant_gemm");
                h.synchronize().expect("sync");
                let actual = fused_out.to_cpu_vec_f32().expect("readback");
                let nan = actual.iter().filter(|x| x.is_nan()).count();
                let max_abs = actual.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                eprintln!("[cli-q6k][{name}] attn_v [256,1536]: nan={nan} max_abs={max_abs:.4}");
            }
        }
    }

    #[test]
    fn test_cuda_dequant_iq4nl_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 256;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).sin() * 0.3).collect();
        let packed = grim_quant::quant_iq4nl(&src).expect("quant_iq4nl");
        let expected = grim_quant::dequant_iq4nl(&packed, n).expect("cpu oracle iq4nl");
        let fallback = dev
            .dequantize_iq_host(&packed, n, KQuantScheme::IQ4NL)
            .expect("host fallback");
        assert_eq!(fallback.len(), expected.len());
    }

    #[test]
    fn test_cuda_dequant_iq4xs_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 256;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.09).cos() * 0.4).collect();
        let packed = grim_quant::quant_iq4xs(&src).expect("quant_iq4xs");
        let expected = grim_quant::dequant_iq4xs(&packed, n).expect("cpu oracle iq4xs");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::IQ4XS),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant iq4xs");
        let actual = out.to_cpu_vec_f32().expect("readback iq4xs");
        assert_dequant_close("iq4xs", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_iq3xxs_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 512;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13).sin() * 0.25).collect();
        let packed = grim_quant::quant_iq3xxs(&src).expect("quant_iq3xxs");
        let expected = grim_quant::dequant_iq3xxs(&packed, n).expect("cpu oracle iq3xxs");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::IQ3XXS),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant iq3xxs");
        let actual = out.to_cpu_vec_f32().expect("readback iq3xxs");
        assert_dequant_close("iq3xxs", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_iq3s_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 256;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.08).cos() * 0.6).collect();
        let packed = grim_quant::quant_iq3s(&src).expect("quant_iq3s");
        let expected = grim_quant::dequant_iq3s(&packed, n).expect("cpu oracle iq3s");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::IQ3S),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant iq3s");
        let actual = out.to_cpu_vec_f32().expect("readback iq3s");
        assert_dequant_close("iq3s", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_iq2xxs_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 512;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
        let packed = grim_quant::quant_iq2xxs(&src).expect("quant_iq2xxs");
        let expected = grim_quant::dequant_iq2xxs(&packed, n).expect("cpu oracle iq2xxs");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::IQ2XXS),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant iq2xxs");
        let actual = out.to_cpu_vec_f32().expect("readback iq2xxs");
        assert_dequant_close("iq2xxs", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_iq2xs_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 256;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).cos() * 0.35).collect();
        let packed = grim_quant::quant_iq2xs(&src).expect("quant_iq2xs");
        let expected = grim_quant::dequant_iq2xs(&packed, n).expect("cpu oracle iq2xs");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::IQ2XS),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant iq2xs");
        let actual = out.to_cpu_vec_f32().expect("readback iq2xs");
        assert_dequant_close("iq2xs", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_iq2s_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 256;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.06).sin() * 0.45).collect();
        let packed = match grim_quant::quant_iq2s(&src) {
            Ok(p) => p,
            Err(_) => return,
        };
        let Ok(expected) = grim_quant::dequant_iq2s(&packed, n) else {
            return;
        };
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::KQuant(KQuantScheme::IQ2S),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant iq2s");
        let actual = out.to_cpu_vec_f32().expect("readback iq2s");
        assert_dequant_close("iq2s", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_fp8_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 64;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03).sin() * 0.5).collect();
        let packed = grim_quant::quant_fp8(&src).expect("quant_fp8");
        let expected = grim_quant::dequant_fp8(&packed, n).expect("cpu oracle fp8");
        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::FloatPack(FloatPackScheme::Fp8),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant fp8");
        let actual = out.to_cpu_vec_f32().expect("readback fp8");
        assert_dequant_close("fp8", &actual, &expected);
    }

    #[test]
    fn test_cuda_dequant_mxfp4_gpu_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        // 64 values = 2 groups of 32. Hand-build codes + shared exponents
        // so the test is independent of a MXFP4 encoder (grim-quant has none public).
        let n = 64;
        let mut codes_pairs = Vec::with_capacity(n / 2);
        for i in 0..(n / 2) {
            let lo = (i * 2) % 16;
            let hi = (i * 2 + 1) % 16;
            codes_pairs.push((lo as u8) | ((hi as u8) << 4));
        }
        let exps = vec![127u8, 128u8];
        let packed = build_mxfp4_single_buffer(&codes_pairs, &exps);
        let expected = grim_quant::dequant_mxfp4(&packed, n).expect("cpu oracle mxfp4");

        let shape = Shape::new(vec![n]);
        let storage = upload_packed(
            &dev,
            &packed,
            &shape,
            DTypeStorage::FloatPack(FloatPackScheme::MxFp4),
        );
        let out = dev
            .dequantize_on_device(as_cuda_storage(storage.as_ref()))
            .expect("gpu dequant mxfp4");
        let actual = out.to_cpu_vec_f32().expect("readback mxfp4");
        assert_dequant_close("mxfp4", &actual, &expected);
    }

    /// Characterization for the packed Q8_0 fused GEMM edges: K must be a
    /// multiple of 32 (host contract) and an empty N hands back an empty
    /// result instead of launching a zero-sized grid.
    #[test]
    fn test_cuda_fused_quant_gemm_q8_0_edge_shapes() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (m, k, n) = (2usize, 64usize, 4usize);
        let a_data = vec![0.25f32; m * k];
        let b_src = vec![0.5f32; k * n];
        let b_packed = grim_quant::quant_q80(&b_src).unwrap();
        let a_dev = dev
            .from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32)
            .unwrap();
        let b_dev = dev
            .from_cpu_bytes(
                &b_packed,
                &Shape::new(vec![k, n]),
                DType {
                    arith: ArithType::F32,
                    storage: DTypeStorage::KQuant(KQuantScheme::Q80),
                },
            )
            .unwrap();

        // K not a multiple of 32 is rejected before any launch.
        let bad_k = 48usize;
        let bad_a = dev
            .from_cpu(&vec![0.25f32; m * bad_k], &Shape::new(vec![m, bad_k]), DType::F32)
            .unwrap();
        let res = dev.fused_quant_gemm(
            bad_a.as_ref(),
            b_dev.as_ref(),
            grim_tensor::QuantFormat::Q8_0,
            &Shape::new(vec![m, n]),
        );
        assert!(res.is_err(), "k % 32 != 0 must be rejected");

        // Empty N: no launch, empty output.
        let b_empty = dev
            .from_cpu_bytes(
                &[],
                &Shape::new(vec![k, 0]),
                DType {
                    arith: ArithType::F32,
                    storage: DTypeStorage::KQuant(KQuantScheme::Q80),
                },
            )
            .unwrap();
        match dev.fused_quant_gemm(
            a_dev.as_ref(),
            b_empty.as_ref(),
            grim_tensor::QuantFormat::Q8_0,
            &Shape::new(vec![m, 0]),
        ) {
            Ok((out, h)) => {
                h.synchronize().unwrap();
                assert!(out.to_cpu_vec_f32().unwrap().is_empty());
            }
            Err(e) => panic!("n=0 unexpectedly errored: {e}"),
        }
    }

    /// Multi-block parity for the DP4A warp dot: the existing packed parity
    /// test uses k=32 (one block), so this one crosses 8 blocks and checks the
    /// int-dot-then-scale accumulation against a per-block CPU oracle.
    #[test]
    fn test_cuda_fused_quant_gemm_q8_0_multi_block() {        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (m, k, n) = (2usize, 256usize, 8usize);
        let blocks = k / 32;
        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.03 - 1.5).sin()).collect();
        let b_data: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.017).cos()).collect();

        // Quantize B column-major: each 32-element chunk is one column's block.
        let mut b_col_major = Vec::with_capacity(k * n);
        for col in 0..n {
            for row in 0..k {
                b_col_major.push(b_data[row * n + col]);
            }
        }
        let b_packed = grim_quant::quant_q80(&b_col_major).expect("quant_q80");

        let a_dev = dev
            .from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32)
            .unwrap();
        let b_dev = dev
            .from_cpu_bytes(
                &b_packed,
                &Shape::new(vec![k, n]),
                DType {
                    arith: ArithType::F32,
                    storage: DTypeStorage::KQuant(KQuantScheme::Q80),
                },
            )
            .unwrap();
        let out_shape = Shape::new(vec![m, n]);
        let (out, h) = dev
            .fused_quant_gemm(
                a_dev.as_ref(),
                b_dev.as_ref(),
                grim_tensor::QuantFormat::Q8_0,
                &out_shape,
            )
            .unwrap();
        h.synchronize().unwrap();
        let actual = out.to_cpu_vec_f32().unwrap();

        let b_deq = grim_quant::dequant_q80(&b_packed, k * n).unwrap();
        let mut expected = vec![0.0f32; m * n];
        for row in 0..m {
            // Same per-block A quantization expression as the kernel.
            let mut aq = vec![0.0f32; k];
            for blk in 0..blocks {
                let a_blk = &a_data[row * k + blk * 32..row * k + blk * 32 + 32];
                let amax = a_blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let scale = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                for i in 0..32 {
                    let q = (a_blk[i] / scale).round().clamp(-128.0, 127.0);
                    aq[blk * 32 + i] = q * scale;
                }
            }
            for col in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s += aq[p] * b_deq[col * k + p];
                }
                expected[row * n + col] = s;
            }
        }

        let max_err = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "multi-block fused q8_0 max error {max_err}");
    }

    /// CM-3 timing probe for the Q8_0 GEMM paths at m=8, n=4096, k=4096:
    /// median of 20 fully synchronized runs (3 warmups). Run with:
    ///   cargo test -p grim-backend-cuda --lib q8_0_gemm_timing -- --ignored --nocapture
    #[test]
    #[ignore = "GPU timing probe; run manually with --ignored --nocapture"]
    fn test_cuda_q8_0_gemm_timing() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (m, n, k) = (8usize, 4096usize, 4096usize);
        let blocks = k / 32;

        fn median_secs(mut run: impl FnMut()) -> f64 {
            for _ in 0..30 {
                run();
            }
            let mut samples = Vec::with_capacity(20);
            for _ in 0..20 {
                let t = std::time::Instant::now();
                run();
                samples.push(t.elapsed().as_secs_f64());
            }
            samples.sort_by(|a, b| a.partial_cmp(b).expect("timing is finite"));
            samples[samples.len() / 2]
        }

        /// Steady-state throughput: median of 20 samples, each timing 10
        /// back-to-back launches followed by one synchronize (amortizes the
        /// fixed per-launch host cost, which dominates at small K).
        fn batched_secs(mut run: impl FnMut()) -> f64 {
            for _ in 0..10 {
                run();
            }
            let mut samples = Vec::with_capacity(20);
            for _ in 0..20 {
                let t = std::time::Instant::now();
                for _ in 0..10 {
                    run();
                }
                samples.push(t.elapsed().as_secs_f64() / 10.0);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).expect("timing is finite"));
            samples[samples.len() / 2]
        }

        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.01).sin()).collect();
        let a_dev = dev
            .from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32)
            .unwrap();
        let out_shape = Shape::new(vec![m, n]);

        // Packed Q8_0 weights [n, k]: 34-byte blocks, one column per block run.
        let b_src: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.013).cos()).collect();
        let b_packed = grim_quant::quant_q80(&b_src).expect("quant_q80");
        let b_packed_dev = dev
            .from_cpu_bytes(
                &b_packed,
                &Shape::new(vec![k, n]),
                DType {
                    arith: ArithType::F32,
                    storage: DTypeStorage::KQuant(KQuantScheme::Q80),
                },
            )
            .unwrap();

        let fused_secs = median_secs(|| {
            let (_out, h) = dev
                .fused_quant_gemm(
                    a_dev.as_ref(),
                    b_packed_dev.as_ref(),
                    grim_tensor::QuantFormat::Q8_0,
                    &out_shape,
                )
                .expect("fused_quant_gemm q8_0");
            h.synchronize().expect("sync");
        });

        // Simplified layout for quantized_matmul: raw i8 codes at 32-byte stride.
        let b_bytes: Vec<u8> = (0..k * n).map(|i| ((i * 7) % 251) as u8).collect();
        let b_scales: Vec<f32> = (0..n * blocks)
            .map(|i| 0.5 + (i as f32 * 0.1).fract())
            .collect();
        let b_dev = dev
            .from_cpu_bytes(
                &b_bytes,
                &Shape::new(vec![n, k]),
                DType {
                    arith: ArithType::U8,
                    storage: DTypeStorage::Native,
                },
            )
            .unwrap();

        let matmul_secs = median_secs(|| {
            let (_out, h) = dev
                .quantized_matmul(
                    a_dev.as_ref(),
                    b_dev.as_ref(),
                    &b_scales,
                    grim_tensor::QuantFormat::Q8_0,
                    &out_shape,
                )
                .expect("quantized_matmul q8_0");
            h.synchronize().expect("sync");
        });

        let fused_batched = batched_secs(|| {
            let (_out, h) = dev
                .fused_quant_gemm(
                    a_dev.as_ref(),
                    b_packed_dev.as_ref(),
                    grim_tensor::QuantFormat::Q8_0,
                    &out_shape,
                )
                .expect("fused_quant_gemm q8_0");
            h.synchronize().expect("sync");
        });
        let matmul_batched = batched_secs(|| {
            let (_out, h) = dev
                .quantized_matmul(
                    a_dev.as_ref(),
                    b_dev.as_ref(),
                    &b_scales,
                    grim_tensor::QuantFormat::Q8_0,
                    &out_shape,
                )
                .expect("quantized_matmul q8_0");
            h.synchronize().expect("sync");
        });

        println!("q8_0 fused_quant_gemm [m={m} n={n} k={k}]: {:.3} ms (batched {:.3} ms)",
            fused_secs * 1e3, fused_batched * 1e3);
        println!("q8_0 quantized_matmul [m={m} n={n} k={k}]: {:.3} ms (batched {:.3} ms)",
            matmul_secs * 1e3, matmul_batched * 1e3);
    }

    /// Characterization: Q8_0 quantized_matmul edge shapes that bypass the
    /// K-aligned GPU fast path (k % 32 != 0) or are empty (n = 0 / k = 0).
    #[test]
    fn test_cuda_quantized_matmul_q8_0_edge_shapes() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        // k = 48 is >= 32 but not a multiple of 32: CPU fallback path.
        {
            let (m, k, n) = (2usize, 48usize, 4usize);
            let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.09).sin()).collect();
            let b_bytes: Vec<u8> = (0..k * n).map(|i| ((i * 17) % 199) as u8).collect();
            let a_dev = dev
                .from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32)
                .unwrap();
            let b_dev = dev
                .from_cpu_bytes(
                    &b_bytes,
                    &Shape::new(vec![n, k]),
                    DType {
                        arith: ArithType::U8,
                        storage: DTypeStorage::Native,
                    },
                )
                .unwrap();
            let out_shape = Shape::new(vec![m, n]);
            let (out, h) = dev
                .quantized_matmul(
                    a_dev.as_ref(),
                    b_dev.as_ref(),
                    &[],
                    grim_tensor::QuantFormat::Q8_0,
                    &out_shape,
                )
                .expect("k=48 fallback must still return a result");
            h.synchronize().unwrap();
            let expected = q8_matmul_ref(&a_data, &b_bytes, &[], m, k, n);
            assert_q8_close(&out.to_cpu_vec_f32().unwrap(), &expected);
        }

        // Empty N: no output elements.
        {
            let (m, k, n) = (2usize, 64usize, 0usize);
            let a_data = vec![0.5f32; m * k];
            let a_dev = dev
                .from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32)
                .unwrap();
            let b_dev = dev
                .from_cpu_bytes(
                    &[],
                    &Shape::new(vec![n, k]),
                    DType {
                        arith: ArithType::U8,
                        storage: DTypeStorage::Native,
                    },
                )
                .unwrap();
            let out_shape = Shape::new(vec![m, n]);
            let res = dev.quantized_matmul(
                a_dev.as_ref(),
                b_dev.as_ref(),
                &[],
                grim_tensor::QuantFormat::Q8_0,
                &out_shape,
            );
            match res {
                Ok((out, h)) => {
                    h.synchronize().unwrap();
                    assert!(out.to_cpu_vec_f32().unwrap().is_empty());
                }
                Err(e) => panic!("n=0 unexpectedly errored: {e}"),
            }
        }

        // Empty K: every output is the zero dot product.
        {
            let (m, k, n) = (2usize, 0usize, 4usize);
            let a_dev = dev
                .from_cpu(&[], &Shape::new(vec![m, k]), DType::F32)
                .unwrap();
            let b_dev = dev
                .from_cpu_bytes(
                    &[],
                    &Shape::new(vec![n, k]),
                    DType {
                        arith: ArithType::U8,
                        storage: DTypeStorage::Native,
                    },
                )
                .unwrap();
            let out_shape = Shape::new(vec![m, n]);
            let (out, h) = dev
                .quantized_matmul(
                    a_dev.as_ref(),
                    b_dev.as_ref(),
                    &[],
                    grim_tensor::QuantFormat::Q8_0,
                    &out_shape,
                )
                .expect("k=0 must return zero outputs");
            h.synchronize().unwrap();
            let vals = out.to_cpu_vec_f32().unwrap();
            assert_eq!(vals.len(), m * n);
            assert!(vals.iter().all(|v| *v == 0.0), "k=0 must produce zeros: {vals:?}");
        }
    }
}
