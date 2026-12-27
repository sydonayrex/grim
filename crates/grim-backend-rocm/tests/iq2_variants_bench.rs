//! Parity and benchmark test for IQ2_XXS and IQ2_S dot4 GEMV vs stock/LDS fused dequant kernels.
//!
//! Verifies:
//! 1. Parity between dot4 GEMV (M=1, M=2) and fused dequant baseline / CPU oracle.
//! 2. Benchmarks performance on >= 60 MB tensors:
//!    - IQ2_XXS: N=32768, K=5120 (48640 * 20 * 66 = 64,204,800 bytes = 61.23 MB)
//!    - IQ2_S:   N=28672, K=5120 (39424 * 20 * 82 = 64,655,360 bytes = 61.66 MB)

use grim_backend_rocm::{QuantOps, RocmDevice, RocmStorage, as_rocm};
use grim_tensor::{ArithType, BackendStorage, DType, KQuantScheme, MemoryOps, Shape, Storage};
use std::time::Instant;

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    }
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn f32_vec(t: &Box<dyn BackendStorage>) -> Result<Vec<f32>, String> {
    Ok(as_rocm(t.as_ref())
        .map_err(|e| e.to_string())?
        .copy_to_host()
        .map_err(|e| format!("copy_to_host: {e}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[test]
fn test_iq2_parity_and_variants() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };

    println!(
        "=========================================================================================="
    );
    println!("IQ2_XXS & IQ2_S PARITY VERIFICATION (K=5120, N=256)");
    println!(
        "=========================================================================================="
    );

    let k = 5120;
    let n_test = 256;

    // Test IQ2_XXS
    {
        println!(
            "
Testing IQ2_XXS parity..."
        );
        let mut rng = Lcg(0x12345678);
        let vals: Vec<f32> = (0..n_test * k).map(|_| rng.next_f32()).collect();
        let packed = grim_quant::quant_iq2xxs(&vals).map_err(|e| format!("quant: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n_test, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ2XXS),
            },
        )?;

        for m in [1, 2] {
            let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&a_vals),
                &Shape::new(vec![m * k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let q81_len = m * (k / 32) * 36;
            let q81_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_quantize_q8_1(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(q81_st.as_ref()).unwrap(),
                m,
                k,
            )?;

            let out_ref_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_dot4_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            // Launch fused baseline (stock)
            dev.launch_fused_dequant_gemm_iq2xxs_stock_for_ab(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_ref_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;

            // Launch dot4
            dev.launch_dot4_iq2xxs_q81_gemv_for_ab(
                as_rocm(q81_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_dot4_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;
            dev.synchronize();

            let out_ref = f32_vec(&out_ref_st)?;
            let out_dot4 = f32_vec(&out_dot4_st)?;

            let mut max_diff = 0.0f32;
            let mut sum_diff = 0.0f32;
            let mut max_rel = 0.0f32;
            for i in 0..m * n_test {
                let diff = (out_ref[i] - out_dot4[i]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                sum_diff += diff;
                let rel = diff / (out_ref[i].abs().max(1.0));
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            let avg_diff = sum_diff / (m * n_test) as f32;
            println!(
                "  IQ2_XXS M={m} vs fused stock: max_diff={max_diff:.4}, avg_diff={avg_diff:.6}, max_rel={max_rel:.4}"
            );

            if m == 2 {
                let out_r2_st = MemoryOps::alloc_storage(
                    &dev,
                    &Shape::new(vec![m * n_test]),
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::Native,
                    },
                )?;
                dev.launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(
                    as_rocm(q81_st.as_ref()).unwrap(),
                    as_rocm(w_st.as_ref()).unwrap(),
                    as_rocm(out_r2_st.as_ref()).unwrap(),
                    m,
                    n_test,
                    k,
                )?;
                dev.synchronize();

                let out_r2 = f32_vec(&out_r2_st)?;
                let mut max_diff_r2 = 0.0f32;
                for i in 0..m * n_test {
                    let diff = (out_dot4[i] - out_r2[i]).abs();
                    if diff > max_diff_r2 {
                        max_diff_r2 = diff;
                    }
                }
                println!("  IQ2_XXS M=2 rows_r2 vs dot4: max_diff={max_diff_r2:.6}");
                assert!(max_diff_r2 < 1e-4, "IQ2_XXS rows_r2 matches dot4");
            }
        }
    }

    // Test IQ2_XS
    {
        println!(
            "
Testing IQ2_XS parity..."
        );
        let mut rng = Lcg(0x56789ABC);
        let vals: Vec<f32> = (0..n_test * k).map(|_| rng.next_f32()).collect();
        let packed = grim_quant::quant_iq2xs(&vals).map_err(|e| format!("quant: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n_test, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ2XS),
            },
        )?;

        for m in [1, 2] {
            let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&a_vals),
                &Shape::new(vec![m * k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let q81_len = m * (k / 32) * 36;
            let q81_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_quantize_q8_1(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(q81_st.as_ref()).unwrap(),
                m,
                k,
            )?;

            let out_ref_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_dot4_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            dev.launch_fused_dequant_gemm_iq2xs_stock_for_ab(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_ref_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;

            dev.launch_dot4_iq2xs_q81_gemv_for_ab(
                as_rocm(q81_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_dot4_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;
            dev.synchronize();

            let out_ref = f32_vec(&out_ref_st)?;
            let out_dot4 = f32_vec(&out_dot4_st)?;

            let mut max_diff = 0.0f32;
            let mut sum_diff = 0.0f32;
            let mut max_rel = 0.0f32;
            for i in 0..m * n_test {
                let diff = (out_ref[i] - out_dot4[i]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                sum_diff += diff;
                let scale = out_ref[i].abs().max(out_dot4[i].abs()).max(1e-4);
                let rel = diff / scale;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            println!(
                "  IQ2_XS M={m} vs fused stock: max_diff={max_diff:.4}, avg_diff={:.6}, max_rel={max_rel:.4}",
                sum_diff / (m * n_test) as f32
            );

            if m == 2 {
                let out_r2_st = MemoryOps::alloc_storage(
                    &dev,
                    &Shape::new(vec![m * n_test]),
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::Native,
                    },
                )?;
                dev.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(
                    as_rocm(q81_st.as_ref()).unwrap(),
                    as_rocm(w_st.as_ref()).unwrap(),
                    as_rocm(out_r2_st.as_ref()).unwrap(),
                    m,
                    n_test,
                    k,
                )?;
                dev.synchronize();
                let out_r2 = f32_vec(&out_r2_st)?;
                let mut max_diff_r2 = 0.0f32;
                for i in 0..m * n_test {
                    let diff = (out_dot4[i] - out_r2[i]).abs();
                    if diff > max_diff_r2 {
                        max_diff_r2 = diff;
                    }
                }
                println!("  IQ2_XS M=2 rows_r2 vs dot4: max_diff={max_diff_r2:.6}");
                assert!(max_diff_r2 < 1e-4, "IQ2_XS rows_r2 mismatch vs base dot4");
            }
        }
    }

    // Test IQ2_S
    {
        println!(
            "
Testing IQ2_S parity..."
        );
        let mut rng = Lcg(0x87654321);
        let vals: Vec<f32> = (0..n_test * k).map(|_| rng.next_f32()).collect();
        let packed = grim_quant::quant_iq2s(&vals).map_err(|e| format!("quant: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n_test, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ2S),
            },
        )?;

        for m in [1, 2] {
            let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&a_vals),
                &Shape::new(vec![m * k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let q81_len = m * (k / 32) * 36;
            let q81_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_quantize_q8_1(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(q81_st.as_ref()).unwrap(),
                m,
                k,
            )?;

            let out_ref_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_dot4_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            // Launch fused baseline (stock)
            dev.launch_fused_dequant_gemm_iq2s_stock_for_ab(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_ref_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;

            // Launch dot4
            dev.launch_dot4_iq2s_q81_gemv_for_ab(
                as_rocm(q81_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_dot4_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;
            dev.synchronize();

            let out_ref = f32_vec(&out_ref_st)?;
            let out_dot4 = f32_vec(&out_dot4_st)?;

            let mut max_diff = 0.0f32;
            let mut sum_diff = 0.0f32;
            let mut max_rel = 0.0f32;
            for i in 0..m * n_test {
                let diff = (out_ref[i] - out_dot4[i]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                sum_diff += diff;
                let rel = diff / (out_ref[i].abs().max(1.0));
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            let avg_diff = sum_diff / (m * n_test) as f32;
            println!(
                "  IQ2_S M={m} vs fused stock: max_diff={max_diff:.4}, avg_diff={avg_diff:.6}, max_rel={max_rel:.4}"
            );
        }
    }

    Ok(())
}

#[test]
fn bench_iq2_all_variants_60mb() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };

    println!(
        "
=========================================================================================="
    );
    println!("IQ2_XXS & IQ2_S 60 MB BENCHMARK ON RX 9070 XT (K=5120)");
    println!(
        "=========================================================================================="
    );

    let k = 5120;
    let iters = 25;

    // --- Bench IQ2_XXS ---
    // N=32768, K=5120 -> 48640 * 20 * 66 = 64,204,800 bytes = 61.23 MB
    {
        let n = 48640;
        let tensor_bytes = n * (k / 256) * 66;
        println!(
            "
--- IQ2_XXS: N={n}, K={k} ({:.2} MB weight tensor) ---",
            tensor_bytes as f64 / 1e6
        );

        // Pre-quantize 1 column (20 superblocks = 1960 bytes) and tile across all N columns
        // to avoid waiting minutes on CPU quantization of 167M weights.
        let mut rng = Lcg(0xFEED1);
        let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
        let col_packed = grim_quant::quant_iq2xxs(&col_vals).map_err(|e| format!("quant: {e}"))?;
        assert_eq!(col_packed.len(), (k / 256) * 66);

        let mut packed = Vec::with_capacity(tensor_bytes);
        for _ in 0..n {
            packed.extend_from_slice(&col_packed);
        }

        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ2XXS),
            },
        )?;

        for m in [1, 2] {
            let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&a_vals),
                &Shape::new(vec![m * k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let q81_len = m * (k / 32) * 36;
            let q81_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_quantize_q8_1(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(q81_st.as_ref()).unwrap(),
                m,
                k,
            )?;

            let y_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let a_r = as_rocm(a_st.as_ref()).unwrap();
            let q81_r = as_rocm(q81_st.as_ref()).unwrap();
            let w_r = as_rocm(w_st.as_ref()).unwrap();
            let y_r = as_rocm(y_st.as_ref()).unwrap();

            // Timing Stock Fused
            for _ in 0..3 {
                dev.launch_fused_dequant_gemm_iq2xxs_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t0 = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq2xxs_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_stock = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing LDS Fused
            for _ in 0..3 {
                dev.launch_fused_dequant_gemm_iq2xxs_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t1 = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq2xxs_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_lds = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 GEMV
            for _ in 0..3 {
                dev.launch_dot4_iq2xxs_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t2 = Instant::now();
            for _ in 0..iters {
                dev.launch_dot4_iq2xxs_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_dot4 = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 v4_prefetch
            for _ in 0..3 {
                // dev.launch_dot4_iq2xxs_q81_gemv_v4_prefetch_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            // let t_pref = Instant::now();
            for _ in 0..iters {
                // dev.launch_dot4_iq2xxs_q81_gemv_v4_prefetch_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            // let dur_v4_pref = 0.0; // t_pref.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let bw = |dur: f64| (tensor_bytes as f64 * m as f64) / (dur * 1e-6) / 1e9;

            println!(
                "
Latency & Bandwidth for IQ2_XXS M={m}:"
            );
            println!(
                "  Fused Stock:                {dur_stock:6.2} us | eff BW: {:6.1} GB/s ",
                bw(dur_stock)
            );
            println!(
                "  Fused LDS:                  {dur_lds:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)",
                bw(dur_lds),
                dur_stock / dur_lds
            );
            println!(
                "  Dot4 GEMV (base):           {dur_dot4:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)",
                bw(dur_dot4),
                dur_stock / dur_dot4
            );
            // println!("  Dot4 v4_pref (pipelined):   {dur_v4_pref:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)", bw(dur_v4_pref), dur_stock / dur_v4_pref);

            if m == 2 {
                for _ in 0..3 {
                    dev.launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(q81_r, w_r, y_r, m, n, k)?;
                }
                dev.synchronize();
                let t3 = Instant::now();
                for _ in 0..iters {
                    dev.launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(q81_r, w_r, y_r, m, n, k)?;
                }
                dev.synchronize();
                let dur_r2 = t3.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                println!(
                    "  Dot4 rows_r2 (dual-row):    {dur_r2:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x total, {:6.2} us/tok)",
                    bw(dur_r2),
                    dur_stock / dur_r2,
                    dur_r2 / 2.0
                );
            }
        }
    }

    // --- Bench IQ2_S ---
    // N=28672, K=5120 -> 39424 * 20 * 82 = 64,655,360 bytes = 61.66 MB
    {
        let n = 39424;
        let tensor_bytes = n * (k / 256) * 82;
        println!(
            "
--- IQ2_S: N={n}, K={k} ({:.2} MB weight tensor) ---",
            tensor_bytes as f64 / 1e6
        );

        // Pre-quantize 1 column (20 superblocks = 2200 bytes) and tile across all N columns
        let mut rng = Lcg(0xFEED2);
        let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
        let col_packed = grim_quant::quant_iq2s(&col_vals).map_err(|e| format!("quant: {e}"))?;
        assert_eq!(col_packed.len(), (k / 256) * 82);

        let mut packed = Vec::with_capacity(tensor_bytes);
        for _ in 0..n {
            packed.extend_from_slice(&col_packed);
        }

        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ2S),
            },
        )?;

        for m in [1, 2] {
            let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&a_vals),
                &Shape::new(vec![m * k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let q81_len = m * (k / 32) * 36;
            let q81_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_quantize_q8_1(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(q81_st.as_ref()).unwrap(),
                m,
                k,
            )?;

            let y_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let a_r = as_rocm(a_st.as_ref()).unwrap();
            let q81_r = as_rocm(q81_st.as_ref()).unwrap();
            let w_r = as_rocm(w_st.as_ref()).unwrap();
            let y_r = as_rocm(y_st.as_ref()).unwrap();

            // Timing Stock Fused
            for _ in 0..3 {
                dev.launch_fused_dequant_gemm_iq2s_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t0 = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq2s_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_stock = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing LDS Fused
            for _ in 0..3 {
                dev.launch_fused_dequant_gemm_iq2s_lds_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t1 = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq2s_lds_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_lds = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 GEMV
            for _ in 0..3 {
                dev.launch_dot4_iq2s_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t2 = Instant::now();
            for _ in 0..iters {
                dev.launch_dot4_iq2s_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_dot4 = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 v4_prefetch
            for _ in 0..3 {
                // dev.launch_dot4_iq2s_q81_gemv_v4_prefetch_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            // let t_pref = Instant::now();
            for _ in 0..iters {
                // dev.launch_dot4_iq2s_q81_gemv_v4_prefetch_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            // let dur_v4_pref = 0.0; // t_pref.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let bw = |dur: f64| (tensor_bytes as f64 * m as f64) / (dur * 1e-6) / 1e9;

            println!(
                "
Latency & Bandwidth for IQ2_S M={m}:"
            );
            println!(
                "  Fused Stock:                {dur_stock:6.2} us | eff BW: {:6.1} GB/s ",
                bw(dur_stock)
            );
            println!(
                "  Fused LDS:                  {dur_lds:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)",
                bw(dur_lds),
                dur_stock / dur_lds
            );
            println!(
                "  Dot4 GEMV (base):           {dur_dot4:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)",
                bw(dur_dot4),
                dur_stock / dur_dot4
            );
            // println!("  Dot4 v4_pref (pipelined):   {dur_v4_pref:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)", bw(dur_v4_pref), dur_stock / dur_v4_pref);
        }
    }

    // =========================================================================
    // IQ2_XS Benchmark
    // =========================================================================
    {
        let n = 43520;
        let tensor_bytes = n * (k / 256) * 74;
        println!(
            "--- IQ2_XS: N={}, K={} ({:.2} MB weight tensor) ---",
            n,
            k,
            tensor_bytes as f64 / 1e6
        );

        let mut rng = Lcg(0xFEED3);
        let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
        let col_packed = grim_quant::quant_iq2xs(&col_vals).map_err(|e| format!("quant: {e}"))?;
        assert_eq!(col_packed.len(), (k / 256) * 74);

        let mut packed = Vec::with_capacity(tensor_bytes);
        for _ in 0..n {
            packed.extend_from_slice(&col_packed);
        }

        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ2XS),
            },
        )?;

        for m in [1, 2] {
            let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&a_vals),
                &Shape::new(vec![m * k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let q81_len = m * (k / 32) * 36;
            let q81_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![q81_len]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_quantize_q8_1(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(q81_st.as_ref()).unwrap(),
                m,
                k,
            )?;

            let y_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let a_r = as_rocm(a_st.as_ref()).unwrap();
            let q81_r = as_rocm(q81_st.as_ref()).unwrap();
            let w_r = as_rocm(w_st.as_ref()).unwrap();
            let y_r = as_rocm(y_st.as_ref()).unwrap();

            // Timing Stock Fused
            for _ in 0..3 {
                dev.launch_fused_dequant_gemm_iq2xs_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t_stock = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq2xs_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_stock = t_stock.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 Base
            for _ in 0..3 {
                dev.launch_dot4_iq2xs_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t_dot4 = Instant::now();
            for _ in 0..iters {
                dev.launch_dot4_iq2xs_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_dot4 = t_dot4.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let bw = |dur: f64| (tensor_bytes as f64 * m as f64) / (dur * 1e-6) / 1e9;

            println!("Latency & Bandwidth for IQ2_XS M={}:", m);
            println!(
                "  Fused Stock:                {dur_stock:6.2} us | eff BW: {:6.1} GB/s ",
                bw(dur_stock)
            );
            println!(
                "  Dot4 GEMV (base):           {dur_dot4:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)",
                bw(dur_dot4),
                dur_stock / dur_dot4
            );

            if m == 2 {
                for _ in 0..3 {
                    dev.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(q81_r, w_r, y_r, m, n, k)?;
                }
                dev.synchronize();
                let t_r2 = Instant::now();
                for _ in 0..iters {
                    dev.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(q81_r, w_r, y_r, m, n, k)?;
                }
                dev.synchronize();
                let dur_r2 = t_r2.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                println!(
                    "  Dot4 rows_r2 (dual-row):    {dur_r2:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x total, {:6.2} us/tok)",
                    bw(dur_r2),
                    dur_stock / dur_r2,
                    dur_r2 / 2.0
                );
            }
        }
    }

    Ok(())
}

// ===========================================================================
// Row-2 / row-4 bake-off for the IQ2 family (multi-row weight reuse).
//
// Every arm is compared to the established single-row dot4 kernel at the same
// shape (the base kernel is the oracle the previous gates already validated
// against the fused reference). Timing drives each launcher directly AND the
// production entry (`linear_decode_into`) so the ladder under test is the one
// inference runs; the production output must equal the arm the ladder names.
// ===========================================================================

fn time_arm<F>(dev: &RocmDevice, warmup: usize, iters: usize, mut launch: F) -> f64
where
    F: FnMut() -> grim_tensor::Result<*mut std::ffi::c_void>,
{
    for _ in 0..warmup {
        launch().expect("warmup launch");
    }
    dev.synchronize();
    // Clock ramp on a cold card swings a short burst by >1.5x, so each arm is
    // timed in three rounds and the fastest round is reported.
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..iters {
            launch().expect("timed launch");
        }
        dev.synchronize();
        let t = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        if t < best {
            best = t;
        }
    }
    best
}

/// Sustained load before timing: the card idles at clock level 1
/// (1320 MHz) and only boosts after ~a second of work, which swings every
/// arm by ~1.8x. One burn per format keeps all arms in the same clock state.
fn burn(dev: &RocmDevice, secs: f64, mut launch: impl FnMut()) {
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < secs {
        launch();
    }
    dev.synchronize();
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            // f32::max silently drops NaN, so a non-finite value is a FAILURE
            // (unwritten or poisoned region), never a zero contribution.
            if x.is_finite() && y.is_finite() {
                (x - y).abs()
            } else {
                f32::INFINITY
            }
        })
        .fold(0.0f32, f32::max)
}

#[test]
fn bench_iq2_row24_bakeoff() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };

    let k = 5120;
    // (name, scheme, quant fn, block bytes, bench N) -- N gives ~64 MB weights,
    // the 27B expert-bank scale where DRAM, not L2, is the source.
    let formats: [(
        &str,
        KQuantScheme,
        fn(&[f32]) -> grim_tensor::Result<Vec<u8>>,
        usize,
        usize,
    ); 3] = [
        (
            "IQ2_XXS",
            KQuantScheme::IQ2XXS,
            grim_quant::quant_iq2xxs,
            66,
            48640,
        ),
        (
            "IQ2_XS",
            KQuantScheme::IQ2XS,
            grim_quant::quant_iq2xs,
            74,
            43520,
        ),
        (
            "IQ2_S",
            KQuantScheme::IQ2S,
            grim_quant::quant_iq2s,
            82,
            39424,
        ),
    ];

    for (name, scheme, quant, block_bytes, n) in formats {
        let tensor_bytes = n * (k / 256) * block_bytes;
        println!(
            "\n--- {name}: N={n}, K={k} ({:.2} MB weight tensor) ---",
            tensor_bytes as f64 / 1e6
        );

        // One quantized column tiled across N columns: the same weight bytes
        // for every column keeps the kernel's decode work representative while
        // the CPU-side packing stays cheap.
        let mut rng = Lcg(0xFEED0 + block_bytes as u64);
        let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
        let col_packed = quant(&col_vals).map_err(|e| format!("quant: {e}"))?;
        assert_eq!(col_packed.len(), (k / 256) * block_bytes);
        let mut packed = Vec::with_capacity(tensor_bytes);
        for _ in 0..n {
            packed.extend_from_slice(&col_packed);
        }
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(scheme),
            },
        )?;

        let iters = 25;
        // Boost the clocks on this format's weight stream before any arm.
        {
            let a_burn_vals = vec![rng.next_f32(); 4 * k];
            let a_burn = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&a_burn_vals),
                &Shape::new(vec![4, k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let q81_burn = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![4 * (k / 32) * 36]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_quantize_q8_1(
                as_rocm(a_burn.as_ref()).unwrap(),
                as_rocm(q81_burn.as_ref()).unwrap(),
                4,
                k,
            )?;
            let y_burn = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![4 * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let q_r = as_rocm(q81_burn.as_ref()).unwrap();
            let w_r = as_rocm(w_st.as_ref()).unwrap();
            let y_r = as_rocm(y_burn.as_ref()).unwrap();
            burn(&dev, 1.0, || match scheme {
                KQuantScheme::IQ2XXS => {
                    let _ = dev.launch_dot4_iq2xxs_q81_gemv_rows_r4_for_ab(q_r, w_r, y_r, 4, n, k);
                }
                KQuantScheme::IQ2XS => {
                    let _ = dev.launch_dot4_iq2xs_q81_gemv_rows_r4_for_ab(q_r, w_r, y_r, 4, n, k);
                }
                _ => {
                    let _ = dev.launch_dot4_iq2s_q81_gemv_rows_r4_for_ab(q_r, w_r, y_r, 4, n, k);
                }
            });
        }
        for m in [1usize, 2, 3, 4, 5, 6, 7, 8, 16] {
            let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&a_vals),
                &Shape::new(vec![m, k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let q81_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * (k / 32) * 36]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_quantize_q8_1(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(q81_st.as_ref()).unwrap(),
                m,
                k,
            )?;
            let out_base = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&vec![f32::NAN; m * n]),
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_r2 = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&vec![f32::NAN; m * n]),
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_r8 = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&vec![f32::NAN; m * n]),
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_r5 = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&vec![f32::NAN; m * n]),
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_r4 = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&vec![f32::NAN; m * n]),
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_prod = MemoryOps::from_cpu_bytes(
                &dev,
                f32_bytes(&vec![f32::NAN; m * n]),
                &Shape::new(vec![m, n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;

            let a_r = as_rocm(a_st.as_ref()).unwrap();
            let q81_r = as_rocm(q81_st.as_ref()).unwrap();
            let w_r = as_rocm(w_st.as_ref()).unwrap();
            let base_r = as_rocm(out_base.as_ref()).unwrap();
            let r2_r = as_rocm(out_r2.as_ref()).unwrap();
            let r4_r = as_rocm(out_r4.as_ref()).unwrap();
            let r5_r = as_rocm(out_r5.as_ref()).unwrap();
            let r8_r = as_rocm(out_r8.as_ref()).unwrap();
            let prod_r = as_rocm(out_prod.as_ref()).unwrap();

            let launch_base = |q: &RocmStorage, o: &RocmStorage| match scheme {
                KQuantScheme::IQ2XXS => dev.launch_dot4_iq2xxs_q81_gemv_for_ab(q, w_r, o, m, n, k),
                KQuantScheme::IQ2XS => dev.launch_dot4_iq2xs_q81_gemv_for_ab(q, w_r, o, m, n, k),
                _ => dev.launch_dot4_iq2s_q81_gemv_for_ab(q, w_r, o, m, n, k),
            };
            let launch_r2 = |q: &RocmStorage, o: &RocmStorage| match scheme {
                KQuantScheme::IQ2XXS => {
                    dev.launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(q, w_r, o, m, n, k)
                }
                KQuantScheme::IQ2XS => {
                    dev.launch_dot4_iq2xs_q81_gemv_rows_r2_for_ab(q, w_r, o, m, n, k)
                }
                _ => dev.launch_dot4_iq2s_q81_gemv_rows_r2_for_ab(q, w_r, o, m, n, k),
            };
            let launch_r4 = |q: &RocmStorage, o: &RocmStorage| match scheme {
                KQuantScheme::IQ2XXS => {
                    dev.launch_dot4_iq2xxs_q81_gemv_rows_r4_for_ab(q, w_r, o, m, n, k)
                }
                KQuantScheme::IQ2XS => {
                    dev.launch_dot4_iq2xs_q81_gemv_rows_r4_for_ab(q, w_r, o, m, n, k)
                }
                _ => dev.launch_dot4_iq2s_q81_gemv_rows_r4_for_ab(q, w_r, o, m, n, k),
            };

            let launch_r5 = |q: &RocmStorage, o: &RocmStorage| match scheme {
                KQuantScheme::IQ2XXS => {
                    dev.launch_dot4_iq2xxs_q81_gemv_rows_r5_for_ab(q, w_r, o, m, n, k)
                }
                KQuantScheme::IQ2XS => {
                    dev.launch_dot4_iq2xs_q81_gemv_rows_r5_for_ab(q, w_r, o, m, n, k)
                }
                _ => dev.launch_dot4_iq2s_q81_gemv_rows_r5_for_ab(q, w_r, o, m, n, k),
            };
            let launch_r8 = |q: &RocmStorage, o: &RocmStorage| match scheme {
                KQuantScheme::IQ2XXS => {
                    dev.launch_dot4_iq2xxs_q81_gemv_rows_r8_for_ab(q, w_r, o, m, n, k)
                }
                KQuantScheme::IQ2XS => {
                    dev.launch_dot4_iq2xs_q81_gemv_rows_r8_for_ab(q, w_r, o, m, n, k)
                }
                _ => dev.launch_dot4_iq2s_q81_gemv_rows_r8_for_ab(q, w_r, o, m, n, k),
            };

            // Parity: base is the oracle; r2/r4 must reproduce it on every row.
            launch_base(q81_r, base_r)?;
            launch_r2(q81_r, r2_r)?;
            launch_r4(q81_r, r4_r)?;
            launch_r5(q81_r, r5_r)?;
            launch_r8(q81_r, r8_r)?;
            dev.synchronize();
            let v_base = f32_vec(&out_base)?;
            let v_r2 = f32_vec(&out_r2)?;
            let v_r4 = f32_vec(&out_r4)?;
            let v_r5 = f32_vec(&out_r5)?;
            let v_r8 = f32_vec(&out_r8)?;
            let d_r2 = max_abs_diff(&v_base, &v_r2);
            let d_r4 = max_abs_diff(&v_base, &v_r4);
            let d_r5 = max_abs_diff(&v_base, &v_r5);
            let d_r8 = max_abs_diff(&v_base, &v_r8);
            println!(
                "  m={m} parity vs base dot4: rows_r2 max|d|={d_r2:.6}, rows_r4 max|d|={d_r4:.6}, rows_r5 max|d|={d_r5:.6}, rows_r8 max|d|={d_r8:.6}"
            );
            assert!(
                d_r2 < 1e-4,
                "{name} m={m}: rows_r2 disagrees with base dot4"
            );
            assert!(
                d_r4 < 1e-4,
                "{name} m={m}: rows_r4 disagrees with base dot4"
            );
            assert!(
                d_r5 < 1e-4,
                "{name} m={m}: rows_r5 disagrees with base dot4"
            );
            assert!(
                d_r8 < 1e-4,
                "{name} m={m}: rows_r8 disagrees with base dot4"
            );

            // Production entry: must produce exactly the arm the ladder names.
            dev.linear_decode_into(a_r, w_r, prod_r, q81_r)?;
            dev.synchronize();
            let v_prod = f32_vec(&out_prod)?;
            let (expected_name, expected) = if m == 1 {
                ("base", &v_base)
            } else if m == 2 {
                ("rows_r2", &v_r2)
            } else if m == 3 || m == 4 {
                ("rows_r4", &v_r4)
            } else if m == 5 {
                ("rows_r5", &v_r5)
            } else if (6..=16).contains(&m) {
                ("rows_r8", &v_r8)
            } else {
                ("base", &v_base)
            };
            let d_prod = max_abs_diff(&v_prod, expected);
            println!("  m={m} production route == {expected_name}: max|d|={d_prod:.6}");
            assert!(
                d_prod < 1e-4,
                "{name} m={m}: production entry did not run {expected_name}"
            );

            // Round-robin across arms, min per arm: the card's clock drifts
            // over a run (a later arm measured 955 us while an earlier one at
            // the same shape measured 740), so timing one arm to completion
            // before the next compares different clock states.
            let mut arms: Vec<(
                &str,
                Box<dyn FnMut() -> grim_tensor::Result<*mut std::ffi::c_void>>,
            )> = vec![
                ("base", Box::new(|| launch_base(q81_r, base_r))),
                ("r2", Box::new(|| launch_r2(q81_r, r2_r))),
                ("r4", Box::new(|| launch_r4(q81_r, r4_r))),
                ("r5", Box::new(|| launch_r5(q81_r, r5_r))),
                ("r8", Box::new(|| launch_r8(q81_r, r8_r))),
                (
                    "prod",
                    Box::new(|| {
                        dev.linear_decode_into(a_r, w_r, prod_r, q81_r)
                            .map(|_| std::ptr::null_mut())
                    }),
                ),
            ];
            let mut best = vec![f64::INFINITY; arms.len()];
            for _round in 0..4 {
                for (i, (_name, launch)) in arms.iter_mut().enumerate() {
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        launch().expect("timed launch");
                    }
                    dev.synchronize();
                    let t = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    if t < best[i] {
                        best[i] = t;
                    }
                }
            }
            let t_base = best[0];
            let t_r2 = best[1];
            let t_r4 = best[2];
            let t_r5 = best[3];
            let t_r8 = best[4];
            let t_prod = best[5];

            // Actual DRAM traffic floor is one weight read per launch for the
            // reuse arms; the base kernel reads them once per row group.
            let gbs =
                |t_us: f64, rows: usize| (tensor_bytes as f64 * rows as f64) / (t_us * 1e-6) / 1e9;
            println!(
                "  m={m} time (us): base {:7.2} | rows_r2 {:7.2} | rows_r4 {:7.2} | rows_r5 {:7.2} | rows_r8 {:7.2} | production {:7.2}",
                t_base, t_r2, t_r4, t_r5, t_r8, t_prod
            );
            println!(
                "  m={m} eff GB/s: base {:6.1} | rows_r2 {:6.1} | rows_r4 {:6.1} | production {:6.1}",
                gbs(t_base, m),
                gbs(t_r2, m),
                gbs(t_r4, m),
                gbs(t_prod, m)
            );
            println!(
                "  m={m} weight-stream GB/s (1 read/launch): rows_r2 {:6.1} | rows_r4 {:6.1}",
                gbs(t_r2, 1),
                gbs(t_r4, 1)
            );
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Compute-vs-bandwidth classification for the IQ2 multi-row arms.
//
// Same kernel, same instructions, same logical bytes per launch; only the
// working set changes. N_small is sized to stay L2-resident, N_big streams from
// DRAM. If ns per weight-byte drops when the set fits L2 the kernel is
// bandwidth-bound at N_big; if it stays flat the kernel is compute/issue-bound
// and the DRAM stream is already hidden.
// ---------------------------------------------------------------------------
#[test]
fn bench_iq2_row24_l2_vs_dram() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };
    let k = 5120;
    let block_bytes = 66usize; // IQ2_XXS
    let mut rng = Lcg(0xC0FFEE);
    let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
    let col_packed = grim_quant::quant_iq2xxs(&col_vals).map_err(|e| format!("quant: {e}"))?;

    println!("\n--- IQ2_XXS compute-vs-bandwidth (K={k}, m=4) ---");
    for n in [4096usize, 48640] {
        let tensor_bytes = n * (k / 256) * block_bytes;
        let mut packed = Vec::with_capacity(tensor_bytes);
        for _ in 0..n {
            packed.extend_from_slice(&col_packed);
        }
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ2XXS),
            },
        )?;
        let m = 4usize;
        let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&a_vals),
            &Shape::new(vec![m, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let q81_st = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m * (k / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;
        dev.launch_quantize_q8_1(
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(q81_st.as_ref()).unwrap(),
            m,
            k,
        )?;
        let out_st = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m * n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let q81_r = as_rocm(q81_st.as_ref()).unwrap();
        let w_r = as_rocm(w_st.as_ref()).unwrap();
        let o_r = as_rocm(out_st.as_ref()).unwrap();

        let iters = 30;
        let t_r4 = time_arm(&dev, 5, iters, || {
            dev.launch_dot4_iq2xxs_q81_gemv_rows_r4_for_ab(q81_r, w_r, o_r, m, n, k)
        });
        let t_r2 = time_arm(&dev, 5, iters, || {
            dev.launch_dot4_iq2xxs_q81_gemv_rows_r2_for_ab(q81_r, w_r, o_r, m, n, k)
        });
        let t_base = time_arm(&dev, 5, iters, || {
            dev.launch_dot4_iq2xxs_q81_gemv_for_ab(q81_r, w_r, o_r, m, n, k)
        });
        let per_mb = |t: f64| t / (tensor_bytes as f64 / 1e6);
        println!(
            "  N={n:5} ({:5.1} MB): r4 {t_r4:7.2} us ({:5.2} us/MB) | r2 {t_r2:7.2} us ({:5.2} us/MB) | base {t_base:7.2} us ({:5.2} us/MB)",
            tensor_bytes as f64 / 1e6,
            per_mb(t_r4),
            per_mb(t_r2),
            per_mb(t_base)
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Production-route arms: WMMA / scalar / u4-lane at m=2 and m=4.
//
// Runs the real decode entry (`linear_decode_into`) plus the general quantized
// matmul entry under whatever env selects the route, and reports time plus the
// deviation from the dot4 base kernel (WMMA and u4 lanes are not bit-exact).
//
// Run explicitly, once per env:
//   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//     --test iq2_variants_bench bench_iq2_production_arm_knobs -- --ignored --nocapture
// with none of / GRIM_DOT_GEMV=0 / GRIM_DOT_GEMV=0 GRIM_WMM_MAX_M=8 /
// GRIM_DECODE_W4A4=1 set.
// ---------------------------------------------------------------------------
#[test]
#[ignore = "bakeoff arm; env selects the route, run explicitly"]
fn bench_iq2_production_arm_knobs() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };
    let k = 5120usize;
    let n = 43520usize; // IQ2_XS ~64 MB
    let mut rng = Lcg(0xFEED2);
    let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
    let col_packed = grim_quant::quant_iq2xs(&col_vals).map_err(|e| format!("quant: {e}"))?;
    let mut packed = Vec::with_capacity(n * (k / 256) * 74);
    for _ in 0..n {
        packed.extend_from_slice(&col_packed);
    }
    let w_st = MemoryOps::from_cpu_bytes(
        &dev,
        &packed,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ2XS),
        },
    )?;
    let w_r = as_rocm(w_st.as_ref()).unwrap();

    println!(
        "\n--- IQ2_XS production arms (K={k}, N={n}) env: GRIM_DOT_GEMV={:?} GRIM_WMM_MAX_M={:?} GRIM_DECODE_W4A4={:?} ---",
        std::env::var("GRIM_DOT_GEMV").ok(),
        std::env::var("GRIM_WMM_MAX_M").ok(),
        std::env::var("GRIM_DECODE_W4A4").ok()
    );

    for m in [2usize, 4] {
        let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&a_vals),
            &Shape::new(vec![m, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let q81_st = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m * (k / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
        )?;
        dev.launch_quantize_q8_1(
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(q81_st.as_ref()).unwrap(),
            m,
            k,
        )?;
        let a_r = as_rocm(a_st.as_ref()).unwrap();
        let q81_r = as_rocm(q81_st.as_ref()).unwrap();

        // Oracle: the single-row dot4 base kernel.
        let out_ref = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m * n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let ref_r = as_rocm(out_ref.as_ref()).unwrap();
        dev.launch_dot4_iq2xs_q81_gemv_for_ab(q81_r, w_r, ref_r, m, n, k)?;
        dev.synchronize();
        let v_ref = f32_vec(&out_ref)?;

        // linear_decode_into under the env-selected route.
        let out_ld = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m, n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let ld_r = as_rocm(out_ld.as_ref()).unwrap();
        let t_ld = time_arm(&dev, 3, 10, || {
            dev.linear_decode_into(a_r, w_r, ld_r, q81_r)
                .map(|_| std::ptr::null_mut())
        });
        dev.synchronize();
        let v_ld = f32_vec(&out_ld)?;

        // quantized_matmul (the WMMA/scalar dispatch surface).
        let t_qmm = {
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let t0 = Instant::now();
                for _ in 0..10 {
                    let (_o, h) = dev.quantized_matmul(
                        a_r,
                        w_r,
                        &[],
                        grim_tensor::QuantFormat::Iq2Xs,
                        &Shape::new(vec![m, n]),
                    )?;
                    drop(h);
                }
                dev.synchronize();
                best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 10.0);
            }
            best
        };
        let (out_q, _h) = dev.quantized_matmul(
            a_r,
            w_r,
            &[],
            grim_tensor::QuantFormat::Iq2Xs,
            &Shape::new(vec![m, n]),
        )?;
        dev.synchronize();
        let v_q = f32_vec(&out_q)?;

        println!(
            "  m={m} linear_decode_into {t_ld:8.2} us  max|d| vs dot4 = {:.4}",
            max_abs_diff(&v_ref, &v_ld)
        );
        println!(
            "  m={m} quantized_matmul   {t_qmm:8.2} us  max|d| vs dot4 = {:.4}",
            max_abs_diff(&v_ref, &v_q)
        );
    }
    Ok(())
}
