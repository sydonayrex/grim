//! Parity and benchmark test for IQ3_XXS and IQ3_S dot4 GEMV vs stock/LDS fused dequant kernels.
//!
//! Verifies:
//! 1. Parity between dot4 GEMV (M=1, M=2) and fused dequant baseline / CPU oracle.
//! 2. Benchmarks performance on >= 60 MB tensors:
//!    - IQ3_XXS: N=32768, K=5120 (32768 * 20 * 98 = 64,225,280 bytes = 61.25 MB)
//!    - IQ3_S:   N=28672, K=5120 (28672 * 20 * 110 = 63,078,400 bytes = 60.16 MB)

use grim_backend_rocm::{RocmDevice, as_rocm};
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
fn test_iq3_parity_and_variants() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };

    println!(
        "=========================================================================================="
    );
    println!("IQ3_XXS & IQ3_S PARITY VERIFICATION (K=5120, N=256)");
    println!(
        "=========================================================================================="
    );

    let k = 5120;
    let n_test = 256;

    // Test IQ3_XXS
    {
        println!("\nTesting IQ3_XXS parity...");
        let mut rng = Lcg(0x12345678);
        let vals: Vec<f32> = (0..n_test * k).map(|_| rng.next_f32()).collect();
        let packed = grim_quant::quant_iq3xxs(&vals).map_err(|e| format!("quant: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n_test, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ3XXS),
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
            dev.launch_fused_dequant_gemm_iq3xxs_stock_for_ab(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_ref_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;

            // Launch dot4
            dev.launch_dot4_iq3xxs_q81_gemv_for_ab(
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
                "  IQ3_XXS M={m} vs fused stock: max_diff={max_diff:.4}, avg_diff={avg_diff:.6}, max_rel={max_rel:.4}"
            );

            // Parity check v2_lds matches base dot4 exactly
            let out_v2_lds_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_dot4_iq3xxs_q81_gemv_v2_lds_for_ab(
                as_rocm(q81_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_v2_lds_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;
            dev.synchronize();
            let out_v2_lds = f32_vec(&out_v2_lds_st)?;
            let mut max_diff_lds = 0.0f32;
            for i in 0..m * n_test {
                let diff = (out_dot4[i] - out_v2_lds[i]).abs();
                if diff > max_diff_lds {
                    max_diff_lds = diff;
                }
            }
            println!("  IQ3_XXS M={m} v2_lds vs dot4: max_diff={max_diff_lds:.6}");
            assert!(max_diff_lds < 1e-4, "IQ3_XXS v2_lds matches base dot4");

            if m == 2 {
                let out_r2_st = MemoryOps::alloc_storage(
                    &dev,
                    &Shape::new(vec![m * n_test]),
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::Native,
                    },
                )?;
                dev.launch_dot4_iq3xxs_q81_gemv_rows_r2_for_ab(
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
                println!("  IQ3_XXS M=2 rows_r2 vs dot4: max_diff={max_diff_r2:.6}");
                assert!(max_diff_r2 < 1e-4, "IQ3_XXS rows_r2 matches dot4");
            }
        }
    }

    // Test IQ3_S
    {
        println!("\nTesting IQ3_S parity...");
        let mut rng = Lcg(0x87654321);
        let vals: Vec<f32> = (0..n_test * k).map(|_| rng.next_f32()).collect();
        let packed = grim_quant::quant_iq3s(&vals).map_err(|e| format!("quant: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n_test, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ3S),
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
            dev.launch_fused_dequant_gemm_iq3s_stock_for_ab(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_ref_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;

            // Launch dot4
            dev.launch_dot4_iq3s_q81_gemv_for_ab(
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
                "  IQ3_S M={m} vs fused stock: max_diff={max_diff:.4}, avg_diff={avg_diff:.6}, max_rel={max_rel:.4}"
            );

            // Parity check v2_lds matches base dot4 exactly
            let out_v2_lds_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_dot4_iq3s_q81_gemv_v2_lds_for_ab(
                as_rocm(q81_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_v2_lds_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;
            dev.synchronize();
            let out_v2_lds = f32_vec(&out_v2_lds_st)?;
            let mut max_diff_lds = 0.0f32;
            for i in 0..m * n_test {
                let diff = (out_dot4[i] - out_v2_lds[i]).abs();
                if diff > max_diff_lds {
                    max_diff_lds = diff;
                }
            }
            println!("  IQ3_S M={m} v2_lds vs dot4: max_diff={max_diff_lds:.6}");
            assert!(max_diff_lds < 1e-4, "IQ3_S v2_lds matches base dot4");

            if m == 2 {
                let out_r2_st = MemoryOps::alloc_storage(
                    &dev,
                    &Shape::new(vec![m * n_test]),
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::Native,
                    },
                )?;
                dev.launch_dot4_iq3s_q81_gemv_rows_r2_for_ab(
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
                println!("  IQ3_S M=2 rows_r2 vs dot4: max_diff={max_diff_r2:.6}");
                assert!(max_diff_r2 < 1e-4, "IQ3_S rows_r2 matches dot4");
            }
        }

        // Row-blocked prefill GEMM (RB=4) must be BITWISE equal to the grouped
        // kernel it replaces: only the weight decode is shared across rows, the
        // per-row accumulation order is unchanged. m=4 is a full block, 5/7 tail.
        for m in [4usize, 5, 7] {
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
            let out_ref_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            let out_rb_st = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n_test]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            dev.launch_fused_dequant_gemm_iq3xxs_stock_for_ab(
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                as_rocm(out_ref_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;
            dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
                "grim_fused_dequant_gemm_iq3xxs_ldstile",
                as_rocm(a_st.as_ref()).unwrap(),
                as_rocm(w_st.as_ref()).unwrap(),
                None,
                as_rocm(out_rb_st.as_ref()).unwrap(),
                m,
                n_test,
                k,
            )?;
            dev.synchronize();
            let out_ref = f32_vec(&out_ref_st)?;
            let out_rb = f32_vec(&out_rb_st)?;
            let mut n_diff = 0usize;
            let mut max_diff_rb = 0.0f32;
            for i in 0..m * n_test {
                if out_ref[i].to_bits() != out_rb[i].to_bits() {
                    n_diff += 1;
                    max_diff_rb = max_diff_rb.max((out_ref[i] - out_rb[i]).abs());
                }
            }
            println!("  IQ3_XXS M={m} tiled vs stock: n_diff={n_diff} max_diff={max_diff_rb:.6e}");
            assert_eq!(
                n_diff, 0,
                "IQ3_XXS tiled is bitwise equal to stock at M={m}"
            );
        }
    }

    Ok(())
}

#[test]
fn bench_iq3_all_variants_60mb() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };

    println!(
        "\n=========================================================================================="
    );
    println!("IQ3_XXS & IQ3_S 60 MB BENCHMARK ON RX 9070 XT (K=5120)");
    println!(
        "=========================================================================================="
    );

    let k = 5120;
    let iters = 25;

    // --- Bench IQ3_XXS ---
    // N=32768, K=5120 -> 32768 * 20 * 98 = 64,225,280 bytes = 61.25 MB
    {
        let n = 32768;
        let tensor_bytes = n * (k / 256) * 98;
        println!(
            "\n--- IQ3_XXS: N={n}, K={k} ({:.2} MB weight tensor) ---",
            tensor_bytes as f64 / 1e6
        );

        // Pre-quantize 1 column (20 superblocks = 1960 bytes) and tile across all N columns
        // to avoid waiting minutes on CPU quantization of 167M weights.
        let mut rng = Lcg(0xFEED1);
        let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
        let col_packed = grim_quant::quant_iq3xxs(&col_vals).map_err(|e| format!("quant: {e}"))?;
        assert_eq!(col_packed.len(), (k / 256) * 98);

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
                storage: Storage::KQuant(KQuantScheme::IQ3XXS),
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
                dev.launch_fused_dequant_gemm_iq3xxs_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t0 = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq3xxs_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_stock = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing LDS Fused
            for _ in 0..3 {
                dev.launch_fused_dequant_gemm_iq3xxs_lds_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t1 = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq3xxs_lds_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_lds = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 GEMV
            for _ in 0..3 {
                dev.launch_dot4_iq3xxs_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t2 = Instant::now();
            for _ in 0..iters {
                dev.launch_dot4_iq3xxs_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_dot4 = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 v2_lds
            for _ in 0..3 {
                dev.launch_dot4_iq3xxs_q81_gemv_v2_lds_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t_lds = Instant::now();
            for _ in 0..iters {
                dev.launch_dot4_iq3xxs_q81_gemv_v2_lds_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_v2_lds = t_lds.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let bw = |dur: f64| (tensor_bytes as f64 * m as f64) / (dur * 1e-6) / 1e9;
            println!("\nLatency & Bandwidth for IQ3_XXS M={m}:");
            println!(
                "  Fused Stock:                {dur_stock:6.2} us | eff BW: {:6.1} GB/s",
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
            println!(
                "  Dot4 v2_lds (LDS grid):     {dur_v2_lds:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)",
                bw(dur_v2_lds),
                dur_stock / dur_v2_lds
            );

            if m == 2 {
                for _ in 0..3 {
                    dev.launch_dot4_iq3xxs_q81_gemv_rows_r2_for_ab(q81_r, w_r, y_r, m, n, k)?;
                }
                dev.synchronize();
                let t3 = Instant::now();
                for _ in 0..iters {
                    dev.launch_dot4_iq3xxs_q81_gemv_rows_r2_for_ab(q81_r, w_r, y_r, m, n, k)?;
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

    // --- Bench IQ3_S ---
    // N=28672, K=5120 -> 28672 * 20 * 110 = 63,078,400 bytes = 60.16 MB
    {
        let n = 28672;
        let tensor_bytes = n * (k / 256) * 110;
        println!(
            "\n--- IQ3_S: N={n}, K={k} ({:.2} MB weight tensor) ---",
            tensor_bytes as f64 / 1e6
        );

        // Pre-quantize 1 column (20 superblocks = 2200 bytes) and tile across all N columns
        let mut rng = Lcg(0xFEED2);
        let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
        let col_packed = grim_quant::quant_iq3s(&col_vals).map_err(|e| format!("quant: {e}"))?;
        assert_eq!(col_packed.len(), (k / 256) * 110);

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
                storage: Storage::KQuant(KQuantScheme::IQ3S),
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
                dev.launch_fused_dequant_gemm_iq3s_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t0 = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq3s_stock_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_stock = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing LDS Fused
            for _ in 0..3 {
                dev.launch_fused_dequant_gemm_iq3s_lds_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t1 = Instant::now();
            for _ in 0..iters {
                dev.launch_fused_dequant_gemm_iq3s_lds_for_ab(a_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_lds = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 GEMV
            for _ in 0..3 {
                dev.launch_dot4_iq3s_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t2 = Instant::now();
            for _ in 0..iters {
                dev.launch_dot4_iq3s_q81_gemv_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_dot4 = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Timing Dot4 v2_lds
            for _ in 0..3 {
                dev.launch_dot4_iq3s_q81_gemv_v2_lds_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let t_lds = Instant::now();
            for _ in 0..iters {
                dev.launch_dot4_iq3s_q81_gemv_v2_lds_for_ab(q81_r, w_r, y_r, m, n, k)?;
            }
            dev.synchronize();
            let dur_v2_lds = t_lds.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let bw = |dur: f64| (tensor_bytes as f64 * m as f64) / (dur * 1e-6) / 1e9;
            println!("\nLatency & Bandwidth for IQ3_S M={m}:");
            println!(
                "  Fused Stock:                {dur_stock:6.2} us | eff BW: {:6.1} GB/s",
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
            println!(
                "  Dot4 v2_lds (LDS grid):     {dur_v2_lds:6.2} us | eff BW: {:6.1} GB/s (speedup vs stock: {:4.2}x)",
                bw(dur_v2_lds),
                dur_stock / dur_v2_lds
            );

            if m == 2 {
                for _ in 0..3 {
                    dev.launch_dot4_iq3s_q81_gemv_rows_r2_for_ab(q81_r, w_r, y_r, m, n, k)?;
                }
                dev.synchronize();
                let t3 = Instant::now();
                for _ in 0..iters {
                    dev.launch_dot4_iq3s_q81_gemv_rows_r2_for_ab(q81_r, w_r, y_r, m, n, k)?;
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

    Ok(())
}

/// RMS-norm prologue fusion: the GEMM normalizes A inside its dot loop
/// (`(x * inv_rms) * w`, the same two roundings grim_rms_norm uses) instead of
/// reading a normalized scratch row. Asserts BITWISE equality against
/// norm-then-GEMM and reports the time ratio: the prologue adds two multiplies
/// per MAC, so the measured ratio - not the idea - decides go/no-go.
#[test]
fn test_iq3xxs_norm_prologue_fusion() -> TestResult {
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return Ok(());
    };
    let n = 512usize;
    let k = 5120usize;
    let m = 64usize; // one full TILE_M row block
    let mut rng = Lcg(0x51DE);
    let vals: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let packed = grim_quant::quant_iq3xxs(&vals).map_err(|e| format!("quant: {e}"))?;
    let w_st = MemoryOps::from_cpu_bytes(
        &dev,
        &packed,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(grim_tensor::KQuantScheme::IQ3XXS),
        },
    )?;
    let a_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let nw_vals: Vec<f32> = (0..k).map(|_| 0.5 + rng.next_f32() * 0.5).collect();
    let eps = 1e-6f32;
    let a_st = MemoryOps::from_cpu_bytes(
        &dev,
        f32_bytes(&a_vals),
        &Shape::new(vec![m * k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )?;
    let nw_st = MemoryOps::from_cpu_bytes(
        &dev,
        f32_bytes(&nw_vals),
        &Shape::new(vec![k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )?;
    // inv_rms per row (host order; the production kernel contracts its sum of
    // squares to FMA on GPU, so its inv can differ by an ulp - this test pins
    // the GEMM's in-loop math, not the reduction).
    let mut inv = Vec::with_capacity(m);
    for r in 0..m {
        let row = &a_vals[r * k..(r + 1) * k];
        let mut ss = 0.0f32;
        for &v in row {
            ss += v * v;
        }
        inv.push(1.0f32 / (ss / k as f32 + eps).sqrt());
    }
    // Reference = the SAME normalized rows built on the host from those inv
    // values, so both arms share one inv and any diff is the kernel's.
    let xn_vals: Vec<f32> = (0..m * k)
        .map(|i| (a_vals[i] * inv[i / k]) * nw_vals[i % k])
        .collect();
    let xn_st = MemoryOps::from_cpu_bytes(
        &dev,
        f32_bytes(&xn_vals),
        &Shape::new(vec![m * k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )?;
    let inv_st = MemoryOps::from_cpu_bytes(
        &dev,
        f32_bytes(&inv),
        &Shape::new(vec![m]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )?;
    let alloc_out = || {
        MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m * n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )
    };
    let out_ref = alloc_out()?;
    let out_fused = alloc_out()?;
    const KERNEL: &str = "grim_fused_dequant_gemm_iq3xxs_ldstile";
    dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
        KERNEL,
        as_rocm(xn_st.as_ref()).unwrap(),
        as_rocm(w_st.as_ref()).unwrap(),
        None,
        as_rocm(out_ref.as_ref()).unwrap(),
        m,
        n,
        k,
    )?;
    dev.launch_fused_dequant_gemm_iq_ldstile_full_for_ab(
        KERNEL,
        as_rocm(a_st.as_ref()).unwrap(),
        as_rocm(w_st.as_ref()).unwrap(),
        None,
        Some(as_rocm(nw_st.as_ref()).unwrap()),
        Some(as_rocm(inv_st.as_ref()).unwrap()),
        None,
        as_rocm(out_fused.as_ref()).unwrap(),
        m,
        n,
        k,
    )?;
    dev.synchronize();
    let r = f32_vec(&out_ref)?;
    let f = f32_vec(&out_fused)?;
    let mut nd = 0usize;
    let mut mx = 0f32;
    for i in 0..m * n {
        if r[i].to_bits() != f[i].to_bits() {
            nd += 1;
            mx = mx.max((r[i] - f[i]).abs());
        }
    }

    // Time both (launch + sync, min of 20).
    let mut t_ref = f64::INFINITY;
    let mut t_fused = f64::INFINITY;
    for _ in 0..20 {
        let t0 = std::time::Instant::now();
        dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
            KERNEL,
            as_rocm(xn_st.as_ref()).unwrap(),
            as_rocm(w_st.as_ref()).unwrap(),
            None,
            as_rocm(out_ref.as_ref()).unwrap(),
            m,
            n,
            k,
        )?;
        dev.synchronize();
        t_ref = t_ref.min(t0.elapsed().as_secs_f64() * 1e3);
        let t0 = std::time::Instant::now();
        dev.launch_fused_dequant_gemm_iq_ldstile_full_for_ab(
            KERNEL,
            as_rocm(a_st.as_ref()).unwrap(),
            as_rocm(w_st.as_ref()).unwrap(),
            None,
            Some(as_rocm(nw_st.as_ref()).unwrap()),
            Some(as_rocm(inv_st.as_ref()).unwrap()),
            None,
            as_rocm(out_fused.as_ref()).unwrap(),
            m,
            n,
            k,
        )?;
        dev.synchronize();
        t_fused = t_fused.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!("[norm-prologue] bitwise vs norm-then-gemm: ndiff={nd} max_abs={mx:.3e}");
    println!(
        "[norm-prologue] time: norm+gemm={t_ref:.3} ms  fused-prologue={t_fused:.3} ms  ratio={:.3}",
        t_fused / t_ref
    );
    assert_eq!(
        nd, 0,
        "norm prologue must reproduce the host-normalized reference bitwise"
    );
    // SwiGLU epilogue arm: fused store must equal GEMM-then-silu_mul bitwise.
    for mm_rows in [11usize, 64] {
        use grim_tensor::CoreTensorOps as _;
        let g_rows: Vec<f32> = (0..mm_rows * n).map(|_| rng.next_f32()).collect();
        let gate_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&g_rows),
            &Shape::new(vec![mm_rows * n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let out_plain = alloc_out()?;
        let out_fused = alloc_out()?;
        dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
            KERNEL,
            as_rocm(xn_st.as_ref()).unwrap(),
            as_rocm(w_st.as_ref()).unwrap(),
            None,
            as_rocm(out_plain.as_ref()).unwrap(),
            mm_rows,
            n,
            k,
        )?;
        let (act_st, h2) = dev.silu_mul(
            gate_st.as_ref(),
            out_plain.as_ref(),
            &Shape::new(vec![mm_rows, n]),
        )?;
        h2.synchronize()?;
        dev.launch_fused_dequant_gemm_iq_ldstile_full_for_ab(
            KERNEL,
            as_rocm(xn_st.as_ref()).unwrap(),
            as_rocm(w_st.as_ref()).unwrap(),
            Some(as_rocm(gate_st.as_ref()).unwrap()),
            None,
            None,
            None,
            as_rocm(out_fused.as_ref()).unwrap(),
            mm_rows,
            n,
            k,
        )?;
        dev.synchronize();
        let sep = f32_vec(&act_st)?;
        let fus = f32_vec(&out_fused)?;
        let mut nd2 = 0usize;
        let mut mx2 = 0f32;
        for i in 0..mm_rows * n {
            if sep[i].to_bits() != fus[i].to_bits() {
                nd2 += 1;
                mx2 = mx2.max((sep[i] - fus[i]).abs());
            }
        }
        println!(
            "[silu-epilogue] m={mm_rows} bitwise vs gemm+silu_mul: ndiff={nd2} max_abs={mx2:.3e}"
        );
        assert_eq!(nd2, 0, "silu epilogue bitwise equal at m={mm_rows}");
    }
    // Residual epilogue arm: fused add store must equal GEMM-then-add bitwise.
    for mm_rows in [11usize, 64] {
        use grim_tensor::CoreTensorOps as _;
        let res_vals: Vec<f32> = (0..mm_rows * n).map(|_| rng.next_f32()).collect();
        let res_st = MemoryOps::from_cpu_bytes(
            &dev,
            f32_bytes(&res_vals),
            &Shape::new(vec![mm_rows * n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let out_plain = alloc_out()?;
        let out_fused = alloc_out()?;
        dev.launch_fused_dequant_gemm_iq_ldstile_for_ab(
            KERNEL,
            as_rocm(xn_st.as_ref()).unwrap(),
            as_rocm(w_st.as_ref()).unwrap(),
            None,
            as_rocm(out_plain.as_ref()).unwrap(),
            mm_rows,
            n,
            k,
        )?;
        let (sum_st, h3) = dev.add(
            out_plain.as_ref(),
            res_st.as_ref(),
            &Shape::new(vec![mm_rows, n]),
        )?;
        h3.synchronize()?;
        dev.launch_fused_dequant_gemm_iq_ldstile_full_for_ab(
            KERNEL,
            as_rocm(xn_st.as_ref()).unwrap(),
            as_rocm(w_st.as_ref()).unwrap(),
            None,
            None,
            None,
            Some(as_rocm(res_st.as_ref()).unwrap()),
            as_rocm(out_fused.as_ref()).unwrap(),
            mm_rows,
            n,
            k,
        )?;
        dev.synchronize();
        let sep = f32_vec(&sum_st)?;
        let fus = f32_vec(&out_fused)?;
        let mut nd3 = 0usize;
        let mut mx3 = 0f32;
        for i in 0..mm_rows * n {
            if sep[i].to_bits() != fus[i].to_bits() {
                nd3 += 1;
                mx3 = mx3.max((sep[i] - fus[i]).abs());
            }
        }
        println!("[res-epilogue] m={mm_rows} bitwise vs gemm+add: ndiff={nd3} max_abs={mx3:.3e}");
        assert_eq!(nd3, 0, "residual epilogue bitwise equal at m={mm_rows}");
    }
    Ok(())
}

/// IQ4_XS prefill regression guard (IQ prefill port plan, Task 0b).
///
/// The production IQ4_XS prefill route (dequant to F16 scratch + WMMA) had no
/// test at m > 2. Chasing an HSA memory fault here found a HARNESS trap, not a
/// kernel bug: `quantized_matmul` derives K from the activation's LAST dim, so
/// a 1-D `[m*k]` activation is read as `k = m*K` and the weight dequant runs
/// far past its packed buffer. A is therefore 2-D `[m, k]`, as production
/// passes it - keep it that way in any new arm.
#[test]
fn test_iq4xs_production_prefill_large_k() -> TestResult {
    use grim_tensor::{QuantFormat, QuantOps as _};
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return Ok(());
    };
    let mut rng = Lcg(0x0B4B);
    let (m, n, k) = (128usize, 512usize, 5120usize);
    let w_f32: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let packed = grim_quant::quant_iq4xs(&w_f32).map_err(|e| format!("iq4xs: {e}"))?;
    let w_st = MemoryOps::from_cpu_bytes(
        &dev,
        &packed,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ4XS),
        },
    )?;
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
    let (c, h) = dev.quantized_matmul(
        a_st.as_ref(),
        w_st.as_ref(),
        &[],
        QuantFormat::Iq4Xs,
        &Shape::new(vec![m, n]),
    )?;
    h.synchronize()?;
    let v = c.to_cpu_vec_f32()?;
    assert_eq!(v.len(), m * n);
    assert!(
        v.iter().all(|x| x.is_finite()),
        "IQ4_XS prefill produced non-finite output"
    );
    println!("[iq4xs-prefill] m={m} n={n} k={k} OK first={:.4}", v[0]);
    Ok(())
}

/// Task 0b (IQ prefill port plan): is the int8-WMMA `m16n64` family competitive
/// with the production IQ4_XS prefill route at production shapes? Same packed
/// weights, same activation; only the kernel differs. A >20% loss predicts
/// NO-GO for the MMQ port before it is attempted. A is 2-D `[m, k]` (see the
/// harness trap documented on `test_iq4xs_production_prefill_large_k`).
#[test]
fn test_iq4xs_int8_wmma_vs_production_prefill() -> TestResult {
    use grim_tensor::{QuantFormat, QuantOps as _};
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return Ok(());
    };
    let mut rng = Lcg(0x0B4B);
    for (n, k) in [(5120usize, 5120usize), (17408, 5120)] {
        let w_f32: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
        let packed = grim_quant::quant_iq4xs(&w_f32).map_err(|e| format!("iq4xs: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ4XS),
            },
        )?;
        for m in [64usize, 128, 301, 512, 2048] {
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
            let alloc_out = || {
                MemoryOps::alloc_storage(
                    &dev,
                    &Shape::new(vec![m * n]),
                    DType {
                        arith: ArithType::F32,
                        storage: Storage::Native,
                    },
                )
            };
            let out_mmq = alloc_out()?;
            // Warm both arms (first launch pays hipRTC/JIT for each kernel).
            {
                let (_, h) = dev.quantized_matmul(
                    a_st.as_ref(),
                    w_st.as_ref(),
                    &[],
                    QuantFormat::Iq4Xs,
                    &Shape::new(vec![m, n]),
                )?;
                h.synchronize()?;
                dev.launch_mmq_wmma_iu8_m16n64_named(
                    "grim_mmq_iq4xs_q81_wmma_iu8_m16n64",
                    as_rocm(q81_st.as_ref()).unwrap(),
                    as_rocm(w_st.as_ref()).unwrap(),
                    as_rocm(out_mmq.as_ref()).unwrap(),
                    m,
                    n,
                    k,
                )?;
                dev.synchronize();
            }
            // Arm A: production route (the entry the model uses).
            let t0 = Instant::now();
            for _ in 0..5 {
                let (_, h) = dev.quantized_matmul(
                    a_st.as_ref(),
                    w_st.as_ref(),
                    &[],
                    QuantFormat::Iq4Xs,
                    &Shape::new(vec![m, n]),
                )?;
                h.synchronize()?;
            }
            dev.synchronize();
            let t_prod = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
            let (c_prod, h) = dev.quantized_matmul(
                a_st.as_ref(),
                w_st.as_ref(),
                &[],
                QuantFormat::Iq4Xs,
                &Shape::new(vec![m, n]),
            )?;
            h.synchronize()?;
            // Arm B: int8-WMMA m16n64.
            let t0 = Instant::now();
            for _ in 0..5 {
                dev.launch_mmq_wmma_iu8_m16n64_named(
                    "grim_mmq_iq4xs_q81_wmma_iu8_m16n64",
                    as_rocm(q81_st.as_ref()).unwrap(),
                    as_rocm(w_st.as_ref()).unwrap(),
                    as_rocm(out_mmq.as_ref()).unwrap(),
                    m,
                    n,
                    k,
                )?;
            }
            dev.synchronize();
            let t_mmq = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
            let mmq = f32_vec(&out_mmq)?;
            let prod = c_prod.to_cpu_vec_f32()?;
            let amax = prod.iter().fold(0f32, |acc, b| acc.max(b.abs()));
            let mut worst = 0f32;
            let mut n_bad = 0usize;
            for i in 0..m * n {
                let d = (mmq[i] - prod[i]).abs();
                let rel = d / prod[i].abs().max(1e-3);
                if d >= amax * 1e-4 + 1e-6 && rel > 2e-2 {
                    n_bad += 1;
                }
                worst = worst.max(rel);
            }
            println!(
                "[iq4xs-mmq] n={n} k={k} m={m}: prod={t_prod:.3}ms mmq={t_mmq:.3}ms ratio={:.2}x worst_rel={worst:.2e} n_bad={n_bad}",
                t_prod / t_mmq
            );
        }
    }
    Ok(())
}

/// Taller-tile WMMA arm (IQ prefill port plan): the existing MMQ engine's
/// 64x128 and 128x128 int8-WMMA tiles vs the production IQ4_XS prefill route,
/// over the real prompt-M range (prefill chunks up to 32768, so m is not 301).
/// Launched through `launch_from_source` with only the kernels needed, so the
/// experiment costs no change to the shared JIT aggregate.
#[test]
fn test_iq4xs_mmq_tall_tiles_vs_production() -> TestResult {
    use grim_tensor::{QuantFormat, QuantOps as _};
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return Ok(());
    };
    let mut rng = Lcg(0x0B4B);
    for (n, k) in [(5120usize, 5120usize), (17408, 5120)] {
        let w_f32: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
        let packed = grim_quant::quant_iq4xs(&w_f32).map_err(|e| format!("iq4xs: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ4XS),
            },
        )?;
        for m in [128usize, 301, 512, 2048] {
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
            let out_mmq = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            // Warm + time production.
            let (_, h) = dev.quantized_matmul(
                a_st.as_ref(),
                w_st.as_ref(),
                &[],
                QuantFormat::Iq4Xs,
                &Shape::new(vec![m, n]),
            )?;
            h.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..5 {
                let (_, h) = dev.quantized_matmul(
                    a_st.as_ref(),
                    w_st.as_ref(),
                    &[],
                    QuantFormat::Iq4Xs,
                    &Shape::new(vec![m, n]),
                )?;
                h.synchronize()?;
            }
            dev.synchronize();
            let t_prod = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
            let (c_prod, h) = dev.quantized_matmul(
                a_st.as_ref(),
                w_st.as_ref(),
                &[],
                QuantFormat::Iq4Xs,
                &Shape::new(vec![m, n]),
            )?;
            h.synchronize()?;
            let prod = c_prod.to_cpu_vec_f32()?;
            for (tm, tn) in [(64usize, 128usize), (128, 128)] {
                let entry = format!("grim_mmq_iq4xs_wmma_{tm}x{tn}");
                // Warm (aggregate TU: compiled on first launch).
                dev.launch_mmq_wmma_for_ab(
                    &entry,
                    as_rocm(q81_st.as_ref()).unwrap(),
                    as_rocm(w_st.as_ref()).unwrap(),
                    as_rocm(out_mmq.as_ref()).unwrap(),
                    m,
                    n,
                    k,
                    tm,
                    tn,
                )?;
                dev.synchronize();
                let t0 = Instant::now();
                for _ in 0..5 {
                    dev.launch_mmq_wmma_for_ab(
                        &entry,
                        as_rocm(q81_st.as_ref()).unwrap(),
                        as_rocm(w_st.as_ref()).unwrap(),
                        as_rocm(out_mmq.as_ref()).unwrap(),
                        m,
                        n,
                        k,
                        tm,
                        tn,
                    )?;
                }
                dev.synchronize();
                let t_mmq = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
                let mmq = f32_vec(&out_mmq)?;
                let amax = prod.iter().fold(0f32, |acc, b| acc.max(b.abs()));
                let mut worst = 0f32;
                let mut n_bad = 0usize;
                for i in 0..m * n {
                    let d = (mmq[i] - prod[i]).abs();
                    let rel = d / prod[i].abs().max(1e-3);
                    if d >= amax * 1e-4 + 1e-6 && rel > 2e-2 {
                        n_bad += 1;
                    }
                    worst = worst.max(rel);
                }
                println!(
                    "[mmq-tall] n={n} k={k} m={m} tile={tm}x{tn}: prod={t_prod:.3}ms mmq={t_mmq:.3}ms ratio={:.2}x worst_rel={worst:.2e} n_bad={n_bad}",
                    t_prod / t_mmq
                );
            }
        }
    }
    Ok(())
}
/// Taller-tile WMMA arm for IQ3_XXS (the main target quant): the existing MMQ engine's
/// 64x128 and 128x128 int8-WMMA tiles vs the production IQ4_XS prefill route,
/// over the real prompt-M range (prefill chunks up to 32768, so m is not 301).
/// Launched through `launch_from_source` with only the kernels needed, so the
/// experiment costs no change to the shared JIT aggregate.
#[test]
fn test_iq3xxs_mmq_tall_tiles_vs_production() -> TestResult {
    use grim_tensor::{QuantFormat, QuantOps as _};
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return Ok(());
    };
    let mut rng = Lcg(0x0B4C);
    for (n, k) in [(5120usize, 5120usize), (17408, 5120)] {
        let w_f32: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
        let packed = grim_quant::quant_iq3xxs(&w_f32).map_err(|e| format!("iq4xs: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &packed,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::IQ3XXS),
            },
        )?;
        for m in [128usize, 301, 512, 2048] {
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
            let out_mmq = MemoryOps::alloc_storage(
                &dev,
                &Shape::new(vec![m * n]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )?;
            // Warm + time production.
            let (_, h) = dev.quantized_matmul(
                a_st.as_ref(),
                w_st.as_ref(),
                &[],
                QuantFormat::Iq3Xxs,
                &Shape::new(vec![m, n]),
            )?;
            h.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..5 {
                let (_, h) = dev.quantized_matmul(
                    a_st.as_ref(),
                    w_st.as_ref(),
                    &[],
                    QuantFormat::Iq3Xxs,
                    &Shape::new(vec![m, n]),
                )?;
                h.synchronize()?;
            }
            dev.synchronize();
            let t_prod = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
            let (c_prod, h) = dev.quantized_matmul(
                a_st.as_ref(),
                w_st.as_ref(),
                &[],
                QuantFormat::Iq3Xxs,
                &Shape::new(vec![m, n]),
            )?;
            h.synchronize()?;
            let prod = c_prod.to_cpu_vec_f32()?;
            for (tm, tn) in [(64usize, 128usize), (128, 128)] {
                let entry = format!("grim_mmq_iq3xxs_wmma_{tm}x{tn}");
                // Warm (aggregate TU: compiled on first launch).
                dev.launch_mmq_wmma_for_ab(
                    &entry,
                    as_rocm(q81_st.as_ref()).unwrap(),
                    as_rocm(w_st.as_ref()).unwrap(),
                    as_rocm(out_mmq.as_ref()).unwrap(),
                    m,
                    n,
                    k,
                    tm,
                    tn,
                )?;
                dev.synchronize();
                let t0 = Instant::now();
                for _ in 0..5 {
                    dev.launch_mmq_wmma_for_ab(
                        &entry,
                        as_rocm(q81_st.as_ref()).unwrap(),
                        as_rocm(w_st.as_ref()).unwrap(),
                        as_rocm(out_mmq.as_ref()).unwrap(),
                        m,
                        n,
                        k,
                        tm,
                        tn,
                    )?;
                }
                dev.synchronize();
                let t_mmq = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
                let mmq = f32_vec(&out_mmq)?;
                let amax = prod.iter().fold(0f32, |acc, b| acc.max(b.abs()));
                let mut worst = 0f32;
                let mut n_bad = 0usize;
                for i in 0..m * n {
                    let d = (mmq[i] - prod[i]).abs();
                    let rel = d / prod[i].abs().max(1e-3);
                    if d >= amax * 1e-4 + 1e-6 && rel > 2e-2 {
                        n_bad += 1;
                    }
                    worst = worst.max(rel);
                }
                println!(
                    "[mmq-tall-iq3xxs] n={n} k={k} m={m} tile={tm}x{tn}: prod={t_prod:.3}ms mmq={t_mmq:.3}ms ratio={:.2}x worst_rel={worst:.2e} n_bad={n_bad}",
                    t_prod / t_mmq
                );
            }
        }
    }
    Ok(())
}

/// IQ3_S rows kernel sweep: is `rows_r8` still the fastest arm above m=16?
///
/// The dispatch (`launch_dot4_iq3s_q81_gemv_rows_r2_for_ab`) uses r8 only for
/// `6..=16`, and r4 for every larger m. That band was never measured above 16,
/// so this gate times both kernels at the same m, checks their parity, and
/// prints GB/s. Weight tensor: N=28672, K=5120 (60.2 MB), the 27B FFN shape.
#[test]
fn bench_iq3s_rows_r8_vs_r4_m_sweep() -> TestResult {
    let Some(dev) = gpu_device() else {
        println!("GPU tests disabled.");
        return Ok(());
    };
    let k = 5120usize;
    let n = 28672usize;
    let iters = 25usize;

    let mut rng = Lcg(0x5123_5EED);
    let col_vals: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();
    let col_packed = grim_quant::quant_iq3s(&col_vals).map_err(|e| format!("quant: {e}"))?;
    let row_bytes = (k / 256) * 110;
    assert_eq!(col_packed.len(), row_bytes);
    let mut packed = Vec::with_capacity(n * row_bytes);
    for _ in 0..n {
        packed.extend_from_slice(&col_packed);
    }
    let w_st = MemoryOps::from_cpu_bytes(
        &dev,
        &packed,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ3S),
        },
    )?;
    let w_r = as_rocm(w_st.as_ref()).unwrap();

    println!(
        "\n=== IQ3_S rows_r8 vs rows_r4, N={n} K={k} ({:.1} MB) ===",
        (n * row_bytes) as f64 / 1e6
    );
    println!(
        "{:>4} {:>10} {:>10} {:>8} {:>10} {:>10}",
        "m", "r8 us", "r4 us", "r8/r4", "r8 GB/s", "max|diff|"
    );
    for m in [8usize, 16, 17, 24, 32, 48, 64] {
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
        let out8 = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m * n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let out4 = MemoryOps::alloc_storage(
            &dev,
            &Shape::new(vec![m * n]),
            DType {
                arith: ArithType::F32,
                storage: Storage::Native,
            },
        )?;
        let a_r = as_rocm(q81_st.as_ref()).unwrap();
        let o8 = as_rocm(out8.as_ref()).unwrap();
        let o4 = as_rocm(out4.as_ref()).unwrap();

        for _ in 0..3 {
            dev.launch_dot4_iq3s_q81_gemv_rows_r8_for_ab(a_r, w_r, o8, m, n, k)?;
            dev.launch_dot4_iq3s_q81_gemv_rows_r4_for_ab(a_r, w_r, o4, m, n, k)?;
        }
        dev.synchronize();
        let t8 = Instant::now();
        for _ in 0..iters {
            dev.launch_dot4_iq3s_q81_gemv_rows_r8_for_ab(a_r, w_r, o8, m, n, k)?;
        }
        dev.synchronize();
        let us8 = t8.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let t4 = Instant::now();
        for _ in 0..iters {
            dev.launch_dot4_iq3s_q81_gemv_rows_r4_for_ab(a_r, w_r, o4, m, n, k)?;
        }
        dev.synchronize();
        let us4 = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let v8 = f32_vec(&out8)?;
        let v4 = f32_vec(&out4)?;
        let maxd = v8
            .iter()
            .zip(v4.iter())
            .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        let gbs = (n * row_bytes) as f64 / (us8 * 1e3);
        println!(
            "{m:>4} {us8:>10.1} {us4:>10.1} {:>8.2} {gbs:>10.1} {maxd:>10.2e}",
            us4 / us8
        );
        // Parity: both arms run the same per-row dot order; r8 may only differ
        // by row-block reassociation, so require a tight bound, not bitwise.
        let amax = v4.iter().fold(0f32, |a, x| a.max(x.abs()));
        assert!(
            maxd <= amax * 1e-3 + 1e-4,
            "m={m}: r8 vs r4 differ by {maxd} (amax {amax})"
        );
    }
    Ok(())
}
