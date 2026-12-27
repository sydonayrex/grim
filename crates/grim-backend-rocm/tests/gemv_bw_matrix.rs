//! Live GPU0 bandwidth matrix for the top Qwen3.8-27B GEMV/MM kernels (`Q4_K`, `Q5_K`, `IQ4_XS`, `F32`)
//! at exact 27B FFN geometry (`N=17408, K=5120`) across `M ∈ {1, 8, 64, 128}`.

use grim_backend_rocm::{BackendStorage, RocmDevice, RocmStorage};
use grim_tensor::{ArithType, DType, KQuantScheme, MemoryOps, Shape, Storage};
use std::time::Instant;

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

fn bench_dtype(
    dev: &RocmDevice,
    label: &str,
    w_bytes: &[u8],
    w_dtype: DType,
    n: usize,
    k: usize,
) -> TestResult {
    let w_st = MemoryOps::from_cpu_bytes(dev, w_bytes, &Shape::new(vec![n, k]), w_dtype)?;
    let w_rocm = w_st
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or("w not RocmStorage")?;
    let w_gb = (w_bytes.len() as f64) / 1e9;

    for &m in &[1usize, 8, 64, 128] {
        let a_bytes: Vec<u8> = (0..m * k)
            .flat_map(|i| (((i % 17) as f32 - 8.0) * 0.05).to_le_bytes())
            .collect();
        let a_st = MemoryOps::from_cpu_bytes(dev, &a_bytes, &Shape::new(vec![m, k]), DType::F32)?;
        let out = RocmStorage::alloc_gpu(
            &Shape::new(vec![m, n]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        let act_q81 = RocmStorage::alloc_gpu(
            &Shape::new(vec![m * (k / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
            &dev.allocator_handle(),
            0,
        )?;

        // Warmup (includes any JIT)
        for _ in 0..3 {
            dev.linear_decode_into(a_st.as_ref(), w_rocm, &out, &act_q81)?;
        }
        dev.synchronize();

        let iters = if m <= 8 { 20 } else { 10 };
        let t0 = Instant::now();
        for _ in 0..iters {
            dev.linear_decode_into(a_st.as_ref(), w_rocm, &out, &act_q81)?;
        }
        dev.synchronize();
        let dt_s = t0.elapsed().as_secs_f64() / (iters as f64);
        let ms = dt_s * 1e3;
        // Total traffic = weight read + activation read + output write
        let total_gb = w_gb + ((m * k * 4 + m * n * 4) as f64) / 1e9;
        let bw_gbs = total_gb / dt_s;
        let tflops = (2.0 * (m as f64) * (n as f64) * (k as f64)) / dt_s / 1e12;
        println!(
            "| {label:<8} | M={m:<3} | {ms:7.3} ms | {bw_gbs:6.1} GB/s | {pct:5.1}% of 640 | {tflops:6.2} TF/s |",
            pct = (bw_gbs / 640.0) * 100.0
        );
    }
    Ok(())
}

#[test]
#[ignore = "live GPU0 bandwidth benchmark"]
fn gemv_bw_matrix_m_1_8_64_128() -> TestResult {
    let dev = RocmDevice::shared(0);
    let (n, k) = (17408usize, 5120usize);
    println!("\n=== GPU0 (gfx1201, 640 GB/s peak) GEMV/MM BW Matrix (N={n}, K={k}) ===");
    println!("| Kernel   | M     | Latency    | Eff. BW     | Peak %       | Compute     |");
    println!("|----------|-------|------------|-------------|--------------|-------------|");

    // 1. Q4_K (144 bytes per 256 weights)
    let q4k_bytes = vec![0x33u8; n * (k / 256) * 144];
    bench_dtype(
        &dev,
        "Q4_K",
        &q4k_bytes,
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q4K),
        },
        n,
        k,
    )?;

    // 2. Q5_K (176 bytes per 256 weights)
    let q5k_bytes = vec![0x33u8; n * (k / 256) * 176];
    bench_dtype(
        &dev,
        "Q5_K",
        &q5k_bytes,
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q5K),
        },
        n,
        k,
    )?;

    // 3. IQ4_XS (136 bytes per 256 weights)
    let iq4xs_bytes = vec![0x33u8; n * (k / 256) * 136];
    bench_dtype(
        &dev,
        "IQ4_XS",
        &iq4xs_bytes,
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::IQ4XS),
        },
        n,
        k,
    )?;

    // 4. F32 (N=5120, K=5120 to keep weight at 100 MB like real F32 layers)
    let f32_n = 5120usize;
    let f32_bytes = vec![0u8; f32_n * k * 4];
    bench_dtype(&dev, "F32_5K", &f32_bytes, DType::F32, f32_n, k)?;

    Ok(())
}

#[test]
#[ignore = "live GPU0 parity test for Q5_K and IQ4_XS gfx12 WMMA IU8 m16n64"]
fn wmma_iu8_q5k_and_iq4xs_match_m1_reference() -> TestResult {
    let dev = RocmDevice::shared(0);
    let (m, n, k) = (20usize, 128usize, 512usize);

    let a_f32: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.04)
        .collect();
    let w_f32: Vec<f32> = (0..n * k)
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.03)
        .collect();

    let w_q5k = grim_quant::quant_q5k(&w_f32).expect("quant_q5k");
    let w_iq4xs = grim_quant::quant_iq4xs(&w_f32).expect("quant_iq4xs");

    for (label, w_bytes, scheme) in [
        ("Q5_K", w_q5k.as_slice(), KQuantScheme::Q5K),
        ("IQ4_XS", w_iq4xs.as_slice(), KQuantScheme::IQ4XS),
    ] {
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            w_bytes,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(scheme),
            },
        )?;
        let w_rocm = w_st
            .as_any()
            .downcast_ref::<RocmStorage>()
            .ok_or("w not RocmStorage")?;

        // Batched M=20 -> hits gfx12 WMMA IU8 m16n64
        let a_bytes: Vec<u8> = a_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let a_st = MemoryOps::from_cpu_bytes(&dev, &a_bytes, &Shape::new(vec![m, k]), DType::F32)?;
        let out_m = RocmStorage::alloc_gpu(
            &Shape::new(vec![m, n]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        let q81_m = RocmStorage::alloc_gpu(
            &Shape::new(vec![m * (k / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
            &dev.allocator_handle(),
            0,
        )?;
        dev.linear_decode_into(a_st.as_ref(), w_rocm, &out_m, &q81_m)?;
        dev.synchronize();
        let got = out_m.to_cpu_vec_f32()?;

        // Reference: M=1 per row -> hits proven dot4 M=1 kernel
        let mut max_diff = 0.0f32;
        let q81_1 = RocmStorage::alloc_gpu(
            &Shape::new(vec![(k / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
            &dev.allocator_handle(),
            0,
        )?;
        let out_1 = RocmStorage::alloc_gpu(
            &Shape::new(vec![1, n]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        for r in 0..m {
            let row_bytes: Vec<u8> = a_f32[r * k..(r + 1) * k]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let a1 =
                MemoryOps::from_cpu_bytes(&dev, &row_bytes, &Shape::new(vec![1, k]), DType::F32)?;
            dev.linear_decode_into(a1.as_ref(), w_rocm, &out_1, &q81_1)?;
            dev.synchronize();
            let want = out_1.to_cpu_vec_f32()?;
            for c in 0..n {
                max_diff = max_diff.max((got[r * n + c] - want[c]).abs());
            }
        }
        println!("[GPU0 WMMA IU8 parity] {label}: M={m} N={n} K={k} max_diff={max_diff:.3e}");
        assert!(
            max_diff < 1e-4,
            "{label} WMMA IU8 parity failed: max_diff={max_diff}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "live GPU0 4-buffer cold-DRAM FP32 bakeoff (nt4_m1 vs mm_tile vs 3xBF16 hi/lo WMMA)"]
fn fp32_cold_dram_bakeoff_4buf() -> TestResult {
    let dev = RocmDevice::shared(0);
    let (n, k) = (5120usize, 5120usize);
    let w_bytes_len = n * k * 4; // 104.86 MB per buffer -> 4 buffers = 419 MB >> 64 MB MALL

    // 1. Parity check first (M=20, N=128, K=512)
    {
        let (pm, pn, pk) = (20usize, 128usize, 512usize);
        let a_f32: Vec<f32> = (0..pm * pk)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let w_f32: Vec<f32> = (0..pn * pk)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            &a_f32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            &Shape::new(vec![pm, pk]),
            DType::F32,
        )?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &w_f32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            &Shape::new(vec![pn, pk]),
            DType::F32,
        )?;
        let a_r = a_st.as_any().downcast_ref::<RocmStorage>().ok_or("a")?;
        let w_r = w_st.as_any().downcast_ref::<RocmStorage>().ok_or("w")?;
        let out_ref = RocmStorage::alloc_gpu(
            &Shape::new(vec![pm, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        let out_nt4 = RocmStorage::alloc_gpu(
            &Shape::new(vec![pm, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        let out_bf16 = RocmStorage::alloc_gpu(
            &Shape::new(vec![pm, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;

        dev.launch_fp32_mm_tile_for_ab(a_r, w_r, &out_ref, pm, pn, pk)?;
        dev.launch_fp32_gemv_nt4_m1_for_ab(a_r, w_r, &out_nt4, pm, pn, pk)?;
        dev.launch_fp32_wmma12_bf16hilo_for_ab(a_r, w_r, &out_bf16, pm, pn, pk)?;
        dev.synchronize();

        let r = out_ref.to_cpu_vec_f32()?;
        let n4 = out_nt4.to_cpu_vec_f32()?;
        let bf = out_bf16.to_cpu_vec_f32()?;
        let diff_nt4 = r
            .iter()
            .zip(n4.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let diff_bf16 = r
            .iter()
            .zip(bf.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        println!(
            "[GPU0 FP32 parity] nt4_m1 max_diff={diff_nt4:.3e}, 3xBF16_hilo_wmma max_diff={diff_bf16:.3e}"
        );
        assert!(diff_nt4 < 1e-5, "nt4_m1 parity failed: {diff_nt4}");
        assert!(
            diff_bf16 < 1e-4,
            "3xBF16_hilo_wmma parity failed: {diff_bf16}"
        );
    }

    // 2. 4-buffer cold-DRAM rotation (419 MB > 6x MALL)
    let mut w_bufs = Vec::with_capacity(4);
    for _ in 0..4 {
        w_bufs.push(RocmStorage::alloc_gpu(
            &Shape::new(vec![n, k]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?);
    }

    println!(
        "\n=== GPU0 (gfx1201, 640 GB/s peak) 4-Buffer Cold-DRAM FP32 Bakeoff (419 MB, N={n}, K={k}) ==="
    );
    println!(
        "| Variant          | M     | Latency    | Cold BW     | Peak %       | Compute     |"
    );
    println!(
        "|------------------|-------|------------|-------------|--------------|-------------|"
    );

    let w_gb = (w_bytes_len as f64) / 1e9;
    for &m in &[1usize, 8, 16, 64, 128] {
        let a_st = RocmStorage::alloc_gpu(
            &Shape::new(vec![m, k]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        let out = RocmStorage::alloc_gpu(
            &Shape::new(vec![m, n]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        let total_gb = w_gb + ((m * k * 4 + m * n * 4) as f64) / 1e9;
        let iters = 16usize; // 4 full rotations of all 4 buffers

        for (name, kind) in [
            ("fp32_mm_tile", 0u8),
            ("fp32_gemv_nt4", 1u8),
            ("fp32_3xbf16_wmma", 2u8),
        ] {
            if kind == 1 && m > 8 {
                continue;
            }
            if kind == 2 && m < 8 {
                continue;
            }
            for i in 0..4 {
                match kind {
                    0 => dev.launch_fp32_mm_tile_for_ab(&a_st, &w_bufs[i], &out, m, n, k)?,
                    1 => dev.launch_fp32_gemv_nt4_m1_for_ab(&a_st, &w_bufs[i], &out, m, n, k)?,
                    _ => {
                        dev.launch_fp32_wmma12_bf16hilo_for_ab(&a_st, &w_bufs[i], &out, m, n, k)?
                    }
                };
            }
            dev.synchronize();

            let t0 = Instant::now();
            for i in 0..iters {
                let wb = &w_bufs[i & 3];
                match kind {
                    0 => dev.launch_fp32_mm_tile_for_ab(&a_st, wb, &out, m, n, k)?,
                    1 => dev.launch_fp32_gemv_nt4_m1_for_ab(&a_st, wb, &out, m, n, k)?,
                    _ => dev.launch_fp32_wmma12_bf16hilo_for_ab(&a_st, wb, &out, m, n, k)?,
                };
            }
            dev.synchronize();
            let dt_s = t0.elapsed().as_secs_f64() / (iters as f64);
            let ms = dt_s * 1e3;
            let bw = total_gb / dt_s;
            let tf = (2.0 * (m as f64) * (n as f64) * (k as f64)) / dt_s / 1e12;
            println!(
                "| {name:<16} | M={m:<3} | {ms:7.3} ms | {bw:6.1} GB/s | {pct:5.1}% of 640 | {tf:6.2} TF/s |",
                pct = (bw / 640.0) * 100.0
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "live GPU0 4-buffer cold-DRAM FP32 M=1 prototype bakeoff (< 0.4ms target)"]
fn fp32_m1_cold_dram_proto_bakeoff() -> TestResult {
    let dev = RocmDevice::shared(0);
    let (n, k) = (5120usize, 5120usize);
    let w_gb = ((n * k * 4) as f64) / 1e9;
    let total_gb = w_gb + ((k * 4 + n * 4) as f64) / 1e9;

    // 1. Parity check (M=1, N=128, K=512)
    {
        let (pm, pn, pk) = (1usize, 128usize, 512usize);
        let a_f32: Vec<f32> = (0..pk)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let w_f32: Vec<f32> = (0..pn * pk)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            &a_f32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            &Shape::new(vec![pm, pk]),
            DType::F32,
        )?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &w_f32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            &Shape::new(vec![pn, pk]),
            DType::F32,
        )?;
        let a_r = a_st.as_any().downcast_ref::<RocmStorage>().ok_or("a")?;
        let w_r = w_st.as_any().downcast_ref::<RocmStorage>().ok_or("w")?;
        let out_ref = RocmStorage::alloc_gpu(
            &Shape::new(vec![pm, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        dev.launch_fp32_mm_tile_for_ab(a_r, w_r, &out_ref, pm, pn, pk)?;
        dev.synchronize();
        let want = out_ref.to_cpu_vec_f32()?;

        for (name, rpc, tpc) in [
            ("grim_fp32_gemv_4row_ilp4", 16u32, 128u32),
            ("grim_fp32_gemv_8row_ilp4", 16u32, 64u32),
            ("grim_fp32_gemv_4row_nt_unroll2", 16u32, 128u32),
            ("grim_fp32_gemv_4wave_1row", 1u32, 128u32),
        ] {
            let out = RocmStorage::alloc_gpu(
                &Shape::new(vec![pm, pn]),
                DType::F32,
                &dev.allocator_handle(),
                0,
            )?;
            dev.launch_fp32_gemv_proto_for_ab(name, rpc, tpc, a_r, w_r, &out, pm, pn, pk)?;
            dev.synchronize();
            let got = out.to_cpu_vec_f32()?;
            let diff = want
                .iter()
                .zip(got.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            println!("[GPU0 parity] {name:<32} max_diff={diff:.3e}");
            assert!(diff < 1e-5, "{name} parity failed: {diff}");
        }
    }

    // 2. 4-buffer cold-DRAM rotation (419 MB > 6x MALL)
    let mut w_bufs = Vec::with_capacity(4);
    for _ in 0..4 {
        w_bufs.push(RocmStorage::alloc_gpu(
            &Shape::new(vec![n, k]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?);
    }
    let a_st = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, k]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;
    let out = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, n]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;

    println!(
        "\n=== GPU0 (gfx1201, 640 GB/s) 4-Buffer Cold-DRAM FP32 M=1 Bakeoff (419 MB, N={n}, K={k}) ==="
    );
    println!("| Prototype                        | Latency    | Cold BW     | Peak %       |");
    println!("|----------------------------------|------------|-------------|--------------|");

    let iters = 32usize;
    for (name, rpc, tpc) in [
        ("grim_fp32_gemv_nt4_m1", 4u32, 128u32),
        ("grim_fp32_gemv_4row_ilp4", 16u32, 128u32),
        ("grim_fp32_gemv_8row_ilp4", 16u32, 64u32),
        ("grim_fp32_gemv_4row_nt_unroll2", 16u32, 128u32),
        ("grim_fp32_gemv_4wave_1row", 1u32, 128u32),
    ] {
        for i in 0..4 {
            dev.launch_fp32_gemv_proto_for_ab(name, rpc, tpc, &a_st, &w_bufs[i], &out, 1, n, k)?;
        }
        dev.synchronize();
        let t0 = Instant::now();
        for i in 0..iters {
            dev.launch_fp32_gemv_proto_for_ab(
                name,
                rpc,
                tpc,
                &a_st,
                &w_bufs[i & 3],
                &out,
                1,
                n,
                k,
            )?;
        }
        dev.synchronize();
        let dt_s = t0.elapsed().as_secs_f64() / (iters as f64);
        let ms = dt_s * 1e3;
        let bw = total_gb / dt_s;
        println!(
            "| {name:<32} | {ms:7.3} ms | {bw:6.1} GB/s | {pct:5.1}% of 640 |",
            pct = (bw / 640.0) * 100.0
        );
    }
    Ok(())
}

#[test]
#[ignore = "live GPU0 4-buffer cold-DRAM M=1 baseline for Q4_K, Q5_K, IQ4_XS"]
fn quant_m1_cold_dram_baseline_4buf() -> TestResult {
    let dev = RocmDevice::shared(0);
    let (n, k) = (17408usize, 5120usize);
    let a_st = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, k]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;
    let out = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, n]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;
    let act_q81 = RocmStorage::alloc_gpu(
        &Shape::new(vec![(k / 32) * 36]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &dev.allocator_handle(),
        0,
    )?;

    println!(
        "\n=== GPU0 (gfx1201, 640 GB/s) 4-Buffer Cold-DRAM M=1 Quant Baseline (N={n}, K={k}) ==="
    );
    println!("| Kernel   | 4-Buf Size | Latency    | Cold BW     | Peak %       |");
    println!("|----------|------------|------------|-------------|--------------|");

    for (label, blk_bytes, scheme) in [
        ("Q4_K", 144usize, KQuantScheme::Q4K),
        ("Q5_K", 176usize, KQuantScheme::Q5K),
        ("IQ4_XS", 136usize, KQuantScheme::IQ4XS),
    ] {
        let one_bytes = n * (k / 256) * blk_bytes;
        let w_bytes = vec![0x33u8; one_bytes];
        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        };
        let mut w_bufs = Vec::with_capacity(4);
        for _ in 0..4 {
            let st =
                MemoryOps::from_cpu_bytes(&dev, &w_bytes, &Shape::new(vec![n, k]), dtype.clone())?;
            w_bufs.push(st);
        }
        let w_rocm: Vec<&RocmStorage> = w_bufs
            .iter()
            .map(|s| s.as_any().downcast_ref::<RocmStorage>().unwrap())
            .collect();

        for i in 0..4 {
            dev.linear_decode_into(&a_st, w_rocm[i], &out, &act_q81)?;
        }
        dev.synchronize();

        let iters = 32usize;
        let t0 = Instant::now();
        for i in 0..iters {
            dev.linear_decode_into(&a_st, w_rocm[i & 3], &out, &act_q81)?;
        }
        dev.synchronize();
        let dt_s = t0.elapsed().as_secs_f64() / (iters as f64);
        let ms = dt_s * 1e3;
        let total_gb = ((one_bytes + k * 4 + n * 4) as f64) / 1e9;
        let bw = total_gb / dt_s;
        println!(
            "| {label:<8} | {:6.1} MB  | {ms:7.3} ms | {bw:6.1} GB/s | {pct:5.1}% of 640 |",
            (one_bytes * 4) as f64 / 1e6,
            pct = (bw / 640.0) * 100.0
        );
    }
    Ok(())
}

#[test]
#[ignore = "live GPU0 4-buffer cold-DRAM M=1 4wave_1row bakeoff + parity for Q4_K, Q5_K, IQ4_XS"]
fn quant_m1_4wave_cold_dram_bakeoff() -> TestResult {
    let dev = RocmDevice::shared(0);

    // 1. Parity check (M=1, N=128, K=512) against proven M=1 dot4 kernels
    {
        let (pn, pk) = (128usize, 512usize);
        let a_f32: Vec<f32> = (0..pk)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let w_f32: Vec<f32> = (0..pn * pk)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            &a_f32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            &Shape::new(vec![1, pk]),
            DType::F32,
        )?;
        let a_r = a_st.as_any().downcast_ref::<RocmStorage>().ok_or("a")?;
        let act_q81 = RocmStorage::alloc_gpu(
            &Shape::new(vec![(pk / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
            &dev.allocator_handle(),
            0,
        )?;
        let out_ref = RocmStorage::alloc_gpu(
            &Shape::new(vec![1, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        let out_new = RocmStorage::alloc_gpu(
            &Shape::new(vec![1, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        dev.launch_quantize_q8_1(a_r, &act_q81, 1, pk)?;

        let w_q4k = grim_quant::quant_q4k(&w_f32).expect("q4k");
        let w_q5k = grim_quant::quant_q5k(&w_f32).expect("q5k");
        let w_iq4 = grim_quant::quant_iq4xs(&w_f32).expect("iq4xs");

        for (_label, kname, w_bytes, scheme) in [
            (
                "Q4_K",
                "grim_dot4_q4k_q81_gemv_4wave_1row",
                w_q4k.as_slice(),
                KQuantScheme::Q4K,
            ),
            (
                "Q5_K",
                "grim_dot4_q5k_q81_gemv_4wave_1row",
                w_q5k.as_slice(),
                KQuantScheme::Q5K,
            ),
            (
                "IQ4_XS",
                "grim_dot4_iq4xs_q81_gemv_4wave_1row",
                w_iq4.as_slice(),
                KQuantScheme::IQ4XS,
            ),
        ] {
            let w_st = MemoryOps::from_cpu_bytes(
                &dev,
                w_bytes,
                &Shape::new(vec![pn, pk]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::KQuant(scheme),
                },
            )?;
            let w_r = w_st.as_any().downcast_ref::<RocmStorage>().ok_or("w")?;
            match scheme {
                KQuantScheme::Q4K => dev.launch_dot4_q4k_q81_gemv_sub_v3_prefetch_for_ab(
                    &act_q81, w_r, &out_ref, 1, pn, pk,
                )?,
                KQuantScheme::Q5K => {
                    dev.launch_dot4_q5k_q81_gemv_sub_v2_for_ab(&act_q81, w_r, &out_ref, 1, pn, pk)?
                }
                _ => {
                    dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(&act_q81, w_r, &out_ref, 1, pn, pk)?
                }
            };
            dev.launch_dot4_4wave_1row_for_ab(kname, &act_q81, w_r, &out_new, 1, pn, pk)?;
            dev.synchronize();
            let want = out_ref.to_cpu_vec_f32()?;
            let got = out_new.to_cpu_vec_f32()?;
            let diff = want
                .iter()
                .zip(got.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            println!("[GPU0 parity] {kname:<36} max_diff={diff:.3e}");
            assert!(diff < 1e-4, "{kname} parity failed: {diff}");
        }
    }

    // 2. 4-buffer cold-DRAM rotation at 27B FFN shape (N=17408, K=5120)
    let (n, k) = (17408usize, 5120usize);
    let act_q81 = RocmStorage::alloc_gpu(
        &Shape::new(vec![(k / 32) * 36]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &dev.allocator_handle(),
        0,
    )?;
    let out = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, n]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;

    println!(
        "\n=== GPU0 (gfx1201, 640 GB/s) 4-Buffer Cold-DRAM M=1 4wave_1row Bakeoff (N={n}, K={k}) ==="
    );
    println!("| Kernel   | 4-Buf Size | Latency    | Cold BW     | Peak %       |");
    println!("|----------|------------|------------|-------------|--------------|");

    for (label, kname, blk_bytes, scheme) in [
        (
            "Q4_K",
            "grim_dot4_q4k_q81_gemv_4wave_1row",
            144usize,
            KQuantScheme::Q4K,
        ),
        (
            "Q5_K",
            "grim_dot4_q5k_q81_gemv_4wave_1row",
            176usize,
            KQuantScheme::Q5K,
        ),
        (
            "IQ4_XS",
            "grim_dot4_iq4xs_q81_gemv_4wave_1row",
            136usize,
            KQuantScheme::IQ4XS,
        ),
    ] {
        let one_bytes = n * (k / 256) * blk_bytes;
        let w_bytes = vec![0x33u8; one_bytes];
        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        };
        let mut w_bufs = Vec::with_capacity(4);
        for _ in 0..4 {
            w_bufs.push(MemoryOps::from_cpu_bytes(
                &dev,
                &w_bytes,
                &Shape::new(vec![n, k]),
                dtype.clone(),
            )?);
        }
        let w_rocm: Vec<&RocmStorage> = w_bufs
            .iter()
            .map(|s| s.as_any().downcast_ref::<RocmStorage>().unwrap())
            .collect();

        for i in 0..4 {
            dev.launch_dot4_4wave_1row_for_ab(kname, &act_q81, w_rocm[i], &out, 1, n, k)?;
        }
        dev.synchronize();

        let iters = 32usize;
        let t0 = Instant::now();
        for i in 0..iters {
            dev.launch_dot4_4wave_1row_for_ab(kname, &act_q81, w_rocm[i & 3], &out, 1, n, k)?;
        }
        dev.synchronize();
        let dt_s = t0.elapsed().as_secs_f64() / (iters as f64);
        let ms = dt_s * 1e3;
        let total_gb = ((one_bytes + (k / 32) * 36 + n * 4) as f64) / 1e9;
        let bw = total_gb / dt_s;
        println!(
            "| {label:<8} | {:6.1} MB  | {ms:7.3} ms | {bw:6.1} GB/s | {pct:5.1}% of 640 |",
            (one_bytes * 4) as f64 / 1e6,
            pct = (bw / 640.0) * 100.0
        );
    }
    Ok(())
}

#[test]
#[ignore = "live GPU0 4-buffer cold-DRAM M=1 4row_u4 bakeoff + parity for Q4_K, Q5_K, IQ4_XS"]
fn quant_m1_4row_u4_cold_dram_bakeoff() -> TestResult {
    let dev = RocmDevice::shared(0);

    // 1. Parity check (M=1, N=128, K=512)
    {
        let (pn, pk) = (128usize, 512usize);
        let a_f32: Vec<f32> = (0..pk)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let w_f32: Vec<f32> = (0..pn * pk)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            &a_f32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            &Shape::new(vec![1, pk]),
            DType::F32,
        )?;
        let a_r = a_st.as_any().downcast_ref::<RocmStorage>().ok_or("a")?;
        let act_q81 = RocmStorage::alloc_gpu(
            &Shape::new(vec![(pk / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
            &dev.allocator_handle(),
            0,
        )?;
        let out_ref = RocmStorage::alloc_gpu(
            &Shape::new(vec![1, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        let out_new = RocmStorage::alloc_gpu(
            &Shape::new(vec![1, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        dev.launch_quantize_q8_1(a_r, &act_q81, 1, pk)?;

        let w_q4k = grim_quant::quant_q4k(&w_f32).expect("q4k");
        let w_q5k = grim_quant::quant_q5k(&w_f32).expect("q5k");
        let w_iq4 = grim_quant::quant_iq4xs(&w_f32).expect("iq4xs");

        for (kname, w_bytes, scheme) in [
            (
                "grim_dot4_q4k_q81_gemv_4row_u4",
                w_q4k.as_slice(),
                KQuantScheme::Q4K,
            ),
            (
                "grim_dot4_q5k_q81_gemv_4row_u4",
                w_q5k.as_slice(),
                KQuantScheme::Q5K,
            ),
            (
                "grim_dot4_iq4xs_q81_gemv_4row_u4",
                w_iq4.as_slice(),
                KQuantScheme::IQ4XS,
            ),
        ] {
            let w_st = MemoryOps::from_cpu_bytes(
                &dev,
                w_bytes,
                &Shape::new(vec![pn, pk]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::KQuant(scheme),
                },
            )?;
            let w_r = w_st.as_any().downcast_ref::<RocmStorage>().ok_or("w")?;
            match scheme {
                KQuantScheme::Q4K => dev.launch_dot4_q4k_q81_gemv_sub_v3_prefetch_for_ab(
                    &act_q81, w_r, &out_ref, 1, pn, pk,
                )?,
                KQuantScheme::Q5K => {
                    dev.launch_dot4_q5k_q81_gemv_sub_v2_for_ab(&act_q81, w_r, &out_ref, 1, pn, pk)?
                }
                _ => {
                    dev.launch_dot4_iq4xs_q81_gemv_v8_for_ab(&act_q81, w_r, &out_ref, 1, pn, pk)?
                }
            };
            dev.launch_dot4_4row_u4_for_ab(kname, &act_q81, w_r, &out_new, 1, pn, pk)?;
            dev.synchronize();
            let want = out_ref.to_cpu_vec_f32()?;
            let got = out_new.to_cpu_vec_f32()?;
            let diff = want
                .iter()
                .zip(got.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            println!("[GPU0 parity] {kname:<36} max_diff={diff:.3e}");
            assert!(diff < 1e-4, "{kname} parity failed: {diff}");
        }
    }

    // 2. 4-buffer cold-DRAM rotation (N=17408, K=5120)
    let (n, k) = (17408usize, 5120usize);
    let act_q81 = RocmStorage::alloc_gpu(
        &Shape::new(vec![(k / 32) * 36]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &dev.allocator_handle(),
        0,
    )?;
    let out = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, n]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;

    println!(
        "\n=== GPU0 (gfx1201, 640 GB/s) 4-Buffer Cold-DRAM M=1 4row_u4 Bakeoff (N={n}, K={k}) ==="
    );
    println!("| Kernel   | 4-Buf Size | Latency    | Cold BW     | Peak %       |");
    println!("|----------|------------|------------|-------------|--------------|");

    for (label, kname, blk_bytes, scheme) in [
        (
            "Q4_K",
            "grim_dot4_q4k_q81_gemv_4row_u4",
            144usize,
            KQuantScheme::Q4K,
        ),
        (
            "Q5_K",
            "grim_dot4_q5k_q81_gemv_4row_u4",
            176usize,
            KQuantScheme::Q5K,
        ),
        (
            "IQ4_XS",
            "grim_dot4_iq4xs_q81_gemv_4row_u4",
            136usize,
            KQuantScheme::IQ4XS,
        ),
    ] {
        let one_bytes = n * (k / 256) * blk_bytes;
        let w_bytes = vec![0x33u8; one_bytes];
        let dtype = DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        };
        let mut w_bufs = Vec::with_capacity(4);
        for _ in 0..4 {
            w_bufs.push(MemoryOps::from_cpu_bytes(
                &dev,
                &w_bytes,
                &Shape::new(vec![n, k]),
                dtype.clone(),
            )?);
        }
        let w_rocm: Vec<&RocmStorage> = w_bufs
            .iter()
            .map(|s| s.as_any().downcast_ref::<RocmStorage>().unwrap())
            .collect();

        for i in 0..4 {
            dev.launch_dot4_4row_u4_for_ab(kname, &act_q81, w_rocm[i], &out, 1, n, k)?;
        }
        dev.synchronize();

        let iters = 32usize;
        let t0 = Instant::now();
        for i in 0..iters {
            dev.launch_dot4_4row_u4_for_ab(kname, &act_q81, w_rocm[i & 3], &out, 1, n, k)?;
        }
        dev.synchronize();
        let dt_s = t0.elapsed().as_secs_f64() / (iters as f64);
        let ms = dt_s * 1e3;
        let total_gb = ((one_bytes + (k / 32) * 36 + n * 4) as f64) / 1e9;
        let bw = total_gb / dt_s;
        println!(
            "| {label:<8} | {:6.1} MB  | {ms:7.3} ms | {bw:6.1} GB/s | {pct:5.1}% of 640 |",
            (one_bytes * 4) as f64 / 1e6,
            pct = (bw / 640.0) * 100.0
        );
    }
    Ok(())
}

#[test]
#[ignore = "live GPU0 4-buffer cold-DRAM head-to-head: Q4_K dot8_w4a4 vs 4row_u4 (incl. quantize)"]
fn q4k_w4a4_vs_4row_u4_cold_dram() -> TestResult {
    let dev = RocmDevice::shared(0);
    let (n, k) = (17408usize, 5120usize);
    let one_bytes = n * (k / 256) * 144;
    let w_bytes = vec![0x33u8; one_bytes];
    let dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q4K),
    };
    let mut w_bufs = Vec::with_capacity(4);
    for _ in 0..4 {
        w_bufs.push(MemoryOps::from_cpu_bytes(
            &dev,
            &w_bytes,
            &Shape::new(vec![n, k]),
            dtype.clone(),
        )?);
    }
    let w_rocm: Vec<&RocmStorage> = w_bufs
        .iter()
        .map(|s| s.as_any().downcast_ref::<RocmStorage>().unwrap())
        .collect();
    let a_st = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, k]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;
    let out = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, n]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;
    let act_q81 = RocmStorage::alloc_gpu(
        &Shape::new(vec![(k / 32) * 36]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &dev.allocator_handle(),
        0,
    )?;
    let total_gb = ((one_bytes + k * 4 + n * 4) as f64) / 1e9;
    let iters = 32usize;

    // 1. dot8_w4a4 (via linear_decode_into)
    for i in 0..4 {
        dev.linear_decode_into(&a_st, w_rocm[i], &out, &act_q81)?;
    }
    dev.synchronize();
    let t0 = Instant::now();
    for i in 0..iters {
        dev.linear_decode_into(&a_st, w_rocm[i & 3], &out, &act_q81)?;
    }
    dev.synchronize();
    let dt_w4a4 = t0.elapsed().as_secs_f64() / (iters as f64);

    // 2. 4row_u4 (incl. launch_quantize_q8_1)
    for i in 0..4 {
        dev.launch_quantize_q8_1(&a_st, &act_q81, 1, k)?;
        dev.launch_dot4_4row_u4_for_ab(
            "grim_dot4_q4k_q81_gemv_4row_u4",
            &act_q81,
            w_rocm[i],
            &out,
            1,
            n,
            k,
        )?;
    }
    dev.synchronize();
    let t1 = Instant::now();
    for i in 0..iters {
        dev.launch_quantize_q8_1(&a_st, &act_q81, 1, k)?;
        dev.launch_dot4_4row_u4_for_ab(
            "grim_dot4_q4k_q81_gemv_4row_u4",
            &act_q81,
            w_rocm[i & 3],
            &out,
            1,
            n,
            k,
        )?;
    }
    dev.synchronize();
    let dt_u4 = t1.elapsed().as_secs_f64() / (iters as f64);

    println!("\n=== GPU0 4-Buffer Cold-DRAM Q4_K M=1 Head-to-Head (200.5 MB, incl. act quant) ===");
    println!("| Variant               | Latency    | Cold BW     | Peak %       |");
    println!("|-----------------------|------------|-------------|--------------|");
    println!(
        "| dot8_w4a4 (4-bit act) | {:7.3} ms | {:6.1} GB/s | {:5.1}% of 640 |",
        dt_w4a4 * 1e3,
        total_gb / dt_w4a4,
        (total_gb / dt_w4a4) / 6.4
    );
    println!(
        "| 4row_u4   (8-bit act) | {:7.3} ms | {:6.1} GB/s | {:5.1}% of 640 |",
        dt_u4 * 1e3,
        total_gb / dt_u4,
        (total_gb / dt_u4) / 6.4
    );
    Ok(())
}

#[test]
#[ignore = "live GPU0 Q6_K 4row_u4 parity + 4-buffer cold-DRAM check"]
fn q6k_4row_u4_parity_and_cold_dram() -> TestResult {
    let dev = RocmDevice::shared(0);
    // 1. Parity vs CPU dequant reference (M=1, N=128, K=512)
    {
        let (pn, pk) = (128usize, 512usize);
        let a_f32: Vec<f32> = (0..pk)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let w_f32: Vec<f32> = (0..pn * pk)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let w_q6k = grim_quant::quant_q6k(&w_f32).expect("q6k");
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            &a_f32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
            &Shape::new(vec![1, pk]),
            DType::F32,
        )?;
        let a_r = a_st.as_any().downcast_ref::<RocmStorage>().ok_or("a")?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &w_q6k,
            &Shape::new(vec![pn, pk]),
            DType {
                arith: ArithType::F32,
                storage: Storage::KQuant(KQuantScheme::Q6K),
            },
        )?;
        let w_r = w_st.as_any().downcast_ref::<RocmStorage>().ok_or("w")?;
        let act_q81 = RocmStorage::alloc_gpu(
            &Shape::new(vec![(pk / 32) * 36]),
            DType {
                arith: ArithType::U8,
                storage: Storage::Native,
            },
            &dev.allocator_handle(),
            0,
        )?;
        let out_new = RocmStorage::alloc_gpu(
            &Shape::new(vec![1, pn]),
            DType::F32,
            &dev.allocator_handle(),
            0,
        )?;
        dev.launch_quantize_q8_1(a_r, &act_q81, 1, pk)?;
        dev.launch_dot4_4row_u4_for_ab(
            "grim_dot4_q6k_q81_gemv_4row_u4",
            &act_q81,
            w_r,
            &out_new,
            1,
            pn,
            pk,
        )?;
        dev.synchronize();
        let got = out_new.to_cpu_vec_f32()?;
        let mut max_diff = 0.0f32;
        for row in 0..pn {
            let mut acc = 0.0f32;
            for j in 0..pk {
                acc += a_f32[j] * w_f32[row * pk + j];
            }
            max_diff = max_diff.max((got[row] - acc).abs());
        }
        println!(
            "[GPU0 parity] grim_dot4_q6k_q81_gemv_4row_u4 vs FP32 ref: max_diff={max_diff:.3e}"
        );
        assert!(max_diff < 5e-2, "Q6_K 4row_u4 parity failed: {max_diff}");
    }

    // 2. 4-buffer cold-DRAM BW (N=17408, K=5120 -> 4 x 73.1 MB = 292.5 MB >> 64 MB MALL)
    let (n, k) = (17408usize, 5120usize);
    let one_bytes = n * (k / 256) * 210;
    let w_bytes = vec![0x33u8; one_bytes];
    let dtype = DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::Q6K),
    };
    let mut w_bufs = Vec::with_capacity(4);
    for _ in 0..4 {
        w_bufs.push(MemoryOps::from_cpu_bytes(
            &dev,
            &w_bytes,
            &Shape::new(vec![n, k]),
            dtype.clone(),
        )?);
    }
    let w_rocm: Vec<&RocmStorage> = w_bufs
        .iter()
        .map(|s| s.as_any().downcast_ref::<RocmStorage>().unwrap())
        .collect();
    let act_q81 = RocmStorage::alloc_gpu(
        &Shape::new(vec![(k / 32) * 36]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &dev.allocator_handle(),
        0,
    )?;
    let out = RocmStorage::alloc_gpu(
        &Shape::new(vec![1, n]),
        DType::F32,
        &dev.allocator_handle(),
        0,
    )?;
    for i in 0..4 {
        dev.launch_dot4_4row_u4_for_ab(
            "grim_dot4_q6k_q81_gemv_4row_u4",
            &act_q81,
            w_rocm[i],
            &out,
            1,
            n,
            k,
        )?;
    }
    dev.synchronize();
    let iters = 32usize;
    let t0 = Instant::now();
    for i in 0..iters {
        dev.launch_dot4_4row_u4_for_ab(
            "grim_dot4_q6k_q81_gemv_4row_u4",
            &act_q81,
            w_rocm[i & 3],
            &out,
            1,
            n,
            k,
        )?;
    }
    dev.synchronize();
    let dt = t0.elapsed().as_secs_f64() / (iters as f64);
    let total_gb = ((one_bytes + (k / 32) * 36 + n * 4) as f64) / 1e9;
    println!(
        "[GPU0 cold-DRAM] Q6_K 4row_u4 (292.5 MB): {:.3} ms | {:.1} GB/s ({:.1}% of 640)",
        dt * 1e3,
        total_gb / dt,
        (total_gb / dt) / 6.4
    );
    Ok(())
}
