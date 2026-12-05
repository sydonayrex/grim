//! WS1 & WS2 GPU parity, capture-safety, zero-rocBLAS, and odd-N 2B-alignment gates.
//!
//! Run on live ROCm hardware:
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TESTS=1 cargo test -p grim-backend-rocm --test ws1_ws2_kernel_gates -- --include-ignored --test-threads=1

use grim_backend_rocm::device::capability_profiler::measure_capability_call_count;
use grim_backend_rocm::kernels::mmq_rdna::{MmqFormat, mmq_entry_resid, mmq_rdna_resid_source_for};
use grim_backend_rocm::kernels::quant_panel_rdna::panel_grid_x;
use grim_backend_rocm::memory::storage::RocmStorage;
use grim_backend_rocm::RocmDevice;
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::{BackendStorage, MemoryOps, Shape};

fn gpu_test_enabled() -> bool {
    matches!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    ) || matches!(
        std::env::var("GRIM_RUN_GPU_TESTS").as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    )
}

fn upload_bytes(dev: &RocmDevice, bytes: &[u8], shape: Vec<usize>, dtype: DType) -> Box<dyn BackendStorage> {
    MemoryOps::from_cpu_bytes(dev, bytes, &Shape::new(shape), dtype).expect("upload bytes")
}

fn as_rocm(b: &dyn BackendStorage) -> &RocmStorage {
    b.as_any().downcast_ref::<RocmStorage>().expect("RocmStorage")
}

fn alloc_f32(dev: &RocmDevice, data: &[f32], shape: Vec<usize>) -> Box<dyn BackendStorage> {
    let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
    upload_bytes(dev, &bytes, shape, DType::F32)
}

fn read_f32(s: &dyn BackendStorage) -> Vec<f32> {
    let raw = as_rocm(s).copy_to_host().expect("download f32");
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn quantize_a_q81(dev: &RocmDevice, a: &[f32], m: usize, k: usize) -> Box<dyn BackendStorage> {
    let a_dev = alloc_f32(dev, a, vec![m, k]);
    let q81_bytes = (k / 32) * 36 * m;
    let q81 = upload_bytes(
        dev,
        &vec![0u8; q81_bytes],
        vec![q81_bytes],
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
    );
    dev.launch_quantize_q8_1(as_rocm(a_dev.as_ref()), as_rocm(q81.as_ref()), m, k)
        .expect("quantize q8_1");
    dev.synchronize();
    q81
}

/// Deterministic valid 144-byte Q4_K blocks (256 weights/block) + exact host dequant.
fn make_q4k_matrix(rows: usize, k: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(k % 256, 0);
    let blocks_per_row = k / 256;
    let d_f16 = half::f16::from_f32(0.05).to_le_bytes();
    let dmin_f16 = half::f16::from_f32(0.02).to_le_bytes();
    let mut packed = Vec::with_capacity(rows * blocks_per_row * 144);
    for r in 0..rows {
        for b in 0..blocks_per_row {
            packed.extend_from_slice(&d_f16);
            packed.extend_from_slice(&dmin_f16);
            for i in 0..12u8 {
                packed.push(((r + b + seed + i as usize) & 0x3F) as u8);
            }
            for i in 0..128u8 {
                packed.push((((r * 7 + b * 3 + seed + i as usize) * 13) & 0xFF) as u8);
            }
        }
    }
    let deq = grim_quant::dequant_q4k(&packed, rows * k).expect("dequant_q4k");
    (packed, deq)
}

/// Deterministic valid 210-byte Q6_K blocks (256 weights/block) + exact host dequant.
fn make_q6k_matrix(rows: usize, k: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(k % 256, 0);
    let blocks_per_row = k / 256;
    let d_f16 = half::f16::from_f32(0.02).to_le_bytes();
    let mut packed = Vec::with_capacity(rows * blocks_per_row * 210);
    for r in 0..rows {
        for b in 0..blocks_per_row {
            for i in 0..128u8 {
                packed.push((((r * 5 + b * 11 + seed + i as usize) * 17) & 0xFF) as u8);
            }
            for i in 0..64u8 {
                packed.push((((r * 3 + b * 7 + seed + i as usize) * 29) & 0xFF) as u8);
            }
            for i in 0..16u8 {
                let s = (((r + b + seed + i as usize) % 7) as i8) - 3;
                packed.push(s as u8);
            }
            packed.extend_from_slice(&d_f16);
        }
    }
    let deq = grim_quant::dequant_q6k(&packed, rows * k).expect("dequant_q6k");
    (packed, deq)
}

fn dequant_q8_1(q81: &dyn BackendStorage, m: usize, k: usize) -> Vec<f32> {
    let raw = as_rocm(q81).copy_to_host().expect("download q81");
    let n_kb = k / 32;
    let mut out = vec![0.0f32; m * k];
    for r in 0..m {
        for kb in 0..n_kb {
            let off = (r * n_kb + kb) * 36;
            let d = half::f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32();
            for j in 0..32 {
                let q = raw[off + 4 + j] as i8;
                out[r * k + kb * 32 + j] = d * (q as f32);
            }
        }
    }
    out
}

#[test]
fn props_snapshot_and_resid_entry_names_t0() {
    let e64 = mmq_entry_resid(MmqFormat::Q4K, grim_backend_rocm::quantization::GcnArch::RDNA4, 16, 64);
    let e64_128 = mmq_entry_resid(MmqFormat::Q4K, grim_backend_rocm::quantization::GcnArch::RDNA4, 16, 128);
    let e128 = mmq_entry_resid(MmqFormat::Q4K, grim_backend_rocm::quantization::GcnArch::RDNA4, 256, 128);
    let edp4a = mmq_entry_resid(MmqFormat::Q4K, grim_backend_rocm::quantization::GcnArch::RDNA2, 16, 64);
    assert_eq!(e64, "grim_mmq_q4k_wmma_64x64_resid");
    assert_eq!(e64_128, "grim_mmq_q4k_wmma_64x128_resid");
    assert_eq!(e128, "grim_mmq_q4k_wmma_128x128_resid");
    assert_eq!(edp4a, "grim_mmq_q4k_dp4a_64x64_resid");
    let src = mmq_rdna_resid_source_for(MmqFormat::Q4K);
    for e in [&e64, &e64_128, &e128, &edp4a] {
        assert!(src.contains(&format!("void {e}(")), "missing {e}");
    }
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_ws1_resid_and_panel_parity_and_capture_safety() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    assert!(dev.props().cu_count > 0, "cu_count snapshot must be populated at init");
    assert!(dev.props().max_lds_bytes >= 32768);
    assert!(dev.props().max_threads_per_block >= 256);

    let (m, n, k) = (8usize, 128usize, 256usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let resid_h: Vec<f32> = (0..m * n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let (b_packed, b_deq) = make_q4k_matrix(n, k, 1);

    let a_q81 = quantize_a_q81(&dev, &a, m, k);
    let cap_calls_before = measure_capability_call_count();
    let a_deq = dequant_q8_1(a_q81.as_ref(), m, k);
    let mut ref_out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += a_deq[r * k + j] * b_deq[c * k + j];
            }
            ref_out[r * n + c] = acc;
        }
    }
    let b_dev = upload_bytes(
        &dev,
        &b_packed,
        vec![n, k],
        DType {
            arith: ArithType::U8,
            storage: Storage::KQuant(KQuantScheme::Q4K),
        },
    );
    let resid_dev = alloc_f32(&dev, &resid_h, vec![m, n]);
    let out_dev = alloc_f32(&dev, &vec![0.0f32; m * n], vec![m, n]);

    // 1. Sibling _resid MMQ parity.
    dev.launch_mmq_rdna_resid(
        MmqFormat::Q4K,
        as_rocm(a_q81.as_ref()),
        as_rocm(b_dev.as_ref()),
        as_rocm(out_dev.as_ref()),
        as_rocm(resid_dev.as_ref()),
        m,
        n,
        k,
    )
    .expect("launch_mmq_rdna_resid");
    dev.synchronize();
    let got_resid = read_f32(out_dev.as_ref());
    let max_diff_resid = got_resid
        .iter()
        .zip(ref_out.iter().zip(resid_h.iter()))
        .map(|(&g, (&r, &res))| (g - (r + res)).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_resid < 2e-1,
        "mmq_rdna_resid max_diff={max_diff_resid} too large"
    );

    // 2. Panel kernel overwrite + _resid parity across M=8 (p2).
    dev.launch_quant_panel_rdna(
        MmqFormat::Q4K,
        as_rocm(a_q81.as_ref()),
        as_rocm(b_dev.as_ref()),
        as_rocm(out_dev.as_ref()),
        None,
        m,
        n,
        k,
    )
    .expect("launch_quant_panel_rdna overwrite");
    dev.synchronize();
    let got_panel = read_f32(out_dev.as_ref());
    let max_diff_panel = got_panel
        .iter()
        .zip(ref_out.iter())
        .map(|(&g, &r)| (g - r).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_panel < 2e-1,
        "quant_panel_rdna max_diff={max_diff_panel} too large"
    );

    dev.launch_quant_panel_rdna(
        MmqFormat::Q4K,
        as_rocm(a_q81.as_ref()),
        as_rocm(b_dev.as_ref()),
        as_rocm(out_dev.as_ref()),
        Some(as_rocm(resid_dev.as_ref())),
        m,
        n,
        k,
    )
    .expect("launch_quant_panel_rdna resid");
    dev.synchronize();
    let got_panel_resid = read_f32(out_dev.as_ref());
    let max_diff_pr = got_panel_resid
        .iter()
        .zip(ref_out.iter().zip(resid_h.iter()))
        .map(|(&g, (&r, &res))| (g - (r + res)).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_pr < 2e-1,
        "quant_panel_rdna_resid max_diff={max_diff_pr} too large"
    );

    // Capture-safety check: zero measure_capability calls triggered by panel/resid launches.
    assert_eq!(
        measure_capability_call_count(),
        cap_calls_before,
        "measure_capability must never be called during panel/resid launches"
    );
    assert!(panel_grid_x(n, m, dev.props().cu_count) >= 1);
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_ws2_mixed_qkv_gate_parity() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    let (m, k, q_heads, kv_heads, head_dim) = (2usize, 256usize, 2usize, 1usize, 32usize);
    let q_ch = q_heads * head_dim;
    let qg_rows = q_ch * 2;
    let kv_rows = kv_heads * head_dim;

    let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let (w_qg_p, w_qg_d) = make_q4k_matrix(qg_rows, k, 3);
    let (w_k_p, w_k_d) = make_q4k_matrix(kv_rows, k, 7);
    let (w_v_p, w_v_d) = make_q6k_matrix(kv_rows, k, 11);

    let a_q81 = quantize_a_q81(&dev, &a, m, k);
    let a_deq = dequant_q8_1(a_q81.as_ref(), m, k);
    let w_qg_dev = upload_bytes(
        &dev,
        &w_qg_p,
        vec![qg_rows, k],
        DType { arith: ArithType::U8, storage: Storage::KQuant(KQuantScheme::Q4K) },
    );
    let w_k_dev = upload_bytes(
        &dev,
        &w_k_p,
        vec![kv_rows, k],
        DType { arith: ArithType::U8, storage: Storage::KQuant(KQuantScheme::Q4K) },
    );
    let w_v_dev = upload_bytes(
        &dev,
        &w_v_p,
        vec![kv_rows, k],
        DType { arith: ArithType::U8, storage: Storage::KQuant(KQuantScheme::Q6K) },
    );

    let q_out = alloc_f32(&dev, &vec![0.0; m * q_ch], vec![m, q_ch]);
    let g_out = alloc_f32(&dev, &vec![0.0; m * q_ch], vec![m, q_ch]);
    let k_out = alloc_f32(&dev, &vec![0.0; m * kv_rows], vec![m, kv_rows]);
    let v_out = alloc_f32(&dev, &vec![0.0; m * kv_rows], vec![m, kv_rows]);

    dev.launch_mixed_qkv_gate_proj(
        MmqFormat::Q4K,
        MmqFormat::Q4K,
        MmqFormat::Q6K,
        as_rocm(a_q81.as_ref()),
        as_rocm(w_qg_dev.as_ref()),
        as_rocm(w_k_dev.as_ref()),
        as_rocm(w_v_dev.as_ref()),
        as_rocm(q_out.as_ref()),
        as_rocm(g_out.as_ref()),
        as_rocm(k_out.as_ref()),
        as_rocm(v_out.as_ref()),
        m,
        k,
        q_heads,
        kv_heads,
        head_dim,
    )
    .expect("launch_mixed_qkv_gate_proj");
    dev.synchronize();

    let got_q = read_f32(q_out.as_ref());
    let got_g = read_f32(g_out.as_ref());
    let got_k = read_f32(k_out.as_ref());
    let got_v = read_f32(v_out.as_ref());

    let mut max_err = 0.0f32;
    for r in 0..m {
        for h in 0..q_heads {
            for d in 0..head_dim {
                let row_q = h * 2 * head_dim + d;
                let row_g = h * 2 * head_dim + head_dim + d;
                let mut aq = 0.0f32;
                let mut ag = 0.0f32;
                for j in 0..k {
                    aq += a_deq[r * k + j] * w_qg_d[row_q * k + j];
                    ag += a_deq[r * k + j] * w_qg_d[row_g * k + j];
                }
                max_err = max_err.max((got_q[r * q_ch + h * head_dim + d] - aq).abs());
                max_err = max_err.max((got_g[r * q_ch + h * head_dim + d] - ag).abs());
            }
        }
        for c in 0..kv_rows {
            let mut ak = 0.0f32;
            let mut av = 0.0f32;
            for j in 0..k {
                ak += a_deq[r * k + j] * w_k_d[c * k + j];
                av += a_deq[r * k + j] * w_v_d[c * k + j];
            }
            max_err = max_err.max((got_k[r * kv_rows + c] - ak).abs());
            max_err = max_err.max((got_v[r * kv_rows + c] - av).abs());
        }
    }
    assert!(max_err < 2e-1, "mixed_qkv_gate_proj max_err={max_err}");
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_q2_0_and_gsq_rco_odd_n_2b_alignment_parity() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    // Odd N=33 forces odd-row 18B offsets (2B-aligned, NOT 4B-aligned) to prove no 32-bit misaligned fault.
    let (m, n, k) = (4usize, 33usize, 128usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 15) as f32 - 7.0) * 0.05).collect();
    let a_q81 = quantize_a_q81(&dev, &a, m, k);
    let a_deq = dequant_q8_1(a_q81.as_ref(), m, k);

    let d_f16 = half::f16::from_f32(0.25).to_le_bytes();
    let blocks_per_row = k / 64;
    let mut raw = Vec::with_capacity(n * blocks_per_row * 18);
    for row in 0..n {
        for b in 0..blocks_per_row {
            raw.extend_from_slice(&d_f16);
            for j in 0..16u8 {
                let c0 = ((row + b + j as usize) & 3) as u8;
                let c1 = ((row + b + j as usize + 1) & 3) as u8;
                let c2 = ((row + b + j as usize + 2) & 3) as u8;
                let c3 = ((row + b + j as usize + 3) & 3) as u8;
                raw.push(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
            }
        }
    }

    for (fmt, storage, bias) in [
        (MmqFormat::Q2_0, Storage::KQuant(KQuantScheme::Q2_0), 1.0f32),
        // GsqRco3p5 is repacked to CityCrow u4-lanes on KQuant upload; pass raw 18B bytes as Native U8.
        (MmqFormat::GsqRco3p5, Storage::Native, 2.0f32),
    ] {
        let b_dev = upload_bytes(
            &dev,
            &raw,
            vec![raw.len()],
            DType { arith: ArithType::U8, storage },
        );
        let out_dev = alloc_f32(&dev, &vec![0.0; m * n], vec![m, n]);
        dev.launch_quant_panel_rdna(
            fmt,
            as_rocm(a_q81.as_ref()),
            as_rocm(b_dev.as_ref()),
            as_rocm(out_dev.as_ref()),
            None,
            m,
            n,
            k,
        )
        .expect("launch odd-N 2B-aligned panel");
        dev.synchronize();
        let got = read_f32(out_dev.as_ref());

        let mut max_err = 0.0f32;
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for b in 0..blocks_per_row {
                    let base = (c * blocks_per_row + b) * 18;
                    for e in 0..64 {
                        let q = ((raw[base + 2 + (e >> 2)] >> (2 * (e & 3))) & 3) as f32;
                        let w = (q - bias) * 0.25;
                        acc += a_deq[r * k + b * 64 + e] * w;
                    }
                }
                max_err = max_err.max((got[r * n + c] - acc).abs());
            }
        }
        assert!(
            max_err < 1e-3,
            "{fmt:?} odd-N 2B-alignment parity failed: max_err={max_err} got[0]={} ref[0]={}",
            got[0],
            {
                let mut acc0 = 0.0f32;
                for b in 0..blocks_per_row {
                    let base = b * 18;
                    for e in 0..64 {
                        let q = ((raw[base + 2 + (e >> 2)] >> (2 * (e & 3))) & 3) as f32;
                        acc0 += a[b * 64 + e] * (q - bias) * 0.25;
                    }
                }
                acc0
            }
        );
    }
}
