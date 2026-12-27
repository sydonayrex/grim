#![cfg(feature = "rocm")]

use std::time::Instant;

use grim_backend_rocm::{
    RocmDevice, RocmStorage, kernel_route_snapshot, reset_kernel_route_counters,
    rocm_kernel_route_counter,
};
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage as DTypeStorage};
use grim_tensor::{BackendStorage, Shape};

const Q4K_SB_ELEMS: usize = 256;
const Q4K_SB_BYTES: usize = 144;

fn make_q4k_bytes(n: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % Q4K_SB_ELEMS, 0);
    let n_sb = k / Q4K_SB_ELEMS;
    let total = n * n_sb * Q4K_SB_BYTES;
    let mut buf = vec![0u8; total];
    for col in 0..n {
        for sb in 0..n_sb {
            let off = (col * n_sb + sb) * Q4K_SB_BYTES;
            let d = 0.03 + 0.01 * ((col + sb) % 5) as f32;
            let dmin = 0.01 + 0.005 * ((col * 3 + sb) % 4) as f32;
            buf[off..off + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
            for i in 0..12 {
                buf[off + 4 + i] =
                    ((col.wrapping_mul(3) + sb.wrapping_mul(5) + i * 7 + 1) & 0xFF) as u8;
            }
            for i in 0..128 {
                let lo = ((col * 3 + sb * 5 + i * 11) & 0x0F) as u8;
                let hi = ((col * 5 + sb * 3 + i * 13) & 0x0F) as u8;
                buf[off + 16 + i] = lo | (hi << 4);
            }
        }
    }
    buf
}

fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

fn dequant_q4k_row_f64(row_bytes: &[u8], k: usize, out: &mut [f64]) {
    let n_sb = k / Q4K_SB_ELEMS;
    for sb in 0..n_sb {
        let blk = &row_bytes[sb * Q4K_SB_BYTES..(sb + 1) * Q4K_SB_BYTES];
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f64();
        let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f64();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for g in 0..4 {
            let (sc0, mn0) = get_scale_min_k4(g * 2, scales);
            let (sc1, mn1) = get_scale_min_k4(g * 2 + 1, scales);
            let d0 = d * (sc0 as f64);
            let m0 = dmin * (mn0 as f64);
            let d1 = d * (sc1 as f64);
            let m1 = dmin * (mn1 as f64);
            let base = sb * Q4K_SB_ELEMS + g * 64;
            let qbase = g * 32;
            for l in 0..32 {
                let byte = qs[qbase + l];
                out[base + l] = d0 * ((byte & 0x0F) as f64) - m0;
                out[base + 32 + l] = d1 * ((byte >> 4) as f64) - m1;
            }
        }
    }
}

/// Compute f64 CPU reference for a subset of output columns (first `check_n` cols)
/// across all `m` rows to keep CPU reference fast even at large N.
fn cpu_ref_f64(
    a: &[f32],
    b_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
    check_n: usize,
) -> Vec<f64> {
    let cols = check_n.min(n);
    let row_bytes_len = (k / Q4K_SB_ELEMS) * Q4K_SB_BYTES;
    let mut w_row = vec![0.0f64; k];
    let mut out = vec![0.0f64; m * cols];
    for col in 0..cols {
        let off = col * row_bytes_len;
        dequant_q4k_row_f64(&b_bytes[off..off + row_bytes_len], k, &mut w_row);
        for row in 0..m {
            let a_row = &a[row * k..(row + 1) * k];
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += (a_row[i] as f64) * w_row[i];
            }
            out[row * cols + col] = acc;
        }
    }
    out
}

fn rel_l2_subset(gpu: &[f32], cpu: &[f64], m: usize, n: usize, check_n: usize) -> f64 {
    let cols = check_n.min(n);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for row in 0..m {
        for col in 0..cols {
            let g = gpu[row * n + col] as f64;
            let c = cpu[row * cols + col];
            let diff = g - c;
            num += diff * diff;
            den += c * c;
        }
    }
    (num / den.max(1e-30)).sqrt()
}

fn gpu_ordinal() -> usize {
    std::env::var("GRIM_B1_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn dispatched_q4k_arm() -> String {
    let snap = kernel_route_snapshot();
    snap.into_iter()
        .filter(|(k, _)| k.contains("q4k"))
        .map(|(k, _)| k)
        .next()
        .unwrap_or_else(|| "<none>".to_string())
}

fn expected_default_arm(m: usize, is_gfx12: bool) -> &'static str {
    if !is_gfx12 {
        return match m {
            1 => "grim_dot4_q4k_q81_gemv_sub_v3_prefetch",
            2 => "grim_dot4_q4k_q81_gemv_rows_r2",
            _ => "grim_dot4_q4k_q81_gemv_rows_r4",
        };
    }
    match m {
        1 => "grim_dot4_q4k_q81_gemv_4row_u4",
        2 => "grim_dot4_q4k_q81_gemv_rows_r2",
        3..=8 => "grim_dot4_q4k_q81_gemv_4row_u4_multi",
        9..=15 => "grim_dot4_q4k_q81_gemv_rows_r4",
        _ => "grim_mmq_q4k_q81_wmma_iu8_m16n64",
    }
}

fn expected_forced_arm(arm: &str, m: usize) -> &'static str {
    match arm {
        "sub_v3" => "grim_dot4_q4k_q81_gemv_sub_v3_prefetch",
        "u4" => match m {
            1 => "grim_dot4_q4k_q81_gemv_4row_u4",
            2 => "grim_dot4_q4k_q81_gemv_2row_u4",
            3..=8 => "grim_dot4_q4k_q81_gemv_4row_u4_multi",
            _ => panic!("u4 unsupported for m={m}"),
        },
        "rows" => match m {
            1..=2 => "grim_dot4_q4k_q81_gemv_rows_r2",
            _ => "grim_dot4_q4k_q81_gemv_rows_r4",
        },
        _ => panic!("unknown arm {arm}"),
    }
}

fn bench_linear_decode_us(
    dev: &RocmDevice,
    a: &RocmStorage,
    w: &RocmStorage,
    out: &RocmStorage,
    act_q81: &RocmStorage,
    warmup: usize,
    iters: usize,
) -> f64 {
    for _ in 0..warmup {
        dev.linear_decode_into(a, w, out, act_q81).unwrap();
    }
    dev.synchronize();
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        dev.linear_decode_into(a, w, out, act_q81).unwrap();
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    median_us(samples)
}

#[test]
fn b1_baseline_m_ladder() {
    // Ensure no forced arm is active for baseline.
    unsafe { std::env::remove_var("GRIM_Q4K_FORCE_ARM") };
    let ord = gpu_ordinal();
    let dev = RocmDevice::new(ord);
    let alloc = dev.allocator_handle();
    let is_gfx12 = dev.gpu_target_str().starts_with("gfx12");
    let b_dtype = DType {
        arith: ArithType::F32,
        storage: DTypeStorage::KQuant(KQuantScheme::Q4K),
    };

    let shapes: &[(usize, usize)] = &[(4096, 4096), (14336, 4096)];
    // Every arm boundary of the gfx12 ladder: 1 (sub_v3), 2 (rows_r2),
    // 3..=8 (window multi), 9..=15 (rows_r4), >=16 (WMMA IU8). m=5 and 7 fill
    // the previously ungated band inside the window arm.
    let ms: &[usize] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 32, 64];
    let check_n = 128usize;

    eprintln!(
        "\n=== B1 Baseline m-ladder | GPU[{ord}] ({}) ===",
        dev.gpu_target_str()
    );
    for &(n, k) in shapes {
        let b_bytes = make_q4k_bytes(n, k);
        let w = RocmStorage::copy_from_host_raw_bytes(
            &b_bytes,
            &Shape::new(vec![n, k]),
            b_dtype.clone(),
            &alloc,
            ord,
        )
        .unwrap();
        let weight_bytes = b_bytes.len() as f64;

        eprintln!(
            "\nShape N={n}, K={k} (weight={:.2} MB):",
            weight_bytes / 1e6
        );
        eprintln!("| m | dispatched_arm | median_us | eff_GB_s | rel_L2_vs_f64 |");
        eprintln!("|---:|---|---:|---:|---:|");

        for &m in ms {
            let a_host: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 251) as f32 - 125.0) * 0.01)
                .collect();
            let a = RocmStorage::copy_from_host(
                &a_host,
                &Shape::new(vec![m, k]),
                DType::F32,
                &alloc,
                ord,
            )
            .unwrap();
            let q81_bytes = m * (k / 32) * 36;
            let act_q81 =
                RocmStorage::alloc_gpu(&Shape::new(vec![q81_bytes]), DType::U8, &alloc, ord)
                    .unwrap();
            let out =
                RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), DType::F32, &alloc, ord).unwrap();

            reset_kernel_route_counters();
            dev.linear_decode_into(&a, &w, &out, &act_q81).unwrap();
            dev.synchronize();

            let expected = expected_default_arm(m, is_gfx12);
            let actual = dispatched_q4k_arm();
            assert_eq!(
                actual, expected,
                "GPU[{ord}] N={n} K={k} m={m}: expected arm {expected}, got {actual}"
            );
            assert_eq!(
                rocm_kernel_route_counter(expected),
                1,
                "expected exactly 1 launch of {expected} at m={m}"
            );

            let gpu_out = out.to_cpu_vec_f32().unwrap();
            let cpu_out = cpu_ref_f64(&a_host, &b_bytes, m, n, k, check_n);
            let rel_l2 = rel_l2_subset(&gpu_out, &cpu_out, m, n, check_n);
            assert!(
                rel_l2 < 1e-2,
                "GPU[{ord}] N={n} K={k} m={m} arm={actual}: rel_l2={rel_l2:.3e} >= 1e-2"
            );

            let med_us = bench_linear_decode_us(&dev, &a, &w, &out, &act_q81, 5, 21);
            let eff_gb_s = (weight_bytes / 1e9) / (med_us / 1e6);
            eprintln!("| {m} | `{actual}` | {med_us:.1} | {eff_gb_s:.1} | {rel_l2:.3e} |");
        }
    }
}

#[test]
fn b1_ab_sub_v3_vs_gfx12_arms() {
    let ord = gpu_ordinal();
    let dev = RocmDevice::new(ord);
    let alloc = dev.allocator_handle();
    let b_dtype = DType {
        arith: ArithType::F32,
        storage: DTypeStorage::KQuant(KQuantScheme::Q4K),
    };

    let shapes: &[(usize, usize)] = &[(4096, 4096), (14336, 4096)];
    let ms: &[usize] = &[1, 2, 3, 4, 6, 8];
    let check_n = 128usize;

    eprintln!(
        "\n=== B1 A/B: sub_v3 vs u4 vs rows | GPU[{ord}] ({}) ===",
        dev.gpu_target_str()
    );

    for &(n, k) in shapes {
        let b_bytes = make_q4k_bytes(n, k);
        let w = RocmStorage::copy_from_host_raw_bytes(
            &b_bytes,
            &Shape::new(vec![n, k]),
            b_dtype.clone(),
            &alloc,
            ord,
        )
        .unwrap();

        eprintln!("\nShape N={n}, K={k}:");
        eprintln!(
            "| m | sub_v3_us | u4_arm | u4_us | rows_arm | rows_us | sub_v3_vs_u4 | sub_v3_vs_rows | sub_v3_rel_L2 |"
        );
        eprintln!("|---:|---:|---|---:|---|---:|---:|---:|---:|");

        for &m in ms {
            let a_host: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 251) as f32 - 125.0) * 0.01)
                .collect();
            let a = RocmStorage::copy_from_host(
                &a_host,
                &Shape::new(vec![m, k]),
                DType::F32,
                &alloc,
                ord,
            )
            .unwrap();
            let q81_bytes = m * (k / 32) * 36;
            let act_q81 =
                RocmStorage::alloc_gpu(&Shape::new(vec![q81_bytes]), DType::U8, &alloc, ord)
                    .unwrap();
            let out =
                RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), DType::F32, &alloc, ord).unwrap();
            let cpu_out = cpu_ref_f64(&a_host, &b_bytes, m, n, k, check_n);

            let run_arm = |arm: &str| -> (String, f64, f64) {
                unsafe { std::env::set_var("GRIM_Q4K_FORCE_ARM", arm) };
                reset_kernel_route_counters();
                dev.linear_decode_into(&a, &w, &out, &act_q81).unwrap();
                dev.synchronize();
                let expected = expected_forced_arm(arm, m);
                let actual = dispatched_q4k_arm();
                assert_eq!(
                    actual, expected,
                    "GPU[{ord}] N={n} K={k} m={m} force={arm}: expected {expected}, got {actual}"
                );
                let gpu_out = out.to_cpu_vec_f32().unwrap();
                let rel_l2 = rel_l2_subset(&gpu_out, &cpu_out, m, n, check_n);
                assert!(
                    rel_l2 < 1e-2,
                    "GPU[{ord}] N={n} K={k} m={m} arm={actual}: rel_l2={rel_l2:.3e} >= 1e-2"
                );
                let med_us = bench_linear_decode_us(&dev, &a, &w, &out, &act_q81, 5, 21);
                (actual, med_us, rel_l2)
            };

            // sub_v3 is m == 1 only: at m >= 2 the launcher must reject it and the
            // route table must never show it, even when explicitly forced.
            let sub_arm = if m == 1 {
                Some(run_arm("sub_v3"))
            } else {
                unsafe { std::env::set_var("GRIM_Q4K_FORCE_ARM", "sub_v3") };
                reset_kernel_route_counters();
                let res = dev.linear_decode_into(&a, &w, &out, &act_q81);
                assert!(
                    res.is_err(),
                    "GPU[{ord}] N={n} K={k} m={m}: sub_v3 must be rejected at m >= 2"
                );
                assert!(
                    !dispatched_q4k_arm().contains("sub_v3"),
                    "GPU[{ord}] N={n} K={k} m={m}: sub_v3 must never be dispatched at m >= 2"
                );
                None
            };
            let (u4_name, u4_us, _u4_l2) = run_arm("u4");
            let (rows_name, rows_us, _rows_l2) = run_arm("rows");

            match sub_arm {
                Some((_sub_name, sub_us, sub_l2)) => {
                    let vs_u4_pct = (u4_us - sub_us) / u4_us * 100.0;
                    let vs_rows_pct = (rows_us - sub_us) / rows_us * 100.0;
                    eprintln!(
                        "| {m} | {sub_us:.1} | `{u4_name}` | {u4_us:.1} | `{rows_name}` | {rows_us:.1} | {vs_u4_pct:+.1}% | {vs_rows_pct:+.1}% | {sub_l2:.3e} |"
                    );
                }
                None => {
                    eprintln!(
                        "| {m} | n/a (m==1 only) | `{u4_name}` | {u4_us:.1} | `{rows_name}` | {rows_us:.1} | n/a | n/a | n/a |"
                    );
                }
            }
        }
    }
    unsafe { std::env::remove_var("GRIM_Q4K_FORCE_ARM") };
}

#[test]
fn b1_sub_rows_opt_in_accuracy_and_mutation_proof() {
    unsafe {
        std::env::remove_var("GRIM_Q4K_FORCE_ARM");
        std::env::remove_var("GRIM_SUB_ROWS");
    }
    let ord = gpu_ordinal();
    let dev = RocmDevice::new(ord);
    let alloc = dev.allocator_handle();
    let is_gfx12 = dev.gpu_target_str().starts_with("gfx12");
    let b_dtype = DType {
        arith: ArithType::F32,
        storage: DTypeStorage::KQuant(KQuantScheme::Q4K),
    };

    let (m, n, k) = (1usize, 4096usize, 4096usize);
    let mut b_bytes = make_q4k_bytes(n, k);
    let w = RocmStorage::copy_from_host_raw_bytes(
        &b_bytes,
        &Shape::new(vec![n, k]),
        b_dtype.clone(),
        &alloc,
        ord,
    )
    .unwrap();
    let a_host: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17 + 3) % 251) as f32 - 125.0) * 0.01)
        .collect();
    let a = RocmStorage::copy_from_host(&a_host, &Shape::new(vec![m, k]), DType::F32, &alloc, ord)
        .unwrap();
    let q81_bytes = m * (k / 32) * 36;
    let act_q81 =
        RocmStorage::alloc_gpu(&Shape::new(vec![q81_bytes]), DType::U8, &alloc, ord).unwrap();
    let out_base =
        RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), DType::F32, &alloc, ord).unwrap();
    let out_sub = RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), DType::F32, &alloc, ord).unwrap();

    // 1. Default route (GRIM_SUB_ROWS unset)
    reset_kernel_route_counters();
    dev.linear_decode_into(&a, &w, &out_base, &act_q81).unwrap();
    dev.synchronize();
    if is_gfx12 {
        assert_eq!(dispatched_q4k_arm(), "grim_dot4_q4k_q81_gemv_4row_u4");
    }

    // 2. Opt-in route (GRIM_SUB_ROWS=1) at m=1
    unsafe { std::env::set_var("GRIM_SUB_ROWS", "1") };
    reset_kernel_route_counters();
    dev.linear_decode_into(&a, &w, &out_sub, &act_q81).unwrap();
    dev.synchronize();
    assert_eq!(
        dispatched_q4k_arm(),
        "grim_dot4_q4k_q81_gemv_sub_v3_prefetch"
    );

    let base_v = out_base.to_cpu_vec_f32().unwrap();
    let sub_v = out_sub.to_cpu_vec_f32().unwrap();
    let cpu_out = cpu_ref_f64(&a_host, &b_bytes, m, n, k, 128);
    let rel_l2 = rel_l2_subset(&sub_v, &cpu_out, m, n, 128);
    assert!(rel_l2 < 1e-2, "sub_v3 rel_l2={rel_l2:.3e} >= 1e-2");
    let max_diff = base_v
        .iter()
        .zip(sub_v.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "sub_v3 vs 4row_u4 max_diff={max_diff:.3e} >= 1e-3"
    );

    // 3. Mutation proof: flip a nibble byte in column 0, superblock 0 -> col 0 changes, col 1 unchanged.
    b_bytes[16] ^= 0xFF;
    let w_mut = RocmStorage::copy_from_host_raw_bytes(
        &b_bytes,
        &Shape::new(vec![n, k]),
        b_dtype,
        &alloc,
        ord,
    )
    .unwrap();
    let out_mut = RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), DType::F32, &alloc, ord).unwrap();
    dev.linear_decode_into(&a, &w_mut, &out_mut, &act_q81)
        .unwrap();
    dev.synchronize();
    let mut_v = out_mut.to_cpu_vec_f32().unwrap();
    assert!(
        (mut_v[0] - sub_v[0]).abs() > 1e-4,
        "mutation proof failed: col 0 did not change ({} vs {})",
        mut_v[0],
        sub_v[0]
    );
    assert_eq!(
        mut_v[1], sub_v[1],
        "mutation proof failed: col 1 changed unexpectedly"
    );

    // 4. m >= 2 must never take sub_v3 even with GRIM_SUB_ROWS=1.
    let m2 = 2usize;
    let a2_host: Vec<f32> = (0..m2 * k)
        .map(|i| (((i * 19 + 5) % 251) as f32 - 125.0) * 0.01)
        .collect();
    let a2 =
        RocmStorage::copy_from_host(&a2_host, &Shape::new(vec![m2, k]), DType::F32, &alloc, ord)
            .unwrap();
    let q81_bytes2 = m2 * (k / 32) * 36;
    let act2 =
        RocmStorage::alloc_gpu(&Shape::new(vec![q81_bytes2]), DType::U8, &alloc, ord).unwrap();
    let out2 = RocmStorage::alloc_gpu(&Shape::new(vec![m2, n]), DType::F32, &alloc, ord).unwrap();
    reset_kernel_route_counters();
    dev.linear_decode_into(&a2, &w, &out2, &act2).unwrap();
    dev.synchronize();
    let arm2 = dispatched_q4k_arm();
    assert_ne!(
        arm2, "grim_dot4_q4k_q81_gemv_sub_v3_prefetch",
        "sub_v3 must never be dispatched at m = 2"
    );
    assert_eq!(arm2, "grim_dot4_q4k_q81_gemv_rows_r2");

    unsafe { std::env::remove_var("GRIM_SUB_ROWS") };
}
