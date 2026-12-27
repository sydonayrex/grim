//! Bitwise parity of the batched MTP-window router GEMV
//! (`grim_fp32_gemv_4wave_4rows_mtp`) against M standalone
//! `grim_fp32_gemv_4wave_1row` launches on router-shaped dims.
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --test fp32_gemv_4wave_4rows_mtp_parity -- --nocapture

use grim_backend_rocm::{BackendStorage, MemoryOps, RocmDevice, RocmStorage};
use grim_tensor::{DType, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

#[test]
fn fp32_gemv_4wave_4rows_mtp_bitwise_parity() {
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (m_max, n, k) = (8usize, 128usize, 2304usize);
    let mut seed = 0x5eed_1234u64;
    let a_host: Vec<f32> = (0..m_max * k).map(|_| rand_f32(&mut seed)).collect();
    let w_host: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();

    let a = RocmStorage::copy_from_host(
        &a_host,
        &Shape::new(vec![m_max, k]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload act");
    let w = RocmStorage::copy_from_host(
        &w_host,
        &Shape::new(vec![n, k]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload weight");

    for m in 2..=m_max {
        let out_ref = RocmStorage::alloc_gpu(
            &Shape::new(vec![m, n]),
            DType::F32,
            &dev.allocator_handle(),
            dev.ordinal(),
        )
        .expect("alloc ref");
        let out = RocmStorage::alloc_gpu(
            &Shape::new(vec![m, n]),
            DType::F32,
            &dev.allocator_handle(),
            dev.ordinal(),
        )
        .expect("alloc out");

        // Reference: M independent 1-row launches (the current inkling2 router).
        for s in 0..m {
            let row = RocmStorage::alloc_gpu(
                &Shape::new(vec![1, k]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("alloc row");
            dev.copy_bytes_into(&row, 0, &a, s * k * 4, k * 4)
                .expect("copy row");
            let row_out = RocmStorage::alloc_gpu(
                &Shape::new(vec![1, n]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("alloc row_out");
            dev.launch_fp32_gemv_proto_for_ab(
                "grim_fp32_gemv_4wave_1row",
                1,
                128,
                &row,
                &w,
                &row_out,
                1,
                n,
                k,
            )
            .expect("1row launch");
            dev.copy_bytes_into(&out_ref, s * n * 4, &row_out, 0, n * 4)
                .expect("copy row_out");
        }

        dev.launch_fp32_gemv_4wave_4rows_mtp(&a, &w, &out, m, n, k)
            .expect("4rows launch");
        dev.synchronize();

        let want = out_ref.to_cpu_vec_f32().expect("d2h ref");
        let got = out.to_cpu_vec_f32().expect("d2h got");
        let mismatches = want
            .iter()
            .zip(got.iter())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        println!("[4rows_mtp] m={m} n={n} k={k} bitwise_mismatches={mismatches}");
        assert_eq!(mismatches, 0, "m={m} is not bitwise equal to m=1 launches");
    }
}

#[test]
fn fp32_gemv_4wave_rows_r4_canary_parity() {
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (m_max, n, k) = (8usize, 128usize, 2304usize);
    let mut seed = 0xdead_beefu64;
    let a_host: Vec<f32> = (0..m_max * k).map(|_| rand_f32(&mut seed)).collect();
    let w_host: Vec<f32> = (0..n * k).map(|_| rand_f32(&mut seed)).collect();
    let canary = vec![-99999.0f32; m_max * n];

    let a = RocmStorage::copy_from_host(
        &a_host,
        &Shape::new(vec![m_max, k]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload act");
    let w = RocmStorage::copy_from_host(
        &w_host,
        &Shape::new(vec![n, k]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload weight");

    for m in 2..=m_max {
        let out_ref = RocmStorage::alloc_gpu(
            &Shape::new(vec![m, n]),
            DType::F32,
            &dev.allocator_handle(),
            dev.ordinal(),
        )
        .expect("alloc ref");
        let out = RocmStorage::copy_from_host(
            &canary[..m * n],
            &Shape::new(vec![m, n]),
            DType::F32,
            &dev.allocator_handle(),
            dev.ordinal(),
        )
        .expect("alloc canary out");

        for s in 0..m {
            let row = RocmStorage::alloc_gpu(
                &Shape::new(vec![1, k]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("alloc row");
            dev.copy_bytes_into(&row, 0, &a, s * k * 4, k * 4)
                .expect("copy row");
            let row_out = RocmStorage::alloc_gpu(
                &Shape::new(vec![1, n]),
                DType::F32,
                &dev.allocator_handle(),
                dev.ordinal(),
            )
            .expect("alloc row_out");
            dev.launch_fp32_gemv_proto_for_ab(
                "grim_fp32_gemv_4wave_1row",
                1,
                128,
                &row,
                &w,
                &row_out,
                1,
                n,
                k,
            )
            .expect("1row launch");
            dev.copy_bytes_into(&out_ref, s * n * 4, &row_out, 0, n * 4)
                .expect("copy row_out");
        }

        // Launch through the exact production launcher (grid = (N, ceil(M/4), 1)).
        dev.launch_fp32_gemv_4wave_rows_r4(&a, &w, &out, m, n, k)
            .expect("rows_r4 launch");
        dev.synchronize();

        let want = out_ref.to_cpu_vec_f32().expect("d2h ref");
        let got = out.to_cpu_vec_f32().expect("d2h got");
        let mismatches = want
            .iter()
            .zip(got.iter())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        println!("[rows_r4_canary] m={m} n={n} k={k} bitwise_mismatches={mismatches}");
        assert_eq!(mismatches, 0, "m={m} rows_r4 is not bitwise equal to m=1 launches");
    }
}
