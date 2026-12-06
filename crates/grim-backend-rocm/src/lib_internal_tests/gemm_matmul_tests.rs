//! gemm matmul tests — split from the original monolithic lib_internal_tests.rs.

use super::common::{approx_eq, run_matmul_on_dev};
#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    const GPU_TEST_ENV: &str = "GRIM_GPU_TEST";

    fn run_matmul_op(
        env_present: bool,
        a: &[f32],
        a_dims: &[usize],
        b: &[f32],
        b_dims: &[usize],
        out_dims: &[usize],
    ) -> Option<Vec<f32>> {
        if !env_present {
            return None;
        }
        let dev = RocmDevice::new(0);
        Some(run_matmul_on_dev(&dev, a, a_dims, b, b_dims, out_dims))
    }

    fn cpu_matmul(a: &[f32], a_dims: &[usize], b: &[f32], b_dims: &[usize]) -> Vec<f32> {
        let (m, k) = (a_dims[0], a_dims[1]);
        debug_assert_eq!(b_dims[1], k, "cpu_matmul: b must be [N, K]");
        let n = b_dims[0];
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p] * b[j * k + p];
                }
                c[i * n + j] = acc;
            }
        }
        c
    }

    fn transpose2d(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; v.len()];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = v[r * cols + c];
            }
        }
        out
    }

    #[test]
    fn matmul_batched_matches_loop_of_single_gemms() {
        // Item 6: a batch of same-shape GEMMs collapsed into one
        let env = std::env::var(GPU_TEST_ENV).is_ok();
        if !env {
            return;
        }
        let _gpu_guard = crate::device::util::gpu_test_lock();
        let dev = RocmDevice::new(0);
        for &batch in &[1usize, 3, 5] {
            let m = 8usize;
            let k = 16usize;
            let n = 8usize;
            let mut a_storages: Vec<Box<dyn BackendStorage>> = Vec::new();
            let mut b_storages: Vec<Box<dyn BackendStorage>> = Vec::new();
            for bi in 0..batch {
                let av: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.05) + bi as f32).collect();
                // SPEED-ROC-16: b is [N, K] = [n, k].
                let bv: Vec<f32> = (0..n * k)
                    .map(|i| (i as f32 * 0.05) - 0.5 + bi as f32)
                    .collect();
                a_storages.push(
                    dev.from_cpu(&av, &Shape::from_slice(&[m, k]), DType::F32)
                        .unwrap(),
                );
                b_storages.push(
                    dev.from_cpu(&bv, &Shape::from_slice(&[n, k]), DType::F32)
                        .unwrap(),
                );
            }
            let a_refs: Vec<&dyn BackendStorage> = a_storages.iter().map(|s| s.as_ref()).collect();
            let b_refs: Vec<&dyn BackendStorage> = b_storages.iter().map(|s| s.as_ref()).collect();
            let batched = dev
                .matmul_batched(&a_refs, &b_refs, &Shape::from_slice(&[m, n]))
                .unwrap();
            assert_eq!(
                batched.len(),
                batch,
                "batch count mismatch for batch={batch}"
            );
            for bi in 0..batch {
                let (ref_out, _h) = dev
                    .matmul(
                        a_storages[bi].as_ref(),
                        b_storages[bi].as_ref(),
                        &Shape::from_slice(&[m, n]),
                    )
                    .unwrap();
                let ref_vec = ref_out.to_cpu_vec_f32().unwrap();
                let got = batched[bi].to_cpu_vec_f32().unwrap();
                assert_eq!(got.len(), ref_vec.len(), "len mismatch batch {bi}");
                for (i, (g, e)) in got.iter().zip(ref_vec.iter()).enumerate() {
                    assert!(
                        approx_eq(*g, *e, 1e-2),
                        "matmul_batched mismatch batch {bi} [{}/{}]: got {}, loop {}",
                        i / n,
                        i % n,
                        g,
                        e
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_ex_f32_matches_cpu_reference() {
        // Force the gemm_ex (extended-datatype) code path even for FP32 inputs by
        temp_env::with_var("GRIM_GPU_TARGET", Some("gfx90a"), || {
            let env = std::env::var(GPU_TEST_ENV).is_ok();
            let _gpu_guard = env.then(crate::device::util::gpu_test_lock);
            let a_dims = [4usize, 8];
            // SPEED-ROC-16: b is [N, K] = [4, 8] (old [K, N] values transposed).
            let b_dims = [4usize, 8];
            let a: Vec<f32> = (0..32).map(|i| i as f32 * 0.1 + 1.0).collect();
            let b_old: Vec<f32> = (0..32).map(|i| (i as f32 * 0.2) - 3.0).collect();
            let b = transpose2d(&b_old, 8, 4);
            let expected = cpu_matmul(&a, &a_dims, &b, &b_dims);
            let got = run_matmul_op(env, &a, &a_dims, &b, &b_dims, &[4, 4]);
            if let Some(out) = got {
                assert_eq!(out.len(), expected.len());
                for (i, (g, e)) in out.iter().zip(expected.iter()).enumerate() {
                    assert!(
                        approx_eq(*g, *e, 1e-2),
                        "gemm_ex f32 mismatch at [{}/{}]: got {}, expected {}",
                        i / 4,
                        i % 4,
                        g,
                        e
                    );
                }
            }
        });
    }
}

#[cfg(test)]
mod splitk_tests {
    use crate::*;
    use grim_tensor::dtype::ArithType;
    use grim_tensor::{DType, MemoryOps, Shape, Storage};

    /// The hand-tuned K-partial tile plus the reduction must equal the single
    /// hand-tuned GEMM. Splitting changes only the summation order.
    #[test]
    fn split_k_f32_matches_single_gemm() {
        if !crate::device::util::gpu_test_enabled() {
            return;
        }
        let Some(dev) = crate::device::util::require_gpu_device() else {
            return;
        };
        let (m, n, k) = (8usize, 256usize, 1024usize);
        let f32ty = DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        };
        let a_host: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();
        let b_host: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            unsafe { std::slice::from_raw_parts(a_host.as_ptr() as *const u8, a_host.len() * 4) },
            &Shape::new(vec![m, k]),
            f32ty.clone(),
        )
        .unwrap();
        let b_st = MemoryOps::from_cpu_bytes(
            &dev,
            unsafe { std::slice::from_raw_parts(b_host.as_ptr() as *const u8, b_host.len() * 4) },
            &Shape::new(vec![n, k]),
            f32ty.clone(),
        )
        .unwrap();
        let single = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f32ty.clone()).unwrap();
        let split_out = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f32ty.clone()).unwrap();
        let splits = 4usize;
        let partials = MemoryOps::alloc_storage(&dev, &Shape::new(vec![splits, m, n]), f32ty.clone()).unwrap();
        let (a_r, b_r) = (as_rocm(a_st.as_ref()).unwrap(), as_rocm(b_st.as_ref()).unwrap());
        let (s_r, o_r, p_r) = (
            as_rocm(single.as_ref()).unwrap(),
            as_rocm(split_out.as_ref()).unwrap(),
            as_rocm(partials.as_ref()).unwrap(),
        );

        dev.launch_f32_tiled_batched_gemm(a_r, b_r, s_r, m, n, k, 1, 0, 0, 0)
            .unwrap();
        dev.launch_f32_splitk_partial(a_r, b_r, p_r, m, n, k, k / splits, splits)
            .unwrap();
        dev.launch_split_k_reduction(p_r, o_r, m, n, splits as u32)
            .unwrap();
        dev.synchronize();

        let read = |t: &crate::memory::storage::RocmStorage| -> Vec<f32> {
            t.copy_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let (want, got) = (read(s_r), read(o_r));
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(worst <= 1e-5, "split-K disagrees with the single GEMM: {worst:.3e}");
    }
}
