use super::common::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::cuda_device::{vram_info, CudaDevice};
    use crate::kernels::registry::KernelId;
    use crate::memory::storage::{
        pooled_bytes, trim_device_cache, CudaStorage, MAX_CACHED_BYTES_PER_ORDINAL,
    };
    use grim_tensor::dtype::DType;
    use grim_tensor::{
        CoreTensorOps, ElementwiseOps, FusionOps, GraphCaptureOps, MemoryOps, OptimizerOps, Shape,
    };

    #[test]
    fn test_cuda_device_probe() {
        let Ok(devices) = CudaDevice::probe() else {
            return;
        };
        if let Some(dev) = devices.first() {
            assert_eq!(dev.ordinal, 0);
        }
    }

    #[test]
    fn test_cuda_zeros() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let shape = Shape::new(vec![2, 4]);
        let storage = dev.zeros(&shape, DType::F32).unwrap();
        let cpu_data = storage.to_cpu_vec_f32().unwrap();
        assert_eq!(cpu_data, vec![0.0; 8]);
    }

    #[test]
    fn test_cuda_from_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let shape = Shape::new(vec![3, 2]);
        let host_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let storage = dev.from_cpu(&host_data, &shape, DType::F32).unwrap();
        let cpu_data = storage.to_cpu_vec_f32().unwrap();
        assert_eq!(cpu_data, host_data);
    }

    #[test]
    fn test_cuda_math_ops() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let shape = Shape::new(vec![4]);
        let host_data = vec![4.0f32, 9.0, 16.0, 25.0];
        let x = dev.from_cpu(&host_data, &shape, DType::F32).unwrap();

        let (out_sqrt, _) = dev.sqrt(x.as_ref(), &shape).unwrap();
        assert_eq!(out_sqrt.to_cpu_vec_f32().unwrap(), vec![2.0, 3.0, 4.0, 5.0]);

        let (out_recip, _) = dev.recip(out_sqrt.as_ref(), &shape).unwrap();
        assert_eq!(
            out_recip.to_cpu_vec_f32().unwrap(),
            vec![0.5, 1.0 / 3.0, 0.25, 0.2]
        );

        let (out_mul, _) = dev.mul_scalar(x.as_ref(), 0.5, &shape).unwrap();
        assert_eq!(out_mul.to_cpu_vec_f32().unwrap(), vec![2.0, 4.5, 8.0, 12.5]);
    }

    #[test]
    fn test_cuda_matmul() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let a_data = vec![1.0, 2.0, 3.0, 4.0];
        let b_data = vec![5.0, 6.0, 7.0, 8.0];
        let a_shape = Shape::new(vec![2, 2]);
        let b_shape = Shape::new(vec![2, 2]);
        let out_shape = Shape::new(vec![2, 2]);

        let a_storage = dev.from_cpu(&a_data, &a_shape, DType::F32).unwrap();
        let b_storage = dev.from_cpu(&b_data, &b_shape, DType::F32).unwrap();

        let (out_storage, handle) = dev
            .matmul(a_storage.as_ref(), b_storage.as_ref(), &out_shape)
            .unwrap();
        handle.synchronize().unwrap();

        let res = out_storage.to_cpu_vec_f32().unwrap();
        // Contract (see grim-backend-cpu): b is the natural weight (N, K), so
        // [1 2; 3 4] @ [5 6; 7 8]^T = [17 23; 39 53].
        assert_eq!(res, vec![17.0, 23.0, 39.0, 53.0]);
    }

    /// The device owns a real stream, and a short op chain issued on it
    /// (from_cpu -> add -> to_cpu_vec_f32) produces correct results
    /// synchronously.
    #[test]
    fn test_cuda_op_chain_under_device_stream() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        assert!(
            !dev.stream().is_null(),
            "CudaDevice must own a CUDA stream"
        );

        let shape = Shape::new(vec![4]);
        let a = dev
            .from_cpu(&[1.0f32, 2.0, 3.0, 4.0], &shape, DType::F32)
            .unwrap();
        let b = dev
            .from_cpu(&[0.25f32, 0.25, 0.25, 0.25], &shape, DType::F32)
            .unwrap();

        let (sum, h) = dev.add(a.as_ref(), b.as_ref(), &shape).unwrap();
        h.synchronize().unwrap();

        assert_eq!(sum.to_cpu_vec_f32().unwrap(), vec![1.25, 2.25, 3.25, 4.25]);
    }

    /// cuBLAS GEMM is issued on the device stream and still matches the CPU
    /// reference for a non-square shape.
    #[test]
    fn test_cuda_cublas_matmul_under_stream_matches_cpu() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        assert!(
            !dev.stream().is_null(),
            "CudaDevice must own a CUDA stream"
        );

        let (m, n, k) = (3usize, 2usize, 4usize);
        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.5 - 1.0).collect();
        let b_data: Vec<f32> = (0..n * k).map(|i| 1.0 + (i as f32) * 0.25).collect();
        let a = dev
            .from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32)
            .unwrap();
        let b = dev
            .from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32)
            .unwrap();

        let (out, handle) = dev
            .matmul(a.as_ref(), b.as_ref(), &Shape::new(vec![m, n]))
            .unwrap();
        handle.synchronize().unwrap();
        let got = out.to_cpu_vec_f32().unwrap();

        // CPU reference: C = A @ B^T (b is the natural (N, K) weight).
        let mut expected = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a_data[i * k + kk] * b_data[j * k + kk];
                }
                expected[i * n + j] = acc;
            }
        }
        assert_close("cublas matmul under stream", &got, &expected, 1e-4);
    }

    /// Launch a rank-1 kernel `(a, b, out, n)` into an existing output buffer.
    /// The function handle is passed in already resolved so a captured region
    /// records only the kernel node, never JIT/module work.
    fn launch_rank1_into(
        dev: &CudaDevice,
        func: crate::device::handles::CUfunction,
        kid: KernelId,
        a: &crate::memory::storage::CudaStorage,
        b: &crate::memory::storage::CudaStorage,
        out: &crate::memory::storage::CudaStorage,
        n: usize,
    ) {
        let mut a_ptr = a.device_ptr.unwrap() as *mut std::ffi::c_void;
        let mut b_ptr = b.device_ptr.unwrap() as *mut std::ffi::c_void;
        let mut out_ptr = out.device_ptr.unwrap() as *mut std::ffi::c_void;
        let mut n_i = n as i32;
        let mut args = [
            &mut a_ptr as *mut *mut std::ffi::c_void as *mut std::ffi::c_void,
            &mut b_ptr as *mut *mut std::ffi::c_void as *mut std::ffi::c_void,
            &mut out_ptr as *mut *mut std::ffi::c_void as *mut std::ffi::c_void,
            &mut n_i as *mut i32 as *mut std::ffi::c_void,
        ];
        let block = 256usize;
        let grid = n.div_ceil(block);
        let res = unsafe {
            crate::device::handles::cuLaunchKernel(
                func,
                grid as u32,
                1,
                1,
                block as u32,
                1,
                1,
                0,
                dev.stream(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(res, 0, "cuLaunchKernel({}) failed: {res}", kid.name());
    }

    /// CP-9: capture a short rank-1 kernel chain on the device stream, replay
    /// it twice, and require each replay to reproduce the eager chain's output.
    /// The outputs are clobbered between replays, so matching values can only
    /// come from the captured device work re-executing.
    #[test]
    fn test_cuda_graph_capture_replay_rank1_chain() {
        let Some(base) = dequant_test_device() else {
            return;
        };
        // Capture applies to the whole stream: use a private non-blocking
        // stream so tests running in parallel on the pooled device stream are
        // not recorded into this graph or rejected while capture is active.
        let Ok(dev) = CudaDevice::with_private_stream(base.ordinal) else {
            return;
        };
        let shape = Shape::new(vec![64]);
        let n = shape.elem_count();
        let a_data = pseudo_random(0x9e37, n);
        let b_data = pseudo_random(0x79b9, n);
        let a = dev.from_cpu(&a_data, &shape, DType::F32).unwrap();
        let b = dev.from_cpu(&b_data, &shape, DType::F32).unwrap();

        // Eager reference through the public ops; the graph records the same
        // ADD -> MUL kernels.
        let (sum, h) = dev.add(a.as_ref(), b.as_ref(), &shape).unwrap();
        h.synchronize().unwrap();
        let (prod, h) = dev.mul(sum.as_ref(), b.as_ref(), &shape).unwrap();
        h.synchronize().unwrap();
        let expected = prod.to_cpu_vec_f32().unwrap();

        // The captured chain writes into pre-allocated buffers: cudaMalloc is
        // not a stream-ordered operation and cannot run inside a capture.
        let mid = dev.alloc_storage(&shape, DType::F32).unwrap();
        let out = dev.alloc_storage(&shape, DType::F32).unwrap();
        let a_s = as_cuda_storage(a.as_ref());
        let b_s = as_cuda_storage(b.as_ref());
        let mid_s = as_cuda_storage(mid.as_ref());
        let out_s = as_cuda_storage(out.as_ref());

        // Resolve the functions before capture: a module lookup is not a
        // stream-ordered operation and would invalidate the capture.
        let add_func = dev.resolve_kernel(KernelId::ADD).unwrap();
        let mul_func = dev.resolve_kernel(KernelId::MUL).unwrap();

        let key = "cp9_rank1_chain";
        assert!(!dev.has_captured_graph(key));
        assert!(!dev.replay_graph(key).unwrap(), "miss returns Ok(false)");

        dev.begin_graph_capture(key).unwrap();
        launch_rank1_into(&dev, add_func, KernelId::ADD, a_s, b_s, mid_s, n);
        launch_rank1_into(&dev, mul_func, KernelId::MUL, mid_s, b_s, out_s, n);
        // A second begin while a session is open is rejected.
        assert!(dev.begin_graph_capture("cp9_other").is_err());
        dev.end_graph_capture(key).unwrap();
        assert!(dev.has_captured_graph(key));

        for garbage in [-1234.5f32, 4321.0] {
            let junk = dev.from_cpu(&vec![garbage; n], &shape, DType::F32).unwrap();
            dev.copy_slice_into(out.as_ref(), junk.as_ref(), 0, n)
                .unwrap();
            assert!(dev.replay_graph(key).unwrap());
            assert_eq!(out.to_cpu_vec_f32().unwrap(), expected);
        }
    }

    #[test]
    fn test_cuda_ops() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let a_data = vec![1.0, 2.0, 3.0, 4.0];
        let b_data = vec![5.0, 6.0, 7.0, 8.0];
        let shape = Shape::new(vec![4]);

        let a = dev.from_cpu(&a_data, &shape, DType::F32).unwrap();
        let b = dev.from_cpu(&b_data, &shape, DType::F32).unwrap();

        // 1. Add
        let (out_add, h) = dev.add(a.as_ref(), b.as_ref(), &shape).unwrap();
        h.synchronize().unwrap();
        assert_eq!(
            out_add.to_cpu_vec_f32().unwrap(),
            vec![6.0, 8.0, 10.0, 12.0]
        );

        // 2. Mul
        let (out_mul, h) = dev.mul(a.as_ref(), b.as_ref(), &shape).unwrap();
        h.synchronize().unwrap();
        assert_eq!(
            out_mul.to_cpu_vec_f32().unwrap(),
            vec![5.0, 12.0, 21.0, 32.0]
        );

        // 3. SiLU Mul
        let (out_silu, h) = dev.silu_mul(a.as_ref(), b.as_ref(), &shape).unwrap();
        h.synchronize().unwrap();
        let res_silu = out_silu.to_cpu_vec_f32().unwrap();
        let expected_silu0 = (1.0f32 / (1.0f32 + (-1.0f32).exp())) * 5.0f32;
        assert!((res_silu[0] - expected_silu0).abs() < 1e-4);

        // 4. RMS Norm
        let weight_data = vec![1.0, 1.0, 1.0, 1.0];
        let weight = dev.from_cpu(&weight_data, &shape, DType::F32).unwrap();
        let (out_rms, h) = dev
            .rms_norm(a.as_ref(), weight.as_ref(), 1e-5, &shape)
            .unwrap();
        h.synchronize().unwrap();
        let res_rms = out_rms.to_cpu_vec_f32().unwrap();
        // RMS([1,2,3,4]) = sqrt((1+4+9+16)/4) ≈ 2.7386
        let rms_val = 7.5f32.sqrt();
        assert!((res_rms[0] - 1.0 / rms_val).abs() < 1e-4);

        // 5. Softmax
        let (out_sm, h) = dev.softmax(a.as_ref(), &shape).unwrap();
        h.synchronize().unwrap();
        let res_sm = out_sm.to_cpu_vec_f32().unwrap();
        let sum_exp = 1.0f32.exp() + 2.0f32.exp() + 3.0f32.exp() + 4.0f32.exp();
        assert!((res_sm[0] - 1.0f32.exp() / sum_exp).abs() < 1e-4);

        // 6. Embedding
        let weight_emb_data = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let weight_emb = dev
            .from_cpu(&weight_emb_data, &Shape::new(vec![3, 2]), DType::F32)
            .unwrap();
        let indices = vec![2u32, 0u32];
        let out_emb_shape = Shape::new(vec![2, 2]);
        let (out_emb, h) = dev
            .embedding(weight_emb.as_ref(), &indices, &out_emb_shape)
            .unwrap();
        h.synchronize().unwrap();
        let res_emb = out_emb.to_cpu_vec_f32().unwrap();
        assert_eq!(res_emb, vec![50.0, 60.0, 10.0, 20.0]);
    }

    #[test]
    fn test_cuda_matmul_shape_mismatch_returns_error() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let a_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let a_shape = Shape::new(vec![2, 3]);
        let b_shape = Shape::new(vec![4, 2]); // K mismatch: 3 != 4
        let out_shape = Shape::new(vec![2, 2]);

        let a_storage = dev.from_cpu(&a_data, &a_shape, DType::F32).unwrap();
        let b_storage = dev.from_cpu(&b_data, &b_shape, DType::F32).unwrap();

        let res = dev.matmul(a_storage.as_ref(), b_storage.as_ref(), &out_shape);
        assert!(
            res.is_err(),
            "matmul with mismatched inner dimension K must return Err"
        );
    }

    #[test]
    fn test_cuda_rms_norm_exact() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let x_data = vec![3.0f32, 4.0]; // mean(x^2) = (9 + 16)/2 = 12.5
        let weight_data = vec![1.0f32, 2.0];
        let shape = Shape::new(vec![2]);

        let x = dev.from_cpu(&x_data, &shape, DType::F32).unwrap();
        let weight = dev.from_cpu(&weight_data, &shape, DType::F32).unwrap();

        let (out_rms, h) = dev
            .rms_norm(x.as_ref(), weight.as_ref(), 1e-6, &shape)
            .unwrap();
        h.synchronize().unwrap();

        let res = out_rms.to_cpu_vec_f32().unwrap();
        let rms_val = (12.5f32 + 1e-6).sqrt();
        let expected_0 = (3.0 / rms_val) * 1.0;
        let expected_1 = (4.0 / rms_val) * 2.0;

        assert!(
            (res[0] - expected_0).abs() < 1e-4,
            "res[0] = {}, want {}",
            res[0],
            expected_0
        );
        assert!(
            (res[1] - expected_1).abs() < 1e-4,
            "res[1] = {}, want {}",
            res[1],
            expected_1
        );
    }

    #[test]
    fn test_cuda_softmax_exact() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        let x_data = vec![1.0f32, 2.0, 3.0];
        let shape = Shape::new(vec![3]);
        let x = dev.from_cpu(&x_data, &shape, DType::F32).unwrap();

        let (out_sm, h) = dev.softmax(x.as_ref(), &shape).unwrap();
        h.synchronize().unwrap();

        let res = out_sm.to_cpu_vec_f32().unwrap();
        let sum_exp = 1.0f32.exp() + 2.0f32.exp() + 3.0f32.exp();
        let expected_0 = 1.0f32.exp() / sum_exp;
        let expected_1 = 2.0f32.exp() / sum_exp;
        let expected_2 = 3.0f32.exp() / sum_exp;

        assert!((res[0] - expected_0).abs() < 1e-4);
        assert!((res[1] - expected_1).abs() < 1e-4);
        assert!((res[2] - expected_2).abs() < 1e-4);
    }

    #[test]
    fn test_cuda_memory_ops_roundtrip() {
        let Some(dev) = dequant_test_device() else {
            return;
        };

        // alloc_storage: exact shape and byte length, uninitialized content.
        let shape = Shape::new(vec![2, 3]);
        let alloc = dev.alloc_storage(&shape, DType::F32).unwrap();
        assert_eq!(alloc.shape().dims(), &[2, 3]);
        assert_eq!(alloc.shape().elem_count() * 4, 2 * 3 * 4);

        // copy_slice_range: copy 2 elements from src[1..3] into dst[4..6].
        let src_data = vec![10.0f32, 11.0, 12.0, 13.0];
        let dst_data = vec![0.0f32; 8];
        let src = dev.from_cpu(&src_data, &Shape::new(vec![4]), DType::F32).unwrap();
        let dst = dev.from_cpu(&dst_data, &Shape::new(vec![8]), DType::F32).unwrap();
        dev.copy_slice_range(dst.as_ref(), 4, src.as_ref(), 1, 2).unwrap();
        assert_eq!(
            dst.to_cpu_vec_f32().unwrap(),
            vec![0.0, 0.0, 0.0, 0.0, 11.0, 12.0, 0.0, 0.0]
        );

        // copy_slice_into: same, from the start of the source.
        dev.copy_slice_into(dst.as_ref(), src.as_ref(), 0, 2).unwrap();
        assert_eq!(
            dst.to_cpu_vec_f32().unwrap(),
            vec![10.0, 11.0, 0.0, 0.0, 11.0, 12.0, 0.0, 0.0]
        );

        // copy_bytes_into: raw packed bytes, dtype-independent.
        let packed = vec![1u8, 2, 3, 4, 5, 6];
        let arena_shape = Shape::new(vec![6]);
        let packed_src = dev
            .from_cpu_bytes(&packed, &arena_shape, DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            })
            .unwrap();
        let arena = dev
            .from_cpu_bytes(&[0u8; 6], &arena_shape, DType {
                arith: grim_tensor::dtype::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            })
            .unwrap();
        dev.copy_bytes_into(arena.as_ref(), 2, packed_src.as_ref(), 1, 3).unwrap();
        let arena_host = arena
            .as_any()
            .downcast_ref::<crate::memory::storage::CudaStorage>()
            .unwrap()
            .copy_to_host_raw_bytes()
            .unwrap();
        assert_eq!(arena_host, vec![0, 0, 2, 3, 4, 0]);

        // Out-of-range copies are errors, never silent clamps.
        assert!(dev.copy_slice_range(dst.as_ref(), 7, src.as_ref(), 0, 2).is_err());
        assert!(dev.copy_bytes_into(arena.as_ref(), 5, packed_src.as_ref(), 0, 2).is_err());
    }

    #[test]
    fn test_cuda_narrow_write_ops() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let x_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = dev.from_cpu(&x_data, &Shape::new(vec![2, 3]), DType::F32).unwrap();

        let (rows_out, h) = dev
            .narrow_rows(x.as_ref(), 1, 1, 3, &Shape::new(vec![1, 3]))
            .unwrap();
        h.synchronize().unwrap();
        assert_eq!(rows_out.to_cpu_vec_f32().unwrap(), vec![4.0, 5.0, 6.0]);

        let (cols_out, h) = dev
            .narrow_cols(x.as_ref(), 3, 1, 2, 2, &Shape::new(vec![2, 2]))
            .unwrap();
        h.synchronize().unwrap();
        assert_eq!(cols_out.to_cpu_vec_f32().unwrap(), vec![2.0, 3.0, 5.0, 6.0]);

        let dst_data = vec![0.0f32; 12];
        let mut dst = dev
            .from_cpu(&dst_data, &Shape::new(vec![4, 3]), DType::F32)
            .unwrap();
        let src = dev
            .from_cpu(&[7.0f32, 8.0, 9.0], &Shape::new(vec![1, 3]), DType::F32)
            .unwrap();
        dev.write_rows(dst.as_mut(), 2, src.as_ref(), 1, 3).unwrap();
        assert_eq!(
            dst.to_cpu_vec_f32().unwrap(),
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 8.0, 9.0, 0.0, 0.0, 0.0]
        );

        let src2 = dev
            .from_cpu(&[1.5f32, 2.5], &Shape::new(vec![2, 1]), DType::F32)
            .unwrap();
        let mut dst2 = dev
            .from_cpu(&[0.0f32; 8], &Shape::new(vec![2, 4]), DType::F32)
            .unwrap();
        dev.write_cols(dst2.as_mut(), 4, 1, src2.as_ref(), 2, 1).unwrap();
        assert_eq!(
            dst2.to_cpu_vec_f32().unwrap(),
            vec![0.0, 1.5, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0]
        );
    }

    /// A launch may opt into more than the 48 KB default dynamic shared memory
    /// via cuFuncSetAttribute; this exercises the opt-in with a 64 KB kernel.
    #[test]
    fn test_cuda_dynamic_shared_memory_over_48k() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        const SRC: &str = r#"
extern "C" __global__ void grim_lds_probe(float* out) {
    extern __shared__ float s[];
    int t = threadIdx.x;
    s[t] = (float)t;
    __syncthreads();
    out[t] = s[(blockDim.x - 1) - t];
}
"#;
        let module = crate::device::jit_cache::compile_and_load_kernel(SRC, dev.ordinal).unwrap();
        let name = std::ffi::CString::new("grim_lds_probe").unwrap();
        let mut func: crate::device::handles::CUfunction = std::ptr::null_mut();
        let res = unsafe {
            crate::device::handles::cuModuleGetFunction(&mut func, module, name.as_ptr())
        };
        assert_eq!(res, 0, "cuModuleGetFunction(grim_lds_probe) failed: {res}");

        const LDS_BYTES: usize = 64 * 1024; // > 48 KB static cap
        dev.set_max_dynamic_shared_mem(func, LDS_BYTES).unwrap();

        let n = 256usize;
        let out = dev.zeros(&Shape::new(vec![n]), DType::F32).unwrap();
        let out_storage = out
            .as_any()
            .downcast_ref::<crate::memory::storage::CudaStorage>()
            .unwrap();
        let mut out_ptr = out_storage.device_ptr.unwrap() as *mut std::ffi::c_void;
        let mut args = [&mut out_ptr as *mut *mut std::ffi::c_void as *mut std::ffi::c_void];
        let res = unsafe {
            crate::device::handles::cuLaunchKernel(
                func,
                1, 1, 1,
                n as u32, 1, 1,
                LDS_BYTES as u32,
                dev.stream(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(res, 0, "cuLaunchKernel with 64 KB LDS failed: {res}");
        unsafe { crate::device::handles::cudaDeviceSynchronize() };

        let host = out.to_cpu_vec_f32().unwrap();
        for t in 0..n {
            assert_eq!(host[t], (n - 1 - t) as f32, "LDS roundtrip mismatch at {t}");
        }
    }

    /// Deterministic pseudo-random f32 values in [-1, 1) for parity tests.
    fn pseudo_random(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect()
    }

    fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: got {a}, want {e} (|diff| = {} > {tol})",
                (a - e).abs()
            );
        }
    }

    /// `row_scale` multiplies each row of `[rows, cols]` by its `scale[r]`.
    #[test]
    fn test_cuda_row_scale_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (rows, cols) = (3usize, 5usize);
        let x_data = pseudo_random(0x1234, rows * cols);
        let scale_data = pseudo_random(0x5678, rows);
        let x = dev
            .from_cpu(&x_data, &Shape::new(vec![rows, cols]), DType::F32)
            .unwrap();
        let scale = dev
            .from_cpu(&scale_data, &Shape::new(vec![rows]), DType::F32)
            .unwrap();

        let out_shape = Shape::new(vec![rows, cols]);
        let (out, h) = dev
            .row_scale(x.as_ref(), scale.as_ref(), rows, cols, &out_shape)
            .unwrap();
        h.synchronize().unwrap();

        let got = out.to_cpu_vec_f32().unwrap();
        let mut want = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                want[r * cols + c] = x_data[r * cols + c] * scale_data[r];
            }
        }
        assert_close("row_scale", &got, &want, 1e-6);
    }

    /// `add_scalar` is out = x + s.
    #[test]
    fn test_cuda_add_scalar_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 17usize;
        let scalar = 1.25f32;
        let x_data = pseudo_random(0xABCD, n);
        let shape = Shape::new(vec![n]);
        let x = dev.from_cpu(&x_data, &shape, DType::F32).unwrap();

        let (out, h) = dev.add_scalar(x.as_ref(), scalar, &shape).unwrap();
        h.synchronize().unwrap();

        let got = out.to_cpu_vec_f32().unwrap();
        let want: Vec<f32> = x_data.iter().map(|v| v + scalar).collect();
        assert_close("add_scalar", &got, &want, 1e-6);
    }

    /// `sub_scalar` is out = x - s (composed as add(-s)).
    #[test]
    fn test_cuda_sub_scalar_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 17usize;
        let scalar = 0.75f32;
        let x_data = pseudo_random(0xBEEF, n);
        let shape = Shape::new(vec![n]);
        let x = dev.from_cpu(&x_data, &shape, DType::F32).unwrap();

        let (out, h) = dev.sub_scalar(x.as_ref(), scalar, &shape).unwrap();
        h.synchronize().unwrap();

        let got = out.to_cpu_vec_f32().unwrap();
        let want: Vec<f32> = x_data.iter().map(|v| v - scalar).collect();
        assert_close("sub_scalar", &got, &want, 1e-6);
    }

    /// `broadcast_bias` replicates a `[out_dim]` row into `[batch, out_dim]`.
    #[test]
    fn test_cuda_broadcast_bias_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, out_dim) = (3usize, 4usize);
        let bias_data = vec![0.1f32, -0.2, 0.3, 0.4];
        let bias = dev
            .from_cpu(&bias_data, &Shape::new(vec![out_dim]), DType::F32)
            .unwrap();

        let out_shape = Shape::new(vec![batch, out_dim]);
        let (out, h) = dev
            .broadcast_bias(bias.as_ref(), batch, out_dim, &out_shape)
            .unwrap();
        h.synchronize().unwrap();

        let got = out.to_cpu_vec_f32().unwrap();
        let mut want = Vec::with_capacity(batch * out_dim);
        for _ in 0..batch {
            want.extend_from_slice(&bias_data);
        }
        assert_close("broadcast_bias", &got, &want, 1e-6);
    }

    /// `scale_bias_epilogue` applies out = out * a_scale[i] * b_scale[j] + bias[j]
    /// in place, and skips every optional term when it is None.
    #[test]
    fn test_cuda_scale_bias_epilogue_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, out_dim) = (4usize, 5usize);
        let gemm_out = pseudo_random(0x5EED, batch * out_dim);
        let a_scale = pseudo_random(0xA1, batch);
        let b_scale = pseudo_random(0xB2, out_dim);
        let bias = pseudo_random(0xC3, out_dim);

        let out_shape = Shape::new(vec![batch, out_dim]);
        let out_storage = dev.from_cpu(&gemm_out, &out_shape, DType::F32).unwrap();
        let a_storage = dev
            .from_cpu(&a_scale, &Shape::new(vec![batch]), DType::F32)
            .unwrap();
        let b_storage = dev
            .from_cpu(&b_scale, &Shape::new(vec![out_dim]), DType::F32)
            .unwrap();
        let bias_storage = dev
            .from_cpu(&bias, &Shape::new(vec![out_dim]), DType::F32)
            .unwrap();

        // Independent CPU reference, same term order as the kernel contract.
        let mut want = gemm_out.clone();
        for i in 0..batch {
            for j in 0..out_dim {
                let idx = i * out_dim + j;
                want[idx] = gemm_out[idx] * a_scale[i] * b_scale[j] + bias[j];
            }
        }

        let h = dev
            .scale_bias_epilogue(
                out_storage.as_ref(),
                Some(a_storage.as_ref()),
                Some(b_storage.as_ref()),
                Some(bias_storage.as_ref()),
                batch,
                out_dim,
            )
            .unwrap();
        h.synchronize().unwrap();
        let got = out_storage.to_cpu_vec_f32().unwrap();
        assert_close("scale_bias_epilogue(all)", &got, &want, 1e-5);

        // All-optional terms absent: NULL kernel args must leave the buffer as-is.
        let h = dev
            .scale_bias_epilogue(out_storage.as_ref(), None, None, None, batch, out_dim)
            .unwrap();
        h.synchronize().unwrap();
        let got_none = out_storage.to_cpu_vec_f32().unwrap();
        assert_close("scale_bias_epilogue(none)", &got_none, &want, 1e-5);
    }

    /// Fused AdamW: p -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * p), with
    /// m and v updated in place before the parameter step.
    #[test]
    fn test_cuda_fused_adamw_step_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 16usize;
        let shape = Shape::new(vec![n]);
        let p_data = pseudo_random(0x11, n);
        let g_data = pseudo_random(0x22, n);
        let m_data = pseudo_random(0x33, n);
        let v_data: Vec<f32> = pseudo_random(0x44, n).iter().map(|v| v.abs() + 0.1).collect();

        let (lr, beta1, beta2, eps, wd, bc1, bc2) =
            (1e-2f32, 0.9f32, 0.999f32, 1e-8f32, 1e-2f32, 0.1f32, 0.001f32);

        let p = dev.from_cpu(&p_data, &shape, DType::F32).unwrap();
        let g = dev.from_cpu(&g_data, &shape, DType::F32).unwrap();
        let m = dev.from_cpu(&m_data, &shape, DType::F32).unwrap();
        let v = dev.from_cpu(&v_data, &shape, DType::F32).unwrap();

        let h = dev
            .fused_adamw_step(
                p.as_ref(), g.as_ref(), m.as_ref(), v.as_ref(),
                lr, beta1, beta2, eps, wd, bc1, bc2, n,
            )
            .unwrap();
        h.synchronize().unwrap();

        // Independent f64 CPU reference.
        let mut want_p = Vec::with_capacity(n);
        let mut want_m = Vec::with_capacity(n);
        let mut want_v = Vec::with_capacity(n);
        for i in 0..n {
            let grad = g_data[i] as f64;
            let m_new = beta1 as f64 * m_data[i] as f64 + (1.0 - beta1 as f64) * grad;
            let v_new = beta2 as f64 * v_data[i] as f64 + (1.0 - beta2 as f64) * grad * grad;
            let m_hat = m_new / bc1 as f64;
            let v_hat = v_new / bc2 as f64;
            let p_new = p_data[i] as f64
                - lr as f64 * ((m_hat / (v_hat.sqrt() + eps as f64)) + wd as f64 * p_data[i] as f64);
            want_p.push(p_new as f32);
            want_m.push(m_new as f32);
            want_v.push(v_new as f32);
        }

        assert_close("adamw p", &p.to_cpu_vec_f32().unwrap(), &want_p, 1e-5);
        assert_close("adamw m", &m.to_cpu_vec_f32().unwrap(), &want_m, 1e-6);
        assert_close("adamw v", &v.to_cpu_vec_f32().unwrap(), &want_v, 1e-6);
    }

    /// Fused Lion: sign(momentum update) step with a second-moment EMA update.
    #[test]
    fn test_cuda_fused_lion_step_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 16usize;
        let shape = Shape::new(vec![n]);
        let p_data = pseudo_random(0x55, n);
        let g_data = pseudo_random(0x66, n);
        let exp_data = pseudo_random(0x77, n);

        let (lr, beta1, beta2, wd) = (1e-2f32, 0.9f32, 0.99f32, 1e-2f32);

        let p = dev.from_cpu(&p_data, &shape, DType::F32).unwrap();
        let g = dev.from_cpu(&g_data, &shape, DType::F32).unwrap();
        let exp_avg = dev.from_cpu(&exp_data, &shape, DType::F32).unwrap();

        let h = dev
            .fused_lion_step(p.as_ref(), g.as_ref(), exp_avg.as_ref(), lr, beta1, beta2, wd, n)
            .unwrap();
        h.synchronize().unwrap();

        let mut want_p = Vec::with_capacity(n);
        let mut want_exp = Vec::with_capacity(n);
        for i in 0..n {
            let grad = g_data[i] as f64;
            let exp = exp_data[i] as f64;
            let update = beta1 as f64 * exp + (1.0 - beta1 as f64) * grad;
            let sign = if update > 0.0 { 1.0 } else if update < 0.0 { -1.0 } else { 0.0 };
            let exp_new = beta2 as f64 * exp + (1.0 - beta2 as f64) * grad;
            let p_new = p_data[i] as f64 - lr as f64 * (sign + wd as f64 * p_data[i] as f64);
            want_p.push(p_new as f32);
            want_exp.push(exp_new as f32);
        }

        assert_close("lion p", &p.to_cpu_vec_f32().unwrap(), &want_p, 1e-5);
        assert_close("lion exp_avg", &exp_avg.to_cpu_vec_f32().unwrap(), &want_exp, 1e-6);
    }

    /// Fused M-Adam: AdamW step whose update is damped by
    /// 1 / (1 + gamma * |g| / (sqrt(v_hat) + eps)).
    #[test]
    fn test_cuda_fused_madam_step_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let n = 16usize;
        let shape = Shape::new(vec![n]);
        let p_data = pseudo_random(0x88, n);
        let g_data = pseudo_random(0x99, n);
        let m_data = pseudo_random(0xAA, n);
        let v_data: Vec<f32> = pseudo_random(0xBB, n).iter().map(|v| v.abs() + 0.1).collect();

        let (lr, beta1, beta2, eps, gamma, wd, bc1, bc2) = (
            1e-2f32, 0.9f32, 0.999f32, 1e-8f32, 0.5f32, 1e-2f32, 0.1f32, 0.001f32,
        );

        let p = dev.from_cpu(&p_data, &shape, DType::F32).unwrap();
        let g = dev.from_cpu(&g_data, &shape, DType::F32).unwrap();
        let m = dev.from_cpu(&m_data, &shape, DType::F32).unwrap();
        let v = dev.from_cpu(&v_data, &shape, DType::F32).unwrap();

        let h = dev
            .fused_madam_step(
                p.as_ref(), g.as_ref(), m.as_ref(), v.as_ref(),
                lr, beta1, beta2, eps, gamma, wd, bc1, bc2, n,
            )
            .unwrap();
        h.synchronize().unwrap();

        let mut want_p = Vec::with_capacity(n);
        let mut want_m = Vec::with_capacity(n);
        let mut want_v = Vec::with_capacity(n);
        for i in 0..n {
            let grad = g_data[i] as f64;
            let m_new = beta1 as f64 * m_data[i] as f64 + (1.0 - beta1 as f64) * grad;
            let v_new = beta2 as f64 * v_data[i] as f64 + (1.0 - beta2 as f64) * grad * grad;
            let m_hat = m_new / bc1 as f64;
            let v_hat = v_new / bc2 as f64;
            let denom = v_hat.sqrt() + eps as f64;
            let mult = 1.0 / (1.0 + gamma as f64 * (grad.abs() / denom));
            let p_new = p_data[i] as f64
                - lr as f64 * ((m_hat / denom) * mult + wd as f64 * p_data[i] as f64);
            want_p.push(p_new as f32);
            want_m.push(m_new as f32);
            want_v.push(v_new as f32);
        }

        assert_close("madam p", &p.to_cpu_vec_f32().unwrap(), &want_p, 1e-5);
        assert_close("madam m", &m.to_cpu_vec_f32().unwrap(), &want_m, 1e-6);
        assert_close("madam v", &v.to_cpu_vec_f32().unwrap(), &want_v, 1e-6);
    }

    /// `transpose_2d` is a pure permutation: square, non-square, odd, tall,
    /// wide and multi-tile shapes must all be bit-exact against the CPU
    /// reference. A mis-sized input is rejected.
    #[test]
    fn test_cuda_transpose_2d_parity() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let shapes = [
            (4usize, 4usize),
            (3, 7),
            (7, 3),
            (33, 2),
            (2, 33),
            (1, 9),
            (9, 1),
            (35, 67),
        ];
        for (rows, cols) in shapes {
            let data = pseudo_random((rows * 131 + cols) as u64, rows * cols);
            let x = dev
                .from_cpu(&data, &Shape::new(vec![rows, cols]), DType::F32)
                .unwrap();
            let out_shape = Shape::new(vec![cols, rows]);
            let (out, h) = dev
                .transpose_2d(x.as_ref(), rows, cols, &out_shape)
                .unwrap();
            h.synchronize().unwrap();
            let got = out.to_cpu_vec_f32().unwrap();

            let mut want = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    want[c * rows + r] = data[r * cols + c];
                }
            }
            assert_eq!(got, want, "transpose_2d [{rows}, {cols}]");
        }

        // The element count must match rows*cols.
        let x = dev
            .from_cpu(&[1.0f32, 2.0, 3.0], &Shape::new(vec![3]), DType::F32)
            .unwrap();
        assert!(
            dev.transpose_2d(x.as_ref(), 2, 2, &Shape::new(vec![2, 2]))
                .is_err(),
            "transpose_2d must reject a mismatched element count"
        );
    }

    /// In-place RMSNorm writes the same values the out-of-place kernel returns,
    /// for single-row, multi-row and non-block-aligned row widths.
    #[test]
    fn test_cuda_rms_norm_inplace_matches_out_of_place() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        for (rows, row_len) in [(1usize, 1usize), (3, 5), (2, 128), (4, 300), (2, 1024)] {
            let shape = Shape::new(vec![rows, row_len]);
            let data = pseudo_random((rows * 61 + row_len) as u64, rows * row_len);
            let w: Vec<f32> = pseudo_random(0xFEED, row_len)
                .iter()
                .map(|v| 1.0 + 0.5 * v)
                .collect();
            let x = dev.from_cpu(&data, &shape, DType::F32).unwrap();
            let weight = dev
                .from_cpu(&w, &Shape::new(vec![row_len]), DType::F32)
                .unwrap();

            let (expected_storage, h) =
                dev.rms_norm(x.as_ref(), weight.as_ref(), 1e-5, &shape).unwrap();
            h.synchronize().unwrap();
            let expected = expected_storage.to_cpu_vec_f32().unwrap();

            let h = dev
                .rms_norm_inplace(x.as_ref(), weight.as_ref(), 1e-5, &shape)
                .unwrap();
            h.synchronize().unwrap();
            let got = x.to_cpu_vec_f32().unwrap();

            assert_close(
                &format!("rms_norm_inplace [{rows}, {row_len}]"),
                &got,
                &expected,
                1e-4,
            );
        }
    }

    /// `matmul_with_solution` is the documented CUDA alias of `matmul`:
    /// cuBLAS has no rocBLAS-style solution index, so the hint is ignored and
    /// the result is identical.
    #[test]
    fn test_cuda_matmul_with_solution_matches_matmul() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (m, n, k) = (3usize, 5usize, 4usize);
        let a_data = pseudo_random(0xAA, m * k);
        let b_data = pseudo_random(0xBB, n * k);
        let a = dev
            .from_cpu(&a_data, &Shape::new(vec![m, k]), DType::F32)
            .unwrap();
        let b = dev
            .from_cpu(&b_data, &Shape::new(vec![n, k]), DType::F32)
            .unwrap();
        let out_shape = Shape::new(vec![m, n]);

        let (plain, h) = dev.matmul(a.as_ref(), b.as_ref(), &out_shape).unwrap();
        h.synchronize().unwrap();
        let (hinted, h) = dev
            .matmul_with_solution(a.as_ref(), b.as_ref(), &out_shape, 42)
            .unwrap();
        h.synchronize().unwrap();

        assert_eq!(
            plain.to_cpu_vec_f32().unwrap(),
            hinted.to_cpu_vec_f32().unwrap(),
            "matmul_with_solution must equal matmul on CUDA"
        );
    }

    /// Gather one packed embedding table through `embedding_packed` and compare
    /// against the CPU dequant of the same bytes plus a row gather. Also checks
    /// that an out-of-range token id and a non-block-aligned width are errors.
    fn check_embedding_packed_scheme(
        dev: &CudaDevice,
        label: &str,
        scheme: grim_tensor::dtype::KQuantScheme,
        quant: fn(&[f32]) -> grim_tensor::error::Result<Vec<u8>>,
        dequant: fn(&[u8], usize) -> grim_tensor::error::Result<Vec<f32>>,
    ) {
        let (rows, dim) = (3usize, 256usize);
        let table: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32) * 0.06).sin() * 0.45)
            .collect();
        let packed = quant(&table).unwrap_or_else(|e| panic!("{label}: quant failed: {e}"));
        let decoded =
            dequant(&packed, rows * dim).unwrap_or_else(|e| panic!("{label}: cpu dequant failed: {e}"));

        let weight = upload_packed(
            dev,
            &packed,
            &Shape::new(vec![rows, dim]),
            grim_tensor::dtype::Storage::KQuant(scheme),
        );
        let indices = [2u32, 0, 1, 2, 0];
        let out_shape = Shape::new(vec![indices.len(), dim]);
        let (out, h) = dev
            .embedding_packed(weight.as_ref(), &indices, &out_shape, dim)
            .unwrap_or_else(|e| panic!("{label}: embedding_packed failed: {e}"));
        h.synchronize().unwrap();
        let got = out.to_cpu_vec_f32().unwrap();

        let mut want = Vec::with_capacity(indices.len() * dim);
        for &t in &indices {
            let start = t as usize * dim;
            want.extend_from_slice(&decoded[start..start + dim]);
        }
        assert_dequant_close(&format!("embedding_packed {label}"), &got, &want);

        // An out-of-range token id is rejected before it can index past the table.
        assert!(
            dev.embedding_packed(
                weight.as_ref(),
                &[rows as u32],
                &Shape::new(vec![1, dim]),
                dim
            )
            .is_err(),
            "{label}: out-of-range token id must be rejected"
        );
        // A width that is not a whole number of super-blocks is rejected.
        assert!(
            dev.embedding_packed(
                weight.as_ref(),
                &[0u32],
                &Shape::new(vec![1, dim - 1]),
                dim - 1
            )
            .is_err(),
            "{label}: non-block-aligned dim must be rejected"
        );
    }

    /// `embedding_packed` decodes every K-quant scheme the device can
    /// dequantize, gathering only the selected rows.
    #[test]
    fn test_cuda_embedding_packed_k_quant_schemes() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        use grim_tensor::dtype::KQuantScheme;
        check_embedding_packed_scheme(
            &dev, "q4k", KQuantScheme::Q4K,
            grim_quant::quant_q4k, grim_quant::dequant_q4k,
        );
        check_embedding_packed_scheme(
            &dev, "q5k", KQuantScheme::Q5K,
            grim_quant::quant_q5k, grim_quant::dequant_q5k,
        );
        check_embedding_packed_scheme(
            &dev, "q6k", KQuantScheme::Q6K,
            grim_quant::quant_q6k, grim_quant::dequant_q6k,
        );
        check_embedding_packed_scheme(
            &dev, "q8_0", KQuantScheme::Q80,
            grim_quant::quant_q80, grim_quant::dequant_q80,
        );
    }

    /// `embedding_packed` for every IQ scheme with a CUDA dequant kernel.
    #[test]
    fn test_cuda_embedding_packed_iq_schemes() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        use grim_tensor::dtype::KQuantScheme;
        check_embedding_packed_scheme(
            &dev, "iq2xxs", KQuantScheme::IQ2XXS,
            grim_quant::quant_iq2xxs, grim_quant::dequant_iq2xxs,
        );
        check_embedding_packed_scheme(
            &dev, "iq2xs", KQuantScheme::IQ2XS,
            grim_quant::quant_iq2xs, grim_quant::dequant_iq2xs,
        );
        check_embedding_packed_scheme(
            &dev, "iq2s", KQuantScheme::IQ2S,
            grim_quant::quant_iq2s, grim_quant::dequant_iq2s,
        );
        check_embedding_packed_scheme(
            &dev, "iq3xxs", KQuantScheme::IQ3XXS,
            grim_quant::quant_iq3xxs, grim_quant::dequant_iq3xxs,
        );
        check_embedding_packed_scheme(
            &dev, "iq3s", KQuantScheme::IQ3S,
            grim_quant::quant_iq3s, grim_quant::dequant_iq3s,
        );
        check_embedding_packed_scheme(
            &dev, "iq4nl", KQuantScheme::IQ4NL,
            grim_quant::quant_iq4nl, grim_quant::dequant_iq4nl,
        );
        check_embedding_packed_scheme(
            &dev, "iq4xs", KQuantScheme::IQ4XS,
            grim_quant::quant_iq4xs, grim_quant::dequant_iq4xs,
        );
    }

    /// The `BackendDevice` declaration must agree with the probed `CudaCaps`
    /// on the real device: arch string, dtype surface, FP8 gating, and the
    /// `wgmma` / block-scaled MXFP8 exclusions.
    #[test]
    fn capability_declaration_matches_probed_device() {
        use crate::caps::ALL_QUANT_FORMATS;
        use grim_tensor::{ArithType, BackendDevice, OpCapability, QuantFormat};

        let Some(dev) = dequant_test_device() else {
            return;
        };
        let caps = dev.caps();
        let declared = dev.capabilities();
        assert!(!declared.is_unknown(), "capabilities() must be declared");

        // Arch string comes straight from the probe.
        assert_eq!(dev.gpu_target_str(), caps.arch_str());
        assert_eq!(
            dev.gpu_target_str(),
            format!("sm_{}{}", caps.compute_major, caps.compute_minor)
        );

        // F32/F16/BF16 are declared as the arithmetic surface.
        assert_eq!(
            caps.supported_arith_dtypes(),
            &[ArithType::F32, ArithType::F16, ArithType::BF16]
        );

        // Quant formats are declared exactly when the hardware probe accepts
        // them; this is what keeps FP8 off pre-Ada devices.
        for fmt in ALL_QUANT_FORMATS {
            assert_eq!(
                declared.supports(OpCapability::QuantGemm(*fmt)),
                caps.supports_quant_format(*fmt),
                "QuantGemm({fmt:?}) declaration disagrees with CudaCaps"
            );
        }
        assert_eq!(
            declared.supports(OpCapability::QuantGemm(QuantFormat::Fp8)),
            caps.supports_fp8_native(),
            "FP8 is declared iff the device has native FP8 mma.sync"
        );

        // The RTX 4070 is sm_89: Ada FP8 mma.sync yes, Hopper wgmma and
        // Blackwell block-scaled MXFP8 no.
        if (caps.compute_major, caps.compute_minor) == (8, 9) {
            assert_eq!(dev.gpu_target_str(), "sm_89");
            assert!(caps.supports_fp8_native());
            assert!(declared.supports(OpCapability::QuantGemm(QuantFormat::Fp8)));
            assert!(!caps.supports_wgmma());
            assert!(!caps.supports_block_scaled_mxfp8());
        }
    }

    /// CM-1: the vectorized elementwise kernels must cover every element for
    /// float4-multiple lengths, tail lengths (n % 4 != 0), and n < 4, and stay
    /// correct when launched over n threads instead of ceil(n/4).
    #[test]
    fn test_cuda_elementwise_vectorized_lengths() {
        let Some(dev) = dequant_test_device() else {
            return;
        };
        for n in [1usize, 2, 3, 7, 1000, 1001, 1024] {
            let shape = Shape::new(vec![n]);
            let a_data = pseudo_random(0xADD5, n);
            let b_data = pseudo_random(0xBEE5, n);
            let a = dev.from_cpu(&a_data, &shape, DType::F32).unwrap();
            let b = dev.from_cpu(&b_data, &shape, DType::F32).unwrap();

            let (out, h) = dev.add(a.as_ref(), b.as_ref(), &shape).unwrap();
            h.synchronize().unwrap();
            let got_add = out.to_cpu_vec_f32().unwrap();
            let want_add: Vec<f32> = a_data.iter().zip(&b_data).map(|(x, y)| x + y).collect();
            // IEEE f32 addition is exactly rounded, so per element it is bitwise equal.
            assert_eq!(got_add, want_add, "add n={n}");

            let (out, h) = dev.silu_mul(a.as_ref(), b.as_ref(), &shape).unwrap();
            h.synchronize().unwrap();
            let got_silu = out.to_cpu_vec_f32().unwrap();
            let want_silu: Vec<f32> = a_data
                .iter()
                .zip(&b_data)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            assert_close("silu_mul", &got_silu, &want_silu, 1e-5);
        }

        // Same kernel launched over n threads (the graph-capture geometry):
        // the per-thread guard must still cover every element exactly once.
        let n = 1001usize;
        let shape = Shape::new(vec![n]);
        let a_data = pseudo_random(0x1234, n);
        let b_data = pseudo_random(0x5678, n);
        let a = dev.from_cpu(&a_data, &shape, DType::F32).unwrap();
        let b = dev.from_cpu(&b_data, &shape, DType::F32).unwrap();
        let out = dev.alloc_storage(&shape, DType::F32).unwrap();
        let func = dev.resolve_kernel(KernelId::ADD).unwrap();
        launch_rank1_into(
            &dev,
            func,
            KernelId::ADD,
            as_cuda_storage(a.as_ref()),
            as_cuda_storage(b.as_ref()),
            as_cuda_storage(out.as_ref()),
            n,
        );
        unsafe { crate::device::handles::cudaDeviceSynchronize() };
        let got = out.to_cpu_vec_f32().unwrap();
        let want: Vec<f32> = a_data.iter().zip(&b_data).map(|(x, y)| x + y).collect();
        assert_eq!(got, want, "add n={n} launched over n threads");

        // The remaining vectorized elementwise kernels are exactly rounded
        // per element, so at a tail length they must stay bitwise identical.
        let run = |res: (
            Box<dyn grim_tensor::BackendStorage>,
            Box<dyn grim_tensor::backend::ComputeHandle>,
        )| {
            let (storage, handle) = res;
            handle.synchronize().unwrap();
            storage.to_cpu_vec_f32().unwrap()
        };
        assert_eq!(
            run(dev.mul(a.as_ref(), b.as_ref(), &shape).unwrap()),
            a_data.iter().zip(&b_data).map(|(x, y)| x * y).collect::<Vec<_>>(),
            "mul n={n}"
        );
        assert_eq!(
            run(dev.sub(a.as_ref(), b.as_ref(), &shape).unwrap()),
            a_data.iter().zip(&b_data).map(|(x, y)| x - y).collect::<Vec<_>>(),
            "sub n={n}"
        );
        assert_eq!(
            run(dev.mul_scalar(a.as_ref(), 0.5, &shape).unwrap()),
            a_data.iter().map(|x| x * 0.5).collect::<Vec<_>>(),
            "mul_scalar n={n}"
        );
        assert_eq!(
            run(dev.add_scalar(a.as_ref(), -1.5, &shape).unwrap()),
            a_data.iter().map(|x| x + -1.5).collect::<Vec<_>>(),
            "add_scalar n={n}"
        );
        let pos: Vec<f32> = (0..n).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
        let p = dev.from_cpu(&pos, &shape, DType::F32).unwrap();
        assert_eq!(
            run(dev.sqrt(p.as_ref(), &shape).unwrap()),
            pos.iter().map(|x| x.sqrt()).collect::<Vec<_>>(),
            "sqrt n={n}"
        );
        assert_eq!(
            run(dev.recip(p.as_ref(), &shape).unwrap()),
            pos.iter().map(|x| 1.0 / x).collect::<Vec<_>>(),
            "recip n={n}"
        );
    }

    /// Non-quant paged decode attention must match the CPU paged reference
    /// (`CpuDevice::qkv_attention_paged`). A permuted block table makes the
    /// page indirection observable; the cases cover the plain path, a sliding
    /// window, a short sequence (one split), and the full 256-wide head.
    #[test]
    fn test_cuda_qkv_attention_paged_parity() {
        use grim_backend_cpu::{CpuDevice, CpuStorage};
        use grim_tensor::AttentionOps;

        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, heads, kv_heads) = (1usize, 4usize, 2usize);
        let (page_size, max_blocks) = (16usize, 48usize);
        let arena_rows = max_blocks * page_size;

        // Non-identity page map: logical page p lives in physical block
        // (p + 5) % max_blocks, so a kernel that ignored the table reads the
        // wrong KV rows.
        let block_of_page = |p: usize| (p + 5) % max_blocks;

        // Block table: (block_id, page_size) u32 pairs stored as f32 bits -
        // the layout both paged paths read.
        let mut table: Vec<f32> = Vec::new();
        for _ in 0..batch {
            for p in 0..max_blocks {
                table.push(f32::from_bits(block_of_page(p) as u32));
                table.push(f32::from_bits(page_size as u32));
            }
        }
        let table_shape = Shape::new(vec![table.len()]);
        let table_s = dev.from_cpu(&table, &table_shape, DType::F32).unwrap();
        let cpu = CpuDevice::new();
        let table_cpu = CpuStorage::new(table.clone(), table_shape, DType::F32);

        // head_dim 256 covers the full per-wave accumulator width; the
        // pre-split kernel only ever wrote dims 0..128.
        let cases: [(usize, usize, u32, Option<usize>); 4] = [
            (64, 700, 699, None),
            (64, 700, 699, Some(128)),
            (64, 200, 199, None),
            (256, 700, 699, None),
        ];
        for (head_dim, kv_seq_len, cache_offset, window) in cases {
            let kv_dim = kv_heads * head_dim;
            let q_data = pseudo_random(0x51, batch * heads * head_dim);
            let k_arena = pseudo_random(0x52, arena_rows * kv_dim);
            let v_arena = pseudo_random(0x53, arena_rows * kv_dim);

            let q_shape = Shape::new(vec![batch, heads, head_dim]);
            let arena_shape = Shape::new(vec![arena_rows, kv_dim]);
            let q_s = dev.from_cpu(&q_data, &q_shape, DType::F32).unwrap();
            let k_s = dev.from_cpu(&k_arena, &arena_shape, DType::F32).unwrap();
            let v_s = dev.from_cpu(&v_arena, &arena_shape, DType::F32).unwrap();
            let q_cpu = CpuStorage::new(q_data.clone(), q_shape.clone(), DType::F32);
            let k_cpu = CpuStorage::new(k_arena.clone(), arena_shape.clone(), DType::F32);
            let v_cpu = CpuStorage::new(v_arena.clone(), arena_shape, DType::F32);

            let out_shape = Shape::new(vec![batch, heads, head_dim]);
            let (out, h) = dev
                .qkv_attention_paged(
                    q_s.as_ref(),
                    table_s.as_ref(),
                    k_s.as_ref(),
                    v_s.as_ref(),
                    kv_heads,
                    max_blocks,
                    page_size,
                    kv_seq_len,
                    cache_offset,
                    window,
                    &out_shape,
                )
                .unwrap();
            h.synchronize().unwrap();
            let got = out.to_cpu_vec_f32().unwrap();

            let (want_st, _) = cpu
                .qkv_attention_paged(
                    &q_cpu,
                    &table_cpu,
                    &k_cpu,
                    &v_cpu,
                    kv_heads,
                    max_blocks,
                    page_size,
                    kv_seq_len,
                    cache_offset,
                    window,
                    &out_shape,
                )
                .unwrap();
            let want = want_st.to_cpu_vec_f32().unwrap();
            assert_close(
                &format!(
                    "qkv_attention_paged(hd={head_dim}, kv={kv_seq_len}, window={window:?})"
                ),
                &got,
                &want,
                1e-4,
            );
        }
    }

    /// Split-K determinism: a decode row's bits must not depend on how its KV
    /// range is split across blocks. Tokens past 512 are neutral (K so negative
    /// that their softmax weight underflows to exactly zero, V zero), so the
    /// 2048-token run - which forces several splits - must reproduce the
    /// 512-token single-split run bitwise, and repeated runs must agree with
    /// each other bitwise.
    #[test]
    fn test_cuda_qkv_attention_paged_split_determinism() {
        use grim_tensor::AttentionOps;

        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (heads, kv_heads, head_dim) = (1usize, 1usize, 32usize);
        let (page_size, max_blocks) = (16usize, 128usize);
        let arena_rows = max_blocks * page_size;
        let real_tokens = 512usize;
        let kv_dim = kv_heads * head_dim;

        // q strictly positive, so K = -1000 puts every padded score far below
        // the real running max and exp(score - max) underflows to exactly 0.
        let q_data: Vec<f32> = pseudo_random(0x61, heads * head_dim)
            .iter()
            .map(|x| 0.5 + x.abs())
            .collect();
        let mut k_arena = pseudo_random(0x62, arena_rows * kv_dim);
        let mut v_arena = pseudo_random(0x63, arena_rows * kv_dim);
        for row in real_tokens..arena_rows {
            for d in 0..kv_dim {
                k_arena[row * kv_dim + d] = -1000.0;
                v_arena[row * kv_dim + d] = 0.0;
            }
        }

        // Identity block table, (block_id, page_size) u32 pairs as f32 bits.
        let mut table: Vec<f32> = Vec::new();
        for p in 0..max_blocks {
            table.push(f32::from_bits(p as u32));
            table.push(f32::from_bits(page_size as u32));
        }

        let out_shape = Shape::new(vec![1, heads, head_dim]);
        let q_s = dev.from_cpu(&q_data, &out_shape, DType::F32).unwrap();
        let table_s = dev
            .from_cpu(&table, &Shape::new(vec![table.len()]), DType::F32)
            .unwrap();
        let arena_shape = Shape::new(vec![arena_rows, kv_dim]);
        let k_s = dev.from_cpu(&k_arena, &arena_shape, DType::F32).unwrap();
        let v_s = dev.from_cpu(&v_arena, &arena_shape, DType::F32).unwrap();

        let run = |kv_seq_len: usize, cache_offset: u32| -> Vec<f32> {
            let (out, h) = dev
                .qkv_attention_paged(
                    q_s.as_ref(),
                    table_s.as_ref(),
                    k_s.as_ref(),
                    v_s.as_ref(),
                    kv_heads,
                    max_blocks,
                    page_size,
                    kv_seq_len,
                    cache_offset,
                    None,
                    &out_shape,
                )
                .unwrap();
            h.synchronize().unwrap();
            out.to_cpu_vec_f32().unwrap()
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        let single = run(real_tokens, (real_tokens - 1) as u32);
        let split_a = run(arena_rows, (arena_rows - 1) as u32);
        let split_b = run(arena_rows, (arena_rows - 1) as u32);
        assert_eq!(
            bits(&split_a),
            bits(&split_b),
            "two identical multi-split runs must agree bitwise"
        );
        assert_eq!(
            bits(&split_a),
            bits(&single),
            "a multi-split row must reproduce the single-split row bitwise when \
             the extra splits are neutral"
        );
    }

    fn free_vram_bytes() -> u64 {
        vram_info(0).expect("vram_info for device 0").0
    }

    /// Serializes the tests that observe the process-global block pool through
    /// free-VRAM readings, so they cannot see each other's cached blocks.
    fn pool_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static POOL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        POOL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// CM-13: a freed CudaStorage block must be reused by the next same-size
    /// allocation instead of round-tripping through cudaMalloc/cudaFree.
    /// Measured through free VRAM: after the drop, allocating the same size
    /// again must not take another full block from the driver.
    #[test]
    fn test_cuda_allocator_reuses_freed_block() {
        let Some(_dev) = dequant_test_device() else {
            return;
        };
        let _guard = pool_test_lock();
        const ALLOC_BYTES: usize = 256 << 20;
        // Noise from the rest of the suite (tests run in parallel) stays well
        // under half a block; a fresh cudaMalloc would take the whole block.
        const TOLERANCE: u64 = 128 << 20;

        let shape = Shape::new(vec![ALLOC_BYTES / 4]);
        let first = CudaStorage::alloc_gpu(&shape, DType::F32, 0).unwrap();
        drop(first);
        let free_after_drop = free_vram_bytes();

        let second = CudaStorage::alloc_gpu(&shape, DType::F32, 0).unwrap();
        let free_after_realloc = free_vram_bytes();
        drop(second);

        let consumed = free_after_drop.saturating_sub(free_after_realloc);
        assert!(
            consumed < TOLERANCE,
            "second {ALLOC_BYTES}-byte allocation consumed {consumed} more bytes of VRAM; \
             the dropped block was not reused"
        );
        trim_device_cache();
    }

    /// CM-13: a dropped storage stays cached, and `trim_device_cache` hands
    /// the block back to the driver.
    #[test]
    fn test_cuda_pool_trim_releases_memory() {
        let Some(_dev) = dequant_test_device() else {
            return;
        };
        let _guard = pool_test_lock();
        const ALLOC_BYTES: usize = 256 << 20;
        const TOLERANCE: u64 = 128 << 20;

        trim_device_cache();
        let baseline = free_vram_bytes();
        let shape = Shape::new(vec![ALLOC_BYTES / 4]);

        let storage = CudaStorage::alloc_gpu(&shape, DType::F32, 0).unwrap();
        drop(storage);
        let pooled = free_vram_bytes();
        assert!(
            baseline.saturating_sub(pooled) + TOLERANCE >= ALLOC_BYTES as u64,
            "dropped storage must stay cached: free VRAM fell by only {} bytes",
            baseline.saturating_sub(pooled)
        );

        trim_device_cache();
        let trimmed = free_vram_bytes();
        assert!(
            trimmed + TOLERANCE >= baseline,
            "trim must return the cached block: free VRAM {trimmed} vs baseline {baseline}"
        );
    }

    /// CM-13: the cache is capped, so 100 alloc/free cycles of distinct sizes
    /// cannot hoard VRAM beyond `MAX_CACHED_BYTES_PER_ORDINAL`.
    #[test]
    fn test_cuda_pool_bounded_across_cycles() {
        let Some(_dev) = dequant_test_device() else {
            return;
        };
        let _guard = pool_test_lock();
        const MAX: usize = MAX_CACHED_BYTES_PER_ORDINAL;
        const TOLERANCE: u64 = 128 << 20;

        trim_device_cache();
        let baseline = free_vram_bytes();

        for i in 0..100 {
            // Distinct sizes: every cycle is a new size class, so without
            // eviction the cache would grow past the cap.
            let bytes = (64 << 20) + (i + 1) * 4096;
            let shape = Shape::new(vec![bytes / 4]);
            let storage = CudaStorage::alloc_gpu(&shape, DType::F32, 0).unwrap();
            drop(storage);
        }

        let cached = pooled_bytes(0);
        assert!(
            cached > 0,
            "pool holds nothing after 100 freed blocks - the cache is not engaged"
        );
        assert!(cached <= MAX, "pool holds {cached} bytes, cap is {MAX}");

        let after = free_vram_bytes();
        assert!(
            baseline.saturating_sub(after) <= MAX as u64 + TOLERANCE,
            "100 cycles consumed {} bytes, more than the {MAX}-byte cap",
            baseline.saturating_sub(after)
        );
        trim_device_cache();
    }

    /// CM-13: cached blocks are keyed by device ordinal - a block freed on
    /// GPU 0 is never handed to an allocation on GPU 1.
    #[test]
    #[ignore = "requires at least two CUDA devices to observe cross-ordinal reuse"]
    fn test_cuda_pool_is_per_ordinal() {
        let Ok(devices) = CudaDevice::probe() else {
            return;
        };
        if devices.len() < 2 {
            return;
        }
        let _guard = pool_test_lock();
        const ALLOC_BYTES: usize = 16 << 20;

        trim_device_cache();
        let shape = Shape::new(vec![ALLOC_BYTES / 4]);
        let first = CudaStorage::alloc_gpu(&shape, DType::F32, 0).unwrap();
        let first_ptr = first.device_ptr().expect("first allocation");
        drop(first);

        let second = CudaStorage::alloc_gpu(&shape, DType::F32, 1).unwrap();
        let second_ptr = second.device_ptr().expect("second allocation");
        assert_ne!(
            second_ptr, first_ptr,
            "a block pooled for GPU 0 must not be reused on GPU 1"
        );
        assert!(
            pooled_bytes(0) >= ALLOC_BYTES,
            "GPU 0's block must stay pooled while GPU 1 allocates"
        );
        drop(second);
        trim_device_cache();
    }

    // ── CM-12: packed-KV decode attention (dp4a score dot) ───────────────

    fn packed_u8_dtype() -> DType {
        DType {
            arith: grim_tensor::dtype::ArithType::U8,
            storage: grim_tensor::dtype::Storage::Native,
        }
    }

    /// Naive GQA attention in f64 over host-dequantized K/V. `abs_step`
    /// advances the absolute query position per query row (1 for the dense
    /// prefill contract, 0 for the paged decode contract).
    #[allow(clippy::too_many_arguments)]
    fn naive_attention_ref(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        steps: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv_len: usize,
        cache_offset: usize,
        abs_step: usize,
    ) -> Vec<f32> {
        let scale = 1.0 / (head_dim as f64).sqrt();
        let group = heads / kv_heads;
        let mut out = vec![0.0f32; steps * heads * head_dim];
        for t in 0..steps {
            let abs_i = cache_offset + t * abs_step;
            let hi = (abs_i + 1).min(kv_len);
            for h in 0..heads {
                let kvh = h / group;
                let scores: Vec<f64> = (0..hi)
                    .map(|j| {
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += q[(t * heads + h) * head_dim + d] as f64
                                * k[(j * kv_heads + kvh) * head_dim + d] as f64;
                        }
                        dot * scale
                    })
                    .collect();
                if scores.is_empty() {
                    continue; // the kernel leaves an empty range zeroed
                }
                let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for (j, e) in exps.iter().enumerate() {
                        acc += e / sum * v[(j * kv_heads + kvh) * head_dim + d] as f64;
                    }
                    out[(t * heads + h) * head_dim + d] = acc as f32;
                }
            }
        }
        out
    }

    /// Q8_0 block pack (34 B: f16 delta + 32 int8 codes) for a
    /// `[rows, kv_heads, head_dim]` tensor, plus an independent decode of
    /// the bytes it wrote (the layout `grim_kv_dequant_attention` reads).
    fn q8_0_pack(
        x: &[f32],
        rows: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> (Vec<u8>, Vec<f32>) {
        let blocks = head_dim.div_ceil(32);
        let row_bytes = blocks * 34;
        let n_rows = rows * kv_heads;
        assert_eq!(x.len(), n_rows * head_dim);
        let mut bytes = vec![0u8; n_rows * row_bytes];
        let mut deq = vec![0.0f32; x.len()];
        for r in 0..n_rows {
            for b in 0..blocks {
                let d0 = b * 32;
                let n = (head_dim - d0).min(32);
                let seg = &x[r * head_dim + d0..r * head_dim + d0 + n];
                let amax = seg.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let off = r * row_bytes + b * 34;
                // Store the delta as f16 and decode THAT back: the kernel
                // dequantizes with the stored block header, not with the f32
                // value it was rounded from.
                let bits = half::f16::from_f32(if amax > 0.0 { amax / 127.0 } else { 0.0 }).to_bits();
                bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                let delta = half::f16::from_bits(bits).to_f32();
                for e in 0..n {
                    let code = if delta > 0.0 {
                        (seg[e] / delta).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                    bytes[off + 2 + e] = code as u8;
                    deq[r * head_dim + d0 + e] = code as f32 * delta;
                }
            }
        }
        (bytes, deq)
    }

    /// CM-12: the paged-quant attention kernel dots the Int8 K codes directly
    /// (`__dp4a` on a two-plane int8 Q decomposition, scale applied once per
    /// 32-block) instead of dequantizing every element. A non-identity page
    /// map keeps the page indirection observable; the output must match the
    /// dequant-then-dot reference elementwise.
    #[test]
    fn test_cuda_qkv_attention_paged_quant_int8_dp4a_parity() {
        use grim_tensor::dtype::{ArithType, Storage as DTypeStorage};
        use grim_tensor::{AttentionOps, PagedKvQuantFormat};

        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (batch, heads, kv_heads) = (2usize, 4usize, 2usize);
        let (page_size, max_blocks) = (3usize, 7usize);
        let kv_seq_len = max_blocks * page_size; // every arena row is attended
        let cache_offset = (kv_seq_len - 1) as u32;
        let scale = 0.05f32;
        let block_of_page = [5usize, 2, 6, 0, 4, 1, 3];

        for head_dim in [64usize, 128, 256] {
            let kv_dim = kv_heads * head_dim;
            let arena_rows = max_blocks * page_size;
            let phys_row = |p: usize| block_of_page[p / page_size] * page_size + (p % page_size);

            let q = pseudo_random(0x31, batch * heads * head_dim);
            let k_arena = pseudo_random(0x32, arena_rows * kv_dim);
            let v_arena = pseudo_random(0x33, arena_rows * kv_dim);
            let quant = |x: &[f32]| -> (Vec<u8>, Vec<f32>) {
                let codes: Vec<u8> = x
                    .iter()
                    .map(|&v| ((v / scale).round().clamp(-128.0, 127.0) as i32 as i8) as u8)
                    .collect();
                let deq: Vec<f32> = codes.iter().map(|&c| (c as i8) as f32 * scale).collect();
                (codes, deq)
            };
            let (k_codes, k_deq) = quant(&k_arena);
            let (v_codes, v_deq) = quant(&v_arena);

            let mut table: Vec<u32> = Vec::new();
            for _ in 0..batch {
                for p in 0..max_blocks {
                    table.push(block_of_page[p] as u32);
                    table.push(page_size as u32);
                }
            }
            let table_bytes: Vec<u8> = table.iter().flat_map(|w| w.to_le_bytes()).collect();
            let table_s = dev
                .from_cpu_bytes(
                    &table_bytes,
                    &Shape::new(vec![table.len()]),
                    DType {
                        arith: ArithType::U32,
                        storage: DTypeStorage::Native,
                    },
                )
                .unwrap();
            let q_s = dev
                .from_cpu(&q, &Shape::new(vec![batch, heads, head_dim]), DType::F32)
                .unwrap();
            let k_s = dev
                .from_cpu_bytes(&k_codes, &Shape::new(vec![k_codes.len()]), packed_u8_dtype())
                .unwrap();
            let v_s = dev
                .from_cpu_bytes(&v_codes, &Shape::new(vec![v_codes.len()]), packed_u8_dtype())
                .unwrap();
            let out_shape = Shape::new(vec![batch, heads, head_dim]);
            let (out, _h) = dev
                .qkv_attention_paged_quant(
                    q_s.as_ref(),
                    table_s.as_ref(),
                    k_s.as_ref(),
                    v_s.as_ref(),
                    kv_heads,
                    max_blocks,
                    page_size,
                    kv_seq_len,
                    cache_offset,
                    &out_shape,
                    PagedKvQuantFormat::Int8,
                    scale,
                    scale,
                )
                .unwrap();
            let got = out.to_cpu_vec_f32().unwrap();

            // Logical row j reads physical row phys_row(j) of the arena.
            let mut k_log = vec![0.0f32; kv_seq_len * kv_dim];
            let mut v_log = vec![0.0f32; kv_seq_len * kv_dim];
            for j in 0..kv_seq_len {
                let src = phys_row(j) * kv_dim;
                k_log[j * kv_dim..(j + 1) * kv_dim].copy_from_slice(&k_deq[src..src + kv_dim]);
                v_log[j * kv_dim..(j + 1) * kv_dim].copy_from_slice(&v_deq[src..src + kv_dim]);
            }
            let want = naive_attention_ref(
                &q,
                &k_log,
                &v_log,
                batch,
                heads,
                kv_heads,
                head_dim,
                kv_seq_len,
                cache_offset as usize,
                0,
            );
            assert_close(
                &format!("paged_quant_int8_dp4a(hd={head_dim})"),
                &got,
                &want,
                1e-4,
            );
        }
    }

    /// CM-12: the fused KV-dequant attention kernel's Q8_0 K arm dots the
    /// packed int8 codes (`__dp4a`, two-plane Q, f16 block delta applied once
    /// per 32-block) instead of dequantizing every element. V keeps the
    /// dequant-on-read accumulation. Matches the host dequant reference.
    #[test]
    fn test_cuda_kv_dequant_attention_q8_0_dp4a_parity() {
        use grim_tensor::AttentionOps;

        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (steps, heads, kv_heads) = (2usize, 4usize, 2usize);
        let kv_len = 17usize;
        let cache_offset = 9u32;

        // The kernel's V/output side spans four 32-lane chunks (128 dims),
        // so head_dim is exercised up to that.
        for head_dim in [64usize, 128] {
            let q = pseudo_random(0x51, steps * heads * head_dim);
            let k = pseudo_random(0x52, kv_len * kv_heads * head_dim);
            let v = pseudo_random(0x53, kv_len * kv_heads * head_dim);
            let (k_bytes, k_deq) = q8_0_pack(&k, kv_len, kv_heads, head_dim);
            let (v_bytes, v_deq) = q8_0_pack(&v, kv_len, kv_heads, head_dim);
            // The Q8_0 arm reads its per-block delta from the packed bytes;
            // the per-row scale tensors are required by the launcher but
            // unused, so zeros are fine.
            let scales = vec![0.0f32; kv_len * kv_heads];

            let q_s = dev
                .from_cpu(&q, &Shape::new(vec![steps, heads, head_dim]), DType::F32)
                .unwrap();
            let k_s = dev
                .from_cpu_bytes(
                    &k_bytes,
                    &Shape::new(vec![kv_len, kv_heads, head_dim]),
                    packed_u8_dtype(),
                )
                .unwrap();
            let ks_s = dev
                .from_cpu(&scales, &Shape::new(vec![kv_len * kv_heads]), DType::F32)
                .unwrap();
            let v_s = dev
                .from_cpu_bytes(
                    &v_bytes,
                    &Shape::new(vec![kv_len, kv_heads, head_dim]),
                    packed_u8_dtype(),
                )
                .unwrap();
            let vs_s = dev
                .from_cpu(&scales, &Shape::new(vec![kv_len * kv_heads]), DType::F32)
                .unwrap();
            let out_shape = Shape::new(vec![steps, heads, head_dim]);
            let (out, _h) = dev
                .kv_dequant_attention(
                    q_s.as_ref(),
                    k_s.as_ref(),
                    ks_s.as_ref(),
                    v_s.as_ref(),
                    vs_s.as_ref(),
                    kv_heads,
                    kv_len,
                    cache_offset,
                    8, // quant_bits: Q8_0 K blocks
                    &out_shape,
                )
                .unwrap();
            let got = out.to_cpu_vec_f32().unwrap();
            let want = naive_attention_ref(
                &q,
                &k_deq,
                &v_deq,
                steps,
                heads,
                kv_heads,
                head_dim,
                kv_len,
                cache_offset as usize,
                1,
            );
            assert_close(
                &format!("kv_dequant_q8_0_dp4a(hd={head_dim})"),
                &got,
                &want,
                1e-4,
            );
        }
    }

    /// CM-12 timing probe (ignored by default): a long-context paged Int8
    /// decode step and a Q8_0 KV-dequant decode step, best of 20 launches.
    #[test]
    #[ignore = "timing probe; run with --ignored --nocapture"]
    fn bench_cuda_packed_kv_decode_attention() {
        use grim_tensor::dtype::{ArithType, Storage as DTypeStorage};
        use grim_tensor::{AttentionOps, PagedKvQuantFormat};

        let Some(dev) = dequant_test_device() else {
            return;
        };
        let (heads, kv_heads, head_dim) = (8usize, 8usize, 128usize);
        let (page_size, max_blocks) = (16usize, 128usize);
        let kv_seq_len = page_size * max_blocks; // 2048 rows
        let cache_offset = (kv_seq_len - 1) as u32;
        let kv_dim = kv_heads * head_dim;
        let scale = 0.05f32;

        let q = pseudo_random(0x41, heads * head_dim);
        let arena = pseudo_random(0x42, kv_seq_len * kv_dim);
        let codes: Vec<u8> = arena
            .iter()
            .map(|&v| ((v / scale).round().clamp(-128.0, 127.0) as i32 as i8) as u8)
            .collect();
        let q_s = dev
            .from_cpu(&q, &Shape::new(vec![1, heads, head_dim]), DType::F32)
            .unwrap();
        let kv_s = dev
            .from_cpu_bytes(&codes, &Shape::new(vec![codes.len()]), packed_u8_dtype())
            .unwrap();
        let mut table: Vec<u32> = Vec::new();
        for p in 0..max_blocks {
            table.push(p as u32);
            table.push(page_size as u32);
        }
        let table_bytes: Vec<u8> = table.iter().flat_map(|w| w.to_le_bytes()).collect();
        let table_s = dev
            .from_cpu_bytes(
                &table_bytes,
                &Shape::new(vec![table.len()]),
                DType {
                    arith: ArithType::U32,
                    storage: DTypeStorage::Native,
                },
            )
            .unwrap();
        let out_shape = Shape::new(vec![1, heads, head_dim]);

        let mut best = f64::MAX;
        for _ in 0..20 {
            let t = std::time::Instant::now();
            let (_out, handle) = dev
                .qkv_attention_paged_quant(
                    q_s.as_ref(),
                    table_s.as_ref(),
                    kv_s.as_ref(),
                    kv_s.as_ref(),
                    kv_heads,
                    max_blocks,
                    page_size,
                    kv_seq_len,
                    cache_offset,
                    &out_shape,
                    PagedKvQuantFormat::Int8,
                    scale,
                    scale,
                )
                .unwrap();
            handle.synchronize().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "paged_quant int8 decode: hd={head_dim} kv={kv_seq_len} heads={heads} kv_heads={kv_heads}: \
             {:.3} ms",
            best * 1e3
        );

        // Q8_0 KV-dequant decode at the same context.
        let k = pseudo_random(0x52, kv_seq_len * kv_dim);
        let (k_bytes, _) = q8_0_pack(&k, kv_seq_len, kv_heads, head_dim);
        let scales = vec![0.0f32; kv_seq_len * kv_heads];
        let k_s = dev
            .from_cpu_bytes(
                &k_bytes,
                &Shape::new(vec![kv_seq_len, kv_heads, head_dim]),
                packed_u8_dtype(),
            )
            .unwrap();
        let scales_s = dev
            .from_cpu(&scales, &Shape::new(vec![kv_seq_len * kv_heads]), DType::F32)
            .unwrap();
        let out_shape = Shape::new(vec![1, heads, head_dim]);
        let mut best = f64::MAX;
        for _ in 0..20 {
            let t = std::time::Instant::now();
            let (_out, handle) = dev
                .kv_dequant_attention(
                    q_s.as_ref(),
                    k_s.as_ref(),
                    scales_s.as_ref(),
                    k_s.as_ref(),
                    scales_s.as_ref(),
                    kv_heads,
                    kv_seq_len,
                    0,
                    8,
                    &out_shape,
                )
                .unwrap();
            handle.synchronize().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "kv_dequant q8_0 decode: hd={head_dim} kv={kv_seq_len} heads={heads} kv_heads={kv_heads}: \
             {:.3} ms",
            best * 1e3
        );
    }
}
