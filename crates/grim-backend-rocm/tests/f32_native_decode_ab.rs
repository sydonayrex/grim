//! Graph-replay A/B for F32 native weights at real decode dims:
//! grim's production route (`matmul_op_into`, which at m <= 32 takes the grim
//! fp32 mm tile on RDNA4) vs a directly captured rocBLAS sgemm.
//!
//! Both arms are captured into HIP graphs on the same buffers and timed by
//! REPLAY, interleaved with a rotated order. A zero-and-replay check proves
//! each graph is non-empty before its numbers are trusted.
//!
//! Gated on `GRIM_GPU_TEST=1`. Prints the table; it does not assert a winner.
//!
//! POLICY: the rocBLAS arm is a yardstick, never a destination. grim keeps its
//! own kernel for every decode shape even where rocBLAS currently wins - the
//! point of the exercise is to own the scheduler - so a losing row is an
//! optimization target for the grim kernel, not a routing decision.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::as_rocm;
use grim_backend_rocm::{
    RocblasInt, RocblasOperation, rocblas_set_stream, rocblas_sgemm, rocblas_status_success,
};
use grim_tensor::{ArithType, BackendStorage, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn time_replay(dev: &RocmDevice, reps: usize, mut f: impl FnMut()) -> f64 {
    dev.synchronize();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        f();
    }
    dev.synchronize();
    t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

fn read_f32(t: &grim_backend_rocm::RocmStorage) -> Vec<f32> {
    t.copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn zero(ptr: *mut std::ffi::c_void, bytes: usize) {
    unsafe { grim_backend_rocm::hipMemset(ptr, 0, bytes) };
}

#[test]
fn f32_native_decode_replay_ab() -> Result<(), String> {
    use grim_backend_rocm::autotune::GemmOp;
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    // (m, n, k): the real decode dims - hc_fn [24, 14336], hidden 4096
    // projections, gate/up 14336, down 14336, lm_head-ish 32000.
    let shapes = [
        (1usize, 14336usize, 24usize),
        (8, 14336, 24),
        (1, 4096, 4096),
        (8, 4096, 4096),
        (8, 14336, 4096),
        (8, 4096, 14336),
        (1, 32000, 4096),
    ];
    println!("[f32ab] m n k | prod-graph ms | rocblas-graph ms | prod/rocblas");
    for (m, n, k) in shapes {
        let a_host = vec![0.03125f32; m * k];
        let w_host = vec![0.0078125f32; n * k];
        let a_st = MemoryOps::from_cpu_bytes(
            &dev,
            unsafe { std::slice::from_raw_parts(a_host.as_ptr() as *const u8, a_host.len() * 4) },
            &Shape::new(vec![m, k]),
            f32ty.clone(),
        )
        .map_err(|e| format!("a: {e}"))?;
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            unsafe { std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len() * 4) },
            &Shape::new(vec![n, k]),
            f32ty.clone(),
        )
        .map_err(|e| format!("w: {e}"))?;
        let out_prod = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f32ty.clone())
            .map_err(|e| format!("out: {e}"))?;
        let out_blas = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m, n]), f32ty.clone())
            .map_err(|e| format!("out: {e}"))?;
        let a_r = as_rocm(a_st.as_ref()).unwrap();
        let w_r = as_rocm(w_st.as_ref()).unwrap();
        let o_prod = as_rocm(out_prod.as_ref()).unwrap();
        let o_blas = as_rocm(out_blas.as_ref()).unwrap();

        // Warm up both routes eagerly: the capture bracket must not JIT.
        dev.matmul_op_into(a_st.as_ref(), w_st.as_ref(), o_prod, GemmOp::Other)
            .map_err(|e| format!("warmup prod: {e}"))?;
        let a_ptr = a_r.device_ptr().unwrap();
        let w_ptr = w_r.device_ptr().unwrap();
        let o_prod_ptr = o_prod.device_ptr().unwrap();
        let o_blas_ptr = o_blas.device_ptr().unwrap();
        let blas_launch = || {
            let handle = dev.get_rocblas_handle().expect("handle");
            unsafe {
                rocblas_set_stream(handle, dev.active_stream());
                let alpha: f32 = 1.0;
                let beta: f32 = 0.0;
                // C_col[N,M] = B[N,K] @ A[K,M]^T (row-major C[m,n] = A @ B^T).
                assert_eq!(
                    rocblas_sgemm(
                        handle,
                        RocblasOperation::Transpose,
                        RocblasOperation::None,
                        n as RocblasInt,
                        m as RocblasInt,
                        k as RocblasInt,
                        &alpha,
                        w_ptr as *const f32,
                        k as RocblasInt,
                        a_ptr as *const f32,
                        k as RocblasInt,
                        &beta,
                        o_blas_ptr as *mut f32,
                        n as RocblasInt,
                    ),
                    rocblas_status_success
                );
            }
        };
        blas_launch();
        dev.synchronize();

        // Capture both arms.
        let prod_key = format!("f32ab_prod_{m}_{n}_{k}");
        dev.begin_graph_capture_force(&prod_key)
            .map_err(|e| format!("begin prod: {e}"))?;
        dev.matmul_op_into(a_st.as_ref(), w_st.as_ref(), o_prod, GemmOp::Other)
            .map_err(|e| format!("captured prod: {e}"))?;
        dev.end_graph_capture_force(&prod_key)
            .map_err(|e| format!("end prod: {e}"))?;
        let blas_key = format!("f32ab_blas_{m}_{n}_{k}");
        dev.begin_graph_capture_force(&blas_key)
            .map_err(|e| format!("begin blas: {e}"))?;
        blas_launch();
        dev.end_graph_capture_force(&blas_key)
            .map_err(|e| format!("end blas: {e}"))?;

        // Prove both graphs are non-empty: zero the output, replay once.
        zero(o_prod_ptr as *mut std::ffi::c_void, m * n * 4);
        zero(o_blas_ptr as *mut std::ffi::c_void, m * n * 4);
        dev.synchronize();
        dev.replay_graph_force(&prod_key)
            .map_err(|e| format!("prod zero replay: {e}"))?;
        dev.replay_graph_force(&blas_key)
            .map_err(|e| format!("blas zero replay: {e}"))?;
        dev.synchronize();
        let (prod_v, blas_v) = (read_f32(o_prod), read_f32(o_blas));
        if prod_v[0] == 0.0 || blas_v[0] == 0.0 {
            return Err(format!(
                "empty graph: after zero+replay prod={} blas={} (m={m} n={n} k={k})",
                prod_v[0], blas_v[0]
            ));
        }
        let worst = prod_v
            .iter()
            .zip(&blas_v)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);

        // Interleaved replay timing.
        let reps = 20usize;
        let mut prod = Vec::new();
        let mut blas = Vec::new();
        for round in 0..15 {
            let arms: [(&str, &mut Vec<f64>); 2] = if round % 2 == 0 {
                [("prod", &mut prod), ("blas", &mut blas)]
            } else {
                [("blas", &mut blas), ("prod", &mut prod)]
            };
            for (name, samples) in arms {
                if name == "prod" {
                    samples.push(time_replay(&dev, reps, || {
                        dev.replay_graph_force(&prod_key).expect("prod replay");
                    }));
                } else {
                    samples.push(time_replay(&dev, reps, || {
                        dev.replay_graph_force(&blas_key).expect("blas replay");
                    }));
                }
            }
        }
        let (p, b) = (median(prod), median(blas));
        println!(
            "[f32ab] {m} {n} {k} | {p:.5} | {b:.5} | {:.3}x | worst rel {worst:.2e}",
            p / b
        );
        dev.drop_captured_graph(&prod_key)
            .map_err(|e| format!("drop prod: {e}"))?;
        dev.drop_captured_graph(&blas_key)
            .map_err(|e| format!("drop blas: {e}"))?;
    }
    Ok(())
}
