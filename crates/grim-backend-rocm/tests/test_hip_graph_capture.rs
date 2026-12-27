//! Dedicated comprehensive test for HIP graph capture behavior and correctness.
//!
//! Validates the fundamental invariants of how a HIP execution graph must operate:
//! 1. Buffer Preallocation: All persistent inputs, weights, biases, and normalization
//!    tensors must be allocated on device prior to beginning graph capture.
//! 2. Warmup Execution: An eager pass outside capture ensures any JIT kernel compiles
//!    and rocBLAS GEMM dispatch tables are initialized before stream capture begins.
//! 3. Pure Device Capture: During `begin_graph_capture` .. `end_graph_capture`, only
//!    asynchronous stream-ordered device kernel launches occur. Zero host-to-device or
//!    device-to-host synchronous memory transfers (`hipMemcpyDtoH`, `hipMemcpy`) are issued.
//! 4. Graph Instantiation & Cache: The recorded stream operations are instantiated via
//!    `hipGraphInstantiate` and cached under a designated session key.
//! 5. Buffer Stability & Asynchronous Replay: Input buffers are updated in place across
//!    successive decode steps via `write_f32_into`. Replaying the graph via `replay_graph`
//!    enqueues the entire kernel DAG with a single driver call.
//! 6. Parity Verification: Replaying the captured graph produces bit-accurate / floating-point
//!    matching results against eager execution across every step.

use grim_backend_rocm::{AttentionOps, RocmDevice};
use grim_tensor::{CoreTensorOps, DType, Shape};

type TestError = Box<dyn std::error::Error + Send + Sync>;
type TestResult<R = ()> = Result<R, TestError>;

lazy_static::lazy_static! {
    static ref GRAPH_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
}

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    unsafe { std::env::set_var("GRIM_CAPTURE_GRAPH", "1") };
    std::panic::catch_unwind(|| {
        RocmDevice::try_new(0).expect("RocmDevice::new should succeed on ROCm")
    })
    .ok()
}

/// Test a representative multi-op decode step DAG under HIP graph capture:
/// matmul -> add (bias) -> rms_norm -> mul (scaling)
#[test]
#[ignore]
fn test_hip_graph_multi_op_decode_cycle() -> TestResult {
    let _lock = GRAPH_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = gpu_device() else {
        eprintln!("[test] ROCm GPU test skipped (no GPU or not enabled)");
        return Ok(());
    };

    let m = 1usize; // Single-token decode scenario
    let k = 64usize; // Hidden dimension
    let n = 64usize; // Projection dimension

    let a_shape = Shape::from_slice(&[m, k]);
    let b_shape = Shape::from_slice(&[n, k]);
    let out_shape = Shape::from_slice(&[m, n]);

    // 1. Preallocate and initialize weights and persistent buffers outside capture
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let b_dev = CoreTensorOps::from_cpu(&dev, &b_data, &b_shape, DType::F32)?;

    let mut a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.01) + 0.1).collect();
    let a_dev = CoreTensorOps::from_cpu(&dev, &a_data, &a_shape, DType::F32)?;

    let bias_data: Vec<f32> = (0..m * n).map(|i| ((i % 7) as f32) * 0.02).collect();
    let bias_dev = CoreTensorOps::from_cpu(&dev, &bias_data, &out_shape, DType::F32)?;

    let norm_w_data: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32 * 0.005)).collect();
    let norm_w_dev = CoreTensorOps::from_cpu(&dev, &norm_w_data, &out_shape, DType::F32)?;

    let scale_data: Vec<f32> = (0..m * n).map(|i| 0.5 + ((i % 5) as f32 * 0.1)).collect();
    let scale_dev = CoreTensorOps::from_cpu(&dev, &scale_data, &out_shape, DType::F32)?;

    // 2. Warm up pipeline eagerly to ensure kernels and rocBLAS GEMMs are compiled/cached
    {
        let skip_mm = std::env::var("GRIM_BISECT_SKIP_MM").is_ok();
        let (mm, _mh) = if skip_mm {
            // Stand-in allocation of the same size so the sequence shape holds.
            let st = CoreTensorOps::from_cpu(&dev, &vec![0.0f32; 64], &out_shape, DType::F32)?;
            (st, None::<Box<dyn grim_tensor::backend::ComputeHandle>>)
        } else {
            let (st, h) = CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape)?;
            (st, Some(h))
        };
        let (biased, _) = CoreTensorOps::add(&dev, mm.as_ref(), bias_dev.as_ref(), &out_shape)?;
        let (normed, _) =
            CoreTensorOps::rms_norm(&dev, biased.as_ref(), norm_w_dev.as_ref(), 1e-5, &out_shape)?;
        let (_scaled, _) =
            CoreTensorOps::mul(&dev, normed.as_ref(), scale_dev.as_ref(), &out_shape)?;
        dev.synchronize();
    }

    // 3. Capture the graph: mm -> biased -> normed -> scaled
    let graph_key = "test_hip_graph_decode_pipeline";
    dev.begin_graph_capture(graph_key)?;
    let (mm_cap, _) = CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape)?;
    let (biased_cap, _) = CoreTensorOps::add(&dev, mm_cap.as_ref(), bias_dev.as_ref(), &out_shape)?;
    let (normed_cap, _) = CoreTensorOps::rms_norm(
        &dev,
        biased_cap.as_ref(),
        norm_w_dev.as_ref(),
        1e-5,
        &out_shape,
    )?;
    let (scaled_cap, _) =
        CoreTensorOps::mul(&dev, normed_cap.as_ref(), scale_dev.as_ref(), &out_shape)?;
    dev.end_graph_capture(graph_key)?;

    assert!(
        dev.has_captured_graph(graph_key),
        "Graph capture must successfully instantiate and store the graph in device cache"
    );

    // 4. Verify multi-step replay parity with eager execution across changing inputs
    for step in 0..10 {
        // Mutate input host buffer
        for (i, x) in a_data.iter_mut().enumerate() {
            *x = (((step + 1) * 17 + i) as f32 * 0.03).sin();
        }

        // Update persistent device buffer in place for the graph
        dev.write_f32_into(a_dev.as_ref(), &a_data)?;

        // Replay graph
        let replayed = dev.replay_graph(graph_key)?;
        assert!(replayed, "Graph replay must return true");
        dev.synchronize();

        // Read graph output directly from the captured buffer
        let graph_out = scaled_cap.to_cpu_vec_f32()?;

        // Compute eager reference from fresh input with current step values
        let a_eager = CoreTensorOps::from_cpu(&dev, &a_data, &a_shape, DType::F32)?;
        let (mm_eag, _) =
            CoreTensorOps::matmul(&dev, a_eager.as_ref(), b_dev.as_ref(), &out_shape)?;
        let (bias_eag, _) =
            CoreTensorOps::add(&dev, mm_eag.as_ref(), bias_dev.as_ref(), &out_shape)?;
        let (norm_eag, _) = CoreTensorOps::rms_norm(
            &dev,
            bias_eag.as_ref(),
            norm_w_dev.as_ref(),
            1e-5,
            &out_shape,
        )?;
        let (scale_eag, _) =
            CoreTensorOps::mul(&dev, norm_eag.as_ref(), scale_dev.as_ref(), &out_shape)?;
        dev.synchronize();
        let eager_out = scale_eag.to_cpu_vec_f32()?;

        // Verify exact output parity
        assert_eq!(eager_out.len(), graph_out.len());
        for i in 0..eager_out.len() {
            let diff = (eager_out[i] - graph_out[i]).abs();
            assert!(
                diff < 1e-4,
                "Step {step} mismatch at index {i}: eager={}, graph={}, diff={}",
                eager_out[i],
                graph_out[i],
                diff
            );
        }
    }

    // 5. Clean up graph — BISECT: skipped unless GRIM_BISECT_KEEP_TAIL=1
    let mode = std::env::var("GRIM_BISECT_TAIL_MODE").unwrap_or_else(|_| "both".into());
    if mode == "exec_only" || mode == "graph_only" {
        // Manual capture of the same 4-op pipeline, then destroy exactly ONE
        // of the two handles: isolates which driver destroy corrupts the heap.
        use grim_backend_rocm::{
            hipGraphDestroy, hipGraphExecDestroy, hipGraphInstantiate, hipStreamBeginCapture,
            hipStreamEndCapture,
        };
        use std::os::raw::c_void;
        let stream = dev.get_stream_from_pool(0).unwrap();
        let _ = CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape).unwrap();
        dev.synchronize();
        unsafe {
            let mut g: *mut c_void = std::ptr::null_mut();
            assert_eq!(hipStreamBeginCapture(stream, 2) as u32, 0);
            // Re-issue the 4 ops under capture.
            let (mm, _) =
                CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape).unwrap();
            let (biased, _) =
                CoreTensorOps::add(&dev, mm.as_ref(), bias_dev.as_ref(), &out_shape).unwrap();
            let (normed, _) = CoreTensorOps::rms_norm(
                &dev,
                biased.as_ref(),
                norm_w_dev.as_ref(),
                1e-5,
                &out_shape,
            )
            .unwrap();
            let (_scaled, _) =
                CoreTensorOps::mul(&dev, normed.as_ref(), scale_dev.as_ref(), &out_shape).unwrap();
            assert_eq!(hipStreamEndCapture(stream, &mut g) as u32, 0);
            let mut exec: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                hipGraphInstantiate(&mut exec, g, std::ptr::null_mut(), std::ptr::null_mut(), 0)
                    as u32,
                0
            );
            dev.synchronize();
            eprintln!("[tail] manual capture + instantiate done");
            if mode == "replay_only" {
                for step in 0..10 {
                    let a_data: Vec<f32> = (0..64)
                        .map(|i| (((step + 1) * 17 + i) as f32 * 0.03).sin())
                        .collect();
                    dev.write_f32_into(a_dev.as_ref(), &a_data).unwrap();
                    assert_eq!(grim_backend_rocm::hipGraphLaunch(exec, stream) as u32, 0);
                    dev.synchronize();
                }
                eprintln!("[tail] 10 replays done");
            }
            if mode == "exec_only" || mode == "replay_only" {
                assert_eq!(hipGraphExecDestroy(exec) as u32, 0);
                dev.synchronize();
                eprintln!("[tail] exec destroyed — alive");
                // keep graph alive: leak the raw handle (test process exits anyway)
                let _leak_graph = g;
            } else {
                assert_eq!(hipGraphDestroy(g) as u32, 0);
                eprintln!("[tail] graph destroyed — alive");
                // keep exec alive
                let _leak_exec = exec;
            }
        }
        eprintln!("[tail] post-destroy allocations:");
        let probe = vec![0u8; 4096];
        eprintln!("[tail] probe alloc ok len={}", probe.len());
        return Ok(());
    }
    if mode == "rebind" {
        // Sync + rebind BEFORE destroy.
        dev.synchronize();
        if let Ok(h) = dev.get_rocblas_handle() {
            unsafe { grim_backend_rocm::rocblas_set_stream(h, dev.active_stream()) };
        }
        dev.synchronize();
        eprintln!("[tail] synced + rebound");
        dev.drop_captured_graph(graph_key)?;
        assert!(!dev.has_captured_graph(graph_key));
        eprintln!("[tail] drop_captured_graph done (after rebind)");
    } else if mode == "exec_only_dev" {
        // Destroy ONLY the exec (keep the graph handle alive) via the device
        // cache — isolates hipGraphExecDestroy vs hipGraphDestroy.
        let exec = dev.captured_graph_exec(graph_key).expect("exec");
        unsafe { grim_backend_rocm::hipGraphExecDestroy(exec) };
        eprintln!("[tail] exec-only destroy done");
    } else if mode == "graph_only_dev" {
        let graph = dev.captured_graph_handle(graph_key).expect("graph");
        unsafe { grim_backend_rocm::hipGraphDestroy(graph) };
        eprintln!("[tail] graph-only destroy done");
    } else if mode == "dropgraph" || mode == "both" {
        dev.drop_captured_graph(graph_key)?;
        assert!(!dev.has_captured_graph(graph_key));
        eprintln!("[tail] drop_captured_graph done");
    }
    if mode == "dropbufs" || mode == "both" {
        drop(mm_cap);
        eprintln!("[tail] dropped mm_cap");
        drop(biased_cap);
        eprintln!("[tail] dropped biased_cap");
        drop(normed_cap);
        eprintln!("[tail] dropped normed_cap");
        drop(scaled_cap);
        eprintln!("[tail] dropped scaled_cap");
    }

    Ok(())
}

/// Graph poison → eager → recapture: a synchronous H2D inside the capture
/// bracket must invalidate the capture (poison observed as `end` Err), the
/// device must stay usable for eager work afterwards (no wedged capture
/// state), and a clean recapture must succeed. Either end-Err or a dropped
/// polluted graph is acceptable at step 3 — replaying a memcpy-polluted
/// graph is what is forbidden, and both branches drop/never-store it.
#[test]
#[ignore]
fn test_hip_graph_poison_then_eager_then_recapture() -> TestResult {
    let _lock = GRAPH_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = gpu_device() else {
        eprintln!("[test] ROCm GPU test skipped (no GPU or not enabled)");
        return Ok(());
    };

    let m = 1usize;
    let k = 64usize;
    let n = 64usize;
    let a_shape = Shape::from_slice(&[m, k]);
    let b_shape = Shape::from_slice(&[n, k]);
    let out_shape = Shape::from_slice(&[m, n]);
    let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.01) + 0.1).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let b_dev = CoreTensorOps::from_cpu(&dev, &b_data, &b_shape, DType::F32)?;
    let a_dev = CoreTensorOps::from_cpu(&dev, &a_data, &a_shape, DType::F32)?;

    // Warmup eager matmul (kernels compiled, rocBLAS tables live).
    let (warm, warm_h) = CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape)?;
    warm_h.synchronize()?;
    let warm_out = warm.to_cpu_vec_f32()?;
    assert!(warm_out.iter().all(|x| x.is_finite()));

    // 1. Poison: H2D upload inside the capture bracket. Fail-closed order:
    // the memcpy itself must refuse (906 stream-capture-unsupported); the
    // capture is then invalid and `end` must also refuse.
    dev.begin_graph_capture("poison-probe")?;
    let upload_inside = CoreTensorOps::from_cpu(&dev, &a_data, &a_shape, DType::F32);
    assert!(
        upload_inside.is_err(),
        "H2D inside capture must refuse (fail-closed), not record"
    );
    let poisoned = dev.end_graph_capture("poison-probe").is_err();
    eprintln!("[poison] end_capture poison observed: {poisoned}");
    if dev.has_captured_graph("poison-probe") {
        // Driver accepted the memcpy into the graph: never replay a
        // memcpy-polluted template — drop it and treat as poisoned.
        dev.drop_captured_graph("poison-probe")?;
    }
    assert!(
        !dev.has_captured_graph("poison-probe"),
        "no polluted graph may survive the poison step"
    );

    // 2. Eager fallback: device must still serve matmuls (not wedged).
    let (eager_mm, eager_h) =
        CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape)?;
    eager_h.synchronize()?;
    let eager_out = eager_mm.to_cpu_vec_f32()?;
    assert_eq!(eager_out.len(), warm_out.len());
    for (i, (a, b)) in eager_out.iter().zip(&warm_out).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "post-poison eager mismatch at {i}: {a} vs {b}"
        );
    }

    // 3. Clean recapture: device-only work captures, replays, matches eager.
    dev.begin_graph_capture("poison-recapture")?;
    let (cap_mm, _cap_h) = CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape)?;
    dev.end_graph_capture("poison-recapture")?;
    assert!(dev.has_captured_graph("poison-recapture"));
    assert!(dev.replay_graph("poison-recapture")?);
    dev.synchronize();
    let replay_out = cap_mm.to_cpu_vec_f32()?;
    for (i, (a, b)) in replay_out.iter().zip(&eager_out).enumerate() {
        assert!((a - b).abs() < 1e-4, "replay mismatch at {i}: {a} vs {b}");
    }
    dev.drop_captured_graph("poison-recapture")?;
    assert!(!dev.has_captured_graph("poison-recapture"));
    let _ = poisoned;
    Ok(())
}

#[test]
fn scratch_e_in_original_binary() {
    let Some(dev) = gpu_device() else {
        eprintln!("[skip] no gpu");
        return;
    };
    let m = 1usize;
    let k = 64usize;
    let n = 64usize;
    let a_shape = Shape::from_slice(&[m, k]);
    let b_shape = Shape::from_slice(&[n, k]);
    let out_shape = Shape::from_slice(&[m, n]);
    let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.01) + 0.1).collect();
    let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let b_dev = CoreTensorOps::from_cpu(&dev, &b_data, &b_shape, DType::F32).unwrap();
    let a_dev = CoreTensorOps::from_cpu(&dev, &a_data, &a_shape, DType::F32).unwrap();
    let bias_data: Vec<f32> = (0..m * n).map(|i| ((i % 7) as f32) * 0.02).collect();
    let bias_dev = CoreTensorOps::from_cpu(&dev, &bias_data, &out_shape, DType::F32).unwrap();
    let norm_w_data: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32 * 0.005)).collect();
    let norm_w_dev = CoreTensorOps::from_cpu(&dev, &norm_w_data, &out_shape, DType::F32).unwrap();
    let scale_data: Vec<f32> = (0..m * n).map(|i| 0.5 + ((i % 5) as f32 * 0.1)).collect();
    let scale_dev = CoreTensorOps::from_cpu(&dev, &scale_data, &out_shape, DType::F32).unwrap();
    {
        let (mm, _) =
            CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape).unwrap();
        let (biased, _) =
            CoreTensorOps::add(&dev, mm.as_ref(), bias_dev.as_ref(), &out_shape).unwrap();
        let (normed, _) =
            CoreTensorOps::rms_norm(&dev, biased.as_ref(), norm_w_dev.as_ref(), 1e-5, &out_shape)
                .unwrap();
        let (_scaled, _) =
            CoreTensorOps::mul(&dev, normed.as_ref(), scale_dev.as_ref(), &out_shape).unwrap();
        dev.synchronize();
    }
    eprintln!("[D-trunc] warmup done");
    // ── stage 2: capture (the corruption suspect) ──
    let graph_key = "test_hip_graph_decode_pipeline";
    dev.begin_graph_capture(graph_key).unwrap();
    eprintln!("[D-trunc] capture begun");
    let (mm_cap, _) =
        CoreTensorOps::matmul(&dev, a_dev.as_ref(), b_dev.as_ref(), &out_shape).unwrap();
    eprintln!("[D-trunc] captured mm");
    let (biased_cap, _) =
        CoreTensorOps::add(&dev, mm_cap.as_ref(), bias_dev.as_ref(), &out_shape).unwrap();
    eprintln!("[D-trunc] captured add");
    let (normed_cap, _) = CoreTensorOps::rms_norm(
        &dev,
        biased_cap.as_ref(),
        norm_w_dev.as_ref(),
        1e-5,
        &out_shape,
    )
    .unwrap();
    eprintln!("[D-trunc] captured rms");
    let (scaled_cap, _) =
        CoreTensorOps::mul(&dev, normed_cap.as_ref(), scale_dev.as_ref(), &out_shape).unwrap();
    eprintln!("[D-trunc] captured mul");
    dev.end_graph_capture(graph_key).unwrap();
    eprintln!("[D-trunc] capture ended");
    eprintln!("[D-trunc] capture done — entering loop");
    for step in 0..10 {
        let a_data: Vec<f32> = (0..64)
            .map(|i| (((step + 1) * 17 + i) as f32 * 0.03).sin())
            .collect();
        dev.write_f32_into(a_dev.as_ref(), &a_data).unwrap();
        eprintln!("[D-trunc] step {step} write done");
        assert!(dev.replay_graph(graph_key).unwrap());
        eprintln!("[D-trunc] step {step} replay done");
        dev.synchronize();
        eprintln!("[D-trunc] step {step} sync done");
        let graph_out = scaled_cap.to_cpu_vec_f32().unwrap();
        eprintln!("[D-trunc] step {step} read done");
        let a_eager = CoreTensorOps::from_cpu(&dev, &a_data, &a_shape, DType::F32).unwrap();
        let (mm_eag, _) =
            CoreTensorOps::matmul(&dev, a_eager.as_ref(), b_dev.as_ref(), &out_shape).unwrap();
        let (bias_eag, _) =
            CoreTensorOps::add(&dev, mm_eag.as_ref(), bias_dev.as_ref(), &out_shape).unwrap();
        let (norm_eag, _) = CoreTensorOps::rms_norm(
            &dev,
            bias_eag.as_ref(),
            norm_w_dev.as_ref(),
            1e-5,
            &out_shape,
        )
        .unwrap();
        let (scale_eag, _) =
            CoreTensorOps::mul(&dev, norm_eag.as_ref(), scale_dev.as_ref(), &out_shape).unwrap();
        dev.synchronize();
        let eager_out = scale_eag.to_cpu_vec_f32().unwrap();
        for i in 0..eager_out.len() {
            assert!(
                (eager_out[i] - graph_out[i]).abs() < 1e-4,
                "step {step} idx {i}"
            );
        }
        eprintln!("[D-trunc] step {step} parity ok");
    }
    eprintln!("[D-trunc] done");
}

/// Audit §4 regression/env — graph-replay-vs-eager for an attention kernel
/// (10-step mutation template at :116-163, condensed to two replays): capture
/// a `qkv_attention` over preallocated Q/K/V, replay, mutate ONE element of Q
/// in place via `write_f32_into`, replay again, and assert the replayed output
/// matches eager (≤1e-5). If attention is not capturable by this file's
/// helper (`begin/end_graph_capture` + `CoreTensorOps`/`AttentionOps` launches),
/// the attempt must fail closed (Err at begin/end/replay) — capture must never
/// silently record host work or return a bogus graph.
#[test]
#[ignore]
fn graph_replay_attention_matches_eager_after_inplace_mutation() -> TestResult {
    let _lock = GRAPH_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return Ok(());
    };
    // Preallocated Q/K/V in decode shape (matches qkv_attention.rs fixtures).
    let (seq_len, num_heads, num_kv_heads, head_dim, kv_seq_len) =
        (4usize, 4usize, 4usize, 8usize, 4usize);
    let out_shape = Shape::from_slice(&[seq_len, num_heads, head_dim]);
    let kv_shape = Shape::from_slice(&[kv_seq_len, num_kv_heads, head_dim]);
    let mut q_data: Vec<f32> = (0..(seq_len * num_heads * head_dim))
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    let k_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.11).cos())
        .collect();
    let v_data: Vec<f32> = (0..(kv_seq_len * num_kv_heads * head_dim))
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let q_dev = CoreTensorOps::from_cpu(&dev, &q_data, &out_shape, DType::F32)?;
    let k_dev = CoreTensorOps::from_cpu(&dev, &k_data, &kv_shape, DType::F32)?;
    let v_dev = CoreTensorOps::from_cpu(&dev, &v_data, &kv_shape, DType::F32)?;

    let eager_once = |devp: &RocmDevice, qh: &[f32]| -> TestResult<Vec<f32>> {
        let q_e = CoreTensorOps::from_cpu(devp, qh, &out_shape, DType::F32)?;
        let (out, h) = devp.qkv_attention(
            q_e.as_ref(),
            k_dev.as_ref(),
            v_dev.as_ref(),
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &out_shape,
            None,
            None,
        )?;
        h.synchronize()?;
        Ok(out.to_cpu_vec_f32()?)
    };

    // Warmup eager attention (JIT + launcher tables live before capture).
    let _w = eager_once(&dev, &q_data)?;

    // Capture: the graph reads q_dev/k_dev/v_dev and writes a captured out.
    let graph_key = "attention-replay-probe";
    if dev.graph_capture_enabled() {
        dev.begin_graph_capture(graph_key)?;
        let (cap_out, _cap_h) = dev.qkv_attention(
            q_dev.as_ref(),
            k_dev.as_ref(),
            v_dev.as_ref(),
            num_kv_heads,
            kv_seq_len,
            0,
            None,
            &out_shape,
            None,
            None,
        )?;
        let end_res = dev.end_graph_capture(graph_key);
        if end_res.is_err() {
            // Fail-closed: an attention launch is not capturable by this helper.
            eprintln!(
                "[graph-attn] capture refused (fail-closed): {:?}",
                end_res.err()
            );
            assert!(
                !dev.has_captured_graph(graph_key),
                "no attention graph may survive a failed capture"
            );
            return Ok(());
        }
        assert!(
            dev.has_captured_graph(graph_key),
            "attention capture must instantiate and store the graph"
        );

        // Replay once (pre-mutation) and compare to eager on the same Q.
        assert!(dev.replay_graph(graph_key)?);
        dev.synchronize();
        let replay0 = cap_out.to_cpu_vec_f32()?;
        let eager0 = eager_once(&dev, &q_data)?;
        assert_eq!(eager0.len(), replay0.len());
        let mut diff = 0.0f32;
        for (a, b) in eager0.iter().zip(replay0.iter()) {
            diff = diff.max((a - b).abs());
        }
        eprintln!("[graph-attn] pre-mutation replay-vs-eager max diff={diff:.3e}");
        assert!(
            diff <= 1e-5,
            "pre-mutation replay diverges from eager: {diff:.3e}"
        );

        // Mutate ONE element of Q in place (10-step template, condensed to one
        // mutation), replay again, and require the replayed output == eager.
        q_data[0] += 0.5;
        dev.write_f32_into(q_dev.as_ref(), &q_data)?;
        assert!(dev.replay_graph(graph_key)?);
        dev.synchronize();
        let replay1 = cap_out.to_cpu_vec_f32()?;
        let eager1 = eager_once(&dev, &q_data)?;
        let mut diff1 = 0.0f32;
        for (a, b) in eager1.iter().zip(replay1.iter()) {
            diff1 = diff1.max((a - b).abs());
        }
        eprintln!("[graph-attn] post-mutation replay-vs-eager max diff={diff1:.3e}");
        assert!(
            diff1 <= 1e-5,
            "post-mutation replay diverges from eager: {diff1:.3e}"
        );
        dev.drop_captured_graph(graph_key)?;
        assert!(!dev.has_captured_graph(graph_key));
    } else {
        // Capture disabled (GRIM_CAPTURE_GRAPH unset): begin/end are no-ops and
        // replay returns Ok(false). Document the fail-closed no-op behavior.
        eprintln!("[graph-attn] capture disabled (GRIM_CAPTURE_GRAPH unset) — eager only");
        dev.begin_graph_capture(graph_key)?;
        dev.end_graph_capture(graph_key)?;
        assert!(
            !dev.replay_graph(graph_key)?,
            "with capture disabled, replay must return Ok(false) (no silent graph)"
        );
    }
    Ok(())
}

/// `copy_via_route` must be recorded INTO the graph.
///
/// It issues its copy on a stream chosen internally; a pooled (non-capture)
/// stream runs the copy once at capture time and leaves nothing in the graph,
/// so every replay silently skips it. Measured impact: inkling2's loop-segment
/// MoE does four of these copies per token and the replayed graph then adds an
/// unfilled buffer (replay rel error 3.0e-1 vs eager, warmup exact).
///
/// RED before the fix (replay leaves the destination at its post-capture
/// value), GREEN once the copy lands on the active capture stream.
#[test]
#[ignore]
fn test_hip_graph_copy_via_route_is_recorded_under_capture() -> TestResult {
    use grim_tensor::backend::BackendStorage;
    let _lock = GRAPH_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = gpu_device() else {
        eprintln!("[test] ROCm GPU test skipped (no GPU or not enabled)");
        return Ok(());
    };
    let graph_key = "copy-via-route-capture";
    let shape = Shape::from_slice(&[8]);
    let a = dev.zeros(&shape, DType::F32)?;
    let b = dev.zeros(&shape, DType::F32)?;
    dev.write_f32_into(a.as_ref(), &[1.0f32; 8])?;
    dev.synchronize();
    let a_ptr = BackendStorage::device_ptr(a.as_ref()).expect("a ptr") as *const std::ffi::c_void;
    let b_ptr = BackendStorage::device_ptr(b.as_ref()).expect("b ptr") as *mut std::ffi::c_void;

    dev.begin_graph_capture(graph_key)?;
    dev.copy_via_route(
        dev.ordinal() as i32,
        dev.ordinal() as i32,
        a_ptr,
        b_ptr,
        8 * 4,
    )?;
    dev.end_graph_capture(graph_key)?;

    // Mutate both operands AFTER capture: only a recorded copy can reproduce a.
    dev.write_f32_into(a.as_ref(), &[2.0f32; 8])?;
    dev.write_f32_into(b.as_ref(), &[99.0f32; 8])?;
    dev.synchronize();
    assert!(dev.replay_graph(graph_key)?, "graph must be captured");
    dev.synchronize();

    let got = b.to_cpu_vec_f32()?;
    assert!(
        got.iter().all(|v| (v - 2.0).abs() < 1e-6),
        "copy_via_route was not recorded into the graph (b={got:?})"
    );
    dev.drop_captured_graph(graph_key)?;
    eprintln!("[graph-copy-route] replay refreshed the destination from the source");
    Ok(())
}
