//! KVQ-3 Live-GPU HIP Graph Capture/Replay 0-ULP Parity & Baked-`total_dev` Mutation Kill:
//! Captures `grim_kvq_lloyd_flash_decode` inside a HIP graph reading `kv_seq_len` from
//! device pointer `total_dev`, then replays across steps `4 -> 5 -> 6` without re-capturing
//! and asserts 0-ULP bit-identical output vs eager GPU execution.

#[cfg(feature = "rocm")]
#[test]
fn kvq_rocm_decode_graph_0_ulp_parity_and_advancing_total_dev() {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::device::handles::{
        hipGetDeviceCount, hipStreamCreateWithFlags, hipStreamDestroy, hipStreamSynchronize,
    };
    use grim_backend_rocm::kernels::kv_lloyd_attention::KERNEL_SOURCE;
    use grim_kvquant::kvq_lloyd::{KvqBits, block_bytes_for_dim, quantize_row_d};
    use std::ffi::c_void;

    let mut count = 0i32;
    if unsafe { hipGetDeviceCount(&mut count) } != 0 || count <= 0 {
        return;
    }
    let dev = RocmDevice::shared(0);
    let (hsaco_path, _) = dev
        .jit_compile_or_cache(KERNEL_SOURCE, "grim_kvq_lloyd_pack_f32", None)
        .expect("compile kv_lloyd_attention");
    let c_path = std::ffi::CString::new(hsaco_path.to_string_lossy().as_ref()).expect("c_path");
    let mut module: grim_hip_sys::hipModule_t = std::ptr::null_mut();
    assert_eq!(
        unsafe { grim_hip_sys::hipModuleLoad(&mut module, c_path.as_ptr()) },
        0
    );
    let cname = std::ffi::CString::new("grim_kvq_lloyd_flash_decode").expect("cname");
    let mut f_decode: grim_hip_sys::hipFunction_t = std::ptr::null_mut();
    assert_eq!(
        unsafe { grim_hip_sys::hipModuleGetFunction(&mut f_decode, module, cname.as_ptr()) },
        0
    );

    let mut stream: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { hipStreamCreateWithFlags(&mut stream, 0, 0) }, 0);

    let head_dim = 64usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let max_seq = 8usize;
    let fmt = KvqBits::Kv5;
    let bs = block_bytes_for_dim(head_dim, fmt);

    let q_host: Vec<f32> = (0..(num_heads * head_dim))
        .map(|i| ((i as f32) * 0.11).sin())
        .collect();
    let mut k_packed = Vec::with_capacity(max_seq * num_kv_heads * bs);
    let mut v_packed = Vec::with_capacity(max_seq * num_kv_heads * bs);
    for t in 0..max_seq {
        for kv_h in 0..num_kv_heads {
            let k_row: Vec<f32> = (0..head_dim)
                .map(|d| (((t * 17 + kv_h * 7 + d) as f32) * 0.23).cos())
                .collect();
            let v_row: Vec<f32> = (0..head_dim)
                .map(|d| (((t * 13 + kv_h * 5 + d) as f32) * 0.19).sin() + t as f32 * 0.5)
                .collect();
            k_packed.extend_from_slice(&quantize_row_d(&k_row, fmt));
            v_packed.extend_from_slice(&quantize_row_d(&v_row, fmt));
        }
    }

    let mut d_q: *mut c_void = std::ptr::null_mut();
    let mut d_k: *mut c_void = std::ptr::null_mut();
    let mut d_v: *mut c_void = std::ptr::null_mut();
    let mut d_out_graph: *mut c_void = std::ptr::null_mut();
    let mut d_out_eager: *mut c_void = std::ptr::null_mut();
    let mut d_total: *mut c_void = std::ptr::null_mut();

    unsafe {
        let h2d = grim_hip_sys::hipMemcpyHostToDevice;
        let d2h = grim_hip_sys::hipMemcpyDeviceToHost;
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_q, q_host.len() * 4), 0);
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_k, k_packed.len()), 0);
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_v, v_packed.len()), 0);
        assert_eq!(
            grim_hip_sys::hipMalloc(&mut d_out_graph, q_host.len() * 4),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMalloc(&mut d_out_eager, q_host.len() * 4),
            0
        );
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_total, 4), 0);

        assert_eq!(
            grim_hip_sys::hipMemcpy(d_q, q_host.as_ptr() as _, q_host.len() * 4, h2d),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMemcpy(d_k, k_packed.as_ptr() as _, k_packed.len(), h2d),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMemcpy(d_v, v_packed.as_ptr() as _, v_packed.len(), h2d),
            0
        );

        // Capture ONCE at total_dev = 4
        let init_total: i32 = 4;
        assert_eq!(
            grim_hip_sys::hipMemcpy(d_total, &init_total as *const i32 as _, 4, h2d),
            0
        );
        assert_eq!(
            grim_hip_sys::hipStreamBeginCapture(
                stream as _,
                grim_hip_sys::hipStreamCaptureModeThreadLocal
            ),
            0
        );
        let mut nh_i = num_heads as i32;
        let mut nkv_i = num_kv_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut bits_i = fmt.bits() as i32;
        let mut inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();
        let mut rows_i = 1i32;
        let mut args_g: [*mut c_void; 11] = [
            &mut d_q as *mut _ as _,
            &mut d_k as *mut _ as _,
            &mut d_v as *mut _ as _,
            &mut d_out_graph as *mut _ as _,
            &mut d_total as *mut _ as _,
            &mut nh_i as *mut _ as _,
            &mut nkv_i as *mut _ as _,
            &mut hd_i as *mut _ as _,
            &mut bits_i as *mut _ as _,
            &mut inv_sqrt as *mut _ as _,
            &mut rows_i as *mut _ as _,
        ];
        assert_eq!(
            grim_hip_sys::hipModuleLaunchKernel(
                f_decode as _,
                num_heads as u32,
                1,
                1,
                head_dim as u32,
                1,
                1,
                0,
                stream as _,
                args_g.as_mut_ptr(),
                std::ptr::null_mut()
            ),
            0
        );
        let mut graph: grim_hip_sys::hipGraph_t = std::ptr::null_mut();
        assert_eq!(
            grim_hip_sys::hipStreamEndCapture(stream as _, &mut graph),
            0
        );
        let mut exec: grim_hip_sys::hipGraphExec_t = std::ptr::null_mut();
        assert_eq!(
            grim_hip_sys::hipGraphInstantiate(
                &mut exec,
                graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0
            ),
            0
        );

        // Replay across advancing total_dev = 4, 5, 6 WITHOUT re-capturing -> must be 0-ULP vs eager!
        let mut prev_out: Option<Vec<u32>> = None;
        for step_total in [4i32, 5, 6] {
            assert_eq!(
                grim_hip_sys::hipMemcpy(d_total, &step_total as *const i32 as _, 4, h2d),
                0
            );
            assert_eq!(grim_hip_sys::hipGraphLaunch(exec, stream as _), 0);
            let mut args_e: [*mut c_void; 11] = [
                &mut d_q as *mut _ as _,
                &mut d_k as *mut _ as _,
                &mut d_v as *mut _ as _,
                &mut d_out_eager as *mut _ as _,
                &mut d_total as *mut _ as _,
                &mut nh_i as *mut _ as _,
                &mut nkv_i as *mut _ as _,
                &mut hd_i as *mut _ as _,
                &mut bits_i as *mut _ as _,
                &mut inv_sqrt as *mut _ as _,
                &mut rows_i as *mut _ as _,
            ];
            assert_eq!(
                grim_hip_sys::hipModuleLaunchKernel(
                    f_decode as _,
                    num_heads as u32,
                    1,
                    1,
                    head_dim as u32,
                    1,
                    1,
                    0,
                    stream as _,
                    args_e.as_mut_ptr(),
                    std::ptr::null_mut()
                ),
                0
            );
            assert_eq!(hipStreamSynchronize(stream), 0);

            let mut g_host = vec![0.0f32; q_host.len()];
            let mut e_host = vec![0.0f32; q_host.len()];
            assert_eq!(
                grim_hip_sys::hipMemcpy(
                    g_host.as_mut_ptr() as _,
                    d_out_graph,
                    g_host.len() * 4,
                    d2h
                ),
                0
            );
            assert_eq!(
                grim_hip_sys::hipMemcpy(
                    e_host.as_mut_ptr() as _,
                    d_out_eager,
                    e_host.len() * 4,
                    d2h
                ),
                0
            );

            let g_bits: Vec<u32> = g_host.iter().map(|x| x.to_bits()).collect();
            let e_bits: Vec<u32> = e_host.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                g_bits, e_bits,
                "0-ULP graph vs eager mismatch at total_dev={step_total}"
            );
            if let Some(prev) = prev_out.as_ref() {
                assert_ne!(
                    &g_bits, prev,
                    "baked kv_seq_len mutation: output did not change when total_dev advanced!"
                );
            }
            prev_out = Some(g_bits);
        }

        let _ = grim_hip_sys::hipGraphExecDestroy(exec);
        let _ = grim_hip_sys::hipGraphDestroy(graph);
        let _ = grim_hip_sys::hipFree(d_q);
        let _ = grim_hip_sys::hipFree(d_k);
        let _ = grim_hip_sys::hipFree(d_v);
        let _ = grim_hip_sys::hipFree(d_out_graph);
        let _ = grim_hip_sys::hipFree(d_out_eager);
        let _ = grim_hip_sys::hipFree(d_total);
        let _ = hipStreamDestroy(stream);
    }
}

/// Multi-row causal-limit oracle for `grim_kvq_lloyd_flash_decode`.
///
/// Row `r` of a `rows`-row launch sits at the last `rows` positions of the
/// cache and must attend `t < kv_seq_len - (rows - 1 - r)`. The same kernel at
/// `rows=1` puts its single row at the end, so the property is checkable
/// without a second implementation:
///   out(rows=2, total=8)[row 0] == out(rows=1, total=7)
///   out(rows=2, total=8)[row 1] == out(rows=1, total=8)
/// Both sides run the same reduction order over the same tokens, so the
/// comparison is bitwise; a missing causal limit makes row 0 read token 7 and
/// the first equality fails.
#[cfg(feature = "rocm")]
#[test]
fn kvq_rocm_multi_row_causal_limit() {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::device::handles::{
        hipGetDeviceCount, hipStreamCreateWithFlags, hipStreamDestroy, hipStreamSynchronize,
    };
    use grim_backend_rocm::kernels::kv_lloyd_attention::KERNEL_SOURCE;
    use grim_kvquant::kvq_lloyd::{KvqBits, quantize_row_d};
    use std::ffi::c_void;

    let mut count = 0i32;
    if unsafe { hipGetDeviceCount(&mut count) } != 0 || count <= 0 {
        return;
    }
    let dev = RocmDevice::shared(0);
    let (hsaco_path, _) = dev
        .jit_compile_or_cache(KERNEL_SOURCE, "grim_kvq_lloyd_flash_decode", None)
        .expect("compile kv_lloyd_attention");
    let c_path = std::ffi::CString::new(hsaco_path.to_string_lossy().as_ref()).expect("c_path");
    let mut module: grim_hip_sys::hipModule_t = std::ptr::null_mut();
    assert_eq!(
        unsafe { grim_hip_sys::hipModuleLoad(&mut module, c_path.as_ptr()) },
        0
    );
    let cname = std::ffi::CString::new("grim_kvq_lloyd_flash_decode").expect("cname");
    let mut f_decode: grim_hip_sys::hipFunction_t = std::ptr::null_mut();
    assert_eq!(
        unsafe { grim_hip_sys::hipModuleGetFunction(&mut f_decode, module, cname.as_ptr()) },
        0
    );

    let mut stream: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { hipStreamCreateWithFlags(&mut stream, 0, 0) }, 0);

    let head_dim = 64usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let max_seq = 4096usize; // long enough that the per-token reduction cost shows in timing
    // 9 rows = one full 8-row group plus a 1-row tail, so the group loop and
    // the causal limit are both exercised.
    let n_rows = 9usize;
    let fmt = KvqBits::Kv5;

    let q_host: Vec<f32> = (0..(n_rows * num_heads * head_dim))
        .map(|i| ((i as f32) * 0.11).sin())
        .collect();
    let mut k_packed = Vec::new();
    let mut v_packed = Vec::new();
    for t in 0..max_seq {
        for kv_h in 0..num_kv_heads {
            let k_row: Vec<f32> = (0..head_dim)
                .map(|d| (((t * 17 + kv_h * 7 + d) as f32) * 0.23).cos())
                .collect();
            let v_row: Vec<f32> = (0..head_dim)
                .map(|d| (((t * 13 + kv_h * 5 + d) as f32) * 0.19).sin())
                .collect();
            k_packed.extend_from_slice(&quantize_row_d(&k_row, fmt));
            v_packed.extend_from_slice(&quantize_row_d(&v_row, fmt));
        }
    }

    let q_bytes = q_host.len() * 4;
    let mut d_q: *mut c_void = std::ptr::null_mut();
    let mut d_k: *mut c_void = std::ptr::null_mut();
    let mut d_v: *mut c_void = std::ptr::null_mut();
    let mut d_total: *mut c_void = std::ptr::null_mut();
    let mut d_out: *mut c_void = std::ptr::null_mut();
    unsafe {
        let h2d = grim_hip_sys::hipMemcpyHostToDevice;
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_q, q_bytes), 0);
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_k, k_packed.len()), 0);
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_v, v_packed.len()), 0);
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_total, 4), 0);
        assert_eq!(grim_hip_sys::hipMalloc(&mut d_out, 9 * q_bytes), 0);
        assert_eq!(
            grim_hip_sys::hipMemcpy(d_q, q_host.as_ptr() as _, q_bytes, h2d),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMemcpy(d_k, k_packed.as_ptr() as _, k_packed.len(), h2d),
            0
        );
        assert_eq!(
            grim_hip_sys::hipMemcpy(d_v, v_packed.as_ptr() as _, v_packed.len(), h2d),
            0
        );
    }

    let q_row_bytes = num_heads * head_dim * 4;
    let mut run = |total: i32, rows: i32, q_row: usize| -> Vec<f32> {
        let mut out_host = vec![0.0f32; rows as usize * num_heads * head_dim];
        unsafe {
            let h2d = grim_hip_sys::hipMemcpyHostToDevice;
            let d2h = grim_hip_sys::hipMemcpyDeviceToHost;
            assert_eq!(
                grim_hip_sys::hipMemcpy(d_total, &total as *const i32 as _, 4, h2d),
                0
            );
            let mut nh_i = num_heads as i32;
            let mut nkv_i = num_kv_heads as i32;
            let mut hd_i = head_dim as i32;
            let mut bits_i = fmt.bits() as i32;
            let mut inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();
            let mut rows_i = rows;
            // rows=1 always reads Q row 0, so the reference for verify row r
            // must point at that row.
            let mut q_ptr = (d_q as *mut u8).add(q_row * q_row_bytes) as *mut c_void;
            let mut args: [*mut c_void; 11] = [
                &mut q_ptr as *mut _ as _,
                &mut d_k as *mut _ as _,
                &mut d_v as *mut _ as _,
                &mut d_out as *mut _ as _,
                &mut d_total as *mut _ as _,
                &mut nh_i as *mut _ as _,
                &mut nkv_i as *mut _ as _,
                &mut hd_i as *mut _ as _,
                &mut bits_i as *mut _ as _,
                &mut inv_sqrt as *mut _ as _,
                &mut rows_i as *mut _ as _,
            ];
            assert_eq!(
                grim_hip_sys::hipModuleLaunchKernel(
                    f_decode as _,
                    num_heads as u32,
                    1,
                    1,
                    head_dim as u32,
                    1,
                    1,
                    0,
                    stream as _,
                    args.as_mut_ptr(),
                    std::ptr::null_mut()
                ),
                0
            );
            assert_eq!(hipStreamSynchronize(stream), 0);
            assert_eq!(
                grim_hip_sys::hipMemcpy(out_host.as_mut_ptr() as _, d_out, out_host.len() * 4, d2h),
                0
            );
        }
        out_host
    };

    let w = num_heads * head_dim;
    let multi = run(16, n_rows as i32, 0);
    for r in 0..n_rows {
        // Row r attends t < 16 - (9-1-r) = 8 + r, which is exactly what a
        // single-row launch at total = 8 + r computes for that row's Q.
        let single = run(8 + r as i32, 1, r);
        assert_eq!(
            &multi[r * w..(r + 1) * w],
            &single[..],
            "rows=9 row {r} must equal rows=1 at total={} (causal limit + row groups)",
            8 + r
        );
    }

    // Timing: row-group reduction cost at a long KV. rows=9 is one full group
    // plus a tail; rows=1 is the same work without row packing.
    for (rows, total) in [(1i32, 4096i32), (9, 4096)] {
        let _ = run(total, rows, 0); // warm
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            let _ = run(total, rows, 0);
        }
        eprintln!(
            "[kvq-multirow-timing] rows={rows} kv={total}: {:.1} us/launch",
            t0.elapsed().as_secs_f64() * 1e6 / 100.0
        );
    }

    unsafe {
        let _ = hipStreamDestroy(stream);
    }
}
