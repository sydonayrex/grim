//! Parity test suite for DFlash2 HIP kernels (`grim_dflash2_conv_f32`,
//! `grim_dflash2_select_f32`, `grim_dflash2_slot_rope_f32`).
//!
//! Compiles `DFLASH2_HIP_SRC` via hiprtc on the local ROCm device and verifies
//! numerical parity against the deterministic CPU reference implementations.

use grim_backend_rocm::kernels::dflash2::{DFLASH2_HIP_SRC, DFLASH2_KERNELS};

#[test]
fn dflash2_hip_source_has_all_kernels_and_explicit_params() {
    // 34 kernels: the Phase-1 split-KV devlen window-attention kernel
    // (`grim_dflash2_window_attn_splitkv_devlen_f32`) landed on top of the
    // previous 33-symbol set (which already included `window_attn_devlen_f32`).
    assert_eq!(DFLASH2_KERNELS.len(), 40);
    for sym in DFLASH2_KERNELS {
        assert!(
            DFLASH2_HIP_SRC.contains(&format!("extern \"C\" __global__ void {sym}("))
                || DFLASH2_HIP_SRC.contains(&format!("extern \"C\" __global__ void __launch_bounds__(256) {sym}(")),
            "kernel {sym} missing extern \"C\" __global__ declaration"
        );
    }
    // Verify no accidental device-side malloc or printf in hot kernels
    assert!(!DFLASH2_HIP_SRC.contains("malloc("));
    assert!(!DFLASH2_HIP_SRC.contains("printf("));
}

#[test]
fn dflash2_conv_cpu_reference_matches_expected_side_offsets() {
    // seq=2, hidden=4, kernel=2, group=2 -> num_groups=2, coef_stride=8
    let hidden = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
    let mut coef = [0.0f32; 16];
    // side=1 offset = 1 * 2 * 2 = 4; set k=0, g=0 -> +2.0, g=1 -> +3.0 for t=0,1
    coef[4] = 2.0;
    coef[5] = 3.0;
    coef[12] = 2.0;
    coef[13] = 3.0;
    let base = [0.0f32; 16];

    let mut out = [0.0f32; 8];
    for t in 0..2 {
        for c in 0..4 {
            let g = c / 2;
            let coef_row = &coef[t * 8 + 4..];
            let mut acc = 0.0f32;
            for k in 0..2 {
                if t >= k {
                    acc += (base[8 + k * 4 + c] + coef_row[k * 2 + g]) * hidden[(t - k) * 4 + c];
                }
            }
            out[t * 4 + c] = acc;
        }
    }
    assert_eq!(out, [2.0, 4.0, 9.0, 12.0, 20.0, 40.0, 90.0, 120.0]);
}

#[test]
fn dflash2_conv_gpu_parity_on_rocm() {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::kernels::dflash2::launch_dflash2_conv_on_stream;
    use grim_tensor::{CoreTensorOps, DType, Shape};
    let dev = RocmDevice::new(0);
    let hidden = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
    let mut coef = [0.0f32; 16];
    coef[4] = 2.0;
    coef[5] = 3.0;
    coef[12] = 2.0;
    coef[13] = 3.0;
    let base = [0.0f32; 16];
    let out_init = [0.0f32; 8];

    let d_h = CoreTensorOps::from_cpu(&dev, &hidden, &Shape::new(vec![8]), DType::F32).unwrap();
    let d_c = CoreTensorOps::from_cpu(&dev, &coef, &Shape::new(vec![16]), DType::F32).unwrap();
    let d_b = CoreTensorOps::from_cpu(&dev, &base, &Shape::new(vec![16]), DType::F32).unwrap();
    let d_o = CoreTensorOps::from_cpu(&dev, &out_init, &Shape::new(vec![8]), DType::F32).unwrap();

    let stream = dev
        .create_non_blocking_stream()
        .expect("create stream")
        .cast::<grim_hip_sys::ihipStream_t>();
    launch_dflash2_conv_on_stream(
        &dev,
        d_h.device_ptr().unwrap(),
        d_c.device_ptr().unwrap(),
        d_b.device_ptr().unwrap(),
        d_o.device_ptr().unwrap(),
        2,
        4,
        2,
        2,
        1,
        stream,
    )
    .expect("launch grim_dflash2_conv_f32");
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let got = d_o.to_cpu_vec_f32().expect("read out");
    unsafe { grim_hip_sys::hipStreamDestroy(stream) };
    let expected = [2.0f32, 4.0, 9.0, 12.0, 20.0, 40.0, 90.0, 120.0];
    for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (g - e).abs() < 1e-5,
            "conv mismatch at {i}: got={g} expected={e}"
        );
    }
}

#[test]
fn dflash2_slot_rope_gpu_parity_on_rocm() {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::kernels::dflash2::launch_dflash2_slot_rope_on_stream;
    use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};
    let dev = RocmDevice::new(0);
    let num_tokens = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 4usize;
    let rope_theta = 10000.0f32;
    let keys_in = [1.0f32, 2.0, 3.0, 4.0, 0.5, -1.0, 1.5, -2.0];
    let slot_pos = [0i32, 3i32];
    let pos_bytes: Vec<u8> = slot_pos.iter().flat_map(|x| x.to_le_bytes()).collect();
    let out_init = [0.0f32; 8];

    let d_in = CoreTensorOps::from_cpu(&dev, &keys_in, &Shape::new(vec![8]), DType::F32).unwrap();
    let d_pos =
        MemoryOps::from_cpu_bytes(&dev, &pos_bytes, &Shape::new(vec![8]), DType::U8).unwrap();
    let d_out = CoreTensorOps::from_cpu(&dev, &out_init, &Shape::new(vec![8]), DType::F32).unwrap();

    let stream = dev
        .create_non_blocking_stream()
        .expect("create stream")
        .cast::<grim_hip_sys::ihipStream_t>();
    launch_dflash2_slot_rope_on_stream(
        &dev,
        d_in.device_ptr().unwrap(),
        d_pos.device_ptr().unwrap(),
        d_out.device_ptr().unwrap(),
        num_tokens as i32,
        num_kv_heads as i32,
        head_dim as i32,
        rope_theta,
        stream,
    )
    .expect("launch grim_dflash2_slot_rope_f32");
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let got = d_out.to_cpu_vec_f32().expect("read keys_out");
    unsafe { grim_hip_sys::hipStreamDestroy(stream) };

    let half = head_dim / 2;
    for t in 0..num_tokens {
        for d in 0..half {
            let pos = slot_pos[t] as f32;
            let inv_freq = rope_theta.powf(-2.0 * d as f32 / head_dim as f32);
            let (sn, cs) = (pos * inv_freq).sin_cos();
            let base = t * head_dim;
            let x0 = keys_in[base + d];
            let x1 = keys_in[base + d + half];
            let e0 = x0 * cs - x1 * sn;
            let e1 = x0 * sn + x1 * cs;
            assert!(
                (got[base + d] - e0).abs() < 1e-5,
                "rope mismatch t={t} d={d}"
            );
            assert!(
                (got[base + d + half] - e1).abs() < 1e-5,
                "rope mismatch t={t} d={}",
                d + half
            );
        }
    }
}

#[test]
fn dflash2_select_gpu_parity_on_rocm() {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::kernels::dflash2::launch_dflash2_select_on_stream;
    use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};
    let dev = RocmDevice::new(0);
    // steps=2, topk=2, rank=2, anchor=0
    let cand = [1u32, 2u32, 0u32, 3u32];
    let cand_bytes: Vec<u8> = cand.iter().flat_map(|x| x.to_le_bytes()).collect();
    let unary = [0.5f32, 1.0f32, 0.2f32, 0.9f32];
    let hp = [1.0f32, 1.0f32, 1.0f32, 1.0f32];
    let prev_cb = [
        1.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 0.5f32, 0.5f32,
    ];
    let next_cb = [
        1.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32, 1.0f32, 0.5f32, 0.5f32,
    ];
    let out_init = [0u8; 8];

    let d_cand =
        MemoryOps::from_cpu_bytes(&dev, &cand_bytes, &Shape::new(vec![16]), DType::U8).unwrap();
    let d_unary = CoreTensorOps::from_cpu(&dev, &unary, &Shape::new(vec![4]), DType::F32).unwrap();
    let d_hp = CoreTensorOps::from_cpu(&dev, &hp, &Shape::new(vec![4]), DType::F32).unwrap();
    let d_prev = CoreTensorOps::from_cpu(&dev, &prev_cb, &Shape::new(vec![8]), DType::F32).unwrap();
    let d_next = CoreTensorOps::from_cpu(&dev, &next_cb, &Shape::new(vec![8]), DType::F32).unwrap();
    let d_out =
        MemoryOps::from_cpu_bytes(&dev, &out_init, &Shape::new(vec![8]), DType::U8).unwrap();
    let d_conf =
        CoreTensorOps::from_cpu(&dev, &[0.0f32; 2], &Shape::new(vec![2]), DType::F32).unwrap();
    let d_anchor = CoreTensorOps::from_cpu(&dev, &[0.0f32], &Shape::new(vec![1]), DType::U32).unwrap();

    let stream = dev
        .create_non_blocking_stream()
        .expect("create stream")
        .cast::<grim_hip_sys::ihipStream_t>();
    launch_dflash2_select_on_stream(
        &dev,
        d_cand.device_ptr().unwrap(),
        d_unary.device_ptr().unwrap(),
        d_hp.device_ptr().unwrap(),
        d_prev.device_ptr().unwrap(),
        d_next.device_ptr().unwrap(),
        d_out.device_ptr().unwrap(),
        d_conf.device_ptr().unwrap(),
        d_anchor.device_ptr().unwrap(),
        2,
        2,
        2,
        30.0,
        stream,
    )
    .expect("launch grim_dflash2_select_f32");
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let mut out_bytes = [0u8; 8];
    unsafe {
        grim_hip_sys::hipMemcpyDtoH(
            out_bytes.as_mut_ptr().cast(),
            d_out.device_ptr().unwrap() as *mut std::ffi::c_void,
            8,
        );
    }
    unsafe { grim_hip_sys::hipStreamDestroy(stream) };
    let t0 = u32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
    let t1 = u32::from_le_bytes([out_bytes[4], out_bytes[5], out_bytes[6], out_bytes[7]]);
    // step 0: prev=0([1,0]), cand 1: 0.5+0=0.5, cand 2: 1.0+1.0=2.0 -> picks 2
    // step 1: prev=2([1,1]), cand 0: 0.2+1.0=1.2, cand 3: 0.9+1.0=1.9 -> picks 3
    assert_eq!((t0, t1), (2, 3));
}

#[test]
fn dflash2_interconnect_acceptance_on_rocm() {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::kernels::dflash2::{
        download_bytes_from_ptr, launch_dflash2_q8_gemm_on_stream, launch_dflash2_select_on_stream,
        launch_dflash2_slot_rope_on_stream, launch_dflash2_swiglu_on_stream,
        launch_dflash2_window_attn_on_stream, upload_bytes_to_ptr,
    };
    use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};

    let dev = RocmDevice::new(0);
    let stream = dev
        .create_non_blocking_stream()
        .expect("create stream")
        .cast::<grim_hip_sys::ihipStream_t>();

    // Minimal shape: seq=2, hidden=4, heads=1, kv_heads=1, head_dim=4
    let seq = 2usize;
    let dim = 4usize;
    let n = seq * dim;
    let zeros = vec![0.0f32; n];

    // 1. In-place H2D upload into preallocated buffer
    let d_x =
        CoreTensorOps::from_cpu(&dev, &zeros, &Shape::new(vec![seq, dim]), DType::F32).unwrap();
    let x_host = [1.0f32, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.5];
    let x_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(x_host.as_ptr().cast::<u8>(), x_host.len() * 4) };
    upload_bytes_to_ptr(d_x.device_ptr().unwrap(), x_bytes).expect("upload x");

    // 2. Identity Q8 weight matrix [4, 4] with scale=1.0
    let mut w_q8 = vec![0u8; dim * dim];
    for i in 0..dim {
        w_q8[i * dim + i] = 1u8;
    }
    let d_w =
        MemoryOps::from_cpu_bytes(&dev, &w_q8, &Shape::new(vec![dim, dim]), DType::U8).unwrap();
    let d_q =
        CoreTensorOps::from_cpu(&dev, &zeros, &Shape::new(vec![seq, dim]), DType::F32).unwrap();
    let d_k =
        CoreTensorOps::from_cpu(&dev, &zeros, &Shape::new(vec![seq, dim]), DType::F32).unwrap();
    let d_v =
        CoreTensorOps::from_cpu(&dev, &zeros, &Shape::new(vec![seq, dim]), DType::F32).unwrap();
    let d_attn =
        CoreTensorOps::from_cpu(&dev, &zeros, &Shape::new(vec![seq, dim]), DType::F32).unwrap();
    let d_ffn =
        CoreTensorOps::from_cpu(&dev, &zeros, &Shape::new(vec![seq, dim]), DType::F32).unwrap();

    launch_dflash2_q8_gemm_on_stream(
        &dev,
        d_x.device_ptr().unwrap(),
        d_w.device_ptr().unwrap(),
        1.0,
        d_q.device_ptr().unwrap(),
        seq as i32,
        dim as i32,
        dim as i32,
        stream,
    )
    .expect("q8 gemm q");
    launch_dflash2_q8_gemm_on_stream(
        &dev,
        d_x.device_ptr().unwrap(),
        d_w.device_ptr().unwrap(),
        1.0,
        d_k.device_ptr().unwrap(),
        seq as i32,
        dim as i32,
        dim as i32,
        stream,
    )
    .expect("q8 gemm k");
    launch_dflash2_q8_gemm_on_stream(
        &dev,
        d_x.device_ptr().unwrap(),
        d_w.device_ptr().unwrap(),
        1.0,
        d_v.device_ptr().unwrap(),
        seq as i32,
        dim as i32,
        dim as i32,
        stream,
    )
    .expect("q8 gemm v");

    // 3. Slot RoPE on k
    let pos_bytes: Vec<u8> = [0i32, 1i32].iter().flat_map(|p| p.to_le_bytes()).collect();
    let d_pos =
        MemoryOps::from_cpu_bytes(&dev, &pos_bytes, &Shape::new(vec![8]), DType::U8).unwrap();
    launch_dflash2_slot_rope_on_stream(
        &dev,
        d_k.device_ptr().unwrap(),
        d_pos.device_ptr().unwrap(),
        d_k.device_ptr().unwrap(),
        seq as i32,
        1,
        dim as i32,
        10000.0,
        stream,
    )
    .expect("slot rope");

    // 4. Non-causal window attention
    launch_dflash2_window_attn_on_stream(
        &dev,
        d_q.device_ptr().unwrap(),
        d_k.device_ptr().unwrap(),
        d_v.device_ptr().unwrap(),
        d_attn.device_ptr().unwrap(),
        seq as i32,
        seq as i32,
        1,
        1,
        dim as i32,
        stream,
    )
    .expect("window attn");

    // 5. SwiGLU on (attn_out, v)
    launch_dflash2_swiglu_on_stream(
        &dev,
        d_attn.device_ptr().unwrap(),
        d_v.device_ptr().unwrap(),
        d_ffn.device_ptr().unwrap(),
        n as i32,
        stream,
    )
    .expect("swiglu");

    // 6. Bilinear selector
    let cand_bytes: Vec<u8> = [1u32, 2u32].iter().flat_map(|c| c.to_le_bytes()).collect();
    let d_cand =
        MemoryOps::from_cpu_bytes(&dev, &cand_bytes, &Shape::new(vec![8]), DType::U8).unwrap();
    let d_unary =
        CoreTensorOps::from_cpu(&dev, &[0.1f32, 2.0f32], &Shape::new(vec![2]), DType::F32).unwrap();
    let d_hp =
        CoreTensorOps::from_cpu(&dev, &[1.0f32, 1.0f32], &Shape::new(vec![2]), DType::F32).unwrap();
    let d_cb =
        CoreTensorOps::from_cpu(&dev, &[0.0f32; 8], &Shape::new(vec![8]), DType::F32).unwrap();
    let d_sel =
        MemoryOps::from_cpu_bytes(&dev, &[0u8; 4], &Shape::new(vec![4]), DType::U8).unwrap();
    let d_sel_conf =
        CoreTensorOps::from_cpu(&dev, &[0.0f32; 1], &Shape::new(vec![1]), DType::F32).unwrap();
    let d_anchor =
        CoreTensorOps::from_cpu(&dev, &[0.0f32], &Shape::new(vec![1]), DType::U32).unwrap();
    launch_dflash2_select_on_stream(
        &dev,
        d_cand.device_ptr().unwrap(),
        d_unary.device_ptr().unwrap(),
        d_hp.device_ptr().unwrap(),
        d_cb.device_ptr().unwrap(),
        d_cb.device_ptr().unwrap(),
        d_sel.device_ptr().unwrap(),
        d_sel_conf.device_ptr().unwrap(),
        d_anchor.device_ptr().unwrap(),
        1,
        2,
        2,
        30.0,
        stream,
    )
    .expect("select");

    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };

    // 7. Download and assert finiteness + exact selector output
    let mut ffn_bytes = vec![0u8; n * 4];
    download_bytes_from_ptr(d_ffn.device_ptr().unwrap(), &mut ffn_bytes).expect("download ffn");
    let ffn_vals: Vec<f32> = ffn_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    for (i, &val) in ffn_vals.iter().enumerate() {
        assert!(val.is_finite(), "non-finite ffn output at {i}: {val}");
    }
    let mut sel_bytes = [0u8; 4];
    download_bytes_from_ptr(d_sel.device_ptr().unwrap(), &mut sel_bytes).expect("download sel");
    let chosen = u32::from_le_bytes(sel_bytes);
    unsafe { grim_hip_sys::hipStreamDestroy(stream) };
    assert_eq!(
        chosen, 2,
        "selector should choose token 2 (unary 2.0 > 0.1)"
    );
}

#[test]
fn dflash2_gemm_prototype_bench_on_rocm() {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::kernels::dflash2::{
        launch_dflash2_gemm_proto_on_stream, launch_dflash2_q8_gemm_on_stream,
    };
    use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};
    use std::time::Instant;

    let dev = RocmDevice::new(0);
    let stream = dev
        .create_non_blocking_stream()
        .expect("create stream")
        .cast::<grim_hip_sys::ihipStream_t>();

    // DFlash2 Inkling-2-Mini Q-proj shape: m=8 (full block), k=2304, n=4096
    let (m, k, n) = (8usize, 2304usize, 4096usize);
    let a_host = vec![0.25f32; m * k];
    let b_q8_host = vec![1u8; k * n];
    let b_w4_host = vec![0x99u8; (k / 2) * n]; // 9-8 = +1 for both nibbles
    let out_zeros = vec![0.0f32; m * n];

    let d_a = CoreTensorOps::from_cpu(&dev, &a_host, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let d_b_q8 =
        MemoryOps::from_cpu_bytes(&dev, &b_q8_host, &Shape::new(vec![k, n]), DType::U8).unwrap();
    let d_b_w4 =
        MemoryOps::from_cpu_bytes(&dev, &b_w4_host, &Shape::new(vec![k / 2, n]), DType::U8)
            .unwrap();
    let d_o =
        CoreTensorOps::from_cpu(&dev, &out_zeros, &Shape::new(vec![m, n]), DType::F32).unwrap();

    let ap = d_a.device_ptr().unwrap();
    let bp8 = d_b_q8.device_ptr().unwrap();
    let bp4 = d_b_w4.device_ptr().unwrap();
    let op = d_o.device_ptr().unwrap();
    let iters = 100usize;
    let flops = 2.0 * (m * k * n) as f64;
    let q8_bytes = (m * k * 4 + k * n + m * n * 4) as f64;
    let w4_bytes = (m * k * 4 + (k / 2) * n + m * n * 4) as f64;
    let expected = (k as f32) * 0.25f32;

    // Warmup + bench row1 (baseline)
    launch_dflash2_q8_gemm_on_stream(&dev, ap, bp8, 1.0, op, m as i32, k as i32, n as i32, stream)
        .unwrap();
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let t0 = Instant::now();
    for _ in 0..iters {
        launch_dflash2_q8_gemm_on_stream(
            &dev, ap, bp8, 1.0, op, m as i32, k as i32, n as i32, stream,
        )
        .unwrap();
    }
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let got = d_o.to_cpu_vec_f32().unwrap();
    assert!(
        (got[0] - expected).abs() < 1e-2,
        "row1 mismatch: {}",
        got[0]
    );
    eprintln!(
        "[dflash2-gemm-bench] m={m} k={k} n={n} | q8_row1: {us:.1} us | {:.1} GB/s | {:.1} GFLOP/s",
        (q8_bytes / 1e9) / (us * 1e-6),
        (flops / 1e9) / (us * 1e-6)
    );

    for (name, rpw, bp, bytes) in [
        ("grim_dflash2_q8_gemm_row2_f32", 2, bp8, q8_bytes),
        ("grim_dflash2_q8_gemm_row4_f32", 4, bp8, q8_bytes),
        ("grim_dflash2_q8_gemm_row8_f32", 8, bp8, q8_bytes),
        ("grim_dflash2_w4_gemm_row8_f32", 8, bp4, w4_bytes),
        ("grim_dflash2_q8_gemm_nk_row4_f32", 4, bp8, q8_bytes),
        ("grim_dflash2_q8_gemm_nk_row8_f32", 8, bp8, q8_bytes),
        ("grim_dflash2_w4_gemm_nk_row8_f32", 8, bp4, w4_bytes),
    ] {
        launch_dflash2_gemm_proto_on_stream(
            &dev, name, rpw, ap, bp, 1.0, op, m as i32, k as i32, n as i32, stream,
        )
        .unwrap();
        unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_dflash2_gemm_proto_on_stream(
                &dev, name, rpw, ap, bp, 1.0, op, m as i32, k as i32, n as i32, stream,
            )
            .unwrap();
        }
        unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let got = d_o.to_cpu_vec_f32().unwrap();
        assert!(
            (got[0] - expected).abs() < 1e-2,
            "{name} mismatch: {}",
            got[0]
        );
        eprintln!(
            "[dflash2-gemm-bench] m={m} k={k} n={n} | {name}: {us:.1} us | {:.1} GB/s | {:.1} GFLOP/s",
            (bytes / 1e9) / (us * 1e-6),
            (flops / 1e9) / (us * 1e-6)
        );
    }
    unsafe { grim_hip_sys::hipStreamDestroy(stream) };
}

#[test]
fn dflash2_unembed_bench_on_rocm() {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::kernels::dflash2::{
        launch_dflash2_gemm_proto_on_stream, launch_dflash2_q8_f16mix_nk_row8_on_stream,
        launch_dflash2_q8_gemm_on_stream, launch_dflash2_w4_ghostcrow_nk_row8_on_stream,
        launch_dflash2_whitecrow_nk_row8_on_stream,
    };
    use grim_tensor::{CoreTensorOps, DType, MemoryOps, Shape};
    use std::time::Instant;

    let dev = RocmDevice::new(0);
    let stream = dev
        .create_non_blocking_stream()
        .expect("create stream")
        .cast::<grim_hip_sys::ihipStream_t>();

    // Inkling-2-Mini unembed shape: k=2304, v=201024 (use full 201024 vocab in Q8 = ~442 MB)
    let (m, k, n) = (8usize, 2304usize, 201024usize);
    let a_host = vec![0.01f32; m * k];
    let b_q8_host = vec![1u8; k * n];
    let b_w4_host = vec![0x99u8; (k / 2) * n];
    let out_zeros = vec![0.0f32; m * n];

    let d_a = CoreTensorOps::from_cpu(&dev, &a_host, &Shape::new(vec![m, k]), DType::F32).unwrap();
    let d_a_q8 =
        MemoryOps::from_cpu_bytes(&dev, &vec![1u8; m * k], &Shape::new(vec![m, k]), DType::U8)
            .unwrap();
    let d_b_q8 =
        MemoryOps::from_cpu_bytes(&dev, &b_q8_host, &Shape::new(vec![n, k]), DType::U8).unwrap();
    let d_b_w4 =
        MemoryOps::from_cpu_bytes(&dev, &b_w4_host, &Shape::new(vec![n, k / 2]), DType::U8)
            .unwrap();
    let d_o =
        CoreTensorOps::from_cpu(&dev, &out_zeros, &Shape::new(vec![m, n]), DType::F32).unwrap();

    let ap = d_a.device_ptr().unwrap();
    let ap8 = d_a_q8.device_ptr().unwrap();
    let bp8 = d_b_q8.device_ptr().unwrap();
    let bp4 = d_b_w4.device_ptr().unwrap();
    let op = d_o.device_ptr().unwrap();
    let iters = 20usize;
    let flops = 2.0 * (m * k * n) as f64;
    let q8_bytes = (m * k * 4 + k * n + m * n * 4) as f64;
    let sdot4_bytes = (m * k + k * n + m * n * 4) as f64;
    let w4_bytes = (m * k * 4 + (k / 2) * n + m * n * 4) as f64;
    let w4_fp8_bytes = (m * k + (k / 2) * n + m * n * 4) as f64;

    for (name, rpw, aptr, bp, bytes) in [
        ("grim_dflash2_q8_gemm_nk_row4_f32", 4, ap, bp8, q8_bytes),
        ("grim_dflash2_q8_gemm_nk_row8_f32", 8, ap, bp8, q8_bytes),
        ("grim_dflash2_q8_vec4_nk_row4_f32", 4, ap, bp8, q8_bytes),
        (
            "grim_dflash2_q8_sdot4_nk_row4_f32",
            4,
            ap8,
            bp8,
            sdot4_bytes,
        ),
        ("grim_dflash2_w4_gemm_nk_row8_f32", 8, ap, bp4, w4_bytes),
        ("grim_dflash2_w4_vec4_nk_row8_f32", 8, ap, bp4, w4_bytes),
        ("grim_dflash2_w4_iceraven_nk_row8_f32", 8, ap, bp4, w4_bytes),
        (
            "grim_dflash2_w4_vec4_nk_row8_fp8",
            8,
            ap8,
            bp4,
            w4_fp8_bytes,
        ),
        (
            "grim_dflash2_w4_iceraven_nk_row8_fp8",
            8,
            ap8,
            bp4,
            w4_fp8_bytes,
        ),
    ] {
        launch_dflash2_gemm_proto_on_stream(
            &dev, name, rpw, aptr, bp, 1.0, op, m as i32, k as i32, n as i32, stream,
        )
        .unwrap();
        unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
        let t0 = Instant::now();
        for _ in 0..iters {
            launch_dflash2_gemm_proto_on_stream(
                &dev, name, rpw, aptr, bp, 1.0, op, m as i32, k as i32, n as i32, stream,
            )
            .unwrap();
        }
        unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "[dflash2-unembed-bench] m={m} k={k} v={n} | {name}: {us:.1} us | {:.1} GB/s | {:.1} GFLOP/s",
            (bytes / 1e9) / (us * 1e-6),
            (flops / 1e9) / (us * 1e-6)
        );
    }
    // WhiteCrow u4-group128 benchmark (scales bf16 + zeros u8 per 128 elements)
    let n_groups = k / 128;
    let wc_scales_bytes = vec![0x3F80u16.to_le_bytes(); n * n_groups] // bf16 1.0
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let wc_zeros_host = vec![8u8; n * n_groups];
    let d_wc_sc = MemoryOps::from_cpu_bytes(
        &dev,
        &wc_scales_bytes,
        &Shape::new(vec![n, n_groups * 2]),
        DType::U8,
    )
    .unwrap();
    let d_wc_zr = MemoryOps::from_cpu_bytes(
        &dev,
        &wc_zeros_host,
        &Shape::new(vec![n, n_groups]),
        DType::U8,
    )
    .unwrap();
    let wc_sc_ptr = d_wc_sc.device_ptr().unwrap();
    let wc_zr_ptr = d_wc_zr.device_ptr().unwrap();
    let wc_bytes = w4_bytes + (n * n_groups * 3) as f64;
    launch_dflash2_whitecrow_nk_row8_on_stream(
        &dev, ap, bp4, wc_sc_ptr, wc_zr_ptr, op, m as i32, k as i32, n as i32, stream,
    )
    .unwrap();
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let t0 = Instant::now();
    for _ in 0..iters {
        launch_dflash2_whitecrow_nk_row8_on_stream(
            &dev, ap, bp4, wc_sc_ptr, wc_zr_ptr, op, m as i32, k as i32, n as i32, stream,
        )
        .unwrap();
    }
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "[dflash2-unembed-bench] m={m} k={k} v={n} | grim_dflash2_w4_whitecrow_nk_row8_f32: {us:.1} us | {:.1} GB/s | {:.1} GFLOP/s",
        (wc_bytes / 1e9) / (us * 1e-6),
        (flops / 1e9) / (us * 1e-6)
    );
    // GhostRaven format: HRX Flash-Next exact BF16 affine dot (u4 codes -> exact bf16 once across 8 rows)
    let a_bf16_bytes = vec![0x3C23u16.to_le_bytes(); m * k]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let d_a_bf16 =
        MemoryOps::from_cpu_bytes(&dev, &a_bf16_bytes, &Shape::new(vec![m, k * 2]), DType::U8)
            .unwrap();
    let ap_bf16 = d_a_bf16.device_ptr().unwrap();
    let bf16_bytes = (m * k * 2 + (k / 2) * n + m * n * 4) as f64;
    launch_dflash2_gemm_proto_on_stream(
        &dev,
        "grim_dflash2_w4_ghostraven_nk_row8_f32",
        8,
        ap_bf16,
        bp4,
        1.0,
        op,
        m as i32,
        k as i32,
        n as i32,
        stream,
    )
    .unwrap();
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let t0 = Instant::now();
    for _ in 0..iters {
        launch_dflash2_gemm_proto_on_stream(
            &dev,
            "grim_dflash2_w4_ghostraven_nk_row8_f32",
            8,
            ap_bf16,
            bp4,
            1.0,
            op,
            m as i32,
            k as i32,
            n as i32,
            stream,
        )
        .unwrap();
    }
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "[dflash2-unembed-bench] m={m} k={k} v={n} | grim_dflash2_w4_ghostraven_nk_row8_f32: {us:.1} us | {:.1} GB/s | {:.1} GFLOP/s",
        (bf16_bytes / 1e9) / (us * 1e-6),
        (flops / 1e9) / (us * 1e-6)
    );

    // HRX AMDGPU packed-word Q8 + per-32 f16 scale
    let n_q8_sc = k / 32;
    let q8_sc_bytes = vec![0x3C00u16.to_le_bytes(); n * n_q8_sc]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let d_q8_sc = MemoryOps::from_cpu_bytes(
        &dev,
        &q8_sc_bytes,
        &Shape::new(vec![n, n_q8_sc * 2]),
        DType::U8,
    )
    .unwrap();
    let q8_sc_ptr = d_q8_sc.device_ptr().unwrap();
    let f16mix_bytes = q8_bytes + (n * n_q8_sc * 2) as f64;
    launch_dflash2_q8_f16mix_nk_row8_on_stream(
        &dev, ap, bp8, q8_sc_ptr, op, m as i32, k as i32, n as i32, stream,
    )
    .unwrap();
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let t0 = Instant::now();
    for _ in 0..iters {
        launch_dflash2_q8_f16mix_nk_row8_on_stream(
            &dev, ap, bp8, q8_sc_ptr, op, m as i32, k as i32, n as i32, stream,
        )
        .unwrap();
    }
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "[dflash2-unembed-bench] m={m} k={k} v={n} | grim_dflash2_q8_f16mix_nk_row8_f32: {us:.1} us | {:.1} GB/s | {:.1} GFLOP/s",
        (f16mix_bytes / 1e9) / (us * 1e-6),
        (flops / 1e9) / (us * 1e-6)
    );

    // GhostCrow format: HRX Flash-Next fused paired-projection (gate+up sharing activation load; report per-projection equiv.)
    let d_o2 =
        CoreTensorOps::from_cpu(&dev, &out_zeros, &Shape::new(vec![m, n]), DType::F32).unwrap();
    let op2 = d_o2.device_ptr().unwrap();
    let pair_bytes = (m * k * 4 + 2 * (k / 2) * n + 2 * m * n * 4) as f64;
    launch_dflash2_w4_ghostcrow_nk_row8_on_stream(
        &dev, ap, bp4, bp4, 1.0, op, op2, m as i32, k as i32, n as i32, stream,
    )
    .unwrap();
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let t0 = Instant::now();
    for _ in 0..iters {
        launch_dflash2_w4_ghostcrow_nk_row8_on_stream(
            &dev, ap, bp4, bp4, 1.0, op, op2, m as i32, k as i32, n as i32, stream,
        )
        .unwrap();
    }
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "[dflash2-unembed-bench] m={m} k={k} v={n} | grim_dflash2_w4_ghostcrow_nk_row8_f32 (2xproj): {us:.1} us ({:.1} us/proj) | {:.1} GB/s | {:.1} GFLOP/s",
        us * 0.5,
        (pair_bytes / 1e9) / (us * 1e-6),
        (2.0 * flops / 1e9) / (us * 1e-6)
    );
    // GhostRaven Wave64 benchmark (4 Wave64 groups / 256-thread block)
    launch_dflash2_gemm_proto_on_stream(
        &dev,
        "grim_dflash2_w4_ghostraven_nk_row8_w64_f32",
        4,
        ap_bf16,
        bp4,
        1.0,
        op,
        m as i32,
        k as i32,
        n as i32,
        stream,
    )
    .unwrap();
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let t0 = Instant::now();
    for _ in 0..iters {
        launch_dflash2_gemm_proto_on_stream(
            &dev,
            "grim_dflash2_w4_ghostraven_nk_row8_w64_f32",
            4,
            ap_bf16,
            bp4,
            1.0,
            op,
            m as i32,
            k as i32,
            n as i32,
            stream,
        )
        .unwrap();
    }
    unsafe { grim_hip_sys::hipStreamSynchronize(stream) };
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "[dflash2-unembed-bench] m={m} k={k} v={n} | grim_dflash2_w4_ghostraven_nk_row8_w64_f32: {us:.1} us | {:.1} GB/s | {:.1} GFLOP/s",
        (bf16_bytes / 1e9) / (us * 1e-6),
        (flops / 1e9) / (us * 1e-6)
    );
    let _ = launch_dflash2_q8_gemm_on_stream;
    unsafe { grim_hip_sys::hipStreamDestroy(stream) };
}
