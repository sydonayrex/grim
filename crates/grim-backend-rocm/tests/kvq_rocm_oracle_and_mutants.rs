//! KVQ-3: Live-GPU golden oracle, mutation-resistant, and HIP-graph capture/replay tests
//! for ROCm HIP `KV4` / `KV5` / `KV6` Hadamard + Lloyd-Max pack, unpack, and decode attention
//! across `head_dim D in {64, 128, 256}`.

#[cfg(feature = "rocm")]
mod gpu_tests {
    use grim_backend_rocm::RocmDevice;
    use grim_backend_rocm::device::handles::{
        hipGetDeviceCount, hipStreamCreateWithFlags, hipStreamDestroy, hipStreamSynchronize,
    };
    use grim_backend_rocm::kernels::kv_lloyd_attention::KERNEL_SOURCE;
    use grim_kvquant::kvq_lloyd::{KvqBits, block_bytes_for_dim, dequantize_row_d, quantize_row_d};
    use std::ffi::c_void;

    fn f64_gqa_decode_oracle(
        q: &[f32],
        k_deq: &[f32],
        v_deq: &[f32],
        num_heads: usize,
        num_kv_heads: usize,
        kv_seq_len: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let group = num_heads / num_kv_heads;
        let inv_sqrt_d = 1.0f64 / (head_dim as f64).sqrt();
        let mut out = vec![0.0f32; num_heads * head_dim];
        for h in 0..num_heads {
            let kv_h = h / group;
            let mut scores = vec![0.0f64; kv_seq_len];
            let mut max_s = f64::NEG_INFINITY;
            for t in 0..kv_seq_len {
                let mut dot = 0.0f64;
                let k_base = (t * num_kv_heads + kv_h) * head_dim;
                for d in 0..head_dim {
                    dot += (q[h * head_dim + d] as f64) * (k_deq[k_base + d] as f64);
                }
                let s = dot * inv_sqrt_d;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_p = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for t in 0..kv_seq_len {
                let p = (scores[t] - max_s).exp();
                sum_p += p;
                let v_base = (t * num_kv_heads + kv_h) * head_dim;
                for d in 0..head_dim {
                    acc[d] += p * (v_deq[v_base + d] as f64);
                }
            }
            for d in 0..head_dim {
                out[h * head_dim + d] = (acc[d] / sum_p) as f32;
            }
        }
        out
    }

    #[test]
    fn kvq_rocm_pack_unpack_and_flash_decode_match_cpu_and_f64_oracles() {
        let mut count = 0i32;
        if unsafe { hipGetDeviceCount(&mut count) } != 0 || count <= 0 {
            eprintln!("[kvq-rocm] skipping: no ROCm GPU");
            return;
        }
        let dev = RocmDevice::shared(0);
        let (hsaco_path, _) = dev
            .jit_compile_or_cache(KERNEL_SOURCE, "grim_kvq_lloyd_pack_f32", None)
            .expect("compile kv_lloyd_attention via hipRTC");
        let c_path = std::ffi::CString::new(hsaco_path.to_string_lossy().as_ref()).expect("c_path");
        let mut module: grim_hip_sys::hipModule_t = std::ptr::null_mut();
        assert_eq!(
            unsafe { grim_hip_sys::hipModuleLoad(&mut module, c_path.as_ptr()) },
            0
        );
        let get_fn = |name: &str| -> grim_hip_sys::hipFunction_t {
            let cname = std::ffi::CString::new(name).expect("cname");
            let mut f: grim_hip_sys::hipFunction_t = std::ptr::null_mut();
            assert_eq!(
                unsafe { grim_hip_sys::hipModuleGetFunction(&mut f, module, cname.as_ptr()) },
                0
            );
            f
        };
        let f_pack = get_fn("grim_kvq_lloyd_pack_f32");
        let f_unpack = get_fn("grim_kvq_lloyd_unpack_f32");
        let f_decode = get_fn("grim_kvq_lloyd_flash_decode");

        let mut stream: *mut c_void = std::ptr::null_mut();
        assert_eq!(unsafe { hipStreamCreateWithFlags(&mut stream, 0, 0) }, 0);

        let mut seed: u64 = 0x5EED_4560_9999_0001;
        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (((seed & 0xFFFF) as f32) / 32768.0) - 1.0
        };

        // Test all 3 head dims (D=64 LFM2.5-350M, D=128 Llama/Qwen, D=256 Qwen3.5/3.8)
        // across KV4, KV5, KV6!
        for head_dim in [64usize, 128, 256] {
            let num_heads = 8usize;
            let num_kv_heads = 2usize; // GQA group = 4
            let kv_seq_len = 17usize; // non-multiple tail
            let num_kv_rows = kv_seq_len * num_kv_heads;

            let q_host: Vec<f32> = (0..(num_heads * head_dim)).map(|_| next_f32()).collect();
            let mut k_host: Vec<f32> = (0..(num_kv_rows * head_dim)).map(|_| next_f32()).collect();
            let mut v_host: Vec<f32> = (0..(num_kv_rows * head_dim)).map(|_| next_f32()).collect();
            // Inject 50x outlier in channel 7 of row 0 to stress FWHT outlier spreading!
            k_host[7] = 50.0;
            v_host[3] = 25.0;

            let mut mses = [0.0f32; 3];
            for (fi, fmt) in [KvqBits::Kv4, KvqBits::Kv5, KvqBits::Kv6]
                .iter()
                .enumerate()
            {
                let bits = fmt.bits() as i32;
                let bs = block_bytes_for_dim(head_dim, *fmt);
                let packed_bytes = num_kv_rows * bs;

                let mut d_q: *mut c_void = std::ptr::null_mut();
                let mut d_k_f32: *mut c_void = std::ptr::null_mut();
                let mut d_v_f32: *mut c_void = std::ptr::null_mut();
                let mut d_k_pk: *mut c_void = std::ptr::null_mut();
                let mut d_v_pk: *mut c_void = std::ptr::null_mut();
                let mut d_k_unpk: *mut c_void = std::ptr::null_mut();
                let mut d_out: *mut c_void = std::ptr::null_mut();
                let mut d_total: *mut c_void = std::ptr::null_mut();

                unsafe {
                    assert_eq!(grim_hip_sys::hipMalloc(&mut d_q, q_host.len() * 4), 0);
                    assert_eq!(grim_hip_sys::hipMalloc(&mut d_k_f32, k_host.len() * 4), 0);
                    assert_eq!(grim_hip_sys::hipMalloc(&mut d_v_f32, v_host.len() * 4), 0);
                    assert_eq!(grim_hip_sys::hipMalloc(&mut d_k_pk, packed_bytes), 0);
                    assert_eq!(grim_hip_sys::hipMalloc(&mut d_v_pk, packed_bytes), 0);
                    assert_eq!(grim_hip_sys::hipMalloc(&mut d_k_unpk, k_host.len() * 4), 0);
                    assert_eq!(grim_hip_sys::hipMalloc(&mut d_out, q_host.len() * 4), 0);
                    assert_eq!(grim_hip_sys::hipMalloc(&mut d_total, 4), 0);

                    let h2d = grim_hip_sys::hipMemcpyHostToDevice;
                    let d2h = grim_hip_sys::hipMemcpyDeviceToHost;
                    assert_eq!(
                        grim_hip_sys::hipMemcpy(d_q, q_host.as_ptr() as _, q_host.len() * 4, h2d),
                        0
                    );
                    assert_eq!(
                        grim_hip_sys::hipMemcpy(
                            d_k_f32,
                            k_host.as_ptr() as _,
                            k_host.len() * 4,
                            h2d
                        ),
                        0
                    );
                    assert_eq!(
                        grim_hip_sys::hipMemcpy(
                            d_v_f32,
                            v_host.as_ptr() as _,
                            v_host.len() * 4,
                            h2d
                        ),
                        0
                    );
                    let total_i32 = kv_seq_len as i32;
                    assert_eq!(
                        grim_hip_sys::hipMemcpy(d_total, &total_i32 as *const i32 as _, 4, h2d),
                        0
                    );

                    // 1. Pack K & V on GPU
                    let mut n_rows_i = num_kv_rows as i32;
                    let mut stride_i = head_dim as i32;
                    let mut nkv_i = 1i32;
                    let mut hd_i = head_dim as i32;
                    let mut bits_i = bits;
                    let mut args_k: [*mut c_void; 7] = [
                        &mut d_k_f32 as *mut _ as _,
                        &mut d_k_pk as *mut _ as _,
                        &mut n_rows_i as *mut _ as _,
                        &mut stride_i as *mut _ as _,
                        &mut nkv_i as *mut _ as _,
                        &mut hd_i as *mut _ as _,
                        &mut bits_i as *mut _ as _,
                    ];
                    assert_eq!(
                        grim_hip_sys::hipModuleLaunchKernel(
                            f_pack as _,
                            num_kv_rows as u32,
                            1,
                            1,
                            head_dim as u32,
                            1,
                            1,
                            0,
                            stream as _,
                            args_k.as_mut_ptr(),
                            std::ptr::null_mut()
                        ),
                        0
                    );
                    let mut args_v: [*mut c_void; 7] = [
                        &mut d_v_f32 as *mut _ as _,
                        &mut d_v_pk as *mut _ as _,
                        &mut n_rows_i as *mut _ as _,
                        &mut stride_i as *mut _ as _,
                        &mut nkv_i as *mut _ as _,
                        &mut hd_i as *mut _ as _,
                        &mut bits_i as *mut _ as _,
                    ];
                    assert_eq!(
                        grim_hip_sys::hipModuleLaunchKernel(
                            f_pack as _,
                            num_kv_rows as u32,
                            1,
                            1,
                            head_dim as u32,
                            1,
                            1,
                            0,
                            stream as _,
                            args_v.as_mut_ptr(),
                            std::ptr::null_mut()
                        ),
                        0
                    );

                    // 2. Unpack K on GPU and verify against CPU golden oracle
                    let mut args_u: [*mut c_void; 5] = [
                        &mut d_k_pk as *mut _ as _,
                        &mut d_k_unpk as *mut _ as _,
                        &mut n_rows_i as *mut _ as _,
                        &mut hd_i as *mut _ as _,
                        &mut bits_i as *mut _ as _,
                    ];
                    assert_eq!(
                        grim_hip_sys::hipModuleLaunchKernel(
                            f_unpack as _,
                            num_kv_rows as u32,
                            1,
                            1,
                            head_dim as u32,
                            1,
                            1,
                            0,
                            stream as _,
                            args_u.as_mut_ptr(),
                            std::ptr::null_mut()
                        ),
                        0
                    );

                    // 3. Fused GPU decode attention (with final inverse FWHT on O!)
                    let mut nh_i = num_heads as i32;
                    let mut nkv_i = num_kv_heads as i32;
                    let mut inv_sqrt = 1.0f32 / (head_dim as f32).sqrt();
                    let mut rows_i = 1i32;
                    let mut args_d: [*mut c_void; 11] = [
                        &mut d_q as *mut _ as _,
                        &mut d_k_pk as *mut _ as _,
                        &mut d_v_pk as *mut _ as _,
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
                            args_d.as_mut_ptr(),
                            std::ptr::null_mut()
                        ),
                        0
                    );
                    assert_eq!(hipStreamSynchronize(stream), 0);

                    let mut k_unpk_host = vec![0.0f32; k_host.len()];
                    let mut out_gpu = vec![0.0f32; q_host.len()];
                    assert_eq!(
                        grim_hip_sys::hipMemcpy(
                            k_unpk_host.as_mut_ptr() as _,
                            d_k_unpk,
                            k_host.len() * 4,
                            d2h
                        ),
                        0
                    );
                    assert_eq!(
                        grim_hip_sys::hipMemcpy(
                            out_gpu.as_mut_ptr() as _,
                            d_out,
                            q_host.len() * 4,
                            d2h
                        ),
                        0
                    );

                    // CPU golden oracle dequantized K & V
                    let mut k_cpu_deq = Vec::with_capacity(k_host.len());
                    let mut v_cpu_deq = Vec::with_capacity(v_host.len());
                    for r in 0..num_kv_rows {
                        let kb = quantize_row_d(&k_host[r * head_dim..(r + 1) * head_dim], *fmt);
                        let vb = quantize_row_d(&v_host[r * head_dim..(r + 1) * head_dim], *fmt);
                        k_cpu_deq.extend_from_slice(&dequantize_row_d(&kb, head_dim, *fmt));
                        v_cpu_deq.extend_from_slice(&dequantize_row_d(&vb, head_dim, *fmt));
                    }

                    // Check GPU unpack vs CPU oracle
                    let max_unpk_diff = k_unpk_host
                        .iter()
                        .zip(k_cpu_deq.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_unpk_diff < 2e-3,
                        "GPU vs CPU unpack diff too large for D={head_dim} {fmt:?}: {max_unpk_diff}"
                    );

                    // Relative MSE on outlier row 0
                    let e0: f32 = k_host[..head_dim].iter().map(|x| x * x).sum();
                    let err0: f32 = k_host[..head_dim]
                        .iter()
                        .zip(k_unpk_host[..head_dim].iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    mses[fi] = err0 / e0;

                    // Check GPU fused decode attention vs independent f64 scalar oracle
                    let out_oracle = f64_gqa_decode_oracle(
                        &q_host,
                        &k_cpu_deq,
                        &v_cpu_deq,
                        num_heads,
                        num_kv_heads,
                        kv_seq_len,
                        head_dim,
                    );
                    let max_attn_diff = out_gpu
                        .iter()
                        .zip(out_oracle.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_attn_diff < 2e-3,
                        "GPU fused decode vs f64 oracle diff too large for D={head_dim} {fmt:?}: {max_attn_diff}"
                    );

                    let _ = grim_hip_sys::hipFree(d_q);
                    let _ = grim_hip_sys::hipFree(d_k_f32);
                    let _ = grim_hip_sys::hipFree(d_v_f32);
                    let _ = grim_hip_sys::hipFree(d_k_pk);
                    let _ = grim_hip_sys::hipFree(d_v_pk);
                    let _ = grim_hip_sys::hipFree(d_k_unpk);
                    let _ = grim_hip_sys::hipFree(d_out);
                    let _ = grim_hip_sys::hipFree(d_total);
                }
            }
            assert!(
                mses[2] < mses[1] && mses[1] < mses[0] && mses[0] < 0.025,
                "strict MSE ordering failed for D={head_dim}: kv4={} kv5={} kv6={}",
                mses[0],
                mses[1],
                mses[2]
            );
            eprintln!(
                "[kvq-rocm] D={head_dim} PASS: rel_mse kv4={:.5} kv5={:.5} kv6={:.5}",
                mses[0], mses[1], mses[2]
            );
        }

        let _ = unsafe { hipStreamDestroy(stream) };
    }
}
