//! Live gfx1201 GPU gates for WS-E (fail-loud Q8_1 finite guard) and
//! WS-B Option 1 (single-launch fused GDN step + head RMSNorm + SiLU gate).
//!
//! Run:
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TESTS=1 cargo test -p grim-backend-rocm --test ws_b_e_kernel_gates -- --include-ignored --test-threads=1

use grim_backend_rocm::memory::storage::RocmStorage;
use grim_backend_rocm::RocmDevice;
use grim_tensor::dtype::{ArithType, DType, Storage};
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

fn as_rocm(b: &dyn BackendStorage) -> &RocmStorage {
    b.as_any().downcast_ref::<RocmStorage>().expect("RocmStorage")
}

fn upload_f32(dev: &RocmDevice, data: &[f32], shape: Vec<usize>) -> Box<dyn BackendStorage> {
    let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
    MemoryOps::from_cpu_bytes(dev, &bytes, &Shape::new(shape), DType::F32).expect("upload f32")
}

fn read_f32(s: &dyn BackendStorage) -> Vec<f32> {
    let raw = as_rocm(s).copy_to_host().expect("download f32");
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_ws_e_q81_checked_reports_nonfinite_and_keeps_scales_finite() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    let (m, k) = (2usize, 64usize);
    let q81_bytes = (k / 32) * 36 * m;
    let u8_ty = DType { arith: ArithType::U8, storage: Storage::Native };

    // 1. Clean finite input -> flag == 0.
    let clean: Vec<f32> = (0..m * k).map(|i| ((i % 15) as f32 - 7.0) * 0.1).collect();
    let src_clean = upload_f32(&dev, &clean, vec![m, k]);
    let dst_q81 = MemoryOps::from_cpu_bytes(&dev, &vec![0u8; q81_bytes], &Shape::new(vec![q81_bytes]), u8_ty.clone()).unwrap();
    let flag_buf = MemoryOps::from_cpu_bytes(&dev, &0u32.to_le_bytes(), &Shape::new(vec![1]), DType::U32).unwrap();

    dev.launch_quantize_q8_1_checked(as_rocm(src_clean.as_ref()), as_rocm(dst_q81.as_ref()), as_rocm(flag_buf.as_ref()), m, k)
        .expect("q81 checked clean");
    dev.synchronize();
    let f_clean = u32::from_le_bytes(as_rocm(flag_buf.as_ref()).copy_to_host().unwrap()[..4].try_into().unwrap());
    assert_eq!(f_clean, 0, "clean input must not trip nonfinite_flag");

    // 2. Inject Inf in lane 15 (tests amax loop) and NaN in lane 0 of row 1.
    let mut poisoned = clean.clone();
    poisoned[15] = f32::INFINITY;
    poisoned[k] = f32::NAN;
    let src_bad = upload_f32(&dev, &poisoned, vec![m, k]);
    let flag_buf2 = MemoryOps::from_cpu_bytes(&dev, &0u32.to_le_bytes(), &Shape::new(vec![1]), DType::U32).unwrap();

    dev.launch_quantize_q8_1_checked(as_rocm(src_bad.as_ref()), as_rocm(dst_q81.as_ref()), as_rocm(flag_buf2.as_ref()), m, k)
        .expect("q81 checked poisoned");
    dev.synchronize();
    let f_bad = u32::from_le_bytes(as_rocm(flag_buf2.as_ref()).copy_to_host().unwrap()[..4].try_into().unwrap());
    assert_eq!(f_bad, 1, "NaN/Inf in lane 0 or lane 15 must set nonfinite_flag");

    // Verify all emitted Q8_1.d and Q8_1.s are finite.
    let q81_raw = as_rocm(dst_q81.as_ref()).copy_to_host().unwrap();
    for blk in q81_raw.chunks_exact(36) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let s = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        assert!(d.is_finite() && s.is_finite(), "Q8_1 header must stay finite: d={d}, s={s}");
    }
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_ws_b_gdn_step_norm_fused_matches_two_launch_reference() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    let (num_v, num_k, head_dim) = (4usize, 2usize, 32usize);
    let conv_ch = 2 * num_k * head_dim + num_v * head_dim;
    let val_dim = num_v * head_dim;
    let state_elems = num_v * head_dim * head_dim;

    let conv_out: Vec<f32> = (0..conv_ch).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let alpha: Vec<f32> = (0..num_v).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let beta: Vec<f32> = (0..num_v).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
    let dt_bias = vec![0.1f32; num_v];
    let ssm_a = vec![-0.25f32; num_v];
    let norm_w: Vec<f32> = (0..head_dim).map(|i| 0.8 + (i as f32) * 0.01).collect();
    let z: Vec<f32> = (0..val_dim).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let init_s: Vec<f32> = (0..state_elems).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();

    let conv_d = upload_f32(&dev, &conv_out, vec![1, conv_ch]);
    let alpha_d = upload_f32(&dev, &alpha, vec![1, num_v]);
    let beta_d = upload_f32(&dev, &beta, vec![1, num_v]);
    let db_d = upload_f32(&dev, &dt_bias, vec![num_v]);
    let sa_d = upload_f32(&dev, &ssm_a, vec![num_v]);
    let nw_d = upload_f32(&dev, &norm_w, vec![head_dim]);
    let z_d = upload_f32(&dev, &z, vec![1, val_dim]);
    let acc_d = upload_f32(&dev, &vec![0.0; val_dim], vec![val_dim]);

    // Reference: 2-launch kda_gated_delta_rule_batched_into
    let ref_s_d = upload_f32(&dev, &init_s, vec![num_v, head_dim, head_dim]);
    let ref_out_d = upload_f32(&dev, &vec![0.0; val_dim], vec![1, val_dim]);
    dev.kda_gated_delta_rule_batched_into(
        conv_d.as_ref(), alpha_d.as_ref(), beta_d.as_ref(), db_d.as_ref(), sa_d.as_ref(),
        nw_d.as_ref(), Some(z_d.as_ref()), ref_s_d.as_ref(), as_rocm(acc_d.as_ref()),
        as_rocm(ref_out_d.as_ref()), num_v, num_k, head_dim, 1e-5,
    ).expect("ref 2-launch kda");
    dev.synchronize();
    let ref_out = read_f32(ref_out_d.as_ref());
    let ref_s = read_f32(ref_s_d.as_ref());

    // WS-B Option 1: 1-launch grim_gdn_step_norm_fused
    let fused_sin_d = upload_f32(&dev, &init_s, vec![num_v, head_dim, head_dim]);
    let fused_sout_d = upload_f32(&dev, &vec![0.0; state_elems], vec![num_v, head_dim, head_dim]);
    let fused_out_d = upload_f32(&dev, &vec![0.0; val_dim], vec![1, val_dim]);
    dev.gdn_step_norm_fused_into(
        conv_d.as_ref(), alpha_d.as_ref(), beta_d.as_ref(), db_d.as_ref(), sa_d.as_ref(),
        nw_d.as_ref(), Some(z_d.as_ref()), as_rocm(fused_sin_d.as_ref()),
        Some(as_rocm(fused_sout_d.as_ref())), as_rocm(fused_out_d.as_ref()),
        num_v, num_k, head_dim, 1e-5,
    ).expect("1-launch gdn_step_norm_fused");
    dev.synchronize();

    let fused_out = read_f32(fused_out_d.as_ref());
    let fused_s = read_f32(fused_sout_d.as_ref());

    let max_out_err = fused_out.iter().zip(ref_out.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_s_err = fused_s.iter().zip(ref_s.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_out_err < 1e-5, "WS-B fused out max_err={max_out_err}");
    assert!(max_s_err < 1e-5, "WS-B fused state max_err={max_s_err}");
}
