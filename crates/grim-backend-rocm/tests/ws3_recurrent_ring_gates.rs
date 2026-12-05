//! WS3 Target A (LFM2 ShortConv) & Target B (Qwen35 KDA/GDN) T-slot ring gates.
//!
//! Run on live ROCm hardware:
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TESTS=1 cargo test -p grim-backend-rocm --test ws3_recurrent_ring_gates -- --include-ignored --test-threads=1

use grim_backend_rocm::kernels::recurrent_ring::DeviceStateRing;
use grim_backend_rocm::memory::storage::RocmStorage;
use grim_backend_rocm::RocmDevice;
use grim_tensor::dtype::DType;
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
fn gpu_target_a_short_conv1d_ring_parity_and_fork_safety() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    let (batch, channels, kernel_size) = (2usize, 64usize, 4usize);
    let state_elems = batch * channels * (kernel_size - 1);

    let proj: Vec<f32> = (0..batch * 3 * channels)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();
    let weight: Vec<f32> = (0..channels * kernel_size)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let init_state: Vec<f32> = (0..state_elems)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.07)
        .collect();

    let proj_d = upload_f32(&dev, &proj, vec![batch, 3 * channels]);
    let w_d = upload_f32(&dev, &weight, vec![channels, kernel_size]);

    // Reference: in-place short_conv1d_fused_step_into
    let ref_state_d = upload_f32(&dev, &init_state, vec![batch, channels, kernel_size - 1]);
    let ref_y_d = upload_f32(&dev, &vec![0.0; batch * channels], vec![batch, channels]);
    dev.short_conv1d_fused_step_into(
        as_rocm(proj_d.as_ref()),
        w_d.as_ref(),
        as_rocm(ref_state_d.as_ref()),
        as_rocm(ref_y_d.as_ref()),
        batch,
        channels,
        kernel_size,
    )
    .expect("ref short_conv1d_fused_step_into");
    dev.synchronize();
    let ref_y = read_f32(ref_y_d.as_ref());
    let ref_state = read_f32(ref_state_d.as_ref());

    // Ring: separate state_in -> state_out
    let state_in_d = upload_f32(&dev, &init_state, vec![batch, channels, kernel_size - 1]);
    let state_out_d = upload_f32(&dev, &vec![0.0; state_elems], vec![batch, channels, kernel_size - 1]);
    let ring_y_d = upload_f32(&dev, &vec![0.0; batch * channels], vec![batch, channels]);
    dev.short_conv1d_fused_step_ring_into(
        as_rocm(proj_d.as_ref()),
        w_d.as_ref(),
        as_rocm(state_in_d.as_ref()),
        as_rocm(state_out_d.as_ref()),
        as_rocm(ring_y_d.as_ref()),
        batch,
        channels,
        kernel_size,
    )
    .expect("short_conv1d_fused_step_ring_into");
    dev.synchronize();

    let ring_y = read_f32(ring_y_d.as_ref());
    let ring_state_in_after = read_f32(state_in_d.as_ref());
    let ring_state_out = read_f32(state_out_d.as_ref());

    // 1. Exact bitwise parity on y_out and state_out.
    assert_eq!(ring_y, ref_y, "short_conv1d ring y_out must match in-place bitwise");
    assert_eq!(ring_state_out, ref_state, "short_conv1d ring state_out must match in-place bitwise");
    // 2. Fork-safety: committed state_in is untouched.
    assert_eq!(ring_state_in_after, init_state, "committed state_in must remain untouched");
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_target_b_kda_ring_multi_token_verify_and_o1_commit() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    let (batch, num_v, num_k, head_dim) = (3usize, 4usize, 2usize, 16usize);
    let conv_ch = 2 * num_k * head_dim + num_v * head_dim;
    let val_dim = num_v * head_dim;
    let slot_elems = num_v * head_dim * head_dim;
    let ring_slots = 4usize;

    let conv_out: Vec<f32> = (0..batch * conv_ch)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    let alpha: Vec<f32> = (0..batch * num_v)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
        .collect();
    let beta: Vec<f32> = (0..batch * num_v)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
        .collect();
    let dt_bias = vec![0.1f32; num_v];
    let ssm_a = vec![-0.25f32; num_v];
    let norm_w = vec![1.0f32; head_dim];
    let init_s: Vec<f32> = (0..slot_elems)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
        .collect();

    let conv_d = upload_f32(&dev, &conv_out, vec![batch, conv_ch]);
    let alpha_d = upload_f32(&dev, &alpha, vec![batch, num_v]);
    let beta_d = upload_f32(&dev, &beta, vec![batch, num_v]);
    let db_d = upload_f32(&dev, &dt_bias, vec![num_v]);
    let sa_d = upload_f32(&dev, &ssm_a, vec![num_v]);
    let nw_d = upload_f32(&dev, &norm_w, vec![head_dim]);
    let acc_d = upload_f32(&dev, &vec![0.0; val_dim], vec![val_dim]);

    // Reference: in-place kda_gated_delta_rule_batched_into across 3 tokens.
    let ref_s_d = upload_f32(&dev, &init_s, vec![num_v, head_dim, head_dim]);
    let ref_out_d = upload_f32(&dev, &vec![0.0; batch * val_dim], vec![batch, val_dim]);
    dev.kda_gated_delta_rule_batched_into(
        conv_d.as_ref(),
        alpha_d.as_ref(),
        beta_d.as_ref(),
        db_d.as_ref(),
        sa_d.as_ref(),
        nw_d.as_ref(),
        None,
        ref_s_d.as_ref(),
        as_rocm(acc_d.as_ref()),
        as_rocm(ref_out_d.as_ref()),
        num_v,
        num_k,
        head_dim,
        1e-5,
    )
    .expect("ref kda_gated_delta_rule_batched_into");
    dev.synchronize();
    let ref_out = read_f32(ref_out_d.as_ref());
    let ref_s_final = read_f32(ref_s_d.as_ref());

    // Ring: 4-slot device ring, committed_slot = 0.
    let mut ring_host = vec![0.0f32; ring_slots * slot_elems];
    ring_host[..slot_elems].copy_from_slice(&init_s);
    let ring_d = upload_f32(&dev, &ring_host, vec![ring_slots, num_v, head_dim, head_dim]);
    let ring_out_d = upload_f32(&dev, &vec![0.0; batch * val_dim], vec![batch, val_dim]);
    let mut ring = DeviceStateRing::new(ring_slots, slot_elems * 4);

    dev.kda_gated_delta_rule_batched_ring_into(
        conv_d.as_ref(),
        alpha_d.as_ref(),
        beta_d.as_ref(),
        db_d.as_ref(),
        sa_d.as_ref(),
        nw_d.as_ref(),
        None,
        as_rocm(ring_d.as_ref()),
        &ring,
        as_rocm(acc_d.as_ref()),
        as_rocm(ring_out_d.as_ref()),
        num_v,
        num_k,
        head_dim,
        1e-5,
    )
    .expect("kda_gated_delta_rule_batched_ring_into");
    dev.synchronize();

    let ring_out = read_f32(ring_out_d.as_ref());
    let ring_all = read_f32(ring_d.as_ref());

    // 1. Output parity across all 3 tokens.
    let max_out_err = ring_out
        .iter()
        .zip(ref_out.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_out_err < 1e-5, "KDA ring output max_err={max_out_err}");

    // 2. Fork-safety: slot 0 (committed before draft) is bitwise untouched!
    assert_eq!(
        &ring_all[0..slot_elems],
        &init_s[..],
        "slot 0 (committed state) must be bitwise untouched during speculative verify"
    );

    // 3. Slot 3 (after 3 tokens) matches the in-place final state!
    let slot3 = &ring_all[3 * slot_elems..4 * slot_elems];
    let max_s_err = slot3
        .iter()
        .zip(ref_s_final.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_s_err < 1e-5, "KDA ring slot 3 state max_err={max_s_err}");

    // 4. O(1) commit of k=2 accepted tokens advances committed_slot without copying.
    ring.commit(2);
    assert_eq!(ring.committed_slot, 2);
}
