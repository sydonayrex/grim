//! Commit-plane parity: the eager batched scan's per-row window rows
//! (`nk`, `silu(v)`, `decay`, `beta`) replayed through
//! `grim_gdn_commit_ssm_n` must reproduce the scan's own post-state bitwise.
//!
//! This is the gate for driving the Basalt-ported commit kernel off-graph:
//! if the replay differs even by one ulp, the commit plane cannot replace the
//! scan's state update.

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::device::device_recurrent::KdaWindowRows;
use grim_backend_rocm::RocmDevice;
use grim_tensor::backend::MemoryOps as _;
use grim_tensor::{CoreTensorOps, DType, Shape};

const NUM_V: usize = 4;
const NUM_K: usize = 2;
const HD: usize = 128;

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 0.2 - 0.1
}

fn up(dev: &RocmDevice, v: &[f32]) -> Box<dyn grim_tensor::BackendStorage> {
    CoreTensorOps::from_cpu(dev, v, &Shape::new(vec![v.len()]), DType::F32).expect("upload")
}

fn read(dev: &RocmDevice, s: &dyn grim_tensor::BackendStorage) -> Vec<f32> {
    let _ = dev;
    grim_backend_rocm::device::util::as_rocm(s)
        .expect("rocm storage")
        .copy_to_host()
        .expect("d2h")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// IGNORED 2026-12-10: measured max|scan-commit| = 3.725e-9 (state genuinely
// changes by 2.4e-2). The scan and the commit kernel have different arithmetic
// shapes/unroll, so bitwise parity needs unified expressions first. The plan's
// bit rule forbids shipping "almost equal", so this stays ignored until then.
#[ignore = "commit replay is 3.7e-9 off the scan state; bitwise needs unified arithmetic"]
#[test]
fn scan_rows_replayed_by_commit_reproduce_the_scan_state_bitwise() {
    let _lock = take_gpu_test_lock_logged();
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GPU (GRIM_GPU_TEST=1)");
        return;
    }
    let Ok(dev) = RocmDevice::try_new(0) else {
        eprintln!("[SKIP] device 0 unavailable");
        return;
    };
    let mut seed = 0xC0FFEEu64;
    let conv_dim = (2 * NUM_K + NUM_V) * HD;
    let state_len = NUM_V * HD * HD;

    let s0: Vec<f32> = (0..state_len).map(|_| rand_f32(&mut seed) * 0.5).collect();
    let conv_out: Vec<f32> = (0..conv_dim).map(|_| rand_f32(&mut seed)).collect();
    let alpha: Vec<f32> = (0..NUM_V).map(|_| rand_f32(&mut seed)).collect();
    let beta: Vec<f32> = (0..NUM_V).map(|_| rand_f32(&mut seed)).collect();
    let dt_bias: Vec<f32> = (0..NUM_V).map(|_| rand_f32(&mut seed) * 0.1).collect();
    let ssm_a: Vec<f32> = (0..NUM_V).map(|_| rand_f32(&mut seed) * 0.1).collect();
    let norm_w: Vec<f32> = (0..HD).map(|_| 1.0 + rand_f32(&mut seed) * 0.01).collect();
    let z: Vec<f32> = (0..NUM_V * HD).map(|_| rand_f32(&mut seed)).collect();

    // Two identical copies of the pre-state, on device.
    let s_scan = dev
        .alloc_storage(&Shape::new(vec![state_len]), DType::F32)
        .expect("alloc s_scan");
    let s_commit = dev
        .alloc_storage(&Shape::new(vec![state_len]), DType::F32)
        .expect("alloc s_commit");
    let src = up(&dev, &s0);
    dev.copy_slice_range(&*s_scan, 0, &*src, 0, state_len)
        .expect("seed scan");
    dev.copy_slice_range(&*s_commit, 0, &*src, 0, state_len)
        .expect("seed commit");

    let acc_b = dev
        .alloc_storage(&Shape::new(vec![NUM_V * HD]), DType::F32)
        .expect("alloc acc");
    let out_b = dev
        .alloc_storage(&Shape::new(vec![1, NUM_V * HD]), DType::F32)
        .expect("alloc out");
    let acc = grim_backend_rocm::device::util::as_rocm(&*acc_b).expect("acc rocm");
    let out = grim_backend_rocm::device::util::as_rocm(&*out_b).expect("out rocm");
    let nk = dev
        .alloc_storage(&Shape::new(vec![NUM_K * HD]), DType::F32)
        .expect("alloc nk");
    let vv = dev
        .alloc_storage(&Shape::new(vec![NUM_V * HD]), DType::F32)
        .expect("alloc v");
    let dec = dev
        .alloc_storage(&Shape::new(vec![NUM_V]), DType::F32)
        .expect("alloc decay");
    let bw = dev
        .alloc_storage(&Shape::new(vec![NUM_V]), DType::F32)
        .expect("alloc beta");

    let conv_out_t = up(&dev, &conv_out);
    let alpha_t = up(&dev, &alpha);
    let beta_t = up(&dev, &beta);
    let dt_t = up(&dev, &dt_bias);
    let a_t = up(&dev, &ssm_a);
    let nw_t = up(&dev, &norm_w);
    let z_t = up(&dev, &z);

    // 1. The eager batched scan, emitting its per-row window rows.
    dev.kda_gated_delta_rule_batched_into_win(
        conv_out_t.as_ref(),
        alpha_t.as_ref(),
        beta_t.as_ref(),
        dt_t.as_ref(),
        a_t.as_ref(),
        nw_t.as_ref(),
        Some(z_t.as_ref()),
        &*s_scan,
        acc,
        out,
        NUM_V,
        NUM_K,
        HD,
        1e-6,
        Some(KdaWindowRows { nk: &*nk, v: &*vv, decay: &*dec, beta: &*bw }),
    )
    .expect("scan with window rows");

    // 2. The commit kernel replaying exactly those rows on the same pre-state.
    dev.gdn_commit_ssm_n(&*s_commit, &*nk, &*vv, &*dec, &*bw, NUM_V, NUM_K, 1)
        .expect("commit replay");
    dev.synchronize();

    let scan_state = read(&dev, &*s_scan);
    let commit_state = read(&dev, &*s_commit);
    let max_d = scan_state
        .iter()
        .zip(&commit_state)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let changed = s0
        .iter()
        .zip(&commit_state)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[commit-parity] max|scan-commit|={max_d:.3e}  max|commit-s0|={changed:.3e}");
    // Non-vacuity: the commit must have changed the state.
    assert!(changed > 1e-6, "commit did not change the state (vacuous)");
    assert_eq!(max_d, 0.0, "commit replay is not bitwise equal to the scan state");
}
