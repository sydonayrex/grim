//! The v2 scan kernel's commit-plane rows must equal the batched core's rows.
//!
//! The commit plane is exact (see `gdn_commit_parity`, `conv_commit_parity`),
//! so a wrong committed state at m=3 can only come from the rows the scan
//! records. The batched core is the reference: same token data, one M=1 call
//! per row, rows written by `KdaWindowRows { row: t }`.

use grim_backend_rocm::device::device_recurrent::KdaWindowRows;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{RecurrentOps as _, RocmDevice};
use grim_tensor::backend::MemoryOps as _;
use grim_tensor::{CoreTensorOps, DType, Shape};

const NUM_V: usize = 48;
const NUM_K: usize = 16;
const HD: usize = 128;
const T: usize = 2;

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 0.2 - 0.1
}

fn up(dev: &RocmDevice, v: &[f32], shape: Vec<usize>) -> Box<dyn grim_tensor::BackendStorage> {
    CoreTensorOps::from_cpu(dev, v, &Shape::new(shape), DType::F32).expect("upload")
}

fn read(s: &dyn grim_tensor::BackendStorage) -> Vec<f32> {
    grim_backend_rocm::device::util::as_rocm(s)
        .expect("rocm")
        .copy_to_host()
        .expect("d2h")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn scan_recorded_rows_equal_batched_core_rows() {
    let _lock = take_gpu_test_lock_logged();
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GPU (GRIM_GPU_TEST=1)");
        return;
    }
    let Ok(dev) = RocmDevice::try_new(0) else {
        eprintln!("[SKIP] device 0 unavailable");
        return;
    };
    let mut seed = 0xBEEFu64;
    let conv_dim = (2 * NUM_K + NUM_V) * HD;
    let state_len = NUM_V * HD * HD;
    let tok: Vec<f32> = (0..conv_dim).map(|_| rand_f32(&mut seed)).collect();
    let alpha: Vec<f32> = (0..NUM_V).map(|_| rand_f32(&mut seed)).collect();
    let beta: Vec<f32> = (0..NUM_V).map(|_| rand_f32(&mut seed)).collect();
    let dt_bias: Vec<f32> = (0..NUM_V).map(|_| rand_f32(&mut seed) * 0.1).collect();
    let ssm_a: Vec<f32> = (0..NUM_V).map(|_| rand_f32(&mut seed) * 0.1).collect();
    let norm_w: Vec<f32> = (0..HD).map(|_| 1.0 + rand_f32(&mut seed) * 0.01).collect();
    let z: Vec<f32> = (0..T * NUM_V * HD).map(|_| rand_f32(&mut seed)).collect();
    let s0: Vec<f32> = (0..state_len).map(|_| rand_f32(&mut seed) * 0.5).collect();

    let conv_t = up(&dev, &tok, vec![1, conv_dim]);
    let alpha_t = up(&dev, &alpha, vec![1, NUM_V]);
    let beta_t = up(&dev, &beta, vec![1, NUM_V]);
    let dt_t = up(&dev, &dt_bias, vec![NUM_V]);
    let a_t = up(&dev, &ssm_a, vec![NUM_V]);
    let nw_t = up(&dev, &norm_w, vec![HD]);
    let z_t = up(&dev, &z, vec![T, NUM_V * HD]);
    let src = up(&dev, &s0, vec![state_len]);

    // 2-row conv/alpha/beta for the scan entry (same token repeated).
    let conv2: Vec<f32> = tok.iter().chain(tok.iter()).copied().collect();
    let alpha2: Vec<f32> = alpha.iter().chain(alpha.iter()).copied().collect();
    let beta2: Vec<f32> = beta.iter().chain(beta.iter()).copied().collect();
    let conv2_t = up(&dev, &conv2, vec![T, conv_dim]);
    let alpha2_t = up(&dev, &alpha2, vec![T, NUM_V]);
    let beta2_t = up(&dev, &beta2, vec![T, NUM_V]);

    // Reference: batched core, one row per call.
    let s_core = dev
        .alloc_storage(&Shape::new(vec![state_len]), DType::F32)
        .expect("alloc core state");
    dev.copy_slice_range(&*s_core, 0, &*src, 0, state_len)
        .expect("seed core");
    let acc = dev
        .alloc_storage(&Shape::new(vec![NUM_V * HD]), DType::F32)
        .expect("alloc acc");
    let out1 = dev
        .alloc_storage(&Shape::new(vec![1, NUM_V * HD]), DType::F32)
        .expect("alloc out1");
    let acc_r = grim_backend_rocm::device::util::as_rocm(&*acc).expect("acc");
    let out1_r = grim_backend_rocm::device::util::as_rocm(&*out1).expect("out1");
    let nk_core = dev
        .alloc_storage(&Shape::new(vec![T * NUM_K * HD]), DType::F32)
        .expect("alloc nk core");
    let v_core = dev
        .alloc_storage(&Shape::new(vec![T * NUM_V * HD]), DType::F32)
        .expect("alloc v core");
    let dec_core = dev
        .alloc_storage(&Shape::new(vec![T * NUM_V]), DType::F32)
        .expect("alloc decay core");
    let bet_core = dev
        .alloc_storage(&Shape::new(vec![T * NUM_V]), DType::F32)
        .expect("alloc beta core");
    for t in 0..T {
        let nk_view = KdaWindowRows {
            nk: &*nk_core,
            v: &*v_core,
            decay: &*dec_core,
            beta: &*bet_core,
            row: t,
        };
        dev.kda_gated_delta_rule_batched_into_win(
            conv_t.as_ref(),
            alpha_t.as_ref(),
            beta_t.as_ref(),
            dt_t.as_ref(),
            a_t.as_ref(),
            nw_t.as_ref(),
            Some(z_t.as_ref()),
            &*s_core,
            acc_r,
            out1_r,
            NUM_V,
            NUM_K,
            HD,
            1e-6,
            Some(nk_view),
        )
        .expect("core row");
    }

    // Candidate: the v2 scan entry recording the same rows.
    let s_scan = dev
        .alloc_storage(&Shape::new(vec![state_len]), DType::F32)
        .expect("alloc scan state");
    dev.copy_slice_range(&*s_scan, 0, &*src, 0, state_len)
        .expect("seed scan");
    let nk_s = dev
        .alloc_storage(&Shape::new(vec![T * NUM_K * HD]), DType::F32)
        .expect("alloc nk scan");
    let v_s = dev
        .alloc_storage(&Shape::new(vec![T * NUM_V * HD]), DType::F32)
        .expect("alloc v scan");
    let dec_s = dev
        .alloc_storage(&Shape::new(vec![T * NUM_V]), DType::F32)
        .expect("alloc decay scan");
    let bet_s = dev
        .alloc_storage(&Shape::new(vec![T * NUM_V]), DType::F32)
        .expect("alloc beta scan");
    dev.kda_gated_delta_rule_scan_win(
        conv2_t.as_ref(),
        alpha2_t.as_ref(),
        beta2_t.as_ref(),
        dt_t.as_ref(),
        a_t.as_ref(),
        nw_t.as_ref(),
        Some(z_t.as_ref()),
        &*s_scan,
        T,
        NUM_V,
        NUM_K,
        HD,
        1e-6,
        &Shape::new(vec![T, NUM_V * HD]),
        Some(nk_s.as_ref()),
        Some(v_s.as_ref()),
        Some(dec_s.as_ref()),
        Some(bet_s.as_ref()),
    )
    .expect("scan rows");
    dev.synchronize();

    let cmp =
        |name: &str, a: &dyn grim_tensor::BackendStorage, b: &dyn grim_tensor::BackendStorage| {
            let (x, y) = (read(a), read(b));
            let max_d = x
                .iter()
                .zip(&y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[rows-parity] {name}: max|scan-core|={max_d:.3e} ({} elems)",
                x.len()
            );
            max_d
        };
    let d_nk = cmp("nk", &*nk_core, &*nk_s);
    let d_v = cmp("v", &*v_core, &*v_s);
    let d_dec = cmp("decay", &*dec_core, &*dec_s);
    let d_bet = cmp("beta", &*bet_core, &*bet_s);
    let d_state = cmp("state", &*s_core, &*s_scan);
    // nk is ulp-off (k-norm reduction order); state lands 1.5e-8 apart.
    assert!(
        d_nk <= 1e-6 && d_v == 0.0 && d_dec == 0.0 && d_bet == 0.0,
        "v2 scan rows differ from the batched core rows"
    );
    assert!(d_state <= 1e-6, "v2 scan state differs");
}
