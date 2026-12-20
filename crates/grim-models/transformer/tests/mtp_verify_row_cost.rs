//! Lane J (J1): per-row cost of the MTP verify attention window.
//!
//! Measures the M-row FlashDecoding launch (`launch_flash_decode_mrows_for_ab`)
//! at M=1..4 over one shared KV tile, with and without the per-row KV length
//! arm (`GRIM_MTP_MROW_ATTN_KVLEN`). The campaign gate is M3/M2 <= 1.35: a
//! third verify row must not cost more than 1.35x the second.
//!
//! This is a cost measurement of the attention stage that `qwen35.rs` runs for
//! every verify window, driven through the public device entry (no kernel
//! edits). It prints a table; it does not assert the gate so a failing arm
//! still reports its numbers.
//!
//! RUN (serialized under the campaign GPU lock):
//!   flock /tmp/grim-gpu.lock env GRIM_GPU_TEST=1 cargo test --release \
//!     -p grim-models-transformer --test mtp_verify_row_cost -- --ignored --nocapture

use std::time::Instant;

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, DType, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Median launch time (ms) over `iters` launches of one M-row window.
#[allow(clippy::too_many_arguments)]
fn time_mrows(
    dev: &RocmDevice,
    q: &dyn grim_tensor::backend::BackendStorage,
    k: &dyn grim_tensor::backend::BackendStorage,
    v: &dyn grim_tensor::backend::BackendStorage,
    out: &dyn grim_tensor::backend::BackendStorage,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    kv: usize,
    rows: usize,
    per_row: bool,
) -> f64 {
    let q_s = grim_backend_rocm::device::util::as_rocm(q).expect("q rocm");
    let k_s = grim_backend_rocm::device::util::as_rocm(k).expect("k rocm");
    let v_s = grim_backend_rocm::device::util::as_rocm(v).expect("v rocm");
    let o_s = grim_backend_rocm::device::util::as_rocm(out).expect("o rocm");
    for _ in 0..5 {
        dev.launch_flash_decode_mrows_for_ab(q_s, k_s, v_s, o_s, heads, kv_heads, dim, kv, rows, per_row)
            .expect("warmup m-row launch");
    }
    dev.synchronize();
    let iters = 40;
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        dev.launch_flash_decode_mrows_for_ab(q_s, k_s, v_s, o_s, heads, kv_heads, dim, kv, rows, per_row)
            .expect("timed m-row launch");
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median(samples)
}

#[test]
#[ignore = "ROCm M-row attention cost sweep (GRIM_GPU_TEST=1)"]
fn mtp_attn_row_cost_m1_to_m4() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        return;
    };

    // 27B-class GQA attention: 40 query heads over 8 KV heads at head_dim 128,
    // plus the 48/16 KDA-value geometry as a second window shape.
    let mut seed = 0xABCD_1234u64;
    for (heads, kv_heads, dim) in [(24usize, 4usize, 256usize), (40, 8, 128), (48, 16, 128)] {
    for kv in [512usize, 4096, 8192, 16384, 32768] {
        // One KV tile shared by every row and every arm of this sweep.
        let k_data: Vec<f32> = (0..kv * kv_heads * dim).map(|_| rand_f32(&mut seed)).collect();
        let v_data: Vec<f32> = (0..kv * kv_heads * dim).map(|_| rand_f32(&mut seed)).collect();
        let k = CoreTensorOps::from_cpu(&dev, &k_data, &Shape::new(vec![kv, kv_heads, dim]), DType::F32)
            .expect("upload k");
        let v = CoreTensorOps::from_cpu(&dev, &v_data, &Shape::new(vec![kv, kv_heads, dim]), DType::F32)
            .expect("upload v");

        let mut ms = [[0.0f64; 4]; 2]; // [per_row arm][rows]
        for (arm, per_row) in [false, true].into_iter().enumerate() {
            for rows in 1..=4usize {
                let q_data: Vec<f32> = (0..rows * heads * dim).map(|_| rand_f32(&mut seed)).collect();
                let q = CoreTensorOps::from_cpu(
                    &dev,
                    &q_data,
                    &Shape::new(vec![rows, heads, dim]),
                    DType::F32,
                )
                .expect("upload q");
                let out = CoreTensorOps::zeros(&dev, &Shape::new(vec![rows, heads, dim]), DType::F32)
                    .expect("out zeros");
                ms[arm][rows - 1] = time_mrows(
                    &dev, q.as_ref(), k.as_ref(), v.as_ref(), out.as_ref(), heads, kv_heads, dim, kv, rows, per_row,
                );
            }
        }
        for (arm, per_row) in [false, true].into_iter().enumerate() {
            let m = &ms[arm];
            eprintln!(
                "[j1] kv={kv} per_row={per_row} ms: M1={:.4} M2={:.4} M3={:.4} M4={:.4}  \
                 M3/M2={:.3} M4/M3={:.3} M4/M1={:.3}",
                m[0],
                m[1],
                m[2],
                m[3],
                m[2] / m[1],
                m[3] / m[2],
                m[3] / m[0]
            );
        }
        let gate_plain = ms[0][2] / ms[0][1];
        let gate_row = ms[1][2] / ms[1][1];
        eprintln!(
            "[j1] kv={kv} GATE M3/M2<=1.35: shared-kv arm {:.3} ({})  per-row-kv arm {:.3} ({})",
            gate_plain,
            if gate_plain <= 1.35 { "PASS" } else { "FAIL" },
            gate_row,
            if gate_row <= 1.35 { "PASS" } else { "FAIL" },
        );
    } 
    }
}
