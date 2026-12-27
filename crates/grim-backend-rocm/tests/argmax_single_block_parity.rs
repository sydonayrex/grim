//! Parity gate for the capture-safe single-pass argmax
//! (`grim_argmax_f32_u32_single_block`, 2026-12-23 chained-draft wiring):
//! device result must equal both the host reference and the legacy
//! stage1/stage2 `gpu_argmax` on every case, including the semantics that
//! matter downstream — first index wins a tie, NaN never selected.
//!
//! Mutation: perturb the max element (or duplicate the max at a later index)
//! and the expected token must change — a vacuous always-zero pass cannot
//! satisfy this gate.
//!
//! RUN ON THIS SYSTEM: GRIM_RUN_GPU_TEST=1 GRIM_GPU_TEST=1 \
//!   cargo test -p grim-backend-rocm --test argmax_single_block_parity

use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, DType, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn host_argmax(x: &[f32]) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut idx = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if v > best || i == 0 {
            best = v;
            idx = i;
        }
    }
    idx as u32
}

#[test]
#[ignore]
fn argmax_single_block_matches_host_and_legacy() {
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    };
    let vocab = 151_936usize; // Qwen3.5-class draft-head vocab
    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 8.0
        }
    }
    // Cases: plain random, tie at a later index, NaN at the max slot,
    // all-equal (index 0 must win), single-hot.
    let mut rng = Lcg(0x5eed_u64);
    let mut cases: Vec<Vec<f32>> = Vec::new();
    for _ in 0..4 {
        cases.push((0..vocab).map(|_| rng.next_f32()).collect());
    }
    let mut tie = (0..vocab).map(|_| rng.next_f32()).collect::<Vec<_>>();
    let m = tie.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    tie[100] = m;
    tie[vocab - 7] = m; // duplicate max: FIRST index (100) must win
    cases.push(tie);
    let mut nan_at_max = (0..vocab).map(|_| rng.next_f32()).collect::<Vec<_>>();
    let m2 = nan_at_max.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let m2_i = nan_at_max.iter().position(|v| *v == m2).unwrap();
    nan_at_max[m2_i] = f32::NAN; // NaN never selected -> runner-up wins
    cases.push(nan_at_max);
    cases.push(vec![1.0f32; vocab]);
    let mut hot = vec![0.0f32; vocab];
    hot[123_456] = 3.5;
    cases.push(hot);

    for (ci, x) in cases.iter().enumerate() {
        let x_dev = CoreTensorOps::from_cpu(&dev, x, &Shape::new(vec![vocab]), DType::F32)
            .expect("upload logits");
        let out_dev = dev
            .zeros(&Shape::new(vec![256]), DType::F32)
            .expect("alloc out");
        let xp = x_dev
            .as_ref()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .unwrap()
            .device_ptr_u64()
            .unwrap();
        let op = out_dev
            .as_ref()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .unwrap()
            .device_ptr_u64()
            .unwrap();
        dev.gpu_argmax_single_block_into_dev(xp, vocab, op)
            .expect("single-block argmax launch");
        dev.synchronize();
        let got = out_dev.to_cpu_vec_f32().unwrap()[0].to_bits();
        let want = host_argmax(x);
        assert_eq!(
            got, want,
            "case {ci}: single-block argmax diverged from host"
        );
        // Cross-check against the legacy two-stage path on the same input.
        let xr = x_dev
            .as_ref()
            .as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .unwrap();
        let legacy = dev.gpu_argmax(xr).expect("legacy argmax");
        assert_eq!(legacy, want, "case {ci}: legacy argmax diverged from host");
    }
    // Mutation proof: moving the max MUST move the answer (a kernel that
    // always writes 0 or the previous token fails here).
    let mut x = (0..vocab).map(|i| (i as f32) * 1e-3).collect::<Vec<_>>();
    x[42] = 1e6;
    let x_dev = CoreTensorOps::from_cpu(&dev, &x, &Shape::new(vec![vocab]), DType::F32).unwrap();
    let out_dev = dev.zeros(&Shape::new(vec![256]), DType::F32).unwrap();
    let xp = x_dev
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .unwrap()
        .device_ptr_u64()
        .unwrap();
    let op = out_dev
        .as_ref()
        .as_any()
        .downcast_ref::<grim_backend_rocm::RocmStorage>()
        .unwrap()
        .device_ptr_u64()
        .unwrap();
    dev.gpu_argmax_single_block_into_dev(xp, vocab, op).unwrap();
    dev.synchronize();
    assert_eq!(out_dev.to_cpu_vec_f32().unwrap()[0].to_bits(), 42u32);
}
