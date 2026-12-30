//! Conv-state half of the commit plane: `grim_gdn_commit_conv_n` must advance
//! the short-conv ring by exactly the rows the scan appended.
//!
//! The SSM half is covered by `gdn_commit_parity` (bitwise at the real
//! geometry). The conv ring is a per-channel shift register
//! `[oldest .. newest]`, so committing `n` rows in one launch must reproduce
//! `n` sequential `short_conv1d_causal_step` launches bitwise.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_tensor::backend::MemoryOps as _;
use grim_tensor::{CoreTensorOps, DType, Shape};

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
fn conv_commit_two_rows_reproduces_two_conv_steps() {
    let _lock = take_gpu_test_lock_logged();
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GPU (GRIM_GPU_TEST=1)");
        return;
    }
    let Ok(dev) = RocmDevice::try_new(0) else {
        eprintln!("[SKIP] device 0 unavailable");
        return;
    };
    let (channels, ks) = (64usize, 4usize);
    let km1 = ks - 1;
    let n = 2usize;
    let mut seed = 0xC0DEu64;
    let state0: Vec<f32> = (0..channels * km1).map(|_| rand_f32(&mut seed)).collect();
    let weight: Vec<f32> = (0..channels * ks).map(|_| rand_f32(&mut seed)).collect();
    let x: Vec<f32> = (0..n * channels).map(|_| rand_f32(&mut seed)).collect();

    let w = up(&dev, &weight, vec![channels, ks]);
    let s_ref = dev
        .alloc_storage(&Shape::new(vec![channels * km1]), DType::F32)
        .expect("alloc ref");
    let s_com = dev
        .alloc_storage(&Shape::new(vec![channels * km1]), DType::F32)
        .expect("alloc com");
    let src = up(&dev, &state0, vec![channels * km1]);
    dev.copy_slice_range(&*s_ref, 0, &*src, 0, channels * km1)
        .expect("seed ref");
    dev.copy_slice_range(&*s_com, 0, &*src, 0, channels * km1)
        .expect("seed com");

    // Reference: n sequential conv steps.
    for t in 0..n {
        let xt = up(
            &dev,
            &x[t * channels..(t + 1) * channels],
            vec![1, channels],
        );
        let out = dev
            .alloc_storage(&Shape::new(vec![1, channels]), DType::F32)
            .expect("alloc out");
        let out_r = grim_backend_rocm::device::util::as_rocm(&*out).expect("out rocm");
        dev.short_conv1d_causal_step_into(xt.as_ref(), w.as_ref(), None, &*s_ref, out_r)
            .expect("conv step");
    }
    // Commit: one launch for the same n rows.
    let qkv = up(&dev, &x, vec![n, channels]);
    dev.gdn_commit_conv_n(&*s_com, qkv.as_ref(), channels, km1, n)
        .expect("conv commit");
    dev.synchronize();

    let reference = read(&*s_ref);
    let committed = read(&*s_com);
    let max_d = reference
        .iter()
        .zip(&committed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let changed = state0
        .iter()
        .zip(&committed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[conv-commit-parity] max|steps-commit|={max_d:.3e}  max|commit-s0|={changed:.3e}");
    assert!(changed > 1e-6, "commit did not change the ring (vacuous)");
    assert_eq!(
        max_d, 0.0,
        "conv commit is not bitwise the sequential steps"
    );

    // Negative-control mutant: commit n-1 rows instead of n on a freshly seeded
    // ring and prove the gate catches the off-by-one row count.
    let s_mut = dev
        .alloc_storage(&Shape::new(vec![channels * km1]), DType::F32)
        .expect("alloc mut");
    dev.copy_slice_range(&*s_mut, 0, &*src, 0, channels * km1)
        .expect("seed mut");
    dev.gdn_commit_conv_n(&*s_mut, qkv.as_ref(), channels, km1, n - 1)
        .expect("conv commit mutant");
    dev.synchronize();
    let mutated = read(&*s_mut);
    let mut_d = reference
        .iter()
        .zip(&mutated)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[conv-commit-parity] mutant(n-1) max|steps-mutant|={mut_d:.3e}");
    assert!(
        mut_d > 0.0,
        "negative-control mutant (n-1) was not caught: max_d == 0.0"
    );
}
