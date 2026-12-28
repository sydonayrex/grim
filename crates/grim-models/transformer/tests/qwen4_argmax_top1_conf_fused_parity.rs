//! Tier-2 bitwise GPU parity for the fused Qwen4 MTP draft-step
//! `(argmax_id, top1_softmax_confidence)` path.
//!
//! `argmax_and_conf_last_row_on_device` (one `grim_ghost_raven_argmax_top1_conf_f32`
//! launch, one 8-byte D2H on a persistent device buffer) must match the separate
//! `argmax_last_row_on_device` + `top1_confidence_on_device` pair bitwise
//! (`f32::to_bits()`) on ties, uniform, spread, last-index-max and multi-row
//! logits.
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-models-transformer \
//!      --release --test qwen4_argmax_top1_conf_fused_parity -- --test-threads=1 --nocapture

use std::sync::Arc;

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::Result as GrimResult;
use grim_tensor::{DType, Device, QuantProvenance, Shape, Tensor};

use grim_models_transformer::qwen4exp_flash_next::{
    argmax_and_conf_last_row_on_device, argmax_last_row_on_device, top1_confidence_on_device,
};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    // Registers the process-wide handle required by `RocmDevice::shared_if_alive`.
    let _ = RocmDevice::shared(0);
    RocmDevice::try_new(0).ok()
}

fn dev_f32(dev: &RocmDevice, ord: usize, v: &[f32], shape: Vec<usize>) -> GrimResult<Tensor> {
    let st = RocmStorage::copy_from_host(
        v,
        &Shape::new(shape.clone()),
        DType::F32,
        &dev.allocator_handle(),
        ord,
    )?;
    Ok(Tensor::new(
        Arc::from(st),
        Shape::new(shape),
        DType::F32,
        QuantProvenance::default(),
        Device::Rocm(ord),
    ))
}

fn lcg(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push(((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0);
    }
    out
}

#[test]
fn fused_argmax_top1_conf_bitwise_parity() -> GrimResult<()> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let _lock = take_gpu_test_lock_logged();
    let ord = dev.ordinal();

    for n in [1024usize, 4096, 248_320] {
        let spread = lcg(0x1234_5678_9abc_def0 ^ (n as u64), n);
        let mut ties = spread.clone();
        ties[n / 4] = 12.0;
        ties[(3 * n) / 4] = 12.0;
        let uniform = vec![0.5f32; n];
        let mut last_max = vec![-1.0f32; n];
        last_max[n - 1] = 4.25;

        let rows: Vec<(&str, Vec<f32>)> = vec![
            ("spread", spread.clone()),
            ("ties", ties),
            ("uniform", uniform),
            ("last_index_max", last_max),
        ];
        for (label, row) in rows {
            let t_dev = dev_f32(&dev, ord, &row, vec![1, n])?;
            let want_id = argmax_last_row_on_device(&t_dev)?;
            let want_conf = top1_confidence_on_device(&t_dev)?;
            let (got_id, got_conf) = argmax_and_conf_last_row_on_device(&t_dev)?;
            println!(
                "[T2-FUSED] n={n} {label}: id={got_id}/{want_id} conf={got_conf:?}/{want_conf:?} bits={:#010x}/{:#010x}",
                got_conf.to_bits(),
                want_conf.to_bits()
            );
            assert_eq!(got_id, want_id, "n={n} {label}: argmax id mismatch");
            assert_eq!(
                got_conf.to_bits(),
                want_conf.to_bits(),
                "n={n} {label}: confidence not bitwise equal"
            );
        }

        // Multi-row [2, n]: fused path must take the last row only.
        let mut stacked = Vec::with_capacity(2 * n);
        stacked.extend_from_slice(&vec![7.5f32; n]);
        stacked.extend_from_slice(&spread);
        let t_dev = dev_f32(&dev, ord, &stacked, vec![2, n])?;
        let want_id = argmax_last_row_on_device(&t_dev)?;
        let want_conf = top1_confidence_on_device(&t_dev)?;
        let (got_id, got_conf) = argmax_and_conf_last_row_on_device(&t_dev)?;
        assert_eq!(got_id, want_id, "n={n} multi-row: argmax id mismatch");
        assert_eq!(
            got_conf.to_bits(),
            want_conf.to_bits(),
            "n={n} multi-row: confidence not bitwise equal"
        );
    }
    Ok(())
}
