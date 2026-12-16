//! Qwen4 MoE multi-row parity: `route_and_dispatch_fused_kq_multi_row`
//! (rows >= 2) must reproduce per-row `route_and_dispatch_fused_kq_native`
//! calls, and a changed router row must change only that row.

use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_core::error::Result as GrimResult;
use grim_nn::moe::ExpertBank;
use grim_nn::Linear;
use grim_models_transformer::qwen4exp_moe_device::{
    route_and_dispatch_fused_kq_multi_row, route_and_dispatch_fused_kq_native, Qwen38FusedKqBank,
};
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::{Device, Shape, Tensor};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    RocmDevice::try_new(0).ok()
}

fn iq2xxs_dtype() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::KQuant(KQuantScheme::IQ2XXS),
    }
}

/// IQ2_XXS blocks with a finite f16 scale and patterned codes. Content is
/// irrelevant to the parity claim; only finiteness matters.
fn iq2xxs_bytes(n: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 256, 0);
    let nb = k / 256;
    let mut out = vec![0u8; n * nb * 66];
    for row in 0..n {
        for b in 0..nb {
            let off = (row * nb + b) * 66;
            // Finite small f16 scale (~9.8e-3): exponent 8, zero mantissa.
            out[off..off + 2].copy_from_slice(&0x2100u16.to_le_bytes());
            for i in 2..66 {
                out[off + i] = ((row * 13 + b * 7 + i * 5) & 0xFF) as u8;
            }
        }
    }
    out
}

fn dev_linear(
    dev: &RocmDevice,
    ord: usize,
    n: usize,
    k: usize,
) -> Linear {
    let alloc = dev.allocator_handle();
    let st = RocmStorage::copy_from_host_raw_bytes(
        &iq2xxs_bytes(n, k),
        &Shape::new(vec![n, k]),
        iq2xxs_dtype(),
        &alloc,
        ord,
    )
    .unwrap();
    let t = Tensor::new(
        std::sync::Arc::from(st),
        Shape::new(vec![n, k]),
        iq2xxs_dtype(),
        grim_tensor::dtype::QuantProvenance::default(),
        Device::Rocm(ord),
    );
    Linear::from_tensor(t, None)
}

fn dev_f32(dev: &RocmDevice, ord: usize, v: &[f32], shape: Vec<usize>) -> Tensor {
    let alloc = dev.allocator_handle();
    let st = RocmStorage::copy_from_host(
        v,
        &Shape::new(shape.clone()),
        DType::F32,
        &alloc,
        ord,
    )
    .unwrap();
    Tensor::new(
        std::sync::Arc::from(st),
        Shape::new(shape),
        DType::F32,
        grim_tensor::dtype::QuantProvenance::default(),
        Device::Rocm(ord),
    )
}

#[ignore = "ROCm Qwen4 MoE multi-row parity (m=2..4 vs per-row)"]
#[test]
fn moe_multi_row_matches_per_row() -> GrimResult<()> {
    let Some(dev) = gpu_device() else { return Ok(()) };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let ord = 0usize;
    let (hidden, inter, n_exp, top_k) = (256usize, 256usize, 4usize, 2usize);
    let bank = ExpertBank {
        gate: (0..n_exp).map(|_| dev_linear(&dev, ord, inter, hidden)).collect(),
        up: (0..n_exp).map(|_| dev_linear(&dev, ord, inter, hidden)).collect(),
        down: (0..n_exp).map(|_| dev_linear(&dev, ord, hidden, inter)).collect(),
    };
    let fused = Qwen38FusedKqBank::try_build(&bank).expect("fused bank");
    let scale = 2.5f32;
    let norm_topk = true;

    for rows in [2usize, 3, 4] {
        let x_host: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect();
        let logits_host: Vec<f32> = (0..rows * n_exp)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.1)
            .collect();

        let x = dev_f32(&dev, ord, &x_host, vec![rows, hidden]);
        let logits = dev_f32(&dev, ord, &logits_host, vec![rows, n_exp]);
        let multi = route_and_dispatch_fused_kq_multi_row(
            &x, &logits, &fused, n_exp, top_k, scale, norm_topk,
        )?
        .to_vec_f32()?;

        let mut per_row: Vec<f32> = Vec::with_capacity(rows * hidden);
        for r in 0..rows {
            let xr = dev_f32(
                &dev,
                ord,
                &x_host[r * hidden..(r + 1) * hidden],
                vec![1, hidden],
            );
            let lr = dev_f32(
                &dev,
                ord,
                &logits_host[r * n_exp..(r + 1) * n_exp],
                vec![1, n_exp],
            );
            per_row.extend(
                route_and_dispatch_fused_kq_native(
                    &xr, &lr, &fused, n_exp, top_k, scale, norm_topk,
                )?
                .to_vec_f32()?,
            );
        }

        let maxd = multi
            .iter()
            .zip(per_row.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[moe-mrow] rows={rows} max_abs_diff={maxd:.3e}");
        assert!(maxd <= 1e-5, "rows={rows}: multi-row vs per-row {maxd}");

        // Mutation control: pushing one expert of row 1 to the top changes
        // the selected SET (a uniform shift would leave the renormalized
        // top-k weights unchanged) and must change only row 1.
        if rows > 1 {
            let mut mutated = logits_host.clone();
            mutated[n_exp] += 30.0;
            let logits_m = dev_f32(&dev, ord, &mutated, vec![rows, n_exp]);
            let after = route_and_dispatch_fused_kq_multi_row(
                &x, &logits_m, &fused, n_exp, top_k, scale, norm_topk,
            )?
            .to_vec_f32()?;
            let row0 = multi[..hidden]
                .iter()
                .zip(after[..hidden].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let row1 = multi[hidden..2 * hidden]
                .iter()
                .zip(after[hidden..2 * hidden].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(row0, 0.0, "rows={rows}: row 0 must be unchanged");
            assert!(row1 > 0.0, "rows={rows}: row 1 must change (router row changed)");
        }
    }
    Ok(())
}
