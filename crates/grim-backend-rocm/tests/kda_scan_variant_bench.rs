//! GDN scan variant bench: v3_reg128 (sequential, the default) vs v4_wy32
//! (chunked WMMA, GRIM_KDA_SCAN_CHUNKED=1) at 27B geometry
//! (nv=48, nk=16, d_state=128), seq_len 128..4096.
//!
//! Reports ms/launch and effective TFLOPS for each arm, cross-checked
//! within f32 tolerance between variants (the chunked parity test asserts
//! the exact math separately).
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!   --test kda_scan_variant_bench -- --nocapture

use grim_backend_rocm::{RecurrentOps, RocmDevice};
use grim_tensor::CoreTensorOps;
use grim_tensor::{ArithType, DType, Shape};
use std::sync::Arc;

const NV: usize = 48;
const NK: usize = 16;
const D: usize = 128;
const EPS: f32 = 1e-6;

fn gpu_device() -> Option<Arc<RocmDevice>> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    Some(Arc::new(RocmDevice::try_new(0).expect("device")))
}

fn upload(
    dev: &Arc<RocmDevice>,
    data: &[f32],
    shape: Shape,
) -> Box<dyn grim_tensor::BackendStorage> {
    CoreTensorOps::from_cpu(dev.as_ref(), data, &shape, DType::F32).expect("from_cpu")
}

fn bench_variant(
    dev: &Arc<RocmDevice>,
    chunked: bool,
    seq_len: usize,
    dt_bias: &Box<dyn grim_tensor::BackendStorage>,
    norm_w: &Box<dyn grim_tensor::BackendStorage>,
    reps: usize,
) -> Result<(f64, Vec<f32>), String> {
    unsafe { std::env::set_var("GRIM_KDA_SCAN_CHUNKED", if chunked { "1" } else { "0" }) };

    let conv_dim = 2 * NK * D + NV * D;
    let mk = |n: usize, seed: u64| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let s = (i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed)
                    >> 33;
                (s as f32 / u32::MAX as f32 - 0.5) * 0.5
            })
            .collect()
    };
    let conv_out = upload(dev, &mk(seq_len * conv_dim, 1), Shape::new(vec![seq_len, conv_dim]));
    let alpha = upload(dev, &mk(seq_len * NV, 2), Shape::new(vec![seq_len, NV]));
    let beta = upload(dev, &mk(seq_len * NV, 3), Shape::new(vec![seq_len, NV]));
    let ssm_a = upload(dev, &mk(NV, 4), Shape::new(vec![NV]));
    let z = upload(dev, &mk(seq_len * NV * D, 5), Shape::new(vec![seq_len, NV * D]));
    let state = upload(dev, &mk(NK * NV * D * D, 6), Shape::new(vec![NK * NV * D * D]));

    // Warm the variant (JIT), then time reps launches.
    let out_first = dev
        .kda_gated_delta_rule_scan(
            conv_out.as_ref(),
            alpha.as_ref(),
            beta.as_ref(),
            dt_bias.as_ref(),
            ssm_a.as_ref(),
            norm_w.as_ref(),
            Some(z.as_ref()),
            state.as_ref(),
            seq_len,
            NV,
            NK,
            D,
            EPS,
            &Shape::new(vec![seq_len, NV * D]),
        )
        .map_err(|e| e.to_string())?
        .0;
    dev.synchronize();

    let t0 = std::time::Instant::now();
    let mut last = None;
    for _ in 0..reps {
        last = Some(
            dev.kda_gated_delta_rule_scan(
                conv_out.as_ref(),
                alpha.as_ref(),
                beta.as_ref(),
                dt_bias.as_ref(),
                ssm_a.as_ref(),
                norm_w.as_ref(),
                Some(z.as_ref()),
                state.as_ref(),
                seq_len,
                NV,
                NK,
                D,
                EPS,
                &Shape::new(vec![seq_len, NV * D]),
            )
            .map_err(|e| e.to_string())?
            .0,
        );
    }
    dev.synchronize();
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    let out = last.unwrap_or(out_first).to_cpu_vec_f32().map_err(|e| e.to_string())?;
    Ok((ms, out))
}

#[test]
fn kda_scan_variant_bench() -> Result<(), String> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let f32ty = DType { arith: ArithType::F32, storage: grim_tensor::Storage::Native };
    let dt_bias = CoreTensorOps::from_cpu(
        dev.as_ref(),
        &(0..NV).map(|i| i as f32 * 0.01 - 0.3).collect::<Vec<_>>(),
        &Shape::new(vec![NV]),
        f32ty.clone(),
    ).expect("dt_bias");
    let norm_w = CoreTensorOps::from_cpu(
        dev.as_ref(),
        &(0..D).map(|i| 0.5 + i as f32 * 0.001).collect::<Vec<_>>(),
        &Shape::new(vec![D]),
        f32ty.clone(),
    ).expect("norm_w");

    println!("[gdn-bench] seq | v3 ms | v4 ms | v4/v3 | v3 TFLOPS | v4 TFLOPS");
    for seq_len in [128usize, 512, 2048, 4096] {
        let reps = (4096 / seq_len).max(4);
        let (ms3, out3) = bench_variant(&dev, false, seq_len, &dt_bias, &norm_w, reps)?;
        let (ms4, out4) = bench_variant(&dev, true, seq_len, &dt_bias, &norm_w, reps)?;
        // Dominant-state FLOP model: per token per v-head ~3 d_state FMAs
        // (pred, update, out) -> 3*d_state*nv*seq*2.
        let flop = 3.0 * D as f64 * NV as f64 * seq_len as f64 * 2.0;
        let tf3 = flop / (ms3 / 1000.0) / 1e12;
        let tf4 = flop / (ms4 / 1000.0) / 1e12;
        let max_d = out3
            .iter()
            .zip(&out4)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "[gdn-bench] {:>4} | {:>8.3} | {:>8.3} | {:>5.2}x | {:>7.2} | {:>7.2} | maxd {:.2e}",
            seq_len, ms3, ms4, ms3 / ms4, tf3, tf4, max_d
        );
        assert!(max_d < 1e-2, "variant outputs diverge: {max_d}");
    }
    Ok(())
}
