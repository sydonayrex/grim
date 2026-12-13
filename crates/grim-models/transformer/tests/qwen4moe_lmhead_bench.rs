//! LM-head kernel benchmark on the real Qwen4 output head.
//!
//! `output.weight` is Q6_K `[248320, 2048]` - the single widest matmul in the
//! model - consumed once per forward through the fused dequant-GEMM path.
//! Decode is a GEMV (one row), prefill a tall-skinny GEMM, so both row counts
//! are measured, together with the fused device argmax that the greedy decode
//! path uses.
//!
//! Gated: `GRIM_GPU_TEST=1` + a real ROCm device. Run with:
//!   GRIM_GPU_TEST=1 cargo test -p grim-models-transformer --test qwen4moe_lmhead_bench -- --ignored --nocapture

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use grim_format::tprov::SplitGgufProvider;
use grim_models_transformer::qwen4exp_flash_next::{
    argmax_last_row_on_device, Qwen38FlashNext, Qwen38FlashNextConfig,
};
use grim_nn::WeightSource;
use grim_tensor::{Device, Shape};

const MAIN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
);

fn gpu_device() -> Option<Arc<grim_backend_rocm::RocmDevice>> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device().map(std::sync::Arc::new)
}

#[test]
#[ignore = "GPU bench: run with GRIM_GPU_TEST=1"]
fn qwen4_lm_head_projection_bench() {
    let Some(dev) = gpu_device() else {
        eprintln!("skipping: no ROCm device");
        return;
    };
    if !Path::new(MAIN).exists() {
        eprintln!("skipping: Qwen4MoE checkpoint not present");
        return;
    }
    let provider = SplitGgufProvider::open(MAIN).expect("open split checkpoint");
    // Geometry from the header, but only the head is loaded.
    let cfg = {
        struct L<'a>(&'a SplitGgufProvider);
        impl grim_core::hyperparams::MetadataLookup for L<'_> {
            fn get_str(&self, k: &str) -> Option<String> {
                self.0.metadata(k)?.as_str().map(|s| s.to_string())
            }
            fn get_u32(&self, k: &str) -> Option<u32> {
                self.0.metadata(k)?.as_u32()
            }
            fn get_f32(&self, k: &str) -> Option<f32> {
                self.0.metadata(k)?.as_f32()
            }
            fn get_u64_array(&self, k: &str) -> Option<Vec<u64>> {
                let arr = self.0.metadata(k)?.as_array()?;
                arr.iter()
                    .map(|v| match v {
                        grim_format::gguf::GgufValue::Uint64(x) => Some(*x),
                        grim_format::gguf::GgufValue::Uint32(x) => Some(*x as u64),
                        _ => None,
                    })
                    .collect()
            }
            fn get_bool_array(&self, k: &str) -> Option<Vec<bool>> {
                let arr = self.0.metadata(k)?.as_array()?;
                arr.iter().map(|v| v.as_bool()).collect()
            }
        }
        Qwen38FlashNextConfig::from_qwen4exp_metadata(&L(&provider))
    };
    let (hidden, vocab) = (cfg.hidden_size, cfg.vocab_size);

    let device = Device::Rocm(0);
    let ws = WeightSource::root(&provider, device.clone());
    let head = grim_nn::Linear::load_shape(&ws.scoped("output"), [hidden, vocab])
        .expect("lm head loads (Q6_K)");
    let head_bytes = head.weight.shape().elem_count();

    let mut rows = vec![];
    for m in [1usize, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64] {
        let x_host: Vec<f32> = (0..m * hidden).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let x = grim_nn::modules::move_to_device(
            &grim_backend_cpu::cpu_tensor(x_host, Shape::new(vec![m, hidden])),
            &device,
        )
        .expect("upload");

        for _ in 0..3 {
            let _ = head.forward(&x).expect("warmup");
        }
        dev.synchronize();

        let reps = if m == 1 { 50 } else { 20 };
        let t0 = Instant::now();
        let mut logits = None;
        for _ in 0..reps {
            logits = Some(head.forward(&x).expect("forward"));
        }
        dev.synchronize();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let gflops = 2.0 * (m * hidden * vocab) as f64 / (ms * 1e-3) / 1e9;
        rows.push((m, ms, gflops));

        // Fused argmax (the greedy decode path) on the last row.
        if m == 1 {
            let logits = logits.unwrap();
            for _ in 0..3 {
                let _ = argmax_last_row_on_device(&logits).expect("argmax warmup");
            }
            dev.synchronize();
            let t0 = Instant::now();
            let reps = 200;
            let mut tok = 0u32;
            for _ in 0..reps {
                tok = argmax_last_row_on_device(&logits).expect("argmax");
            }
            dev.synchronize();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!("[lm-head] argmax M=1: {ms:.4} ms/call (token {tok})");
        }
    }
    for (m, ms, gflops) in rows {
        eprintln!(
            "[lm-head] M={m:<3} {ms:8.3} ms  {gflops:7.2} GFLOP/s  (weight elems {head_bytes})"
        );
    }
    // Exactness A/B at the window edge: batched rows vs the per-row m=1 path.
    {
        let m = 8usize;
        let x_host: Vec<f32> = (0..m * hidden).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let x = grim_nn::modules::move_to_device(
            &grim_backend_cpu::cpu_tensor(x_host.clone(), Shape::new(vec![m, hidden])),
            &device,
        )
        .unwrap();
        let batched = head.forward(&x).unwrap().to_vec_f32().unwrap();
        let mut per_row = Vec::with_capacity(m * vocab);
        for r in 0..m {
            let xr = grim_nn::modules::move_to_device(
                &grim_backend_cpu::cpu_tensor(
                    x_host[r * hidden..(r + 1) * hidden].to_vec(),
                    Shape::new(vec![1, hidden]),
                ),
                &device,
            )
            .unwrap();
            per_row.extend(head.forward(&xr).unwrap().to_vec_f32().unwrap());
        }
        let max_diff = batched
            .iter()
            .zip(per_row.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mut top1_mismatch = 0;
        for r in 0..m {
            let a = &batched[r * vocab..(r + 1) * vocab];
            let b = &per_row[r * vocab..(r + 1) * vocab];
            let ta = a.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            let tb = b.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            if ta != tb {
                top1_mismatch += 1;
            }
        }
        eprintln!(
            "[lm-head] m=8 batched vs per-row exact: max |logit diff| = {max_diff:.6e}, top-1 mismatches = {top1_mismatch}/{m}"
        );
        // Parity gate: the m=6..8 rows share the big tile with m>=9, which is
        // not bitwise with m=1. Measured agreement must stay tight and the
        // token must not flip.
        assert!(max_diff < 1e-3, "m=8 batched differs from exact: {max_diff}");
        assert_eq!(top1_mismatch, 0, "a batched row flipped its top-1 token");
    }

    // The head must still be a real projection, not a stub.
    let x = grim_nn::modules::move_to_device(
        &grim_backend_cpu::cpu_tensor(vec![0.01f32; hidden], Shape::new(vec![1, hidden])),
        &device,
    )
    .unwrap();
    let logits = head.forward(&x).unwrap().to_vec_f32().unwrap();
    assert_eq!(logits.len(), vocab);
    assert!(logits.iter().all(|v| v.is_finite()));
    let _ = Qwen38FlashNext::is_mmproj_candidate(Path::new("x"));
}
