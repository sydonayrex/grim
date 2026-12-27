//! Q6_K output-head parity for the Qwen3.8 Q4_K checkpoint.
//!
//! `output.weight` is Q6_K `[248320, 5120]` (1.04 GB packed) and is consumed
//! through the fused dequant-GEMM path. It is the last unverified component in
//! Qwen's first forward pass: the prompt tokens now match the Ollama reference
//! byte for byte, and the packed Q4_K embedding gather is bit-exact against the
//! host reference, yet the model still emits gibberish at token 0.
//!
//! A wrong Q6_K dequant on the head produces exactly that signature: no fault,
//! a plausible token count, meaningless text.
//!
//! The reference is the HOST `grim_quant::dequant_q6k` on the same packed bytes,
//! not another device kernel, so a shared error cannot cancel out.
//!
//! Gated: `GRIM_GPU_TEST=1` + a real ROCm device.

use grim_backend_rocm::RocmDevice;
use grim_tensor::{CoreTensorOps, MemoryOps, QuantOps};
use grim_tensor::{DType, Shape};
use std::sync::Arc;

fn gpu_device() -> Option<Arc<RocmDevice>> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device().map(std::sync::Arc::new)
}

/// Row count is kept small so the test runs in milliseconds; `dim` matches the
/// real head so the same tile/quant-block geometry is exercised.
const N_ROWS: usize = 64;
const DIM: usize = 5120;

#[test]
#[ignore = "device-gated: run with GRIM_GPU_TEST=1"]
fn q6k_fused_gemm_matches_host_reference() {
    let Some(dev) = gpu_device() else { return };

    // A representative weight matrix: values spanning the range Q6_K encodes,
    // with a few large magnitudes to exercise the per-block ql scale.
    let w_host: Vec<f32> = (0..N_ROWS * DIM)
        .map(|i| {
            let t = i as f32;
            (t * 0.0007).sin() * 0.8 + (t * 0.013).cos() * 0.2
        })
        .collect();
    let w_packed = grim_quant::quant_q6k(&w_host).expect("quant_q6k");
    let w_ref = grim_quant::dequant_q6k(&w_packed, N_ROWS * DIM).expect("dequant_q6k");

    // Typed KQuant(Q6K) as the loader assigns to a resident quantized weight —
    // the dispatcher switches on this, and a U8/Native buffer silently falls
    // through to an f32 read of packed bytes.
    let packed_storage = dev
        .from_cpu_bytes(
            &w_packed,
            &Shape::new(vec![N_ROWS, DIM]),
            // MUST be typed KQuant(Q6K), which is what the loader gives a
            // resident quantized weight. Forcing U8/Native here made the
            // dispatcher skip every KQuant arm and read packed bytes as f32.
            DType {
                arith: grim_tensor::ArithType::F32,
                storage: grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q6K),
            },
        )
        .expect("upload packed q6k");

    // Row counts across the tile: m=1 (decode), and m=16/32 which now route
    // to the 64x128 big tile with row bounds checks.
    let a_row: Vec<f32> = (0..DIM).map(|i| (i as f32) * 0.01 - 25.0).collect();
    let mut want = vec![0.0f64; N_ROWS];
    for r in 0..N_ROWS {
        let mut acc = 0.0f64;
        for c in 0..DIM {
            acc += w_ref[r * DIM + c] as f64 * a_row[c] as f64;
        }
        want[r] = acc;
    }

    for m in [1usize, 16, 32] {
        // Every row gets the same activation, so every output row must match
        // the same host reference.
        let a_rows: Vec<f32> = a_row.iter().copied().cycle().take(m * DIM).collect();
        let a_storage = dev
            .from_cpu(&a_rows, &Shape::new(vec![m, DIM]), DType::F32)
            .expect("upload activation");

        let out_shape = Shape::new(vec![m, N_ROWS]);
        let res = dev.fused_quant_gemm(
            a_storage.as_ref(),
            packed_storage.as_ref(),
            grim_tensor::QuantFormat::Q6K,
            &out_shape,
        );
        let (out, _handle) = match res {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[q6k-head] fused_quant_gemm unavailable at m={m}: {e}");
                panic!("fused_quant_gemm(Q6K) must be callable: {e}");
            }
        };
        let got = out.to_cpu_vec_f32().expect("read output");
        assert_eq!(got.len(), m * N_ROWS);

        let mut worst_rel = 0.0f32;
        let mut worst_at = (0usize, 0usize);
        for row in 0..m {
            for r in 0..N_ROWS {
                let scale = want[r].abs().max(1.0);
                let rel = ((got[row * N_ROWS + r] as f64 - want[r]).abs() / scale) as f32;
                if rel > worst_rel {
                    worst_rel = rel;
                    worst_at = (row, r);
                }
            }
        }
        eprintln!(
            "[q6k-head] m={m}: worst relative error {worst_rel:.6} at (row {}, head {})",
            worst_at.0, worst_at.1
        );
        assert!(
            worst_rel < 0.02,
            "Q6_K output head disagrees with the host reference at m={m}: worst \
             relative error {worst_rel} at {worst_at:?}"
        );
    }
}

/// Row invariance of the Q6_K head: each row of an m=3 launch must be the
/// m=1 launch's bits for the SAME activation row. The MTP accept decision
/// compares the verify window's row against a plain decode row, so a row that
/// depends on its neighbours in the batch silently flips greedy tokens.
#[test]
#[ignore = "device-gated: run with GRIM_GPU_TEST=1"]
fn q6k_head_m3_rows_equal_m1() {
    let Some(dev) = gpu_device() else { return };
    let w_host: Vec<f32> = (0..N_ROWS * DIM)
        .map(|i| {
            let t = i as f32;
            (t * 0.0007).sin() * 0.8 + (t * 0.013).cos() * 0.2
        })
        .collect();
    let w_packed = grim_quant::quant_q6k(&w_host).expect("quant_q6k");
    let packed_storage = dev
        .from_cpu_bytes(
            &w_packed,
            &Shape::new(vec![N_ROWS, DIM]),
            DType {
                arith: grim_tensor::ArithType::F32,
                storage: grim_tensor::Storage::KQuant(grim_tensor::KQuantScheme::Q6K),
            },
        )
        .expect("upload packed q6k");

    // Three DIFFERENT rows, so a batch-position mixup cannot hide.
    let rows: Vec<Vec<f32>> = (0..3)
        .map(|r| {
            (0..DIM)
                .map(|i| ((i + r * 17) as f32) * 0.01 - 25.0)
                .collect()
        })
        .collect();
    let flat: Vec<f32> = rows.concat();
    let a3 = dev
        .from_cpu(&flat, &Shape::new(vec![3, DIM]), DType::F32)
        .expect("upload m=3 acts");
    let (o3, _h) = dev
        .fused_quant_gemm(
            a3.as_ref(),
            packed_storage.as_ref(),
            grim_tensor::QuantFormat::Q6K,
            &Shape::new(vec![3, N_ROWS]),
        )
        .expect("m=3 head");
    let v3 = o3.to_cpu_vec_f32().expect("read m=3");

    let mut worst = (0usize, 0f32);
    for r in 0..3 {
        let a1 = dev
            .from_cpu(&rows[r], &Shape::new(vec![1, DIM]), DType::F32)
            .expect("upload m=1 act");
        let (o1, _h) = dev
            .fused_quant_gemm(
                a1.as_ref(),
                packed_storage.as_ref(),
                grim_tensor::QuantFormat::Q6K,
                &Shape::new(vec![1, N_ROWS]),
            )
            .expect("m=1 head");
        let v1 = o1.to_cpu_vec_f32().expect("read m=1");
        let maxd = (0..N_ROWS)
            .map(|i| (v3[r * N_ROWS + i] - v1[i]).abs())
            .fold(0f32, f32::max);
        eprintln!("[q6k-head-row] row {r}: max|diff| vs m=1 = {maxd:.3e}");
        if maxd > worst.1 {
            worst = (r, maxd);
        }
    }
    assert!(
        worst.1 == 0.0,
        "Q6_K head row {} of an m=3 launch differs from the m=1 launch by {:.3e}",
        worst.0,
        worst.1
    );
}
