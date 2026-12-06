//! Pair-dispatch vs grouped-dispatch crossover for MoE.
//!
//! This is the decision `CharonSelector` and the per-type MMVQ cap would
//! encode: below some token count the per-pair kernel wins, above it the
//! grouped kernel does. Both arms are real Charon kernels over the SAME f32
//! expert stacks and the same routing, writing same-shaped outputs, and are
//! event-timed across a token sweep. Gated on `GRIM_GPU_TEST=1`.
//!
//! STATUS: INCONCLUSIVE (2026-12-05, gfx1201). The first run gave 19-29 ms for
//! the pair arm and 12-242 ms for the grouped arm - ~1000x the compute time of
//! these tiny shapes, so per-call overhead dominates the measurement - and the
//! two arms disagreed numerically by up to 44% relative, which should be
//! f32-rounding noise. Do NOT adopt a crossover from this table until both are
//! explained (suspects: per-call uploads/allocs inside the launchers, and a
//! routing-weight or block-size contract difference between the arms).

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::as_rocm;
use grim_backend_rocm::device::compute::bench::time_batched_ms;
use grim_backend_rocm::kernels::charon::{RoutingAssignment, moe_align_block_size};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn read_f32(t: &grim_backend_rocm::RocmStorage) -> Vec<f32> {
    t.copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn moe_pair_vs_grouped_crossover() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u32ty = DType {
        arith: ArithType::U32,
        storage: Storage::Native,
    };
    // Small but structurally real MoE layer.
    let (hidden, inter, experts, top_k) = (256usize, 256usize, 4usize, 2usize);
    let f32_st = |v: &[f32]| {
        MemoryOps::from_cpu_bytes(
            &dev,
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            &Shape::new(vec![v.len()]),
            f32ty.clone(),
        )
        .unwrap()
    };
    let u32_st = |v: &[u32]| {
        MemoryOps::from_cpu_bytes(
            &dev,
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            &Shape::new(vec![v.len()]),
            u32ty.clone(),
        )
        .unwrap()
    };
    // Deterministic, finite weights.
    let mk = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / 16777216.0 - 0.25) * 0.125
            })
            .collect()
    };
    let gate = mk(experts * inter * hidden, 0x61);
    let up = mk(experts * inter * hidden, 0x62);
    let down = mk(experts * hidden * inter, 0x63);
    let gate_st = f32_st(&gate);
    let up_st = f32_st(&up);
    let down_st = f32_st(&down);

    println!("[moe-x] T | pairs | pair ms | grouped ms | pair/grouped | worst rel diff");
    for tokens in [8usize, 16, 32, 64, 128] {
        let act = mk(tokens * hidden, 0x70 + tokens as u64);
        let act_st = MemoryOps::from_cpu_bytes(
            &dev,
            unsafe { std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4) },
            &Shape::new(vec![tokens, hidden]),
            f32ty.clone(),
        )
        .map_err(|e| format!("act: {e}"))?;
        let act_r = as_rocm(act_st.as_ref()).unwrap();
        let out_shape = Shape::new(vec![tokens, hidden]);
        let pair_out = MemoryOps::alloc_storage(&dev, &out_shape, f32ty.clone())
            .map_err(|e| format!("out: {e}"))?;
        let grouped_out = MemoryOps::alloc_storage(&dev, &out_shape, f32ty.clone())
            .map_err(|e| format!("out: {e}"))?;
        let (po_r, go_r) = (
            as_rocm(pair_out.as_ref()).unwrap(),
            as_rocm(grouped_out.as_ref()).unwrap(),
        );

        // Round-robin routing so every expert is exercised.
        let num_pairs = tokens * top_k;
        let assignment = RoutingAssignment {
            tokens: (0..num_pairs).map(|p| (p / top_k) as u32).collect(),
            experts: (0..num_pairs).map(|p| (p % experts) as u32).collect(),
            weights: vec![1.0 / top_k as f32; num_pairs],
        };
        let tok_st = u32_st(&assignment.tokens);
        let exp_st = u32_st(&assignment.experts);
        let wt_st = f32_st(&assignment.weights);
        let sorted = moe_align_block_size(&assignment, 64, experts);

        // Pair arm: device-resident routing, no per-call upload.
        let pair_launch = || {
            dev.moe_fused_dispatch_resident_routing_into(
                act_r,
                gate_st.as_ref(),
                up_st.as_ref(),
                down_st.as_ref(),
                as_rocm(tok_st.as_ref()).unwrap(),
                as_rocm(exp_st.as_ref()).unwrap(),
                as_rocm(wt_st.as_ref()).unwrap(),
                num_pairs,
                po_r,
                hidden,
                inter,
                1.0,
            )
            .expect("pair");
        };
        let grouped_launch = || {
            dev.moe_fused_grouped_dispatch_resident(
                act_r,
                gate_st.as_ref(),
                up_st.as_ref(),
                down_st.as_ref(),
                &sorted,
                &out_shape,
                hidden,
                inter,
                experts,
                1.0,
            )
            .expect("grouped");
        };
        // Warm up (JIT + module load) before timing.
        pair_launch();
        grouped_launch();
        dev.synchronize();
        let (pair_v, grouped_v) = (read_f32(po_r), read_f32(go_r));
        let worst = pair_v
            .iter()
            .zip(&grouped_v)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);

        let reps = 10usize;
        let pair_ms = time_batched_ms(&dev, reps, pair_launch).map_err(|e| e.to_string())?;
        let grouped_ms = time_batched_ms(&dev, reps, grouped_launch).map_err(|e| e.to_string())?;
        println!(
            "[moe-x] {tokens:<4} | {num_pairs:<5} | {pair_ms:.5} | {grouped_ms:.5} | {:.3}x | {worst:.2e}",
            pair_ms / grouped_ms
        );
    }
    Ok(())
}
