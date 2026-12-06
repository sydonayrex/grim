//! Pair-dispatch vs grouped-dispatch crossover for MoE.
//!
//! This is the decision `CharonSelector` and the per-type MMVQ cap would
//! encode: below some token count the per-pair kernel wins, above it the
//! grouped kernel does. Both arms are real Charon kernels over the SAME f32
//! expert stacks and the same routing, writing same-shaped outputs, and are
//! event-timed across a token sweep. Gated on `GRIM_GPU_TEST=1`.
//!
//! ANOMALIES ATTRIBUTED (2026-12-05, gfx1201). Run 1's 19 ms pair /
//! 12-242 ms grouped numbers decompose into three causes:
//! * 44% "numeric disagreement" was a TEST BUG: the grouped resident launcher
//!   allocates its OWN output per call; the test read a never-written buffer.
//!   Fixed by launching `grim_moe_fused_grouped` directly into the caller
//!   buffer via `launch_charon_grouped_dispatch_entry`. Both arms now match a
//!   CPU oracle to <6e-7.
//! * Grouped timing trend (328 -> 260 ms across the sweep) is
//!   `moe_align_block_size` PADDING WASTE: with 4 experts and block_size 128,
//!   every expert run pads to 128 slots, so 16 real pairs fill 512 slots at
//!   T=8 and 256 pairs still fill 512 slots at T=128 (half padding). Padding
//!   slots run a full weight-0 MLP each. This is REAL production cost of the
//!   grouped path at decode token counts.
//! * The ~19 ms pair floor is the fp32 atomic epilogue itself (65536 global
//!   atomicAdds per pair onto `hidden` addresses), not harness overhead: the
//!   launcher fast path is a cached-function `hipModuleLaunchKernel`.
//!
//! VERDICT AT THESE SHAPES (hidden=inter=256): pair wins 13-16x across the
//! whole sweep. Per REAL pair the grouped arm costs ~1.0 ms even at T=128
//! where padding is 2x, vs ~0.08 ms/pair for the pair arm. NOTE: this shape
//! is atomic-epilogue-bound; production dims (hidden 4096+) shift the
//! balance, so do not transplant the ratio — rerun at production dims before
//! wiring any selector cutoff.
//!
//! ARM SCOPE (why f32/atomic): this sweep prices the FP32 arms only — the
//! f32 pair kernel IS live production code (the decode graph's resident
//! stacked-weights path, decode_graph.rs) and the f32 Charon grouped kernel
//! is the eager fallback for f32 stacks. It is NOT the eager default for
//! K-quant models, which run `moe_fused_dispatch_kq_native_into`
//! (GRIM_MOE_KQ_NATIVE, IQ3_S gate/up + Q4_K down). That arm has NO grouped
//! counterpart over the same weights: `grim_moe_fused_grouped_iqk` consumes
//! uniform-format banks plus per-token act scales — a different weight
//! contract, not an alternative dispatch of the same banks. So there is no
//! K-quant pair-vs-grouped decision to make today; building one would mean a
//! NEW heterogeneous grouped kernel, and the f32 verdict (grouped loses via
//! structural padding at decode counts) gives no reason to.
//!
//! ALSO RECORDED: the grouped kernel's padding skip is `tok >= num_tokens`
//! with `num_tokens = num_tokens_post_padded`, but the sentinel is
//! max_token+1 — so padding slots are COMPUTED (weight 0, numerically inert)
//! and the sentinel row issues packed atomics one row PAST `out` (adds of
//! 0.0; an OOB touch, wasted work, not corruption). Fixing that touches the
//! shared KERNEL_SOURCE (HIPRTC Gate D re-run required) — deferred.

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

/// CPU oracle: same fused math as both kernels (gate+up dot, SiLU, down,
/// rsf*weight scaling, per-pair accumulate).
fn cpu_oracle(
    act: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    a: &RoutingAssignment,
    hidden: usize,
    inter: usize,
    rsf: f32,
) -> Vec<f32> {
    let tokens = act.len() / hidden;
    let mut out = vec![0.0f32; tokens * hidden];
    for p in 0..a.num_pairs() {
        let tok = a.tokens[p] as usize;
        let exp = a.experts[p] as usize;
        let w = a.weights[p];
        let av = &act[tok * hidden..tok * hidden + hidden];
        let gw = &gate[exp * inter * hidden..][..inter * hidden];
        let uw = &up[exp * inter * hidden..][..inter * hidden];
        let dw = &down[exp * hidden * inter..][..hidden * inter];
        for j in 0..inter {
            let (mut g, mut u) = (0.0f32, 0.0f32);
            for i in 0..hidden {
                g += gw[j * hidden + i] * av[i];
                u += uw[j * hidden + i] * av[i];
            }
            let scale = rsf * w * (g / (1.0 + (-g).exp())) * u;
            for h in 0..hidden {
                out[tok * hidden + h] += dw[h * inter + j] * scale;
            }
        }
    }
    out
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
    let rsf = 1.0f32;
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

    println!("[moe-x] T | pairs | slots(pad) | pair ms | grouped ms | pair/grouped | pair err | grouped err");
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
        // Production block_size (128) — the grouped path's padding cost at
        // decode token counts is part of what the crossover must price in.
        let sorted = moe_align_block_size(&assignment, 128, experts);
        let padded_slots = sorted.num_tokens_post_padded;
        let pad = padded_slots - num_pairs.min(padded_slots);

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
                rsf,
            )
            .expect("pair");
        };
        let ptr = |s: &grim_backend_rocm::RocmStorage| s.device_ptr_checked().unwrap();
        let grouped_launch = || {
            // Same kernel entry the resident launcher uses, but writing into
            // the CALLER-OWNED buffer so both arms write the same output —
            // the resident launcher allocates its own output per call, which
            // is what made run 1's "grouped" readback a never-written buffer.
            dev.launch_charon_grouped_dispatch_entry(
                act_r,
                ptr(as_rocm(gate_st.as_ref()).unwrap()),
                ptr(as_rocm(up_st.as_ref()).unwrap()),
                ptr(as_rocm(down_st.as_ref()).unwrap()),
                &sorted,
                go_r,
                hidden,
                inter,
                rsf,
                experts,
                "grim_moe_fused_grouped",
                None,
                None,
            )
            .expect("grouped");
        };
        // Warm up (JIT + module load) before timing AND before the oracle read.
        pair_launch();
        grouped_launch();
        dev.synchronize();
        let (pair_v, grouped_v) = (read_f32(po_r), read_f32(go_r));
        let oracle = cpu_oracle(&act, &gate, &up, &down, &assignment, hidden, inter, rsf);
        let err_of = |v: &[f32]| {
            v.iter()
                .zip(&oracle)
                .map(|(x, o)| (x - o).abs())
                .fold(0.0f32, f32::max)
        };
        let (pair_err, grouped_err) = (err_of(&pair_v), err_of(&grouped_v));
        // Localize on failure only.
        if pair_err >= 1e-3 || grouped_err >= 1e-3 {
            let mut worst: Vec<(usize, f32, f32, f32)> = pair_v
                .iter()
                .zip(&grouped_v)
                .zip(&oracle)
                .enumerate()
                .map(|(i, ((a, b), o))| (i, *a, *b, *o))
                .collect();
            worst.sort_by(|x, y| {
                (y.2 - y.3)
                    .abs()
                    .partial_cmp(&(x.2 - x.3).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for (i, a, b, o) in worst.iter().take(5) {
                println!(
                    "[moe-x]   idx {i} (tok {} h {}): pair {a:.3e} grouped {b:.3e} oracle {o:.3e}",
                    i / hidden,
                    i % hidden
                );
            }
        }

        let reps = 10usize;
        let pair_ms = time_batched_ms(&dev, reps, pair_launch).map_err(|e| e.to_string())?;
        let grouped_ms = time_batched_ms(&dev, reps, grouped_launch).map_err(|e| e.to_string())?;
        println!(
            "[moe-x] {tokens:<4} | {num_pairs:<5} | {padded_slots}({pad}) | {pair_ms:.5} | {grouped_ms:.5} | {:.3}x | {pair_err:.2e} | {grouped_err:.2e}",
            pair_ms / grouped_ms
        );
        assert!(
            pair_err < 1e-3 && grouped_err < 1e-3,
            "arm vs oracle: pair {pair_err} grouped {grouped_err} (outputs ~1e-4 scale; anything >=1e-3 means a wrong arm, not rounding)"
        );
    }
    Ok(())
}
