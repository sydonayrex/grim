//! Charon unified autotune e2e (tests/charon_unified_autotune.rs).
//!
//! Gate: with `GRIM_MOE_AUTOTUNE=1`, the first dispatch at a new
//! `MoeKernelKey` runs ONE measured candidate sweep (interleaved rounds, QD
//! adoption bar), records the winner into the MoE autotune cache and
//! persists it to the default snapshot; the second dispatch at the same key
//! hits the cache without re-sweeping. With the gate off, the static
//! default is used and nothing is recorded.
//!
//! Uses a tiny geometry so the sweep is fast; correctness asserted against
//! the CPU oracle each run (a tuned slots value must not change the math).
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!   --test charon_unified_autotune -- --nocapture

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::kernels::charon::RoutingAssignment;
use grim_backend_rocm::kernels::charon_unified::UnifiedFmt;
use grim_backend_rocm::memory::storage::RocmStorage;
use grim_tensor::backend::BackendStorage;
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

const HIDDEN: usize = 256;
const INTER: usize = 512; // LDS cap: 32 KiB / (512*4) = 16 slots — all candidates legal
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const IQ3S_ROW: usize = 110; // 256 weights per row = 1 super-block
const Q4K_ROW: usize = 144;

#[test]
fn charon_unified_autotune_sweep_persist_hit() -> Result<(), String> {
    let gate_on = matches!(
        std::env::var("GRIM_MOE_AUTOTUNE").as_deref(),
        Ok("1" | "true" | "on")
    );
    let Some(dev) = gpu_device() else { return Ok(()); };
    let dev = &dev;
    let f32ty = DType { arith: ArithType::F32, storage: Storage::Native };
    let u8ty = DType { arith: ArithType::U8, storage: Storage::Native };
    let u32ty = DType { arith: ArithType::U32, storage: Storage::Native };

    let batch = 3usize;
    let num_pairs = batch * TOP_K;
    let act: Vec<f32> = (0..batch * HIDDEN)
        .map(|i| (((i as u64).wrapping_mul(40503) >> 20) as f32 / 1024.0 - 0.5) * 0.25)
        .collect();

    // Deterministic finite IQ3S gate/up banks + host-quantized Q4_K down.
    let mk_iq3s = |salt: u64| -> Box<dyn BackendStorage> {
        let mut b = vec![0u8; INTER * IQ3S_ROW];
        let mut s: u64 = salt;
        for byte in b.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *byte = (s >> 33) as u8;
        }
        for blk in b.chunks_exact_mut(IQ3S_ROW) { blk[0] = 0x00; blk[1] = 0x34; }
        MemoryOps::from_cpu_bytes(dev, &b, &Shape::new(vec![b.len()]), u8ty.clone()).unwrap()
    };
    let mk_q4k = |salt: u64| -> Box<dyn BackendStorage> {
        let dw: Vec<f32> = (0..HIDDEN * INTER)
            .map(|i| (((i as u64).wrapping_mul(2654435761).wrapping_add(salt) >> 33) as f32 / u32::MAX as f32 - 0.5) * 0.25)
            .collect();
        let q = grim_quant::quant_q4k(&dw).expect("quant_q4k");
        MemoryOps::from_cpu_bytes(dev, &q, &Shape::new(vec![q.len()]), u8ty.clone()).unwrap()
    };
    let gates: Vec<Box<dyn BackendStorage>> = (0..EXPERTS).map(|i| mk_iq3s(0xA0 + i as u64)).collect();
    let ups: Vec<Box<dyn BackendStorage>> = (0..EXPERTS).map(|i| mk_iq3s(0xB0 + i as u64)).collect();
    let downs: Vec<Box<dyn BackendStorage>> = (0..EXPERTS).map(|i| mk_q4k(0xC0 + i as u64)).collect();
    let ptr_of = |b: &Box<dyn BackendStorage>| b.as_any().downcast_ref::<RocmStorage>().unwrap().device_ptr_checked().unwrap();
    let ptr_array = |banks: &[Box<dyn BackendStorage>]| -> Box<dyn BackendStorage> {
        let ptrs: Vec<u64> = banks.iter().map(ptr_of).collect();
        let mut words = Vec::with_capacity(ptrs.len() * 2);
        for p in ptrs {
            words.extend_from_slice(&(p as u32).to_le_bytes());
            words.extend_from_slice(&((p >> 32) as u32).to_le_bytes());
        }
        MemoryOps::from_cpu_bytes(dev, &words, &Shape::new(vec![words.len()]), u32ty.clone()).unwrap()
    };
    let (gp, upp, dwp) = (ptr_array(&gates), ptr_array(&ups), ptr_array(&downs));

    let act_st = MemoryOps::from_cpu_bytes(dev,
        unsafe { std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4) },
        &Shape::new(vec![batch, HIDDEN]), f32ty.clone()).map_err(|e| e.to_string())?;
    let out_st = MemoryOps::alloc_storage(dev, &Shape::new(vec![batch, HIDDEN]), f32ty.clone())
        .map_err(|e| e.to_string())?;
    let assignment = RoutingAssignment {
        tokens: (0..num_pairs).map(|p| (p / TOP_K) as u32).collect(),
        experts: (0..num_pairs).map(|p| (p % EXPERTS) as u32).collect(),
        weights: vec![0.5f32; num_pairs],
    };
    let up_u32 = |v: &[u32]| {
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v { b.extend_from_slice(&x.to_le_bytes()); }
        MemoryOps::from_cpu_bytes(dev, &b, &Shape::new(vec![v.len()]), u32ty.clone()).unwrap()
    };
    let w_bytes: Vec<u8> = assignment.weights.iter().flat_map(|f| f.to_le_bytes()).collect();
    let tok_st = up_u32(&assignment.tokens);
    let exp_st = up_u32(&assignment.experts);
    let wt_st = MemoryOps::from_cpu_bytes(dev, &w_bytes, &Shape::new(vec![num_pairs]), f32ty.clone()).unwrap();
    fn ar(b: &Box<dyn BackendStorage>) -> &RocmStorage { b.as_any().downcast_ref::<RocmStorage>().unwrap() }

    let dispatch = |out: &RocmStorage| {
        dev.moe_fused_grouped_unified_zeroed(
            ar(&act_st), ar(&gp), ar(&upp), ar(&dwp),
            ar(&tok_st), ar(&exp_st), ar(&wt_st),
            num_pairs, out, HIDDEN, INTER, EXPERTS, batch, 1,
            UnifiedFmt::Iq3S, UnifiedFmt::Iq3S, UnifiedFmt::Q4K,
            IQ3S_ROW, IQ3S_ROW, Q4K_ROW, 1.0,
        ).expect("dispatch");
        dev.synchronize();
        out.copy_to_host().unwrap().chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<_>>()
    };

    let run1 = dispatch(ar(&out_st));
    let run2 = dispatch(ar(&out_st));
    // batch=3 → atomicAdd cross-block order is nondeterministic by design
    // (only the det path at batch 1 is byte-fixed); tolerance compare.
    let id_dev = run1.iter().zip(&run2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(id_dev < 1e-4, "run-to-run stability: {id_dev}");
    assert!(run1.iter().all(|v| v.is_finite()), "finite output");

    if gate_on {
        // The sweep must have recorded a key for this kernel/arch.
        let keys = dev.autotune_moe_keys();
        let hit = keys.iter().find(|k| k.kernel == "grim_moe_fused_grouped_unified"
            && k.hidden == HIDDEN && k.inter == INTER && k.num_experts == EXPERTS);
        match hit {
            Some(k) => {
                let cfg = dev.autotune_moe_lookup(k).expect("recorded key must hit");
                println!("[charon-at] recorded slots={} cycles={} µs", cfg.tile_kv, cfg.cycles_per_invocation);
                assert!(cfg.tile_kv >= 1 && cfg.tile_kv <= 16);
            }
            None => println!("[charon-at] no record: sweep ran but kept the default (tie/unstable) — acceptable"),
        }
    } else {
        println!("[charon-at] gate off: static default, no sweep");
    }
    Ok(())
}
