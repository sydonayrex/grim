//! Perf spike: unified Charon grouped decode vs the production `kq_native`
//! pair kernel on the xing4.0 decode geometry (hidden=3584, inter=1024,
//! 64 experts, IQ3_S gate/up + Q4_K down, batch=1 decode pairs).
//!
//! Adoption bar (QD methodology): the winner must clear max(1%, 2× elite
//! spread) over >= 3 interleaved rounds. A loss is recorded, not adopted —
//! wiring behind GRIM_MOE_CHARON_UNIFIED happens only on a measured win.
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!   --test charon_unified_vs_kq_native -- --nocapture

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::device::compute::bench::{AbConfig, time_interleaved};
use grim_backend_rocm::kernels::charon_unified::UnifiedFmt;
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};
use grim_tensor::backend::BackendStorage;
use grim_backend_rocm::memory::storage::RocmStorage;

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

const HIDDEN: usize = 3584;
const INTER: usize = 1024;
const EXPERTS: usize = 64;
const IQ3S_ROW: usize = 110 * (HIDDEN / 256); // 1540 B per gate/up row
const Q4K_ROW: usize = 144 * (INTER / 256);   // 576 B per down row

#[test]
fn unified_vs_kq_native_spike() -> Result<(), String> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let dev = &dev;
    let f32ty = DType { arith: ArithType::F32, storage: Storage::Native };
    let u8ty = DType { arith: ArithType::U8, storage: Storage::Native };
    let u32ty = DType { arith: ArithType::U32, storage: Storage::Native };

    // One real-size bank per expert? 64 experts x (2*INTER*1540 + HIDDEN*576)
    // = 64 * (3.2 + 2.1) MB ~ 330 MB — fits but wasteful for a spike: use
    // 8 REAL banks and point all 64 expert slots at those 8 (decode work is
    // identical; only the pointer differs).
    let real_banks = 8usize;
    let zero_fill = std::env::var("SPIKE_ZERO").is_ok();
    let mk_iq3s = |salt: u64| -> Box<dyn BackendStorage> {
        let mut b = if zero_fill {
            vec![0u8; INTER * IQ3S_ROW]
        } else {
            let mut v = vec![0u8; INTER * IQ3S_ROW];
            let mut s: u64 = salt;
            for byte in v.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *byte = (s >> 33) as u8;
            }
            v
        };
        for blk in b.chunks_exact_mut(110) { blk[0] = 0x00; blk[1] = 0x34; } // d = 0.25 per super-block
        MemoryOps::from_cpu_bytes(dev, &b, &Shape::new(vec![b.len()]), u8ty.clone()).unwrap()
    };
    let mk_q4k = |salt: u64| -> Box<dyn BackendStorage> {
        let dw: Vec<f32> = (0..HIDDEN * INTER)
            .map(|i| (((i as u64).wrapping_mul(2654435761).wrapping_add(salt) >> 33) as f32 / u32::MAX as f32 - 0.5) * 0.25)
            .collect();
        let q = grim_quant::quant_q4k(&dw).expect("quant_q4k");
        MemoryOps::from_cpu_bytes(dev, &q, &Shape::new(vec![q.len()]), u8ty.clone()).unwrap()
    };
    let gates: Vec<Box<dyn BackendStorage>> = (0..real_banks).map(|i| mk_iq3s(0xC0 + i as u64)).collect();
    let ups: Vec<Box<dyn BackendStorage>> = (0..real_banks).map(|i| mk_iq3s(0xD0 + i as u64)).collect();
    let downs: Vec<Box<dyn BackendStorage>> = (0..real_banks).map(|i| mk_q4k(0xE0 + i as u64)).collect();
    let ptr_of = |b: &Box<dyn BackendStorage>| b.as_any().downcast_ref::<RocmStorage>().unwrap().device_ptr_checked().unwrap();
    let mk_ptr_array = |banks: &[Box<dyn BackendStorage>]| -> Box<dyn BackendStorage> {
        let ptrs: Vec<u64> = (0..EXPERTS).map(|e| ptr_of(&banks[e % banks.len()])).collect();
        let mut words = Vec::with_capacity(ptrs.len() * 2);
        for p in ptrs {
            words.extend_from_slice(&(p as u32).to_le_bytes());
            words.extend_from_slice(&((p >> 32) as u32).to_le_bytes());
        }
        MemoryOps::from_cpu_bytes(dev, &words, &Shape::new(vec![words.len()]), u32ty.clone()).unwrap()
    };
    let gate_ptrs = mk_ptr_array(&gates);
    let up_ptrs = mk_ptr_array(&ups);
    let down_ptrs = mk_ptr_array(&downs);

    // batch = 1 decode: top_k = 8 pairs, distinct experts.
    let top_k = 8usize;
    let num_pairs = top_k;
    let act: Vec<f32> = (0..HIDDEN)
        .map(|i| (((i as u64).wrapping_mul(40503) >> 20) as f32 / 1024.0 - 0.5) * 0.25)
        .collect();
    let act_st = MemoryOps::from_cpu_bytes(dev,
        unsafe { std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4) },
        &Shape::new(vec![1, HIDDEN]), f32ty.clone()).map_err(|e| e.to_string())?;
    let out_st = MemoryOps::alloc_storage(dev, &Shape::new(vec![1, HIDDEN]), f32ty.clone())
        .map_err(|e| e.to_string())?;
    let up_u32 = |v: &[u32]| {
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v { b.extend_from_slice(&x.to_le_bytes()); }
        MemoryOps::from_cpu_bytes(dev, &b, &Shape::new(vec![v.len()]), u32ty.clone()).unwrap()
    };
    let toks: Vec<u32> = vec![0; num_pairs];
    let exps: Vec<u32> = (0..num_pairs).map(|p| (p * 7 % EXPERTS) as u32).collect();
    let wts: Vec<f32> = vec![1.0 / top_k as f32; num_pairs];
    let w_bytes: Vec<u8> = wts.iter().flat_map(|f| f.to_le_bytes()).collect();
    let tok_st = up_u32(&toks);
    let exp_st = up_u32(&exps);
    let wt_st = MemoryOps::from_cpu_bytes(dev, &w_bytes, &Shape::new(vec![num_pairs]), f32ty.clone()).unwrap();

    fn ar(b: &Box<dyn BackendStorage>) -> &RocmStorage { b.as_any().downcast_ref::<RocmStorage>().unwrap() }
    // Warm both arms (JIT + module load).
    dev.moe_fused_dispatch_kq_native_into(
        ar(&act_st), ar(&gate_ptrs), ar(&up_ptrs), ar(&down_ptrs),
        ar(&tok_st), ar(&exp_st), ar(&wt_st), num_pairs, ar(&out_st),
        HIDDEN, INTER, 1.0, IQ3S_ROW as u64, Q4K_ROW as u64, 1,
    ).map_err(|e| e.to_string())?;
    dev.synchronize();
    dev.moe_fused_grouped_unified_zeroed(
        ar(&act_st), ar(&gate_ptrs), ar(&up_ptrs), ar(&down_ptrs),
        ar(&tok_st), ar(&exp_st), ar(&wt_st), num_pairs, ar(&out_st),
        HIDDEN, INTER, EXPERTS, 1, 1,
        UnifiedFmt::Iq3S, UnifiedFmt::Iq3S, UnifiedFmt::Q4K,
        IQ3S_ROW, IQ3S_ROW, Q4K_ROW, 1.0,
    ).map_err(|e| e.to_string())?;
    dev.synchronize();

    // Correctness cross-check first: same bytes, same math contract.
    let kq_out = MemoryOps::alloc_storage(dev, &Shape::new(vec![1, HIDDEN]), f32ty.clone()).map_err(|e| e.to_string())?;
    let uni_out = MemoryOps::alloc_storage(dev, &Shape::new(vec![1, HIDDEN]), f32ty.clone()).map_err(|e| e.to_string())?;
    dev.moe_fused_dispatch_kq_native_into(
        ar(&act_st), ar(&gate_ptrs), ar(&up_ptrs), ar(&down_ptrs),
        ar(&tok_st), ar(&exp_st), ar(&wt_st), num_pairs, ar(&kq_out),
        HIDDEN, INTER, 1.0, IQ3S_ROW as u64, Q4K_ROW as u64, 1,
    ).map_err(|e| e.to_string())?;
    dev.moe_fused_grouped_unified_zeroed(
        ar(&act_st), ar(&gate_ptrs), ar(&up_ptrs), ar(&down_ptrs),
        ar(&tok_st), ar(&exp_st), ar(&wt_st), num_pairs, ar(&uni_out),
        HIDDEN, INTER, EXPERTS, 1, 1,
        UnifiedFmt::Iq3S, UnifiedFmt::Iq3S, UnifiedFmt::Q4K,
        IQ3S_ROW, IQ3S_ROW, Q4K_ROW, 1.0,
    ).map_err(|e| e.to_string())?;
    dev.synchronize();
    let read = |s: &RocmStorage| -> Vec<f32> {
        s.copy_to_host().unwrap().chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let (kv, uv) = (read(ar(&kq_out)), read(ar(&uni_out)));
    let fin = |v: &[f32]| v.iter().filter(|x| x.is_finite()).count();
    println!("[spike] kq finite {}/{} max {:.3e} | unified finite {}/{} max {:.3e}",
        fin(&kv), kv.len(), kv.iter().fold(0f32, |m, x| m.max(x.abs())),
        fin(&uv), uv.len(), uv.iter().fold(0f32, |m, x| m.max(x.abs())));
    let mut rel = 0f32;
    for (a, b) in kv.iter().zip(&uv) {
        assert!(a.is_finite() && b.is_finite(), "non-finite output");
        let r = (a - b).abs() / a.abs().max(1e-6);
        if r > rel { rel = r; }
    }
    println!("[spike] cross-check max rel err = {rel:.3e}");
    assert!(rel < 2e-3, "arms disagree: {rel}");

    // Interleaved A/B with the QD bar.
    let mut arms: [(&str, Box<dyn FnMut() + '_>); 2] = [
        ("kq_native", Box::new(|| {
            dev.moe_fused_dispatch_kq_native_into(
                ar(&act_st), ar(&gate_ptrs), ar(&up_ptrs), ar(&down_ptrs),
                ar(&tok_st), ar(&exp_st), ar(&wt_st), num_pairs, ar(&kq_out),
                HIDDEN, INTER, 1.0, IQ3S_ROW as u64, Q4K_ROW as u64, 1,
            ).expect("kq");
        })),
        ("unified", Box::new(|| {
            dev.moe_fused_grouped_unified_zeroed(
                ar(&act_st), ar(&gate_ptrs), ar(&up_ptrs), ar(&down_ptrs),
                ar(&tok_st), ar(&exp_st), ar(&wt_st), num_pairs, ar(&uni_out),
                HIDDEN, INTER, EXPERTS, 1, 1,
                UnifiedFmt::Iq3S, UnifiedFmt::Iq3S, UnifiedFmt::Q4K,
                IQ3S_ROW, IQ3S_ROW, Q4K_ROW, 1.0,
            ).expect("unified");
        })),
    ];
    let cfg = AbConfig { min_rounds: 5, max_rounds: 21, ..AbConfig::default() };
    let outcome = time_interleaved(dev, &mut arms, &cfg).map_err(|e| e.to_string())?;
    for (i, s) in outcome.stats.iter().enumerate() {
        println!("[spike] {:?} p50 {:.4} ms p90 {:.4} ms spread {} ppm", arms[i].0, s.p50_ms, s.p90_ms, s.spread_ppm);
    }
    println!("[spike] winner {} ratio {:.3} stable {} rounds {}",
        arms[outcome.winner].0, outcome.ratio, outcome.stable, outcome.rounds);
    let bar = (0.01f64).max(2.0 * outcome.stats[outcome.winner].p90_ms / outcome.stats[outcome.winner].p50_ms - 2.0);
    println!("[spike] QD adoption bar: winner must exceed {bar:.3}; adopted = {}",
        outcome.adopt(&cfg).map(|i| arms[i].0.to_string()).unwrap_or_else(|| "NONE (keep kq_native)".into()));
    Ok(())
}
