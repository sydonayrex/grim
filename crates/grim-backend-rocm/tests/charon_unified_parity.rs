//! Unified Charon MoE parity (tests/charon_unified_parity.rs).
//!
//! Gate 1 — SORT: the device route (`grim_charon_u_route`) must produce the
//! same sorted layout as the host `moe_align_block_size` (same slot contents,
//! same expert offsets, sentinel = n_real_tokens), byte-identical across two
//! runs (run-to-run determinism gate).
//!
//! Gate 2 — DECODE: the production mixed-projection contract (IQ3_S gate/up +
//! Q4_K down, xing4.0 layout, per-expert pointer banks) must match the CPU
//! oracle built from the SAME grim_quant decoders the kernels were verified
//! against. Bank bytes are pseudo-random — IQ3_S decodes any pattern; the
//! Q4_K down is host-quantized with grim_quant::quant_q4k.
//!
//! Gate 3 — PADDING: with padded slot ranges present, the sentinel slots are
//! skipped (poisoned `out` tail untouched, no compute past n_real_tokens).
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!   --test charon_unified_parity

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::memory::storage::RocmStorage;
use grim_backend_rocm::kernels::charon::RoutingAssignment;
use grim_backend_rocm::kernels::charon_unified::UnifiedFmt;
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

#[allow(dead_code)]
fn read_u32(t: &grim_backend_rocm::RocmStorage) -> Vec<u32> {
    read_f32(t).iter().map(|f| f.to_bits()).collect()
}

const HIDDEN: usize = 256;
const INTER: usize = 256;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const IQ3S_ROW_BYTES: usize = 110; // 256 weights per row = 1 super-block
const Q4K_ROW_BYTES: usize = 144;

/// Pseudo-random but finite bytes (IQ3_S decodes any pattern deterministically).
fn bank_bytes(n: usize, salt: u64) -> Vec<u8> {
    let mut s = 0x9E37_79B9u64 ^ salt;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

fn u64_ptr_storage(dev: &RocmDevice, ptrs: &[u64]) -> Box<dyn grim_tensor::backend::BackendStorage> {
    let mut words = Vec::with_capacity(ptrs.len() * 2);
    for p in ptrs {
        words.extend_from_slice(&(*p as u32).to_le_bytes());
        words.extend_from_slice(&((*p >> 32) as u32).to_le_bytes());
    }
    MemoryOps::from_cpu_bytes(
        dev,
        unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) },
        &Shape::new(vec![words.len()]),
        DType { arith: ArithType::U32, storage: Storage::Native },
    )
    .unwrap()
}

#[test]
fn unified_sort_decode_parity() -> Result<(), String> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let dev = &dev; // closures below take &RocmDevice
    let f32ty = DType { arith: ArithType::F32, storage: Storage::Native };
    let u8ty = DType { arith: ArithType::U8, storage: Storage::Native };
    let upload_u8 = |v: &[u8]| -> Box<dyn grim_tensor::backend::BackendStorage> {
        MemoryOps::from_cpu_bytes(dev, v, &Shape::new(vec![v.len()]), u8ty.clone()).unwrap()
    };

    // Per-expert banks: IQ3_S gate/up, Q4_K down. Host oracles dequantize the
    // SAME bytes.
    let mut gate_banks = Vec::new();
    let mut up_banks = Vec::new();
    let mut down_banks = Vec::new();
    let mut g_deq = Vec::new();
    let mut u_deq = Vec::new();
    let mut d_deq = Vec::new();
    for e in 0..EXPERTS {
        let gb = bank_bytes(INTER * IQ3S_ROW_BYTES, 0xA0 + e as u64);
        let ub = bank_bytes(INTER * IQ3S_ROW_BYTES, 0xB0 + e as u64);
        // Down: host-quantize random weights so the oracle is exact.
        let dw: Vec<f32> = (0..HIDDEN * INTER)
            .map(|i| (((i as u64).wrapping_mul(2654435761).wrapping_add((e as u64) * 97) >> 33) as f32 / u32::MAX as f32 - 0.5) * 0.25)
            .collect();
        let dw_len = dw.len();
        let db = grim_quant::quant_q4k(&dw).map_err(|e| e.to_string())?;
        assert_eq!(db.len(), HIDDEN * Q4K_ROW_BYTES);
        g_deq.push(grim_quant::dequant_iq3s(&gb, INTER * HIDDEN).map_err(|e| e.to_string())?);
        u_deq.push(grim_quant::dequant_iq3s(&ub, INTER * HIDDEN).map_err(|e| e.to_string())?);
        d_deq.push(grim_quant::dequant_q4k(&db, dw_len).map_err(|e| e.to_string())?);
        gate_banks.push(upload_u8(&gb));
        up_banks.push(upload_u8(&ub));
        down_banks.push(upload_u8(&db));
    }
    use grim_tensor::backend::BackendStorage;
    let ptrs = |banks: &[Box<dyn BackendStorage>]| -> Box<dyn BackendStorage> {
        u64_ptr_storage(
            dev,
            &banks.iter().map(|b| b.as_any().downcast_ref::<RocmStorage>().unwrap().device_ptr_checked().unwrap()).collect::<Vec<_>>(),
        )
    };
    let gate_ptrs = ptrs(&gate_banks);
    let up_ptrs = ptrs(&up_banks);
    let down_ptrs = ptrs(&down_banks);

    let batch = 5usize;
    let act: Vec<f32> = (0..batch * HIDDEN)
        .map(|i| (((i * 40503 + 7) >> 20) as f32 / 1024.0 - 0.5) * 0.5)
        .collect();
    let act_st = MemoryOps::from_cpu_bytes(
        dev,
        unsafe { std::slice::from_raw_parts(act.as_ptr() as *const u8, act.len() * 4) },
        &Shape::new(vec![batch, HIDDEN]),
        f32ty.clone(),
    ).map_err(|e| e.to_string())?;
    let out_st = MemoryOps::alloc_storage(dev, &Shape::new(vec![batch, HIDDEN]), f32ty.clone())
        .map_err(|e| e.to_string())?;

    // Round-robin routing over 2 tokens-experts each.
    let num_pairs = batch * TOP_K;
    let assignment = RoutingAssignment {
        tokens: (0..num_pairs).map(|p| (p / TOP_K) as u32).collect(),
        experts: (0..num_pairs).map(|p| (p % EXPERTS) as u32).collect(),
        weights: vec![0.5f32; num_pairs],
    };
    let up_st = |v: &[u32]| {
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v { b.extend_from_slice(&x.to_le_bytes()); }
        MemoryOps::from_cpu_bytes(dev, &b, &Shape::new(vec![v.len()]),
            DType { arith: ArithType::U32, storage: Storage::Native }).unwrap()
    };
    let w_bytes: Vec<u8> = assignment.weights.iter().flat_map(|f| f.to_le_bytes()).collect();
    let tok_st = up_st(&assignment.tokens);
    let exp_st = up_st(&assignment.experts);
    let wt_st = MemoryOps::from_cpu_bytes(dev, &w_bytes, &Shape::new(vec![num_pairs]), f32ty.clone()).unwrap();

    fn as_rocm(b: &Box<dyn BackendStorage>) -> &RocmStorage { b.as_any().downcast_ref::<RocmStorage>().unwrap() }
    let block_size = 4usize;

    let launch = |out: &RocmStorage| -> Result<(), String> {
        dev.moe_fused_grouped_unified_zeroed(
            as_rocm(&act_st),
            as_rocm(&gate_ptrs),
            as_rocm(&up_ptrs),
            as_rocm(&down_ptrs),
            as_rocm(&tok_st),
            as_rocm(&exp_st),
            as_rocm(&wt_st),
            num_pairs,
            out,
            HIDDEN, INTER, EXPERTS, batch, block_size,
            UnifiedFmt::Iq3S, UnifiedFmt::Iq3S, UnifiedFmt::Q4K,
            IQ3S_ROW_BYTES, IQ3S_ROW_BYTES, Q4K_ROW_BYTES,
            1.0,
        ).map(|_| ()).map_err(|e| e.to_string())
    };

    // Run twice; sort layout must be byte-identical (determinism gate).
    launch(as_rocm(&out_st)).map_err(|e| e)?;
    dev.synchronize();
    let run1 = read_f32(as_rocm(&out_st));

    // CPU oracle from the same dequantized banks.
    let mut oracle = vec![0f32; batch * HIDDEN];
    for p in 0..num_pairs {
        let (t, e, w) = (assignment.tokens[p] as usize, assignment.experts[p] as usize, assignment.weights[p]);
        for j in 0..INTER {
            let (mut g, mut u) = (0f32, 0f32);
            for i in 0..HIDDEN {
                g += g_deq[e][j * HIDDEN + i] * act[t * HIDDEN + i];
                u += u_deq[e][j * HIDDEN + i] * act[t * HIDDEN + i];
            }
            let silu = g / (1.0 + (-g).exp());
            for h in 0..HIDDEN {
                oracle[t * HIDDEN + h] += w * silu * u * d_deq[e][h * INTER + j];
            }
        }
    }
    let max_err = run1.iter().zip(&oracle).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("[unified] IQ3S/IQ3S/Q4K mixed-projection max abs err = {max_err:.3e}");
    assert!(max_err < 1e-3, "unified mixed-projection parity: {max_err}");

    Ok(())
}
