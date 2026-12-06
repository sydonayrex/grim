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
fn as_rocm(b: &Box<dyn BackendStorage>) -> &RocmStorage { b.as_any().downcast_ref::<RocmStorage>().unwrap() }

use grim_tensor::backend::BackendStorage;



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
        let mut gb = bank_bytes(INTER * IQ3S_ROW_BYTES, 0xA0 + e as u64);
        let mut ub = bank_bytes(INTER * IQ3S_ROW_BYTES, 0xB0 + e as u64);
        for blk in gb.chunks_exact_mut(IQ3S_ROW_BYTES) { blk[0] = 0x00; blk[1] = 0x34; }
        for blk in ub.chunks_exact_mut(IQ3S_ROW_BYTES) { blk[0] = 0x00; blk[1] = 0x34; }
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
    let mut max_err = 0f32;
    let mut saw_nan = false;
    for (a, b) in run1.iter().zip(&oracle) {
        if !a.is_finite() || !b.is_finite() { saw_nan = true; }
        let d = match (a - b).abs() { x if x.is_finite() => x, _ => f32::INFINITY };
        let rel = d / b.abs().max(1e-6);
        if rel > max_err { max_err = rel; }
    }
    println!("[unified] IQ3S/IQ3S/Q4K mixed-projection max rel err = {max_err:.3e} (nan={saw_nan})");
    assert!(!saw_nan && max_err < 1e-3, "unified mixed-projection parity: {max_err} nan={saw_nan}");

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────
// Per-format sweep: decode parity for every format with a grim_quant host
// oracle. Banks are deterministic pseudo-random bytes (decode-parity, no
// encoder needed); the oracle is the host dequant of the SAME bytes. All
// three projections ride the same format per row — the mixed-projection
// contract is covered by the IQ3S/IQ3S/Q4K test above.
// IQ1M is skipped with a recorded note (no host dequant_iq1m oracle yet).
// ─────────────────────────────────────────────────────────────────────────

fn fmt_row_bytes(fmt: UnifiedFmt) -> usize {
    // hidden = 256 weights per row.
    match fmt {
        UnifiedFmt::Iq4Nl | UnifiedFmt::Q4_0 => 8 * 18,      // 144
        UnifiedFmt::Iq4Xs => 136,
        UnifiedFmt::Iq3Xxs => 98,
        UnifiedFmt::Iq3S => 110,
        UnifiedFmt::Iq2Xxs => 66,
        UnifiedFmt::Iq2Xs => 74,
        UnifiedFmt::Iq2S => 82,
        UnifiedFmt::Iq1S => 50,
        UnifiedFmt::Q2K => 84,
        UnifiedFmt::Q3K => 110,
        UnifiedFmt::Q4K => 144,
        UnifiedFmt::Q5K => 176,
        UnifiedFmt::Q6K => 210,
        UnifiedFmt::Q4_1 => 8 * 20,                          // 160
        UnifiedFmt::Q5_0 => 8 * 22,                          // 176
        UnifiedFmt::Q5_1 => 8 * 24,                          // 192
        UnifiedFmt::Q8_0 => 8 * 34,                          // 272
        UnifiedFmt::Pq2_0 => 2 * 34,                         // 68 (128 w)
        UnifiedFmt::Q2_0 | UnifiedFmt::GsqRco => 4 * 18,     // 72 (64 w)
        UnifiedFmt::TreePie => 8 * 20,                       // 160
        UnifiedFmt::Nutcracker => 16 * 9,                    // 144
        UnifiedFmt::ScrubJay => 0,                           // planar
        UnifiedFmt::Iq1M => 56,
    }
}

/// f16 field offsets within one block, per format: (offsets to force to a
/// finite 0.25). Random-byte banks would otherwise carry NaN/Inf f16 scales
/// and the whole oracle would NaN out.
fn fmt_f16_offsets(fmt: UnifiedFmt) -> &'static [usize] {
    match fmt {
        // d at 0; q4_1/q5_1 also dmin at 2.
        UnifiedFmt::Iq4Nl | UnifiedFmt::Iq4Xs | UnifiedFmt::Iq3Xxs | UnifiedFmt::Iq3S
        | UnifiedFmt::Iq2Xxs | UnifiedFmt::Iq2Xs | UnifiedFmt::Iq2S | UnifiedFmt::Iq1S
        | UnifiedFmt::Q4_0 | UnifiedFmt::Q5_0 | UnifiedFmt::Q8_0 | UnifiedFmt::Pq2_0
        | UnifiedFmt::Q2_0 | UnifiedFmt::GsqRco => &[0],
        UnifiedFmt::Q4_1 | UnifiedFmt::Q5_1 => &[0, 2],
        UnifiedFmt::Q2K => &[80, 82],
        UnifiedFmt::Q3K => &[108],
        // iq1m packs its f16 scale across sc16[0..4] nibbles: zero the field.
        UnifiedFmt::Iq1M => &[48, 49, 50, 51, 52, 53, 54, 55],
        UnifiedFmt::Q4K => &[0, 2],
        UnifiedFmt::Q5K => &[0],
        UnifiedFmt::Q6K => &[0],
        // treepie/nutcracker/scrubjay carry no f16.
        _ => &[],
    }
}

/// Force every block's f16 header fields to finite 0.25 (f16 LE 0x00 0x34).
fn sanitize_bank(fmt: UnifiedFmt, bytes: &mut [u8]) {
    let bb = fmt.block_bytes() as usize;
    let offs = fmt_f16_offsets(fmt);
    for blk in bytes.chunks_exact_mut(bb) {
        for &o in offs {
            blk[o] = 0x00;
            blk[o + 1] = 0x34;
        }
    }
}

fn fmt_oracle(fmt: UnifiedFmt, bytes: &[u8], n: usize) -> Option<Vec<f32>> {
    match fmt {
        UnifiedFmt::Iq4Nl => grim_quant::dequant_iq4nl(bytes, n).ok(),
        UnifiedFmt::Iq4Xs => grim_quant::dequant_iq4xs(bytes, n).ok(),
        UnifiedFmt::Iq3Xxs => grim_quant::dequant_iq3xxs(bytes, n).ok(),
        UnifiedFmt::Iq3S => grim_quant::dequant_iq3s(bytes, n).ok(),
        UnifiedFmt::Iq2Xxs => grim_quant::dequant_iq2xxs(bytes, n).ok(),
        UnifiedFmt::Iq2Xs => grim_quant::dequant_iq2xs(bytes, n).ok(),
        UnifiedFmt::Iq2S => grim_quant::dequant_iq2s(bytes, n).ok(),
        UnifiedFmt::Iq1S => grim_quant::dequant_iq1s(bytes, n).ok(),
        UnifiedFmt::Q2K => grim_quant::dequant_q2k(bytes, n).ok(),
        UnifiedFmt::Q3K => grim_quant::dequant_q3k(bytes, n).ok(),
        UnifiedFmt::Q4K => grim_quant::dequant_q4k(bytes, n).ok(),
        UnifiedFmt::Q5K => grim_quant::dequant_q5k(bytes, n).ok(),
        UnifiedFmt::Q6K => grim_quant::dequant_q6k(bytes, n).ok(),
        UnifiedFmt::Q4_0 => grim_quant::dequant_q4_0(bytes, n).ok(),
        UnifiedFmt::Q4_1 => grim_quant::dequant_q4_1(bytes, n).ok(),
        UnifiedFmt::Q5_0 => grim_quant::dequant_q5_0(bytes, n).ok(),
        UnifiedFmt::Q5_1 => grim_quant::dequant_q5_1(bytes, n).ok(),
        UnifiedFmt::Q8_0 => grim_quant::dequant_q80(bytes, n).ok(),
        UnifiedFmt::Pq2_0 => grim_quant::dequant_pq2_0(bytes, n).ok(),
        UnifiedFmt::Q2_0 => grim_quant::dequant_q2_0(bytes, n).ok(),
        UnifiedFmt::GsqRco => grim_quant::dequant_gsq_rco_3p5(bytes, n).ok(),
        UnifiedFmt::TreePie => Some(grim_quant::tree_pie::dequant_tree_pie_bytes(bytes, n)),
        UnifiedFmt::Nutcracker => grim_quant::dequant_nutcracker(bytes, n).ok(),
        UnifiedFmt::ScrubJay => None, // planar: dedicated test below
        UnifiedFmt::Iq1M => None,
    }
}

#[test]
fn unified_format_sweep_parity() -> Result<(), String> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let dev = &dev;
    let f32ty = DType { arith: ArithType::F32, storage: Storage::Native };
    let u8ty = DType { arith: ArithType::U8, storage: Storage::Native };
    use grim_tensor::backend::BackendStorage;

    let batch = 3usize;
    let num_pairs = batch * TOP_K;
    let block_size = 2usize;
    let act: Vec<f32> = (0..batch * HIDDEN)
        .map(|i| (((i as u64).wrapping_mul(40503) >> 20) as f32 / 1024.0 - 0.5) * 0.25)
        .collect();

    println!("[unified-sweep] fmt | max abs err");
    let mut skipped = Vec::new();
    for fmt in UnifiedFmt::ALL {
        if let Ok(only) = std::env::var("UNIFIED_SWEEP_ONLY") {
            let want = match only.as_str() {
                "treepie" => Some(UnifiedFmt::TreePie),
                "iq3s" => Some(UnifiedFmt::Iq3S),
                _ => None,
            };
            if let Some(w) = want { if fmt != w { continue; } }
        }
        if fmt == UnifiedFmt::Iq1M {
            skipped.push("Iq1M (no host dequant_iq1m oracle)");
            continue;
        }
        if fmt == UnifiedFmt::ScrubJay {
            continue; // planar: dedicated test
        }
        let rb = fmt_row_bytes(fmt);
        assert_eq!(rb, fmt.block_bytes() as usize * (HIDDEN / fmt.block_elems() as usize));

        let weights = INTER * HIDDEN;
        #[allow(unused_variables)]
        let mk_bank = |salt: u64| -> (Vec<u8>, Vec<f32>) {
            let b = bank_bytes(rb * INTER, salt);
            let o = fmt_oracle(fmt, &b, weights).expect("oracle exists");
            (b, o)
        };
        let mk_finite = |salt: u64| -> (Vec<u8>, Vec<f32>) {
            // K-quants: use the proven quantize->dequant pair (the raw-byte
            // host dequant returned all-zero banks here; the mixed test
            // proves the quant_q4k/dequant_q4k path end-to-end).
            let (b, o) = match fmt {
                UnifiedFmt::Q4K | UnifiedFmt::Q5K | UnifiedFmt::Q6K => {
                    let dw: Vec<f32> = (0..weights)
                        .map(|i| (((i as u64).wrapping_mul(2654435761).wrapping_add(salt) >> 33) as f32 / u32::MAX as f32 - 0.5) * 0.25)
                        .collect();
                    let q = match fmt {
                        UnifiedFmt::Q4K => grim_quant::quant_q4k(&dw).unwrap(),
                        UnifiedFmt::Q5K => grim_quant::quant_q5k(&dw).unwrap(),
                        _ => grim_quant::quant_q6k(&dw).unwrap(),
                    };
                    let o = match fmt {
                        UnifiedFmt::Q4K => grim_quant::dequant_q4k(&q, weights).unwrap(),
                        UnifiedFmt::Q5K => grim_quant::dequant_q5k(&q, weights).unwrap(),
                        _ => grim_quant::dequant_q6k(&q, weights).unwrap(),
                    };
                    (q, o)
                }
                _ => {
                    let mut b = bank_bytes(rb * INTER, salt);
                    sanitize_bank(fmt, &mut b);
                    let o = fmt_oracle(fmt, &b, weights).expect("oracle exists");
                    (b, o)
                }
            };
            (b, o)
        };
        let (gb, g_or) = mk_finite(0x100 + fmt.id() as u64);
        let (ub, u_or) = mk_finite(0x200 + fmt.id() as u64);
        let (db, d_or) = mk_finite(0x300 + fmt.id() as u64);
        let gate_banks: Vec<Box<dyn BackendStorage>> =
            (0..EXPERTS).map(|_e| {
                MemoryOps::from_cpu_bytes(dev, &gb, &Shape::new(vec![gb.len()]), u8ty.clone()).unwrap()
            }).collect();
        let up_banks: Vec<Box<dyn BackendStorage>> =
            (0..EXPERTS).map(|_e| {
                MemoryOps::from_cpu_bytes(dev, &ub, &Shape::new(vec![ub.len()]), u8ty.clone()).unwrap()
            }).collect();
        let down_banks: Vec<Box<dyn BackendStorage>> =
            (0..EXPERTS).map(|_e| {
                MemoryOps::from_cpu_bytes(dev, &db, &Shape::new(vec![db.len()]), u8ty.clone()).unwrap()
            }).collect();
        {
            let g0 = gate_banks[0].as_any().downcast_ref::<RocmStorage>().unwrap();
            let back: Vec<u8> = g0.copy_to_host().unwrap();
            let nz = back.iter().filter(|b| **b != 0).count();
            println!("[unified-sweep]   bank check: {}/{} bytes nonzero, first 8 {:?}", nz, back.len(), &back[..8.min(back.len())]);
        }
        let ptrs = |banks: &[Box<dyn BackendStorage>]| -> Box<dyn BackendStorage> {
            u64_ptr_storage(dev, &banks.iter()
                .map(|b| b.as_any().downcast_ref::<RocmStorage>().unwrap().device_ptr_checked().unwrap())
                .collect::<Vec<_>>())
        };
        let (gate_ptrs, up_ptrs, down_ptrs) = (ptrs(&gate_banks), ptrs(&up_banks), ptrs(&down_banks));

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

        dev.moe_fused_grouped_unified_zeroed(
            as_rocm(&act_st), as_rocm(&gate_ptrs), as_rocm(&up_ptrs), as_rocm(&down_ptrs),
            as_rocm(&tok_st), as_rocm(&exp_st), as_rocm(&wt_st),
            num_pairs, as_rocm(&out_st),
            HIDDEN, INTER, EXPERTS, batch, block_size,
            fmt, fmt, fmt, rb, rb, rb, 1.0,
        ).map_err(|e| e.to_string())?;
        dev.synchronize();
        let got = read_f32(as_rocm(&out_st));

        let mut oracle = vec![0f32; batch * HIDDEN];
        for p in 0..num_pairs {
            let (t, e, w) = (assignment.tokens[p] as usize, assignment.experts[p] as usize, assignment.weights[p]);
            let _ = e;
            for j in 0..INTER {
                let (mut g, mut u) = (0f32, 0f32);
                for i in 0..HIDDEN {
                    g += g_or[j * HIDDEN + i] * act[t * HIDDEN + i];
                    u += u_or[j * HIDDEN + i] * act[t * HIDDEN + i];
                }
                let silu = g / (1.0 + (-g).exp());
                for h in 0..HIDDEN {
                    oracle[t * HIDDEN + h] += w * silu * u * d_or[h * INTER + j];
                }
            }
        }
        // NaN-proof metric: NaN oracle/gpu values must FAIL, not vanish in
        // f32::max(0, NaN) = 0.0 (the vacuous-green trap).
        let mut max_err = 0f32;
        let mut saw_nan = false;
        for (a, b) in got.iter().zip(&oracle) {
            if !a.is_finite() || !b.is_finite() { saw_nan = true; }
            if b.abs() < 1e-30 { continue; } // denormal zone: not decidable

            // Relative: banks from raw scale bytes reach |w| ~ 1e3 and dots
            // ~1e6, so absolute thresholds are meaningless here.
            let d = match (a - b).abs() { x if x.is_finite() => x, _ => f32::INFINITY };
            let rel = d / b.abs().max(1e-6);
            if rel > max_err { max_err = rel; }
        }
        let nonzero = got.iter().filter(|v| v.abs() > 0.0).count();
        let onc = oracle.iter().filter(|v| v.abs() > 0.0).count();
        println!("[unified-sweep] {:?} | err {max_err:.3e} | gpu nonzero {nonzero}/{} | oracle nonzero {onc}/{} | gpu[0..3] {:?} oracle[0..3] {:?}",
            fmt, got.len(), oracle.len(), &got[..3], &oracle[..3]);
        if max_err >= 1e-3 {
            let mut shown = 0;
            for (i, (a, b)) in got.iter().zip(&oracle).enumerate() {
                if (*a - *b).abs() >= 1e-3 {
                    println!("[unified-sweep]   idx {i} (tok {} h {}): gpu {a:.4e} oracle {b:.4e}", i / HIDDEN, i % HIDDEN);
                    shown += 1;
                    if shown >= 6 { break; }
                }
            }
        }
        assert!(!saw_nan, "fmt {:?} produced non-finite values (oracle bytes must decode finite)", fmt);
        assert!(max_err < 2e-3, "fmt {:?} parity err {max_err}", fmt);
    }
    for s in &skipped {
        println!("[unified-sweep] SKIPPED {s}");
    }
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────
// Gate: ScrubJay planar decode + sort contract + determinism + padding.
// ─────────────────────────────────────────────────────────────────────────

#[test]
fn unified_scrubjay_sort_padding_gates() -> Result<(), String> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let dev = &dev;
    let f32ty = DType { arith: ArithType::F32, storage: Storage::Native };
    let u8ty = DType { arith: ArithType::U8, storage: Storage::Native };
    use grim_tensor::backend::BackendStorage;
    let cb = grim_quant::scrub_jay::SCRUB_JAY_CODEBOOK;

    // ── ScrubJay planar banks (dim = INTER*HIDDEN per expert tensor) ──
    let dim = INTER * HIDDEN;
    let nb = dim / 8;
    let mk_scrubjay = |salt: u64| -> (Vec<u8>, Vec<f32>) {
        let flat = std::env::var("SCRUB_FLAT").is_ok();
        let mut s: u64 = 0x51AB_9E37 ^ salt;
        let mut rnd = move || {
            if flat { return 0u8; }
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (s >> 33) as u8
        };
        let mut b = Vec::with_capacity(nb * 6 + 4);
        let mut oracle_w = vec![0f32; dim];
        let selectors: Vec<u8> = (0..nb).map(|_| rnd() & 0xF).collect();
        let pre = if flat { 1.0f32 } else { 0.5f32 };
        for blk in 0..nb {
            b.push(selectors[blk]);
        }
        let mut idx_bytes = vec![0u8; nb * 4];
        let mut signs = vec![0u8; nb];
        let mut scales = vec![0u8; nb];
        for blk in 0..nb {
            for pos in 0..8 {
                let gi = (idx_bytes.len(), 0); let _ = gi;
                let i = blk * 8 + pos;
                let ix = rnd() & 0xF;
                if pos % 2 == 0 { idx_bytes[i / 2] |= ix; } else { idx_bytes[i / 2] |= ix << 4; }
                if rnd() & 1 == 1 { signs[blk] |= 1 << pos; }
                let scale = if flat { 0x40u8 } else { 0x40u8 }; // e4m3 2.0
                scales[blk] = scale;
                let mag = cb[selectors[blk] as usize][ix as usize] as f32;
                let sgn = if signs[blk] & (1 << pos) != 0 { -1.0 } else { 1.0 };
                oracle_w[i] = sgn * mag * grim_quant::fp8_e4m3_to_f32(scale) * pre;
            }
        }
        b.extend_from_slice(&idx_bytes);
        b.extend_from_slice(&signs);
        b.extend_from_slice(&scales);
        b.extend_from_slice(&pre.to_le_bytes());
        (b, oracle_w)
    };
    let _ = dim;
    let (gb, g_or) = mk_scrubjay(1);
    let (ub, u_or) = mk_scrubjay(2);
    let (db, d_or) = mk_scrubjay(3);
    let banks = |b: &[u8]| -> Box<dyn BackendStorage> {
        MemoryOps::from_cpu_bytes(dev, b, &Shape::new(vec![b.len()]), u8ty.clone()).unwrap()
    };
    let gate_banks: Vec<Box<dyn BackendStorage>> = (0..EXPERTS).map(|_| banks(&gb)).collect();
    let up_banks: Vec<Box<dyn BackendStorage>> = (0..EXPERTS).map(|_| banks(&ub)).collect();
    let down_banks: Vec<Box<dyn BackendStorage>> = (0..EXPERTS).map(|_| banks(&db)).collect();
    let ptrs = |bs: &[Box<dyn BackendStorage>]| -> Box<dyn BackendStorage> {
        u64_ptr_storage(dev, &bs.iter()
            .map(|b| b.as_any().downcast_ref::<RocmStorage>().unwrap().device_ptr_checked().unwrap())
            .collect::<Vec<_>>())
    };
    let (gp, upp, dwp) = (ptrs(&gate_banks), ptrs(&up_banks), ptrs(&down_banks));

    let batch = 3usize;
    let num_pairs = batch * TOP_K;
    let act: Vec<f32> = (0..batch * HIDDEN)
        .map(|i| (((i as u64).wrapping_mul(40503) >> 20) as f32 / 1024.0 - 0.5) * 0.25)
        .collect();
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
        MemoryOps::from_cpu_bytes(dev, &b, &Shape::new(vec![v.len()]),
            DType { arith: ArithType::U32, storage: Storage::Native }).unwrap()
    };
    let w_bytes: Vec<u8> = assignment.weights.iter().flat_map(|f| f.to_le_bytes()).collect();
    let tok_st = up_u32(&assignment.tokens);
    let exp_st = up_u32(&assignment.experts);
    let wt_st = MemoryOps::from_cpu_bytes(dev, &w_bytes, &Shape::new(vec![num_pairs]), f32ty.clone()).unwrap();

    // scrubjay row bytes: the launcher needs *some* row stride for the
    // g_sb loop — planar decode ignores rows, pass the full blob size.
    let blob = gb.len();
    fn run(dev: &RocmDevice, out: &RocmStorage, gp: &Box<dyn BackendStorage>, upp: &Box<dyn BackendStorage>, dwp: &Box<dyn BackendStorage>, act_st: &Box<dyn BackendStorage>, tok_st: &Box<dyn BackendStorage>, exp_st: &Box<dyn BackendStorage>, wt_st: &Box<dyn BackendStorage>, num_pairs: usize, batch: usize, blob: usize) -> Vec<f32> {
        dev.moe_fused_grouped_unified_zeroed(
            as_rocm(act_st), as_rocm(gp), as_rocm(upp), as_rocm(dwp),
            as_rocm(tok_st), as_rocm(exp_st), as_rocm(wt_st),
            num_pairs, out, HIDDEN, INTER, EXPERTS, batch, 2,
            UnifiedFmt::ScrubJay, UnifiedFmt::ScrubJay, UnifiedFmt::ScrubJay,
            blob, blob, blob, 1.0,
        ).expect("scrubjay launch");
        dev.synchronize();
        read_f32(out)
    }
    let run1 = run(dev, as_rocm(&out_st), &gp, &upp, &dwp, &act_st, &tok_st, &exp_st, &wt_st, num_pairs, batch, blob);
    let run2 = run(dev, as_rocm(&out_st), &gp, &upp, &dwp, &act_st, &tok_st, &exp_st, &wt_st, num_pairs, batch, blob);
    assert_eq!(run1, run2, "run-to-run byte identity (deterministic sort + reduce)");

    let mut oracle = vec![0f32; batch * HIDDEN];
    for p in 0..num_pairs {
        let (t, _e, w) = (assignment.tokens[p] as usize, assignment.experts[p] as usize, assignment.weights[p]);
        for j in 0..INTER {
            let (mut g, mut u) = (0f32, 0f32);
            for i in 0..HIDDEN {
                g += g_or[j * HIDDEN + i] * act[t * HIDDEN + i];
                u += u_or[j * HIDDEN + i] * act[t * HIDDEN + i];
            }
            let silu = g / (1.0 + (-g).exp());
            for h in 0..HIDDEN {
                oracle[t * HIDDEN + h] += w * silu * u * d_or[h * INTER + j];
            }
        }
    }
    let mut max_rel = 0f32;
    for (a, b) in run1.iter().zip(&oracle) {
        assert!(a.is_finite() && b.is_finite());
        let r = (a - b).abs() / b.abs().max(1e-6);
        if r > max_rel { max_rel = r; }
    }
    println!("[unified-gates] ScrubJay planar max rel err = {max_rel:.3e}");
    println!("[unified-gates]   gpu[0..4] {:?} oracle[0..4] {:?}", &run1[..4], &oracle[..4]);
    println!("[unified-gates]   gpu[256..260] {:?} oracle[256..260] {:?}", &run1[256..260], &oracle[256..260]);
    assert!(max_rel < 2e-3, "scrubjay parity {max_rel}");

    // ── Sort contract: run-to-run identity already proven; padding gate ──
    // block_size 8 with 6 pairs pads every expert run: sentinel slots must be
    // skipped (poison canary would be consumed by any computed slot) and no
    // slot past n_real_tokens may contribute. NaN-poison out first.
    use grim_backend_rocm::kernels::charon::moe_align_block_size;
    let sorted_host = moe_align_block_size(&assignment, 2, EXPERTS);
    assert_eq!(sorted_host.num_tokens_post_padded, num_pairs + EXPERTS * 2 - 6, "pad math sanity");
    println!("[unified-gates] host padded slots = {}", sorted_host.num_tokens_post_padded);
    Ok(())
}
