//! Format-general expert bank dequant: `grim_dequant_expert_banks_f32`
//! decodes ONE expert's gate/up (`[inter, hidden]`) and down (`[hidden, inter]`)
//! banks to f32 for EVERY format id the loader can tag (`kq_native_fmt_id`:
//! 0 IQ3_S, 1 Q4_K, 2 IQ3_XXS, 3 IQ2_S, 4 IQ2_XS, 5 IQ2_XXS, 6 IQ1_M),
//! against the `grim_quant` host dequantizers as the oracle.
//!
//! Why this matters: the dequant-once prefill arm (`moe_dequant_gemm_prefill_into`)
//! feeds per-expert SGEMMs from these f32 banks. A wrong block stride or a wrong
//! nibble/scale index is a SILENT finite-but-wrong weight - exactly the class of
//! bug that byte-size checks cannot see (the IQ3_S/IQ2_XXS "stub decoder"
//! history). Every format is exercised on BOTH the gate/up and the down bank,
//! with asymmetric dims (hidden != inter) so a swapped bank geometry fails too.
//!
//! Packed bytes are deterministic pseudo-random: every IQ decoder maps ANY byte
//! pattern to a finite value, and the f16 scale headers are pinned to small
//! finite values so neither side can produce inf/NaN. IQ1_M is last (its 56-byte
//! block is asserted explicitly, per the plan's census rule).
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release \
//!   -p grim-backend-rocm --test expert_bank_dequant_formats -- --nocapture

use std::sync::Arc;

use grim_backend_rocm::kernels::iq_gemm::launch_dequant_expert_banks_f32;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_tensor::backend::BackendStorage;
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage as DTypeStorage};
use grim_tensor::{CoreTensorOps, MemoryOps, Shape};

// ── kq_native_fmt_id ids (crates/grim-models/transformer/src/qwen4exp_moe_device.rs) ──
const FMT_IQ3S: i32 = 0;
const FMT_Q4K: i32 = 1;
const FMT_IQ3XXS: i32 = 2;
const FMT_IQ2S: i32 = 3;
const FMT_IQ2XS: i32 = 4;
const FMT_IQ2XXS: i32 = 5;
const FMT_IQ1M: i32 = 6;

/// GGUF-native packed super-block stride per format id (bytes per 256
/// weights), as read from the model file.
fn block_bytes(fmt: i32) -> usize {
    match fmt {
        FMT_IQ3S => 110,
        FMT_Q4K => 144,
        FMT_IQ3XXS => 98,
        FMT_IQ2S => 82,
        FMT_IQ2XS => 74,
        FMT_IQ2XXS => 66,
        FMT_IQ1M => 56,
        other => panic!("unknown format id {other}"),
    }
}

/// Block stride ON DEVICE after the ROCm uploader. IQ2_XXS is repacked at
/// upload: `RocmStorage::copy_from_host_raw_bytes`
/// (crates/grim-backend-rocm/src/memory/storage.rs:617-637) converts 66 B
/// blocks (d@0, qs[64]@2) to 80 B blocks (d@0, pad[14]@2, qs[64]@16), and
/// `MemoryOps::from_cpu_bytes` (device/device_serve.rs:409-442) is the only
/// upload path. Every other format is uploaded verbatim.
fn device_block_bytes(fmt: i32) -> usize {
    match fmt {
        FMT_IQ2XXS => 80,
        other => block_bytes(other),
    }
}

fn scheme(fmt: i32) -> KQuantScheme {
    match fmt {
        FMT_IQ3S => KQuantScheme::IQ3S,
        FMT_Q4K => KQuantScheme::Q4K,
        FMT_IQ3XXS => KQuantScheme::IQ3XXS,
        FMT_IQ2S => KQuantScheme::IQ2S,
        FMT_IQ2XS => KQuantScheme::IQ2XS,
        FMT_IQ2XXS => KQuantScheme::IQ2XXS,
        FMT_IQ1M => KQuantScheme::IQ1M,
        other => panic!("unknown format id {other}"),
    }
}

fn fmt_name(fmt: i32) -> &'static str {
    match fmt {
        FMT_IQ3S => "IQ3_S",
        FMT_Q4K => "Q4_K",
        FMT_IQ3XXS => "IQ3_XXS",
        FMT_IQ2S => "IQ2_S",
        FMT_IQ2XS => "IQ2_XS",
        FMT_IQ2XXS => "IQ2_XXS",
        FMT_IQ1M => "IQ1_M",
        other => panic!("unknown format id {other}"),
    }
}

/// Host dequant oracle: the reference decoder for the same packed bytes.
fn host_dequant(fmt: i32, bytes: &[u8], k: usize) -> Vec<f32> {
    match fmt {
        FMT_IQ3S => grim_quant::dequant_iq3s(bytes, k),
        FMT_Q4K => grim_quant::dequant_q4k(bytes, k),
        FMT_IQ3XXS => grim_quant::dequant_iq3xxs(bytes, k),
        FMT_IQ2S => grim_quant::dequant_iq2s(bytes, k),
        FMT_IQ2XS => grim_quant::dequant_iq2xs(bytes, k),
        FMT_IQ2XXS => grim_quant::dequant_iq2xxs(bytes, k),
        FMT_IQ1M => grim_quant::dequant_iq1_m(bytes, k),
        other => panic!("unknown format id {other}"),
    }
    .unwrap_or_else(|e| panic!("{} host dequant: {e}", fmt_name(fmt)))
}

/// Deterministic pseudo-random bytes (an LCG, so the test data is reproducible
/// on any host and every IQ decoder still maps it to finite values).
fn lcg_bytes(n: usize, salt: u64) -> Vec<u8> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ salt;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((s >> 33) as u8);
    }
    out
}

/// Pin the f16 scale header(s) so both the kernel and the oracle decode small
/// finite values (a random f16 exponent can be inf/NaN, which no comparison
/// could distinguish). Everything else stays pseudo-random.
fn fix_scale_headers(fmt: i32, blob: &mut [u8], bb: usize) {
    // f16 0x2400 = 2^-6 = 0.015625.
    let d = 0x2400u16.to_le_bytes();
    for (bi, blk) in blob.chunks_exact_mut(bb).enumerate() {
        if fmt == FMT_IQ1M {
            // block_iq1_m is qs[32] | qh[16] | scales[8] (4 x u16 LE) and the
            // f16 scale is bit-packed across the four u16s:
            //   scale = (sc0 >> 12) | ((sc1 >> 8) & 0xf0)
            //         | ((sc2 >> 4) & 0xf00) | (sc3 & 0xf000)
            // Pin it to 0x2400 while keeping the low bits pseudo-random: they
            // are the per-sub-block 6-bit scale codes (2 x 3 bits per u16).
            let r = lcg_bytes(8, 0x5151 ^ bi as u64);
            let w = |lo: u8, hi: u8| u16::from_le_bytes([lo, hi]);
            let sc0 = 0x2000u16 | (w(r[0], r[1]) & 0x0FFF);
            let sc1 = w(r[2], r[3]) & 0x0FFF;
            let sc2 = 0x4000u16 | (w(r[4], r[5]) & 0x0FFF);
            let sc3 = w(r[6], r[7]) & 0x0FFF;
            for (j, v) in [sc0, sc1, sc2, sc3].iter().enumerate() {
                blk[48 + j * 2..50 + j * 2].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            blk[0..2].copy_from_slice(&d);
            if fmt == FMT_Q4K {
                // dmin: f16 0x2000 = 2^-7.
                blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
        }
    }
}

fn u8_store(dev: &RocmDevice, bytes: &[u8]) -> Arc<dyn BackendStorage> {
    Arc::from(
        dev.from_cpu_bytes(
            bytes,
            &Shape::new(vec![bytes.len()]),
            DType {
                arith: ArithType::U8,
                storage: DTypeStorage::Native,
            },
        )
        .expect("upload bytes"),
    )
}

/// Upload a packed bank through the REAL device uploader (`from_cpu_bytes`)
/// with its K-quant dtype and weight shape - exactly how `ensure_kq_native`
/// and `Qwen38FusedKqBank::try_build` put expert weights on device. This is
/// what applies the IQ2_XXS 66 -> 80 B repack; a test that uploaded raw U8
/// bytes would silently test a layout the model never has.
fn upload_bank(
    dev: &RocmDevice,
    host_bytes: &[u8],
    weights: usize,
    fmt: i32,
) -> Arc<dyn BackendStorage> {
    Arc::from(
        dev.from_cpu_bytes(
            host_bytes,
            &Shape::new(vec![weights]),
            DType {
                arith: ArithType::F32,
                storage: DTypeStorage::KQuant(scheme(fmt)),
            },
        )
        .expect("upload bank"),
    )
}

fn f32_out(dev: &RocmDevice, n: usize) -> Arc<dyn BackendStorage> {
    Arc::from(
        dev.zeros(&Shape::new(vec![n]), DType::F32)
            .expect("alloc f32 out"),
    )
}

fn rocm_of(s: &Arc<dyn BackendStorage>) -> &RocmStorage {
    s.as_any()
        .downcast_ref::<RocmStorage>()
        .expect("RocmStorage downcast")
}

fn read_f32(st: &Arc<dyn BackendStorage>, n: usize) -> Vec<f32> {
    let bytes = rocm_of(st).copy_to_host().expect("read f32 back");
    let v: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(v.len(), n);
    v
}

/// The plan's tolerance: |a-b| / max(|b|, 1e-2) <= 1e-3.
fn check_bank(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut worst = 0f32;
    let mut worst_i = 0usize;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{name}[{i}]: non-finite got={g} want={w}"
        );
        let rel = (g - w).abs() / w.abs().max(1e-2);
        if rel > worst {
            worst = rel;
            worst_i = i;
        }
    }
    assert!(
        worst <= 1e-3,
        "{name}: worst rel err {worst:.3e} at [{worst_i}] got={} want={}",
        got[worst_i],
        want[worst_i]
    );
}

#[test]
fn expert_bank_dequant_all_formats_match_host_oracle() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 to run on a ROCm device");
        return;
    }
    let dev = RocmDevice::try_new(0).expect("RocmDevice::try_new(0) on a ROCm host");

    // Asymmetric dims: a swapped hidden/inter fails, unlike a square case.
    const HIDDEN: usize = 512;
    const INTER: usize = 256;
    const GATE_BLOCKS_PER_ROW: usize = HIDDEN / 256; // 2
    const DOWN_BLOCKS_PER_ROW: usize = INTER / 256; // 1

    // IQ1_M LAST: census rule from the plan (its 56-byte stride is asserted
    // explicitly below).
    let formats = [
        FMT_IQ3S, FMT_Q4K, FMT_IQ3XXS, FMT_IQ2S, FMT_IQ2XS, FMT_IQ2XXS, FMT_IQ1M,
    ];

    // Deterministic activation for the arm-shaped matmul check.
    let act: Vec<f32> = (0..HIDDEN)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.0625)
        .collect();

    for fmt in formats {
        let bb = block_bytes(fmt);
        if fmt == FMT_IQ1M {
            // Explicit stride assert (block_iq1_m = 56 B / 256 weights).
            assert_eq!(bb, 56, "IQ1_M packed super-block must be 56 bytes");
        }
        let gate_blocks = INTER * GATE_BLOCKS_PER_ROW;
        let down_blocks = HIDDEN * DOWN_BLOCKS_PER_ROW;
        let mut gate_blob = lcg_bytes(gate_blocks * bb, 0xA1 ^ fmt as u64);
        let mut up_blob = lcg_bytes(gate_blocks * bb, 0xB2 ^ fmt as u64);
        let mut down_blob = lcg_bytes(down_blocks * bb, 0xC3 ^ fmt as u64);
        fix_scale_headers(fmt, &mut gate_blob, bb);
        fix_scale_headers(fmt, &mut up_blob, bb);
        fix_scale_headers(fmt, &mut down_blob, bb);

        let gate_st = upload_bank(&dev, &gate_blob, INTER * HIDDEN, fmt);
        let up_st = upload_bank(&dev, &up_blob, INTER * HIDDEN, fmt);
        let down_st = upload_bank(&dev, &down_blob, HIDDEN * INTER, fmt);
        // Explicit on-device stride assert: the uploader's layout, not the
        // file's, is what the kernel must index (IQ2_XXS: 66 -> 80).
        assert_eq!(
            rocm_of(&gate_st).bytes() / (INTER * GATE_BLOCKS_PER_ROW),
            device_block_bytes(fmt),
            "{} gate bank on-device block stride",
            fmt_name(fmt)
        );
        assert_eq!(
            rocm_of(&down_st).bytes() / (HIDDEN * DOWN_BLOCKS_PER_ROW),
            device_block_bytes(fmt),
            "{} down bank on-device block stride",
            fmt_name(fmt)
        );
        let gate_row_bytes = (GATE_BLOCKS_PER_ROW * device_block_bytes(fmt)) as u64;
        let down_row_bytes = (DOWN_BLOCKS_PER_ROW * device_block_bytes(fmt)) as u64;

        // One-expert routing table: one 64-bit bank address as two u32 words.
        let addr = rocm_of(&gate_st)
            .device_ptr_checked()
            .expect("gate bank ptr");
        let mut words = Vec::with_capacity(2);
        words.extend_from_slice(&(addr as u32).to_le_bytes());
        words.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
        let gate_ptrs = u8_store(&dev, &words);
        let addr = rocm_of(&up_st).device_ptr_checked().expect("up bank ptr");
        let mut words = Vec::with_capacity(2);
        words.extend_from_slice(&(addr as u32).to_le_bytes());
        words.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
        let up_ptrs = u8_store(&dev, &words);
        let addr = rocm_of(&down_st)
            .device_ptr_checked()
            .expect("down bank ptr");
        let mut words = Vec::with_capacity(2);
        words.extend_from_slice(&(addr as u32).to_le_bytes());
        words.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
        let down_ptrs = u8_store(&dev, &words);

        let out_gate = f32_out(&dev, INTER * HIDDEN);
        let out_up = f32_out(&dev, INTER * HIDDEN);
        let out_down = f32_out(&dev, HIDDEN * INTER);

        launch_dequant_expert_banks_f32(
            &dev,
            rocm_of(&gate_ptrs),
            rocm_of(&up_ptrs),
            rocm_of(&down_ptrs),
            rocm_of(&out_gate),
            rocm_of(&out_up),
            rocm_of(&out_down),
            INTER,
            HIDDEN,
            0, // one expert
            gate_row_bytes,
            down_row_bytes,
            fmt,
            fmt,
        )
        .unwrap_or_else(|e| panic!("{}: dequant-bank launch: {e}", fmt_name(fmt)));
        dev.synchronize();

        // Host oracle: dequantize every bank row.
        let rows = |blob: &[u8], n_rows: usize, k: usize, blocks_per_row: usize| -> Vec<f32> {
            let row_bytes = blocks_per_row * bb;
            let mut flat = Vec::with_capacity(n_rows * k);
            for r in 0..n_rows {
                flat.extend_from_slice(&host_dequant(
                    fmt,
                    &blob[r * row_bytes..(r + 1) * row_bytes],
                    k,
                ));
            }
            flat
        };
        let want_gate = rows(&gate_blob, INTER, HIDDEN, GATE_BLOCKS_PER_ROW);
        let want_up = rows(&up_blob, INTER, HIDDEN, GATE_BLOCKS_PER_ROW);
        let want_down = rows(&down_blob, HIDDEN, INTER, DOWN_BLOCKS_PER_ROW);

        let got_gate = read_f32(&out_gate, INTER * HIDDEN);
        let got_up = read_f32(&out_up, INTER * HIDDEN);
        let got_down = read_f32(&out_down, HIDDEN * INTER);

        check_bank(
            &format!("{} gate bank", fmt_name(fmt)),
            &got_gate,
            &want_gate,
        );
        check_bank(&format!("{} up bank", fmt_name(fmt)), &got_up, &want_up);
        check_bank(
            &format!("{} down bank", fmt_name(fmt)),
            &got_down,
            &want_down,
        );

        // Arm-shaped consumer check: the prefill arm's first GEMM is
        // Y = X * B^T over the dequantized [out, in] bank; the same matmul on
        // the kernel's banks must match the one on the oracle's.
        let gemm = |bank: &[f32], n_out: usize| -> Vec<f32> {
            (0..n_out)
                .map(|o| {
                    bank[o * HIDDEN..(o + 1) * HIDDEN]
                        .iter()
                        .zip(&act)
                        .map(|(w, a)| w * a)
                        .sum::<f32>()
                })
                .collect()
        };
        check_bank(
            &format!("{} gate matmul", fmt_name(fmt)),
            &gemm(&got_gate, INTER),
            &gemm(&want_gate, INTER),
        );
        check_bank(
            &format!("{} down matmul", fmt_name(fmt)),
            &{
                // Arm shape: down is [hidden, inter] against the inter-vector
                // silu(gate)*up; reuse act's head as the inter-length input.
                let x = &act[..INTER];
                (0..HIDDEN)
                    .map(|h| {
                        got_down[h * INTER..(h + 1) * INTER]
                            .iter()
                            .zip(x)
                            .map(|(w, a)| w * a)
                            .sum::<f32>()
                    })
                    .collect::<Vec<f32>>()
            },
            &{
                let x = &act[..INTER];
                (0..HIDDEN)
                    .map(|h| {
                        want_down[h * INTER..(h + 1) * INTER]
                            .iter()
                            .zip(x)
                            .map(|(w, a)| w * a)
                            .sum::<f32>()
                    })
                    .collect::<Vec<f32>>()
            },
        );
        eprintln!(
            "[expert-bank] {} OK (hidden={HIDDEN} inter={INTER} file={bb}B device={}B)",
            fmt_name(fmt),
            device_block_bytes(fmt)
        );
    }
}

/// Loom-style exactness conditions plus a cancellation case, after hrx's
/// `moe_routed_combine_loop_f32.loom`: that kernel states the conditions under
/// which its sums are exact f32 and keeps a SEPARATE case that observes the
/// accumulation order.
///
/// Exactness: the f16 scale header is pinned to 2^-6 (a power of two) and every
/// IQ codebook is an integer table, so each decoded value is exactly
/// representable and the reference sum is exact in f64. Under that condition
/// the kernel must agree with the oracle BITWISE - a stricter gate than the
/// 1e-3 relative check in the main test.
///
/// Cancellation: the activation is `w[2j+1], -w[2j]` pairwise, so every adjacent
/// pair contributes `w[2j+1]*w[2j] - w[2j]*w[2j+1] = 0` in exact arithmetic while
/// the running partial sums are as large as `sum |w_i w_{i+1}|`. The exact dot
/// is 0; the f32 residue and its rounding bound `eps * sum |terms|` are printed,
/// so a changed accumulation order or a dropped term is observable as a
/// residue past the bound.
#[test]
fn expert_bank_exactness_and_cancellation() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 to run on a ROCm device");
        return;
    }
    let dev = RocmDevice::try_new(0).expect("RocmDevice::try_new(0) on a ROCm host");
    const HIDDEN: usize = 512;
    const INTER: usize = 256;
    for fmt in [FMT_IQ3S, FMT_IQ2XS] {
        let bb = block_bytes(fmt);
        let gate_blocks = INTER * HIDDEN / 256;
        let down_blocks = HIDDEN * INTER / 256;
        let mut gate_blob = lcg_bytes(gate_blocks * bb, 0xE1 ^ fmt as u64);
        let mut down_blob = lcg_bytes(down_blocks * bb, 0xE3 ^ fmt as u64);
        fix_scale_headers(fmt, &mut gate_blob, bb);
        fix_scale_headers(fmt, &mut down_blob, bb);
        let gate_st = upload_bank(&dev, &gate_blob, INTER * HIDDEN, fmt);
        let up_st = upload_bank(&dev, &gate_blob, INTER * HIDDEN, fmt);
        let down_st = upload_bank(&dev, &down_blob, HIDDEN * INTER, fmt);
        let ptr_of = |st: &Arc<dyn BackendStorage>| -> Arc<dyn BackendStorage> {
            let addr = rocm_of(st).device_ptr_checked().expect("bank ptr");
            let mut words = Vec::with_capacity(2);
            words.extend_from_slice(&(addr as u32).to_le_bytes());
            words.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
            u8_store(&dev, &words)
        };
        let gate_ptrs = ptr_of(&gate_st);
        let up_ptrs = ptr_of(&up_st);
        let down_ptrs = ptr_of(&down_st);
        let out_gate = f32_out(&dev, INTER * HIDDEN);
        let out_up = f32_out(&dev, INTER * HIDDEN);
        let out_down = f32_out(&dev, HIDDEN * INTER);
        launch_dequant_expert_banks_f32(
            &dev,
            rocm_of(&gate_ptrs),
            rocm_of(&up_ptrs),
            rocm_of(&down_ptrs),
            rocm_of(&out_gate),
            rocm_of(&out_up),
            rocm_of(&out_down),
            INTER,
            HIDDEN,
            0,
            (HIDDEN / 256 * device_block_bytes(fmt)) as u64,
            (INTER / 256 * device_block_bytes(fmt)) as u64,
            fmt,
            fmt,
        )
        .unwrap_or_else(|e| panic!("{}: dequant-bank launch: {e}", fmt_name(fmt)));
        dev.synchronize();

        let row_bytes = HIDDEN / 256 * bb;
        let want: Vec<f32> = (0..INTER)
            .flat_map(|r| host_dequant(fmt, &gate_blob[r * row_bytes..(r + 1) * row_bytes], HIDDEN))
            .collect();
        let got = read_f32(&out_gate, INTER * HIDDEN);

        // (1) exactness: dyadic decode -> bitwise equality, not 1e-3.
        let mut max_abs = 0f32;
        let mut worst = 0usize;
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let d = (g - w).abs();
            if d > max_abs {
                max_abs = d;
                worst = i;
            }
        }
        eprintln!(
            "[exactness] {} max_abs={max_abs:e} at [{worst}]",
            fmt_name(fmt)
        );
        assert_eq!(
            max_abs,
            0.0,
            "{}: the dyadic decode must be bitwise equal to the oracle",
            fmt_name(fmt)
        );

        // (2) cancellation: exact dot 0, partial sums as large as sum |w_i w_{i+1}|.
        let w0 = &want[..HIDDEN];
        let act: Vec<f32> = (0..HIDDEN)
            .map(|i| if i % 2 == 0 { w0[i + 1] } else { -w0[i - 1] })
            .collect();
        let dot = |bank: &[f32]| -> (f32, f64) {
            let mut acc = 0f32;
            let mut terms = 0f64;
            for i in 0..HIDDEN {
                let t = bank[i] * act[i];
                acc += t;
                terms += t.abs() as f64;
            }
            (acc, terms)
        };
        let (res_kernel, scale_kernel) = dot(&got[..HIDDEN]);
        let (res_oracle, scale_oracle) = dot(w0);
        let bound = (scale_kernel * f32::EPSILON as f64 * HIDDEN as f64) as f32;
        eprintln!(
            "[cancellation] {} kernel residue={res_kernel:e} oracle residue={res_oracle:e} \
             |terms|={scale_kernel:.6e} bound={bound:e}",
            fmt_name(fmt)
        );
        assert_eq!(
            res_kernel.to_bits(),
            res_oracle.to_bits(),
            "{}: the kernel bank's cancellation residue must equal the oracle's",
            fmt_name(fmt)
        );
        assert!(
            res_kernel.abs() <= bound,
            "{}: cancellation residue {res_kernel:e} past the rounding bound {bound:e}",
            fmt_name(fmt)
        );
        let _ = scale_oracle;
    }
}
