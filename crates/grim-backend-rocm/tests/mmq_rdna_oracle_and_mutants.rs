//! Oracle gate for the zero-rocBLAS RDNA MMQ engine (`kernels/mmq_rdna.rs`).
//!
//! Every format runs on the GPU and is compared against a CPU oracle that
//! dequantizes the SAME packed weight bytes with the host decoder and dots
//! them with the SAME Q8_1 activation codes the kernel consumed. This checks
//! the kernel's unpack bit fields, sub-block scale indexing, 16-wide split and
//! min folding end to end, not a reimplementation of itself.
//!
//! Gated on `GRIM_GPU_TEST=1`, like every other ROCm parity test.

use grim_backend_rocm::as_rocm;
use grim_backend_rocm::kernels::mmq_rdna::MmqFormat;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{ArithType, BackendStorage, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0
    }
    fn next_u8(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u8
    }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn bytes_of(t: &Box<dyn BackendStorage>) -> Result<Vec<u8>, String> {
    as_rocm(t.as_ref())
        .map_err(|e| e.to_string())?
        .copy_to_host()
        .map_err(|e| format!("copy_to_host: {e}"))
}

fn f32_vec(t: &Box<dyn BackendStorage>) -> Result<Vec<f32>, String> {
    Ok(bytes_of(t)?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// f16 -> f32 (round trip helper for scale patching).
fn f16_to_f32(bits: u16) -> f32 {
    let s = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((bits >> 10) & 0x1f) as i32;
    let m = (bits & 0x3ff) as f32;
    s * if e == 0 {
        m / 1024.0 * 2f32.powi(-14)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    }
}

/// Decode the packed Q8_1 activation layout (f16 d, f16 sum, 32 i8 codes).
fn dequant_q81(packed: &[u8], len: usize) -> Vec<f32> {
    let f16 = |b: &[u8]| f16_to_f32((b[0] as u16) | ((b[1] as u16) << 8));
    let mut out = vec![0f32; len];
    for (bi, chunk) in out.chunks_mut(32).enumerate() {
        let base = bi * 36;
        let scale = f16(&packed[base..base + 2]);
        for (i, o) in chunk.iter_mut().enumerate() {
            *o = scale * (packed[base + 4 + i] as i8 as f32);
        }
    }
    out
}

/// Host decoder per format: the same bytes the kernel reads.
fn host_dequant(fmt: MmqFormat, bytes: &[u8], n: usize) -> Result<Vec<f32>, String> {
    use grim_quant as gq;
    let r = match fmt {
        MmqFormat::Q4_0 => gq::dequant_q4_0(bytes, n),
        MmqFormat::Q4_1 => gq::dequant_q4_1(bytes, n),
        MmqFormat::Q5_0 => gq::dequant_q5_0(bytes, n),
        MmqFormat::Q5_1 => gq::dequant_q5_1(bytes, n),
        MmqFormat::Q8_0 => gq::dequant_q80(bytes, n),
        MmqFormat::Q2K => gq::dequant_q2k(bytes, n),
        MmqFormat::Q3K => gq::dequant_q3k(bytes, n),
        MmqFormat::Q4K => gq::dequant_q4k(bytes, n),
        MmqFormat::Q5K => gq::dequant_q5k(bytes, n),
        MmqFormat::Q6K => gq::dequant_q6k(bytes, n),
        MmqFormat::IQ4NL => gq::dequant_iq4nl(bytes, n),
        MmqFormat::IQ4XS => gq::dequant_iq4xs(bytes, n),
        MmqFormat::IQ3S => gq::dequant_iq3s(bytes, n),
        MmqFormat::IQ3XXS => gq::dequant_iq3xxs(bytes, n),
        MmqFormat::IQ2S => gq::dequant_iq2s(bytes, n),
        MmqFormat::IQ2XS => gq::dequant_iq2xs(bytes, n),
        MmqFormat::IQ2XXS => gq::dequant_iq2xxs(bytes, n),
        MmqFormat::IQ1S => gq::dequant_iq1s(bytes, n),
        MmqFormat::IQ1M => gq::dequant_iq1_m(bytes, n),
        MmqFormat::Pq2_0 => gq::dequant_pq2_0(bytes, n),
    };
    r.map_err(|e| format!("{fmt:?} host dequant: {e}"))
}

/// Encode one 32-element Block-format block from f32 values.
fn encode_block_32(fmt: MmqFormat, v: &[f32]) -> Vec<u8> {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let min = v.iter().cloned().fold(f32::INFINITY, f32::min);
    match fmt {
        MmqFormat::Q4_0 => {
            let d = max / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut out = vec![0u8; 18];
            out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            for j in 0..16 {
                let q0 = ((v[j] * id).round() + 8.0).clamp(0.0, 15.0) as u8;
                let q1 = ((v[j + 16] * id).round() + 8.0).clamp(0.0, 15.0) as u8;
                out[2 + j] = q0 | (q1 << 4);
            }
            out
        }
        MmqFormat::Q4_1 => {
            let d = (max - min) / 15.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut out = vec![0u8; 20];
            out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            out[2..4].copy_from_slice(&f32_to_f16(min).to_le_bytes());
            for j in 0..16 {
                let q0 = ((v[j] - min) * id).round().clamp(0.0, 15.0) as u8;
                let q1 = ((v[j + 16] - min) * id).round().clamp(0.0, 15.0) as u8;
                out[4 + j] = q0 | (q1 << 4);
            }
            out
        }
        MmqFormat::Q5_0 => {
            let mut out = vec![0u8; 22];
            grim_quant::quantize_q5_0(v, &mut out).expect("quantize_q5_0");
            out
        }
        MmqFormat::Q5_1 => {
            let mut out = vec![0u8; 24];
            grim_quant::quantize_q5_1(v, &mut out).expect("quantize_q5_1");
            out
        }
        _ => unreachable!("{fmt:?} is not a 32-element Block format"),
    }
}

/// Round-to-nearest-even f32 -> f16 bits.
fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mut exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let mut e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return sign;
    }
    let mut m = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
        m += 1;
        if m == 0x800 {
            m = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    let _ = &mut exp;
    sign | ((e as u16) << 10) | m
}

/// Fill a block with pseudorandom bytes, then force the fp16 scale fields to
/// a small, finite value so the oracle stays in a sane numeric range.
fn synth_block(fmt: MmqFormat, rng: &mut Lcg) -> Vec<u8> {
    let bb = fmt.block_bytes();
    let mut b: Vec<u8> = (0..bb).map(|_| rng.next_u8()).collect();
    const D: u16 = 0x2400; // 2^-6
    match fmt {
        MmqFormat::IQ1M => {
            // Assemble scale bits 0x2400 across the four u16 scale words while
            // leaving the two 3-bit sub-scales random.
            let w = |i: usize| {
                (b[48 + 2 * i] as u16) | ((b[49 + 2 * i] as u16) << 8)
            };
            let s: [u16; 4] = [w(0) & 0x0FFF, w(1) & 0x0FFF, 0x4000 | (w(2) & 0x0FFF), 0x2000 | (w(3) & 0x0FFF)];
            for i in 0..4 {
                b[48 + 2 * i..50 + 2 * i].copy_from_slice(&s[i].to_le_bytes());
            }
        }
        _ => {
            // Every other format keeps the fp16 scale at offset 0 (and dmin
            // at 2 for the K-quants with a min).
            b[0..2].copy_from_slice(&D.to_le_bytes());
            if matches!(fmt, MmqFormat::Q2K | MmqFormat::Q4K | MmqFormat::Q5K) {
                b[2..4].copy_from_slice(&D.to_le_bytes());
            }
        }
    }
    b
}

/// Pack `n` rows of `k` weights for `fmt`; returns bytes per row.
fn pack_rows(fmt: MmqFormat, w: &[f32], n: usize, k: usize, rng: &mut Lcg) -> (usize, Vec<u8>) {
    let be = fmt.block_elems();
    let bb = fmt.block_bytes();
    let row_bytes = (k / be) * bb;
    let mut out = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..(k / be) {
            let vals = &w[row * k + blk * be..row * k + (blk + 1) * be];
            let enc: Vec<u8> = match fmt {
                MmqFormat::Q8_0 => grim_quant::quant_q80(vals).expect("quant_q80"),
                MmqFormat::Q2K => grim_quant::quant_q2k(vals).expect("quant_q2k"),
                MmqFormat::Q3K => grim_quant::quant_q3k(vals).expect("quant_q3k"),
                MmqFormat::Q4K => grim_quant::quant_q4k(vals).expect("quant_q4k"),
                MmqFormat::Q5K => grim_quant::quant_q5k(vals).expect("quant_q5k"),
                MmqFormat::Q6K => grim_quant::quant_q6k(vals).expect("quant_q6k"),
                MmqFormat::Q4_0
                | MmqFormat::Q4_1
                | MmqFormat::Q5_0
                | MmqFormat::Q5_1 => encode_block_32(fmt, vals),
                _ => synth_block(fmt, rng),
            };
            let off = row * row_bytes + blk * bb;
            out[off..off + bb].copy_from_slice(&enc);
        }
    }
    (row_bytes, out)
}

fn run_case(fmt: MmqFormat, m: usize, n: usize, k: usize, seed: u64) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let mut rng = Lcg(seed);
    let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let w: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();

    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8ty = DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };

    // Q8_1 activations through the production quantizer.
    let a_st = MemoryOps::from_cpu_bytes(&dev, f32_bytes(&a), &Shape::new(vec![m * k]), f32ty.clone())
        .map_err(|e| format!("a h2d: {e}"))?;
    let q81_len = m * (k / 32) * 36;
    let q81_st = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; q81_len],
        &Shape::new(vec![q81_len]),
        u8ty.clone(),
    )
    .map_err(|e| format!("q81 alloc: {e}"))?;
    dev.launch_quantize_q8_1(
        as_rocm(a_st.as_ref()).unwrap(),
        as_rocm(q81_st.as_ref()).unwrap(),
        m,
        k,
    )
    .map_err(|e| format!("quantize: {e}"))?;
    dev.synchronize();
    let q81 = bytes_of(&q81_st)?;

    let (row_bytes, bq) = pack_rows(fmt, &w, n, k, &mut rng);
    let b_st = MemoryOps::from_cpu_bytes(&dev, &bq, &Shape::new(vec![bq.len()]), u8ty)
        .map_err(|e| format!("b h2d: {e}"))?;
    let out_st = MemoryOps::alloc_storage(&dev, &Shape::new(vec![m * n]), f32ty.clone())
        .map_err(|e| format!("out alloc: {e}"))?;

    dev.launch_mmq_rdna(
        fmt,
        as_rocm(q81_st.as_ref()).unwrap(),
        as_rocm(b_st.as_ref()).unwrap(),
        as_rocm(out_st.as_ref()).unwrap(),
        m,
        n,
        k,
    )
    .map_err(|e| format!("launch: {e}"))?;
    dev.synchronize();
    let got = f32_vec(&out_st)?;

    // f64 oracle: host-dequantized weights dotted with the kernel's own
    // activation codes.
    let a_deq = dequant_q81(&q81, m * k);
    let mut worst = 0.0f32;
    let mut detail = String::new();
    for row in 0..n {
        let wd = host_dequant(fmt, &bq[row * row_bytes..(row + 1) * row_bytes], k)?;
        for mm in 0..m {
            let want: f64 = (0..k)
                .map(|kk| a_deq[mm * k + kk] as f64 * wd[kk] as f64)
                .sum();
            let g = got[mm * n + row] as f64;
            let err = (g - want).abs() / want.abs().max(1e-2);
            if err as f32 > worst {
                worst = err as f32;
                detail = format!("row={row} m={mm} got={g} want={want}");
            }
        }
    }
    if worst > 2e-3 {
        eprintln!("[oracle-detail] {fmt:?} m={m} n={n} k={k}: {detail}");
    }
    println!(
        "mmq {:?} m={m} n={n} k={k}: worst relative error {worst:.3e}",
        fmt
    );
    assert!(
        worst <= 2e-3,
        "{fmt:?} m={m} n={n} k={k}: MMQ disagrees with the oracle by {worst:.3e} on {}",
        dev.gpu_target_str()
    );
    Ok(())
}

const FORMATS: &[MmqFormat] = &MmqFormat::ALL;

#[test]
fn mmq_rdna_matches_host_oracle_all_formats() -> Result<(), String> {
    for (i, fmt) in FORMATS.iter().enumerate() {
        for (m, n, k) in [(1usize, 64usize, 256usize), (2, 64, 256), (5, 64, 256), (33, 64, 256)] {
            run_case(*fmt, m, n, k, 0x51D0 + i as u64)?;
        }
    }
    Ok(())
}

#[test]
fn mmq_rdna_handles_n_and_k_tails() -> Result<(), String> {
    // Odd N (not a multiple of the 16-wide fragment) and a K that is not a
    // multiple of the 256-element super-block for the 32-element formats.
    for fmt in [
        MmqFormat::Q4_0,
        MmqFormat::Q4K,
        MmqFormat::Q6K,
        MmqFormat::Q2K,
        MmqFormat::IQ4NL,
        MmqFormat::IQ1S,
    ] {
        let k = if fmt.block_elems() == 32 { 288 } else { 512 };
        run_case(fmt, 3, 3, k, 0x7A11)?;
        // Multi-CTA grid (2x2 tiles) so the L2 CTA swizzle is exercised.
        run_case(fmt, 65, 128, k, 0x7A12)?;
        // Large-M path: selects the 128x128 tile (m >= 256, n >= 128).
        run_case(fmt, 257, 128, k, 0x7A13)?;
    }
    Ok(())
}

/// Every format through the 128x128 tile (selected at m >= 256, n >= 128).
#[test]
fn mmq_rdna_128x128_tile_all_formats() -> Result<(), String> {
    for (i, fmt) in FORMATS.iter().enumerate() {
        let k = if fmt.block_elems() == 32 { 288 } else { 512 };
        run_case(*fmt, 257, 128, k, 0x1280 + i as u64)?;
    }
    Ok(())
}
