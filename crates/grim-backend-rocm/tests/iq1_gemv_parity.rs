//! Parity for the IQ1_S / IQ1_M int8 dot4 GEMVs (`grim_dot4_iq1*_q81_gemv`
//! and their `rows_r2` twins): the kernel must agree with the host dequantizer
//! of the SAME packed bytes dotted with the SAME Q8_1 activation codes.
//!
//! No local IQ1 checkpoint exists, so the weights are synthesized: random block
//! bytes with a small finite fp16 scale forced into the header. That covers the
//! bit-field unpack (grid index, sign, scale) with arbitrary patterns; the
//! oracle is the reference decoder, not a reimplementation.
//!
//! Gated on `GRIM_GPU_TEST=1`.

use grim_backend_rocm::as_rocm;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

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

/// Pseudorandom IQ1 block with a small finite scale (2^-6 for IQ1_S; IQ1_M's
/// assembled scale bits are forced to 0x2400).
fn synth_block(iq1m: bool, rng: &mut Lcg) -> Vec<u8> {
    let bb = if iq1m { 56 } else { 50 };
    let mut b: Vec<u8> = (0..bb).map(|_| rng.next_u8()).collect();
    if iq1m {
        let w = |i: usize, b: &[u8]| (b[48 + 2 * i] as u16) | ((b[49 + 2 * i] as u16) << 8);
        let s: [u16; 4] = [
            w(0, &b) & 0x0FFF,
            w(1, &b) & 0x0FFF,
            0x4000 | (w(2, &b) & 0x0FFF),
            0x2000 | (w(3, &b) & 0x0FFF),
        ];
        for i in 0..4 {
            b[48 + 2 * i..50 + 2 * i].copy_from_slice(&s[i].to_le_bytes());
        }
    } else {
        b[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    b
}

fn run_case(iq1m: bool, m: usize, n: usize, k: usize, seed: u64) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let mut rng = Lcg(seed);
    let bb = if iq1m { 56 } else { 50 };
    let blocks_per_row = k / 256;
    let row_bytes = blocks_per_row * bb;
    let mut bq = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..blocks_per_row {
            let enc = synth_block(iq1m, &mut rng);
            let off = row * row_bytes + blk * bb;
            bq[off..off + bb].copy_from_slice(&enc);
        }
    }
    let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();

    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8ty = DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    let a_st = MemoryOps::from_cpu_bytes(
        &dev,
        unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) },
        &Shape::new(vec![m, k]),
        f32ty,
    )
    .map_err(|e| format!("a h2d: {e}"))?;
    let q81_len = m * (k / 32) * 36;
    let q81_st =
        MemoryOps::from_cpu_bytes(&dev, &vec![0u8; q81_len], &Shape::new(vec![q81_len]), u8ty.clone())
            .map_err(|e| format!("q81 alloc: {e}"))?;
    dev.launch_quantize_q8_1(as_rocm(a_st.as_ref()).unwrap(), as_rocm(q81_st.as_ref()).unwrap(), m, k)
        .map_err(|e| format!("quantize: {e}"))?;
    dev.synchronize();
    let q81 = as_rocm(q81_st.as_ref())
        .unwrap()
        .copy_to_host()
        .map_err(|e| format!("q81 read: {e}"))?;

    let b_st = MemoryOps::from_cpu_bytes(&dev, &bq, &Shape::new(vec![n, k]), u8ty)
        .map_err(|e| format!("b h2d: {e}"))?;
    let out_st = MemoryOps::alloc_storage(
        &dev,
        &Shape::new(vec![m, n]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("out alloc: {e}"))?;

    let b_r = as_rocm(b_st.as_ref()).unwrap();
    let q_r = as_rocm(q81_st.as_ref()).unwrap();
    let o_r = as_rocm(out_st.as_ref()).unwrap();
    match (iq1m, m) {
        (false, 2) => dev.launch_dot4_iq1s_q81_gemv_rows_r2_for_ab(q_r, b_r, o_r, m, n, k),
        (false, _) => dev.launch_dot4_iq1s_q81_gemv_for_ab(q_r, b_r, o_r, m, n, k),
        (true, 2) => dev.launch_dot4_iq1m_q81_gemv_rows_r2_for_ab(q_r, b_r, o_r, m, n, k),
        (true, _) => dev.launch_dot4_iq1m_q81_gemv_for_ab(q_r, b_r, o_r, m, n, k),
    }
    .map_err(|e| format!("launch: {e}"))?;
    dev.synchronize();
    let got: Vec<f32> = as_rocm(out_st.as_ref())
        .unwrap()
        .copy_to_host()
        .map_err(|e| format!("out read: {e}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let a_deq = dequant_q81(&q81, m * k);
    let mut worst = 0.0f32;
    for row in 0..n {
        let wd = if iq1m {
            grim_quant::dequant_iq1_m(&bq[row * row_bytes..(row + 1) * row_bytes], k)
        } else {
            grim_quant::dequant_iq1s(&bq[row * row_bytes..(row + 1) * row_bytes], k)
        }
        .map_err(|e| format!("oracle dequant: {e}"))?;
        for mm in 0..m {
            let mut want = 0.0f64;
            let mut l1 = 0.0f64;
            for kk in 0..k {
                let t = a_deq[mm * k + kk] as f64 * wd[kk] as f64;
                want += t;
                l1 += t.abs();
            }
            let err = ((got[mm * n + row] as f64 - want).abs() / l1.max(1e-6)) as f32;
            worst = worst.max(err);
        }
    }
    println!(
        "iq1{} m={m} n={n} k={k}: worst L1-normalized err {worst:.3e}",
        if iq1m { "m" } else { "s" }
    );
    assert!(worst <= 1e-5, "IQ1 GEMV disagrees with the oracle by {worst:.3e}");
    Ok(())
}

#[test]
fn iq1_gemv_matches_host_oracle() -> Result<(), String> {
    for (iq1m, m, k) in [
        (false, 1usize, 256usize),
        (false, 2, 512),
        (true, 1, 256),
        (true, 2, 512),
        (false, 3, 768),
    ] {
        run_case(iq1m, m, 64, k, 0x1A15)?;
    }
    Ok(())
}
