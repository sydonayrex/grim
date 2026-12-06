//! Parity for the IQ2_S `rows_r2` GEMV and the Q3_K M=2 path.
//!
//! Weights are synthesized (random block bytes with a small finite fp16 scale
//! forced into the header) because no local checkpoint carries these formats;
//! the oracle is the host dequantizer of the same bytes dotted with the same
//! Q8_1 activation codes.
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

#[derive(Clone, Copy, PartialEq, Debug)]
enum F {
    Iq2s,
    Q3k,
    Iq2xs,
}

impl F {
    fn geometry(self) -> (usize, usize) {
        match self {
            F::Iq2s => (256, 82),
            F::Q3k => (256, 110),
            F::Iq2xs => (256, 74),
        }
    }
    fn scale_offset(self) -> usize {
        match self {
            F::Iq2s => 0,
            F::Q3k => 108,
            F::Iq2xs => 0,
        }
    }
    fn host_dequant(self, bytes: &[u8], n: usize) -> Result<Vec<f32>, String> {
        match self {
            F::Iq2s => grim_quant::dequant_iq2s(bytes, n),
            F::Q3k => grim_quant::dequant_q3k(bytes, n),
            F::Iq2xs => grim_quant::dequant_iq2xs(bytes, n),
        }
        .map_err(|e| format!("host dequant: {e}"))
    }
}

fn run_case(fmt: F, m: usize, n: usize, k: usize, seed: u64) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let (be, bb) = fmt.geometry();
    let so = fmt.scale_offset();
    let mut rng = Lcg(seed);
    let blocks = k / be;
    let row_bytes = blocks * bb;
    let mut bq = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..blocks {
            let off = row * row_bytes + blk * bb;
            for b in &mut bq[off..off + bb] {
                *b = rng.next_u8();
            }
            bq[off + so..off + so + 2].copy_from_slice(&0x2400u16.to_le_bytes());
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
            .map_err(|e| format!("q81: {e}"))?;
    dev.launch_quantize_q8_1(
        as_rocm(a_st.as_ref()).unwrap(),
        as_rocm(q81_st.as_ref()).unwrap(),
        m,
        k,
    )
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
    .map_err(|e| format!("out: {e}"))?;
    let b_r = as_rocm(b_st.as_ref()).unwrap();
    let q_r = as_rocm(q81_st.as_ref()).unwrap();
    let o_r = as_rocm(out_st.as_ref()).unwrap();
    match (fmt, m) {
        (F::Iq2s, _) => dev.launch_dot4_iq2s_q81_gemv_for_ab(q_r, b_r, o_r, m, n, k),
        (F::Q3k, _) => dev.launch_dot4_q3k_q81_gemv(q_r, b_r, o_r, m, n, k),
        (F::Iq2xs, _) => dev.launch_dot4_iq2xs_q81_gemv(q_r, b_r, o_r, m, n, k),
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
        let wd = fmt.host_dequant(&bq[row * row_bytes..(row + 1) * row_bytes], k)?;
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
    println!("{:?} m={m} n={n} k={k}: worst L1-normalized err {worst:.3e}", fmt);
    assert!(worst <= 1e-3, "{fmt:?} m={m}: disagrees with the oracle by {worst:.3e}");
    Ok(())
}

#[test]
fn iq2s_rows_r2_and_q3k_m2_match_the_oracle() -> Result<(), String> {
    for m in [1usize, 2] {
        run_case(F::Iq2s, m, 64, 512, 0x1C2)?;
    }
    for m in [1usize, 2] {
        run_case(F::Q3k, m, 64, 512, 0x73C)?;
    }
    // The IQ2_XS master routes m >= 4 to rows_r4 (two waves, row pair per
    // warp) and m in 2..4 to rows_r2, so every tier is oracle-checked.
    for m in [1usize, 2, 3, 4, 5, 8, 9] {
        run_case(F::Iq2xs, m, 64, 512, 0x2A7)?;
    }
    Ok(())
}
