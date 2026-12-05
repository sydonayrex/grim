//! Zero-rocBLAS route gate: the MMQ engine (and its unified GEMV) must never
//! issue a rocBLAS launch, and must agree with the host oracle on the way.
//!
//! Gated on `GRIM_GPU_TEST=1` like every other ROCm parity test.

use grim_backend_rocm::as_rocm;
use grim_backend_rocm::device::roc_device::rocblas_launch_count;
use grim_backend_rocm::kernels::mmq_rdna::MmqFormat;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{ArithType, BackendStorage, DType, MemoryOps, QuantOps, QuantFormat, Shape, Storage};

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
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn read_f32(t: &Box<dyn BackendStorage>) -> Vec<f32> {
    let bytes = as_rocm(t.as_ref()).unwrap().copy_to_host().unwrap();
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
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

/// Host dequant of the packed Q8_1 activation layout.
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

fn q4_0_block(v: &[f32]) -> Vec<u8> {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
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

fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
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
    sign | ((e as u16) << 10) | m
}

fn run(fmt: MmqFormat, m: usize, n: usize, k: usize) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let mut rng = Lcg(0xB10C + k as u64);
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

    // Q8_1 activations via the production quantizer, so the oracle uses the
    // same codes the kernel sees.
    // 2-D shape [m, k]: the dispatch derives K from the activation's last dim.
    let a_st = MemoryOps::from_cpu_bytes(&dev, f32_bytes(&a), &Shape::new(vec![m, k]), f32ty.clone())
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
    let q81 = as_rocm(q81_st.as_ref())
        .unwrap()
        .copy_to_host()
        .map_err(|e| format!("q81 read: {e}"))?;

    // Q4_0 packed weights, n rows of k.
    let row_bytes = (k / 32) * 18;
    let mut bq = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..(k / 32) {
            let enc = q4_0_block(&w[row * k + blk * 32..row * k + (blk + 1) * 32]);
            let off = row * row_bytes + blk * 18;
            bq[off..off + 18].copy_from_slice(&enc);
        }
    }
    let b_st = MemoryOps::from_cpu_bytes(
        &dev,
        &bq,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Block(grim_tensor::BlockDtype::Q4_0),
        },
    )
    .map_err(|e| format!("b h2d: {e}"))?;

    let before = rocblas_launch_count();
    let (c_t, _handle) = dev
        .quantized_matmul(
            &*a_st,
            &*b_st,
            &[],
            QuantFormat::Q8_0, // ignored hint: the Block route keys off the weight dtype
            &Shape::new(vec![m, n]),
        )
        .map_err(|e| format!("quantized_matmul: {e}"))?;
    dev.synchronize();
    let after = rocblas_launch_count();
    assert_eq!(
        after - before,
        0,
        "{fmt:?} m={m} n={n} k={k}: rocBLAS launch on the MMQ route"
    );

    let got = read_f32(&c_t);
    let a_deq = dequant_q81(&q81, m * k);
    let mut worst = 0.0f32;
    for row in 0..n {
        let wd = grim_quant::dequant_q4_0(&bq[row * row_bytes..(row + 1) * row_bytes], k)
            .map_err(|e| format!("oracle dequant: {e}"))?;
        for mm in 0..m {
            let want: f64 = (0..k)
                .map(|kk| a_deq[mm * k + kk] as f64 * wd[kk] as f64)
                .sum();
            let err = ((got[mm * n + row] as f64 - want).abs() / want.abs().max(1e-2)) as f32;
            worst = worst.max(err);
        }
    }
    println!("zero-rocblas {fmt:?} m={m} n={n} k={k}: worst rel err {worst:.3e}");
    assert!(worst <= 2e-3, "{fmt:?} disagrees with oracle by {worst:.3e}");
    Ok(())
}

#[test]
fn q4_0_route_has_zero_rocblas_launches_and_matches_the_oracle() -> Result<(), String> {
    // m = 1 exercises the unified GEMV; m = 5 and 33 the WMMA MMQ.
    for m in [1usize, 5, 33] {
        run(MmqFormat::Q4_0, m, 64, 256)?;
    }
    Ok(())
}

/// The graph-decode entry point (`linear_decode_into`) for a legacy Block
/// weight: Q4_0 at the m=1 decode shape must match the same oracle, and must
/// leave the rocBLAS counter untouched.
#[test]
fn q4_0_linear_decode_into_matches_the_oracle() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let m = 1usize;
    let n = 64usize;
    let k = 256usize;
    let mut rng = Lcg(0xD3C0DE);
    let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let w: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let row_bytes = (k / 32) * 18;
    let mut bq = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..(k / 32) {
            let enc = q4_0_block(&w[row * k + blk * 32..row * k + (blk + 1) * 32]);
            let off = row * row_bytes + blk * 18;
            bq[off..off + 18].copy_from_slice(&enc);
        }
    }
    let a_st = MemoryOps::from_cpu_bytes(
        &dev,
        f32_bytes(&a),
        &Shape::new(vec![m, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Native,
        },
    )
    .map_err(|e| format!("a h2d: {e}"))?;
    let w_box = MemoryOps::from_cpu_bytes(
        &dev,
        &bq,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Block(grim_tensor::BlockDtype::Q4_0),
        },
    )
    .map_err(|e| format!("w h2d: {e}"))?;
    let w_r = as_rocm(w_box.as_ref()).unwrap();
    let alloc = dev.allocator_handle();
    let ord = dev.ordinal();
    let out_dev = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::new(vec![m, n]),
        DType::F32,
        &alloc,
        ord,
    )
    .map_err(|e| format!("out alloc: {e}"))?;
    let q81_elems = m * (k / 32) * 36;
    let act_q81 = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::new(vec![q81_elems]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &alloc,
        ord,
    )
    .map_err(|e| format!("q81 alloc: {e}"))?;

    let before = rocblas_launch_count();
    dev.linear_decode_into(a_st.as_ref(), w_r, &out_dev, &act_q81)
        .map_err(|e| format!("linear_decode_into: {e}"))?;
    dev.synchronize();
    assert_eq!(rocblas_launch_count() - before, 0, "rocBLAS launch in graph decode");

    // Oracle: host-dequantized weights dotted with the Q8_1 codes the same
    // quantizer produced (the act scratch now holds them).
    let q81 = act_q81.copy_to_host().map_err(|e| format!("q81 read: {e}"))?;
    let a_deq = dequant_q81(&q81, m * k);
    let got: Vec<f32> = out_dev
        .copy_to_host()
        .map_err(|e| format!("out read: {e}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for row in 0..n {
        let wd = grim_quant::dequant_q4_0(&bq[row * row_bytes..(row + 1) * row_bytes], k)
            .map_err(|e| format!("oracle dequant: {e}"))?;
        let want: f64 = (0..k).map(|kk| a_deq[kk] as f64 * wd[kk] as f64).sum();
        let err = ((got[row] as f64 - want).abs() / want.abs().max(1e-2)) as f32;
        assert!(err <= 2e-3, "row {row}: rel err {err:.3e}");
    }
    Ok(())
}
