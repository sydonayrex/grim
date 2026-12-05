//! Measured comparison: the zero-rocBLAS MMQ engine vs the existing default
//! path for EVERY engine format, across M. The plan promotes MMQ only where
//! measured throughput ties or wins, so each row is recorded, not asserted.
//!
//! Formats with no default kernel (the legacy Block quants, which the ROCm
//! backend used to refuse) report the MMQ time alone.
//!
//! Gated on `GRIM_GPU_TEST=1`.

use grim_backend_rocm::kernels::mmq_rdna::MmqFormat;
use grim_backend_rocm::RocmDevice;
use grim_tensor::{
    ArithType, BlockDtype, DType, KQuantScheme, MemoryOps, QuantFormat, QuantOps, Shape, Storage,
};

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

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = Lcg(seed);
    (0..n).map(|_| s.next_f32()).collect()
}

fn time_ms(dev: &RocmDevice, reps: usize, mut f: impl FnMut()) -> f64 {
    dev.synchronize();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        f();
    }
    dev.synchronize();
    t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

fn quant_format(fmt: MmqFormat) -> Option<QuantFormat> {
    Some(match fmt {
        MmqFormat::Q4_0 | MmqFormat::Q4_1 | MmqFormat::Q5_0 | MmqFormat::Q5_1 => return None,
        MmqFormat::Q8_0 => QuantFormat::Q8_0,
        MmqFormat::Q2K => QuantFormat::Q2K,
        MmqFormat::Q3K => QuantFormat::Q3K,
        MmqFormat::Q4K => QuantFormat::Q4K,
        MmqFormat::Q5K => QuantFormat::Q5K,
        MmqFormat::Q6K => QuantFormat::Q6K,
        MmqFormat::IQ4NL => QuantFormat::Iq4Nl,
        MmqFormat::IQ4XS => QuantFormat::Iq4Xs,
        MmqFormat::IQ3S => QuantFormat::Iq3S,
        MmqFormat::IQ3XXS => QuantFormat::Iq3Xxs,
        MmqFormat::IQ2S => QuantFormat::Iq2S,
        MmqFormat::IQ2XS => QuantFormat::Iq2Xs,
        MmqFormat::IQ2XXS => QuantFormat::Iq2Xxs,
        MmqFormat::IQ1S => QuantFormat::Iq1S,
        MmqFormat::IQ1M => QuantFormat::Iq1M,
        MmqFormat::Pq2_0 => return None,
        MmqFormat::Q2_0 => QuantFormat::Q2_0,
        MmqFormat::GsqRco3p5 => QuantFormat::GsqRco3p5,
    })
}

fn storage_for(fmt: MmqFormat) -> Storage {
    match fmt {
        MmqFormat::Q4_0 => Storage::Block(BlockDtype::Q4_0),
        MmqFormat::Q4_1 => Storage::Block(BlockDtype::Q4_1),
        MmqFormat::Q5_0 => Storage::Block(BlockDtype::Q5_0),
        MmqFormat::Q5_1 => Storage::Block(BlockDtype::Q5_1),
        MmqFormat::Q8_0 => Storage::KQuant(KQuantScheme::Q80),
        MmqFormat::Q2K => Storage::KQuant(KQuantScheme::Q2K),
        MmqFormat::Q3K => Storage::KQuant(KQuantScheme::Q3K),
        MmqFormat::Q4K => Storage::KQuant(KQuantScheme::Q4K),
        MmqFormat::Q5K => Storage::KQuant(KQuantScheme::Q5K),
        MmqFormat::Q6K => Storage::KQuant(KQuantScheme::Q6K),
        MmqFormat::IQ4NL => Storage::KQuant(KQuantScheme::IQ4NL),
        MmqFormat::IQ4XS => Storage::KQuant(KQuantScheme::IQ4XS),
        MmqFormat::IQ3S => Storage::KQuant(KQuantScheme::IQ3S),
        MmqFormat::IQ3XXS => Storage::KQuant(KQuantScheme::IQ3XXS),
        MmqFormat::IQ2S => Storage::KQuant(KQuantScheme::IQ2S),
        MmqFormat::IQ2XS => Storage::KQuant(KQuantScheme::IQ2XS),
        MmqFormat::IQ2XXS => Storage::KQuant(KQuantScheme::IQ2XXS),
        MmqFormat::IQ1S => Storage::KQuant(KQuantScheme::IQ1S),
        MmqFormat::IQ1M => Storage::KQuant(KQuantScheme::IQ1M),
        MmqFormat::Pq2_0 => Storage::Block(BlockDtype::Pq2_0),
        MmqFormat::Q2_0 => Storage::KQuant(KQuantScheme::Q2_0),
        MmqFormat::GsqRco3p5 => Storage::KQuant(KQuantScheme::GsqRco3p5),
    }
}

/// Round-to-nearest-even f32 -> f16 bits.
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
        _ => unreachable!(),
    }
}

/// Pseudorandom packed block with a small finite fp16 scale, for formats with
/// no host quantizer. Correctness on these bytes is covered by the oracle
/// test; here they only feed the throughput comparison.
fn synth_block(fmt: MmqFormat, rng: &mut Lcg) -> Vec<u8> {
    let bb = fmt.block_bytes();
    let mut b: Vec<u8> = (0..bb).map(|_| rng.next_u8()).collect();
    const D: u16 = 0x2400; // 2^-6
    if fmt == MmqFormat::IQ1M {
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
        b[0..2].copy_from_slice(&D.to_le_bytes());
        if matches!(fmt, MmqFormat::Q2K | MmqFormat::Q4K | MmqFormat::Q5K) {
            b[2..4].copy_from_slice(&D.to_le_bytes());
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
                MmqFormat::Q4_0 | MmqFormat::Q4_1 | MmqFormat::Q5_0 | MmqFormat::Q5_1 => {
                    encode_block_32(fmt, vals)
                }
                _ => synth_block(fmt, rng),
            };
            let off = row * row_bytes + blk * bb;
            out[off..off + bb].copy_from_slice(&enc);
        }
    }
    (row_bytes, out)
}

#[test]
fn mmq_vs_default_prefill_throughput() -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let k = 4096usize;
    let n = 4096usize;
    let w = rand_vec(n * k, 0x2222);
    let mut rng = Lcg(0x5EED);
    for fmt in MmqFormat::ALL {
        let (_row_bytes, bq) = pack_rows(fmt, &w, n, k, &mut rng);
        let w_st = MemoryOps::from_cpu_bytes(
            &dev,
            &bq,
            &Shape::new(vec![n, k]),
            DType {
                arith: ArithType::F32,
                storage: storage_for(fmt),
            },
        )
        .map_err(|e| format!("{} weight h2d: {e}", fmt.tag()))?;
        let qf = quant_format(fmt);
        for m in [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
            let a = rand_vec(m * k, 0x1337 + m as u64);
            let a_st = MemoryOps::from_cpu_bytes(
                &dev,
                unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) },
                &Shape::new(vec![m, k]),
                DType {
                    arith: ArithType::F32,
                    storage: Storage::Native,
                },
            )
            .map_err(|e| format!("act h2d: {e}"))?;
            let run = |mmq: bool, qf: QuantFormat| -> Result<(), String> {
                // SAFETY: single-threaded test; no other thread reads the environment.
                unsafe { std::env::set_var("GRIM_MMQ", if mmq { "all" } else { "off" }) };
                let r = dev
                    .quantized_matmul(&*a_st, &*w_st, &[], qf, &Shape::new(vec![m, n]))
                    .map(|(out, _h)| drop(out))
                    .map_err(|e| format!("{} m={m} mmq={mmq}: {e}", fmt.tag()));
                // SAFETY: single-threaded test; no other thread reads the environment.
                unsafe { std::env::remove_var("GRIM_MMQ") };
                r
            };
            let hint = qf.unwrap_or(QuantFormat::Q8_0);
            let mmq_ms = match run(true, hint) {
                Ok(()) => time_ms(&dev, 3, || run(true, hint).expect("mmq matmul")),
                Err(e) => {
                    println!("[bench] {} m={m}: MMQ failed: {e}", fmt.tag());
                    continue;
                }
            };
            let tf = |ms: f64| 2.0 * (m * n * k) as f64 / (ms * 1e-3) / 1e12;
            match qf {
                None => println!(
                    "[bench] {:<6} m={m:<5}: no default kernel | mmq {mmq_ms:>9.3} ms ({:.1} TF)",
                    fmt.tag(),
                    tf(mmq_ms)
                ),
                Some(qf) => match run(false, qf) {
                    Ok(()) => {
                        let default_ms = time_ms(&dev, 3, || run(false, qf).expect("default matmul"));
                        println!(
                            "[bench] {:<6} m={m:<5}: default {default_ms:>9.3} ms ({:.1} TF) | mmq {mmq_ms:>9.3} ms ({:.1} TF) | ratio {:.3}",
                            fmt.tag(),
                            tf(default_ms),
                            tf(mmq_ms),
                            default_ms / mmq_ms
                        );
                    }
                    Err(e) => println!(
                        "[bench] {:<6} m={m:<5}: default failed ({e}) | mmq {mmq_ms:>9.3} ms ({:.1} TF)",
                        fmt.tag(),
                        tf(mmq_ms)
                    ),
                },
            }
        }
    }
    Ok(())
}
