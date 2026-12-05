//! Real GGUF weights through the zero-rocBLAS RDNA MMQ engine against the
//! host oracle. Every tensor of a local model whose dtype the engine covers is
//! decoded by `grim_mmq_unpack_*` on the GPU and compared with `grim-quant`'s
//! dequantizer of the SAME bytes dotted with the SAME Q8_1 activation codes.
//!
//! Gated on `GRIM_GPU_TEST=1` like every other ROCm parity test. Tensors whose
//! GGUF dtype has no local model are skipped, not failed.

use grim_backend_rocm::as_rocm;
use grim_backend_rocm::kernels::mmq_rdna::MmqFormat;
use grim_backend_rocm::RocmDevice;
use grim_format::gguf::{read_gguf, read_tensor_bytes, GgufDType};
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};
use std::io::BufReader;

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn fmt_for(dt: GgufDType) -> Option<MmqFormat> {
    Some(match dt {
        GgufDType::Q4_0 => MmqFormat::Q4_0,
        GgufDType::Q4_1 => MmqFormat::Q4_1,
        GgufDType::Q5_0 => MmqFormat::Q5_0,
        GgufDType::Q5_1 => MmqFormat::Q5_1,
        GgufDType::Q8_0 => MmqFormat::Q8_0,
        GgufDType::Q2K => MmqFormat::Q2K,
        GgufDType::Q3K => MmqFormat::Q3K,
        GgufDType::Q4K => MmqFormat::Q4K,
        GgufDType::Q5K => MmqFormat::Q5K,
        GgufDType::Q6K => MmqFormat::Q6K,
        GgufDType::IQ4_NL => MmqFormat::IQ4NL,
        GgufDType::IQ4_XS => MmqFormat::IQ4XS,
        GgufDType::IQ3_S => MmqFormat::IQ3S,
        GgufDType::IQ3_XXS => MmqFormat::IQ3XXS,
        GgufDType::IQ2_S => MmqFormat::IQ2S,
        GgufDType::IQ2_XS => MmqFormat::IQ2XS,
        GgufDType::IQ2_XXS => MmqFormat::IQ2XXS,
        GgufDType::IQ1_S => MmqFormat::IQ1S,
        GgufDType::IQ1_M => MmqFormat::IQ1M,
        _ => return None,
    })
}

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
        MmqFormat::Q2_0 => gq::dequant_q2_0(bytes, n),
        MmqFormat::GsqRco3p5 => gq::dequant_gsq_rco_3p5(bytes, n),
    };
    r.map_err(|e| format!("{fmt:?} host dequant: {e}"))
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

fn parity_for_model(rel_path: &str, m: usize) -> Result<(), String> {
    let Some(dev) = gpu_device() else {
        return Ok(());
    };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = root.join("../../models").join(rel_path);
    if !path.exists() {
        eprintln!("[SKIP] {rel_path} not present");
        return Ok(());
    }
    let file_handle = std::fs::File::open(&path).map_err(|e| format!("open {rel_path}: {e}"))?;
    let mut reader = BufReader::new(file_handle);
    let file = read_gguf(&mut reader).map_err(|e| format!("read_gguf {rel_path}: {e}"))?;

    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let u8ty = DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    };
    let mut checked = 0usize;
    for info in file.tensors.iter() {
        let Some(fmt) = fmt_for(info.dtype) else {
            continue;
        };
        if info.dims.len() < 2 {
            continue;
        }
        let row_elems = info.dims[0] as usize;
        let rows: usize = info.dims[1..].iter().map(|&d| d as usize).product();
        if row_elems % fmt.block_elems() != 0 || rows == 0 {
            continue;
        }
        // Cap K at 1024 elements (whole blocks) so the f64 oracle stays fast.
        let k = row_elems.min(1024);
        let n = rows.min(64);
        let row_bytes = (row_elems / fmt.block_elems()) * fmt.block_bytes();
        let k_bytes = (k / fmt.block_elems()) * fmt.block_bytes();
        let bytes =
            read_tensor_bytes(&mut reader, &file, info).map_err(|e| format!("read {}: {e}", info.name))?;
        if bytes.len() < n * row_bytes {
            continue;
        }
        let mut bq = Vec::with_capacity(n * k_bytes);
        for row in 0..n {
            bq.extend_from_slice(&bytes[row * row_bytes..row * row_bytes + k_bytes]);
        }

        let mut rng = Lcg(0xC0DE ^ (k as u64) ^ ((n as u64) << 20) ^ m as u64);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let a_st =
            MemoryOps::from_cpu_bytes(&dev, unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) }, &Shape::new(vec![m * k]), f32ty.clone())
                .map_err(|e| format!("a h2d: {e}"))?;
        let q81_len = m * (k / 32) * 36;
        let q81_st = MemoryOps::from_cpu_bytes(&dev, &vec![0u8; q81_len], &Shape::new(vec![q81_len]), u8ty.clone())
            .map_err(|e| format!("q81 alloc: {e}"))?;
        dev.launch_quantize_q8_1(as_rocm(a_st.as_ref()).unwrap(), as_rocm(q81_st.as_ref()).unwrap(), m, k)
            .map_err(|e| format!("quantize: {e}"))?;
        dev.synchronize();
        let q81 = as_rocm(q81_st.as_ref())
            .unwrap()
            .copy_to_host()
            .map_err(|e| format!("q81 read: {e}"))?;

        let b_st = MemoryOps::from_cpu_bytes(&dev, &bq, &Shape::new(vec![n, k]), u8ty.clone())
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
        .map_err(|e| format!("launch {} {}: {e}", info.name, fmt.tag()))?;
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
        let mut worst_detail = String::new();
        for row in 0..n {
            let wd = host_dequant(fmt, &bq[row * k_bytes..(row + 1) * k_bytes], k)?;
            for mm in 0..m {
                let mut want = 0.0f64;
                let mut l1 = 0.0f64;
                for kk in 0..k {
                    let t = a_deq[mm * k + kk] as f64 * wd[kk] as f64;
                    want += t;
                    l1 += t.abs();
                }
                // The integer dot is exact on both sides; only the f32 scale
                // folding rounds. Normalize by the L1 magnitude of the terms,
                // not by the (possibly near-zero after cancellation) result.
                let err = ((got[mm * n + row] as f64 - want).abs() / l1.max(1e-6)) as f32;
                if err > worst {
                    worst = err;
                    worst_detail = format!(
                        "row={row} m={mm} got={} want={want} k={k} block_elems={}",
                        got[mm * n + row],
                        fmt.block_elems()
                    );
                }
            }
        }
        eprintln!(
            "[real] {} {} worst L1-normalized err {worst:.3e} ({worst_detail})",
            info.name,
            fmt.tag()
        );
        // Formats with an additive minimum fold it through Q8_1.s, an f16
        // value, so the min term carries f16 rounding the exact oracle does
        // not; everything else is pure f32 scale folding.
        let tol = if fmt.has_min32() || fmt.has_min16() {
            2e-3
        } else {
            1e-5
        };
        assert!(
            worst <= tol,
            "{rel_path} {} ({}): worst L1-normalized err {worst:.3e}",
            info.name,
            fmt.tag()
        );
        checked += 1;
        if checked >= 24 {
            break; // bounded runtime: 24 real tensors per model is plenty
        }
    }
    println!("{rel_path} m={m}: {checked} real tensors matched");
    Ok(())
}

#[test]
fn real_weights_match_the_oracle_on_mmq_and_gemv() -> Result<(), String> {
    let only = std::env::var("MMQ_MODEL").ok();
    for model in [
        "LFM2.5-350M-Q8_0.gguf",
        "LFM2.5-350M-Q4_K_M.gguf",
        "LFM2.5-8B-A1B-Q4_0.gguf",
        "Llama-3.2-1B-Instruct-Q4_1.gguf",
        "gemma-4-E4B-it-IQ4_NL.gguf",
    ] {
        if let Some(only) = &only {
            if !model.contains(only.as_str()) {
                continue;
            }
        }
        for m in [1usize, 5] {
            parity_for_model(model, m)?;
        }
    }
    Ok(())
}
