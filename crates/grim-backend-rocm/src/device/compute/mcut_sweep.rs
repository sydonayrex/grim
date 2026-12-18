//! GPU timing arm for the M_cut sweep.
//!
//! The MMQ engine and the GEMV/WMMA arms are chosen by `OnceLock`-latched env
//! flags, so one process can only measure one arm; `grim tune --small-m` runs
//! this A/B in two child processes and merges the timings through
//! `mmq_rdna::record_m_cut_from_samples`.

use crate::memory::storage::RocmStorage;
use crate::RocmDevice;
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::Shape;

/// Patterned blocks with a finite f16 scale. Content only needs to be finite:
/// the sweep measures TIME; correctness is gated elsewhere.
fn weight_bytes(n: usize, k: usize, block_elems: usize, block_bytes: usize) -> Vec<u8> {
    assert!(block_elems > 0 && k % block_elems == 0 && block_bytes >= 4);
    let nb = k / block_elems;
    let mut buf = vec![0u8; n * nb * block_bytes];
    for row in 0..n {
        for b in 0..nb {
            let off = (row * nb + b) * block_bytes;
            buf[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes()); // d ~ 0.0625
            buf[off + 2..off + 4].copy_from_slice(&0x1C00u16.to_le_bytes());
            for i in 4..block_bytes {
                buf[off + i] = ((row * 13 + b * 7 + i * 5) & 0xFF) as u8;
            }
        }
    }
    buf
}

/// Run one quantized matmul at the production entry and return the output as
/// host f32 values. Shares the setup with [`time_matmul`], so a checksum taken
/// here and a timing taken there describe the same computation. Used by parity
/// tests that must compare two arms in separate processes (the arm flags are
/// `OnceLock`-latched).
#[allow(clippy::too_many_arguments)]
pub fn matmul_output(
    dev: &RocmDevice,
    scheme: KQuantScheme,
    block_elems: usize,
    block_bytes: usize,
    n: usize,
    k: usize,
    m: usize,
) -> Result<Vec<f32>, crate::Error> {
    use grim_tensor::QuantOps;
    let ord = dev.ordinal();
    let alloc = dev.allocator_handle();
    let w = RocmStorage::copy_from_host_raw_bytes(
        &weight_bytes(n, k, block_elems, block_bytes),
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        },
        &alloc,
        ord,
    )?;
    let a_host: Vec<f32> = (0..m * k)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
        .collect();
    let a = RocmStorage::copy_from_host(&a_host, &Shape::new(vec![m, k]), DType::F32, &alloc, ord)?;
    let out_shape = Shape::new(vec![m, n]);
    let (out, _handle) =
        dev.quantized_matmul(&a, &w, &[], grim_tensor::QuantFormat::Q8_0, &out_shape)?;
    dev.synchronize();
    let bytes = crate::as_rocm(&*out)?.copy_to_host()?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Median microseconds of one quantized matmul over `m` rows, plus the route
/// the last launch actually took (the caller keeps a sample only when the two
/// arms' routes differ, so an unreachable arm cannot record noise as a win).
#[allow(clippy::too_many_arguments)]
pub fn time_matmul(
    dev: &RocmDevice,
    scheme: KQuantScheme,
    block_elems: usize,
    block_bytes: usize,
    n: usize,
    k: usize,
    m: usize,
    reps: usize,
) -> Result<(f64, String), crate::Error> {
    use grim_tensor::QuantOps;
    let ord = dev.ordinal();
    let alloc = dev.allocator_handle();
    let w = RocmStorage::copy_from_host_raw_bytes(
        &weight_bytes(n, k, block_elems, block_bytes),
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::KQuant(scheme),
        },
        &alloc,
        ord,
    )?;
    let a_host: Vec<f32> = (0..m * k)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
        .collect();
    let a = RocmStorage::copy_from_host(
        &a_host,
        &Shape::new(vec![m, k]),
        DType::F32,
        &alloc,
        ord,
    )?;
    let out_shape = Shape::new(vec![m, n]);

    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        // The ROCm dispatch switches on the weight dtype; the format arg is
        // ignored by it.
        let _ = dev.quantized_matmul(&a, &w, &[], grim_tensor::QuantFormat::Q8_0, &out_shape)?;
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));

    // The route of one clean launch, for the parent's arm-difference check.
    crate::reset_kernel_route_counters();
    let _ = dev.quantized_matmul(&a, &w, &[], grim_tensor::QuantFormat::Q8_0, &out_shape)?;
    dev.synchronize();
    let route = crate::kernel_route_snapshot()
        .into_iter()
        .filter(|(_, c)| *c > 0)
        .map(|(k, _)| k)
        .collect::<Vec<_>>()
        .join("+");
    Ok((samples[samples.len() / 2], route))
}
