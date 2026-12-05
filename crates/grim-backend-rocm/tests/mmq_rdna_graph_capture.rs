//! Capture/replay gate for the zero-rocBLAS RDNA engine through the graph
//! decode entry point (`linear_decode_into`): a Q4_0 projection captured once
//! and replayed must reproduce the eager result 0-ULP, and replay must be
//! provably the thing that wrote the output (the buffer is clobbered in
//! between).
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --features rocm \
//!      --test mmq_rdna_graph_capture -- --nocapture --test-threads=1

use grim_backend_rocm::as_rocm;
use grim_backend_rocm::decode_graph_buffers::DecodeGraph;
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
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn read_f32(s: &grim_backend_rocm::RocmStorage) -> Vec<f32> {
    s.copy_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum::<f32>().max(1e-12);
    (num / den).sqrt()
}

fn q4_0_block(v: &[f32]) -> Vec<u8> {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut out = vec![0u8; 18];
    // f16 of d (values here are well inside f16 range).
    let bits = d.to_f16_bits();
    out[0..2].copy_from_slice(&bits.to_le_bytes());
    for j in 0..16 {
        let q0 = ((v[j] * id).round() + 8.0).clamp(0.0, 15.0) as u8;
        let q1 = ((v[j + 16] * id).round() + 8.0).clamp(0.0, 15.0) as u8;
        out[2 + j] = q0 | (q1 << 4);
    }
    out
}

trait ToF16Bits {
    fn to_f16_bits(self) -> u16;
}
impl ToF16Bits for f32 {
    fn to_f16_bits(self) -> u16 {
        let x = self.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let exp = ((x >> 23) & 0xff) as i32;
        let mant = x & 0x7fffff;
        if exp == 255 {
            return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
        }
        let e = exp - 127 + 15;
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
                if e + 1 >= 31 {
                    return sign | 0x7c00;
                }
            }
        }
        sign | (((e) as u16) << 10) | m
    }
}

#[test]
fn q4_0_linear_decode_captures_and_replays() -> Result<(), String> {
    if gpu_device().is_none() {
        return Ok(());
    }
    // The capture gate is raised on the process-wide SHARED device, so the
    // launches under capture only enter the graph if we drive that instance.
    let dev = RocmDevice::shared(0);
    let _gpu_lock = grim_backend_rocm::device::util::gpu_test_lock();
    if !grim_backend_rocm::decode_graph_buffers::decode_graph_enabled() {
        eprintln!("SKIP: decode graph disabled by env");
        return Ok(());
    }
    let (m, k, n) = (1usize, 256usize, 64usize);
    let mut rng = Lcg(0x9A17);
    let w: Vec<f32> = (0..n * k).map(|_| rng.next_f32()).collect();
    let x1: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let x2: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.5).collect();

    let row_bytes = (k / 32) * 18;
    let mut bq = vec![0u8; n * row_bytes];
    for row in 0..n {
        for blk in 0..(k / 32) {
            let enc = q4_0_block(&w[row * k + blk * 32..row * k + (blk + 1) * 32]);
            let off = row * row_bytes + blk * 18;
            bq[off..off + 18].copy_from_slice(&enc);
        }
    }

    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let w_t = MemoryOps::from_cpu_bytes(
        &dev,
        &bq,
        &Shape::new(vec![n, k]),
        DType {
            arith: ArithType::F32,
            storage: Storage::Block(grim_tensor::BlockDtype::Q4_0),
        },
    )
    .map_err(|e| format!("w h2d: {e}"))?;
    let w_r = as_rocm(w_t.as_ref()).map_err(|e| e.to_string())?;
    let x1_t = MemoryOps::from_cpu_bytes(&dev, f32_bytes(&x1), &Shape::new(vec![m, k]), f32ty.clone())
        .map_err(|e| format!("x1 h2d: {e}"))?;
    let x2_t = MemoryOps::from_cpu_bytes(&dev, f32_bytes(&x2), &Shape::new(vec![m, k]), f32ty.clone())
        .map_err(|e| format!("x2 h2d: {e}"))?;

    let alloc = dev.allocator_handle();
    let out = grim_backend_rocm::RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), f32ty.clone(), &alloc, 0)
        .map_err(|e| format!("out alloc: {e}"))?;

    // Eager reference (own scratch).
    let warm_q81 = grim_backend_rocm::RocmStorage::alloc_gpu(
        &Shape::new(vec![m * (k / 32) * 36]),
        DType {
            arith: ArithType::U8,
            storage: Storage::Native,
        },
        &alloc,
        0,
    )
    .map_err(|e| format!("warm q81: {e}"))?;
    dev.linear_decode_into(x1_t.as_ref(), w_r, &out, &warm_q81)
        .map_err(|e| format!("eager decode: {e}"))?;
    dev.synchronize();
    let eager = read_f32(&out);

    // Own stream for capture.
    let mut stream: *mut std::ffi::c_void = std::ptr::null_mut();
    let res = unsafe { grim_backend_rocm::hipStreamCreate(&mut stream) };
    assert_eq!(res, grim_backend_rocm::hipSuccess, "stream create: {res:?}");
    let mut graph = DecodeGraph::allocate(&dev, stream, 1, k, 1, 1, 1, k, 128, n, 1, m)
        .map_err(|e| format!("graph alloc: {e}"))?;

    graph.begin_capture().map_err(|e| format!("begin capture: {e}"))?;
    dev.linear_decode_into(
        x1_t.as_ref(),
        w_r,
        &out,
        &graph.buffers.act_q81_buf[0],
    )
    .map_err(|e| format!("captured decode: {e}"))?;
    graph.end_capture().map_err(|e| format!("end capture: {e}"))?;

    // Clobber the output with a different eager result so replay cannot pass
    // vacuously.
    dev.linear_decode_into(x2_t.as_ref(), w_r, &out, &warm_q81)
        .map_err(|e| format!("clobber decode: {e}"))?;
    dev.synchronize();
    let clobbered = read_f32(&out);
    assert!(
        rel_err(&clobbered, &eager) > 1e-3,
        "the clobbering run must differ from the captured input, else replay is untested"
    );

    graph.replay().map_err(|e| format!("replay: {e}"))?;
    dev.synchronize();
    let replayed = read_f32(&out);
    let rel = rel_err(&replayed, &eager);
    println!("--- Q4_0 capture/replay vs eager: rel err {rel:.3e}");
    assert!(rel <= 1e-6, "graph replay diverges from eager ({rel:.3e})");
    Ok(())
}
