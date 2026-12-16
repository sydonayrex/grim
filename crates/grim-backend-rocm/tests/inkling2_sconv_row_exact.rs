//! Row-exactness of the Inkling 2 short-conv kernel: one `seq=2` call must be
//! bitwise equal, row by row, to two `seq=1` calls carrying the same ring state.
//! This is the component gate for the multi-row decode-equivalence bisect: the
//! model-level dumps show the K/V short-conv output differing between arms with
//! apparently identical inputs, so the kernel itself is the first thing to pin.
//!
//! Gated: GRIM_GPU_TEST=1 (asserts, never silently skips - a vacuous green is
//! the failure mode this file exists to avoid).

use grim_backend_rocm::RocmDevice;
use std::sync::Arc;
use grim_tensor::{CoreTensorOps, Shape};

fn gpu() -> Arc<RocmDevice> {
    assert_eq!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1"),
        "set GRIM_GPU_TEST=1 to run this GPU gate"
    );
    RocmDevice::shared(0)
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn upload(dev: &RocmDevice, v: &[f32], rows: usize, cols: usize) -> Box<dyn grim_tensor::BackendStorage> {
    CoreTensorOps::from_cpu(dev, v, &Shape::new(vec![rows, cols]), grim_tensor::DType::F32).expect("upload")
}

fn download(t: &dyn grim_tensor::BackendStorage) -> Vec<f32> {
    t.to_cpu_vec_f32().expect("d2h")
}

#[test]
fn multi_row_sconv_matches_single_row_chain() {
    let dev = gpu();
    let dim = 1024usize;
    let k = 4usize;
    let hist = k - 1;
    let prev_len = hist; // ring full: the model's steady state
    let mut seed = 0x5EEDu64;
    let x: Vec<f32> = (0..2 * dim).map(|_| lcg(&mut seed)).collect();
    let w: Vec<f32> = (0..k * dim).map(|_| lcg(&mut seed)).collect();
    let ring: Vec<f32> = (0..hist * dim).map(|_| lcg(&mut seed)).collect();

    let x_dev = upload(&dev, &x, 2, dim);
    let w_dev = upload(&dev, &w, k, dim);
    let ring_a = upload(&dev, &ring, hist, dim);
    let ring_b = upload(&dev, &ring, hist, dim);

    // Arm A: one seq=2 call.
    let (out_a, _) = dev
        .inkling2_sconv_static(x_dev.as_ref(), w_dev.as_ref(), ring_a.as_ref(), 2, dim, k, prev_len)
        .expect("multi sconv");
    let out_a = download(out_a.as_ref());

    // Arm B: two seq=1 calls on a copy of the same ring.
    let mut out_b = Vec::with_capacity(2 * dim);
    for s in 0..2 {
        let x_row = upload(&dev, &x[s * dim..(s + 1) * dim], 1, dim);
        let (o, _) = dev
            .inkling2_sconv_static(x_row.as_ref(), w_dev.as_ref(), ring_b.as_ref(), 1, dim, k, prev_len)
            .expect("single sconv");
        out_b.extend(download(o.as_ref()));
    }

    let ring_a = download(ring_a.as_ref());
    let ring_b = download(ring_b.as_ref());
    let ring_bad = ring_a.iter().zip(&ring_b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();

    for row in 0..2 {
        let a = &out_a[row * dim..(row + 1) * dim];
        let b = &out_b[row * dim..(row + 1) * dim];
        let bad = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let md = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("[sconv-row] row {row}: non-bitwise {bad}/{dim}, max|d| = {md:.3e}");
        assert_eq!(bad, 0, "row {row} of a multi-row sconv is not bitwise equal to the chain");
    }
    let ring_elems = hist * dim;
    eprintln!("[sconv-row] ring after: non-bitwise {ring_bad}/{ring_elems}");
    assert_eq!(ring_bad, 0, "ring state after multi-row differs from the chain");
}
