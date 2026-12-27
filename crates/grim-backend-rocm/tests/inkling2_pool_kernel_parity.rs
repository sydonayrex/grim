//! Kernel-level row parity for the Inkling block pooling kernel
//! (`grim_inkling2_block_attn`): row 0 of a seq=4 launch must be bitwise equal
//! to a seq=1 launch on the same row-0 inputs. The model-level anchor bisect
//! suspects this write, so this test confirms or clears the kernel itself.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_tensor::{CoreTensorOps, DType, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] set GRIM_GPU_TEST=1 to run");
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

#[test]
fn pool_row0_bitwise_seq4_matches_seq1() {
    let _lock = take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else { return };
    let dim = 2304usize;
    let nq = 4usize;
    let nb = 3usize;
    let seq = 4usize;
    let mut seed = 0x901u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let queries: Vec<f32> = (0..nq * dim).map(|_| rnd()).collect();
    let cur4: Vec<f32> = (0..seq * dim).map(|_| rnd()).collect();
    let states4: Vec<f32> = (0..nb * seq * dim).map(|_| rnd()).collect();
    // seq=1 views: row 0 of every block and of cur - the same values a single
    // row would have seen.
    let cur1: Vec<f32> = cur4[..dim].to_vec();
    let mut states1: Vec<f32> = Vec::with_capacity(nb * dim);
    for b in 0..nb {
        states1.extend_from_slice(&states4[(b * seq) * dim..(b * seq + 1) * dim]);
    }
    let run = |states: &[f32], cur: &[f32], s: usize| -> Vec<f32> {
        let st = CoreTensorOps::from_cpu(&dev, states, &Shape::new(vec![nb, s, dim]), DType::F32)
            .expect("states");
        let c =
            CoreTensorOps::from_cpu(&dev, cur, &Shape::new(vec![s, dim]), DType::F32).expect("cur");
        let q = CoreTensorOps::from_cpu(&dev, &queries, &Shape::new(vec![nq, dim]), DType::F32)
            .expect("q");
        let (o, h) = dev
            .inkling2_block_attn(
                Some(st.as_ref()),
                c.as_ref(),
                q.as_ref(),
                nb,
                nq,
                s,
                dim,
                1e-6,
            )
            .expect("block_attn");
        h.synchronize().expect("sync");
        o.to_cpu_vec_f32().expect("d2h")
    };
    let out1 = run(&states1, &cur1, 1);
    let out4 = run(&states4, &cur4, 4);
    assert_eq!(out1.len(), nq * dim);
    assert_eq!(out4.len(), nq * seq * dim);
    for q in 0..nq {
        let a = &out1[q * dim..(q + 1) * dim];
        let b = &out4[(q * seq) * dim..(q * seq + 1) * dim];
        let md = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let bad = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        eprintln!("[pool-row0] q={q} max_abs={md:.3e} non-bitwise={bad}/{dim}");
        assert_eq!(bad, 0, "pooling row 0 is NOT bitwise for q={q} (max {md})");
    }
}
