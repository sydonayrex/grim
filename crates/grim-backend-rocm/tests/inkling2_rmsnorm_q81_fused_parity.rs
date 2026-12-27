//! Bitwise parity of the fused `grim_ghost_raven_rmsnorm_q8_1` dual-output
//! kernel against `inkling2_rmsnorm` + `inkling2_quantize_q8_1` (the two-pass
//! Inkling2 MoE activation path) on router-shaped dims.
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --test inkling2_rmsnorm_q81_fused_parity -- --nocapture

use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_tensor::{DType, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn rand_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

#[test]
fn inkling2_rmsnorm_q81_fused_bitwise_parity() {
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (rows, dim) = (3usize, 2304usize);
    let eps = 1e-6f32;
    let mut seed = 0xabcd_4321u64;
    let x_host: Vec<f32> = (0..rows * dim).map(|_| rand_f32(&mut seed)).collect();
    let w_host: Vec<f32> = (0..dim).map(|_| 0.5 + rand_f32(&mut seed).abs()).collect();

    let x = RocmStorage::copy_from_host(
        &x_host,
        &Shape::new(vec![rows, dim]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload x");
    let w = RocmStorage::copy_from_host(
        &w_host,
        &Shape::new(vec![dim]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload w");

    let (ref_f32, _) = dev
        .inkling2_rmsnorm(&x, Some(&w), rows, dim, eps)
        .expect("two-pass rmsnorm");
    let ref_q81 = dev
        .inkling2_quantize_q8_1(ref_f32.as_ref(), rows, dim)
        .expect("two-pass quantize_q8_1");
    let (fused_f32, fused_q81) = dev
        .inkling2_rmsnorm_quant_q8_1(&x, Some(&w), rows, dim, eps)
        .expect("fused rmsnorm_q81");
    dev.synchronize();

    let want_f32 = ref_f32.to_cpu_vec_f32().expect("d2h ref f32");
    let got_f32 = fused_f32.to_cpu_vec_f32().expect("d2h fused f32");
    let f32_mismatches = want_f32
        .iter()
        .zip(got_f32.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let want_q81 = ref_q81
        .as_any()
        .downcast_ref::<RocmStorage>()
        .expect("ref q81 rocm")
        .copy_to_host()
        .expect("d2h ref q81");
    let got_q81 = fused_q81
        .as_any()
        .downcast_ref::<RocmStorage>()
        .expect("fused q81 rocm")
        .copy_to_host()
        .expect("d2h fused q81");
    let q81_mismatches = want_q81
        .iter()
        .zip(got_q81.iter())
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "[fused rmsnorm_q81] rows={rows} dim={dim} f32_mismatches={f32_mismatches} q81_mismatches={q81_mismatches}"
    );
    assert_eq!(f32_mismatches, 0, "out_f32 is not bitwise equal");
    assert_eq!(q81_mismatches, 0, "out_q81 is not byte-equal");
}
