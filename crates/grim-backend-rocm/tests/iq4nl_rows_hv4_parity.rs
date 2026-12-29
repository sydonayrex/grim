//! GPU parity test: `grim_dot4_iq4nl_q81_gemv_rows_hv4` vs `rows_r2`.

use grim_backend_rocm::RocmDevice;
use grim_backend_rocm::memory::storage::RocmStorage;
use grim_tensor::dtype::{ArithType, DType, KQuantScheme, Storage};
use grim_tensor::shape::Shape;

fn rand_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*state >> 33) as u32) as f32 / (u32::MAX as f32);
    (u * 2.0 - 1.0) * 0.5
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x7FFFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7BFF
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

#[test]
fn test_iq4nl_rows_hv4_vs_rows_r2_parity() {
    let dev = RocmDevice::shared(0);
    let mut seed = 0xB4_B4_B4_B4u64;

    for &(m, n, k) in &[(3, 256, 2304), (4, 2304, 2304), (4, 2304, 3072), (5, 3072, 2304)] {
        let blocks_per_row = k / 32;
        let q81_row_bytes = blocks_per_row * 36;
        let mut a_f32 = vec![0.0f32; m * k];
        for v in &mut a_f32 {
            *v = rand_f32(&mut seed);
        }
        // Build IQ4_NL packed weights: 18 bytes per 32-elem block (f16 scale + 16 packed nibbles).
        let mut w_bytes = vec![0u8; n * blocks_per_row * 18];
        for row in 0..n {
            for b in 0..blocks_per_row {
                let off = (row * blocks_per_row + b) * 18;
                let sc = (0.01 + (rand_f32(&mut seed).abs() * 0.05)).max(1e-4);
                w_bytes[off..off + 2].copy_from_slice(&f32_to_f16_bits(sc).to_le_bytes());
                for i in 0..16 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    w_bytes[off + 2 + i] = (seed >> 24) as u8;
                }
            }
        }

        let a_dev = RocmStorage::copy_from_host(&a_f32, &Shape::new(vec![m, k]), DType::F32, &dev.allocator_handle(), 0)
            .expect("upload a_f32");
        let q81_dt = DType { arith: ArithType::U8, storage: Storage::Native };
        let q81_dev = RocmStorage::alloc_gpu(&Shape::new(vec![m * q81_row_bytes]), q81_dt, &dev.allocator_handle(), 0)
            .expect("alloc q81");
        dev.launch_quantize_q8_1(&a_dev, &q81_dev, m, k).expect("quantize q8_1");

        let w_dt = DType { arith: ArithType::F32, storage: Storage::KQuant(KQuantScheme::IQ4NL) };
        let w_dev = RocmStorage::copy_from_host_raw_bytes(&w_bytes, &Shape::new(vec![n, k]), w_dt, &dev.allocator_handle(), 0)
            .expect("upload iq4nl");

        let o_r2 = RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), DType::F32, &dev.allocator_handle(), 0)
            .expect("alloc r2");
        let o_hv4 = RocmStorage::alloc_gpu(&Shape::new(vec![m, n]), DType::F32, &dev.allocator_handle(), 0)
            .expect("alloc hv4");

        dev.launch_dot4_iq4nl_q81_gemv_rows_r2_for_ab(&q81_dev, &w_dev, &o_r2, m, n, k)
            .expect("launch rows_r2");
        dev.launch_dot4_iq4nl_q81_gemv_rows_hv_proto_for_ab(4, &q81_dev, &w_dev, &o_hv4, m, n, k)
            .expect("launch rows_hv4");
        dev.synchronize();

        let to_f32 = |s: &RocmStorage| -> Vec<f32> {
            s.copy_to_host()
                .expect("read host")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let r2 = to_f32(&o_r2);
        let hv4 = to_f32(&o_hv4);
        let mut max_abs = 0.0f32;
        for (a, b) in r2.iter().zip(&hv4) {
            assert!(a.is_finite() && b.is_finite(), "non-finite output m={m} n={n} k={k}");
            max_abs = max_abs.max((a - b).abs());
        }
        eprintln!("[iq4nl-hv4] m={m} n={n} k={k}: max_abs={max_abs:.3e}");
        assert!(max_abs <= 1e-4, "m={m} n={n} k={k}: max_abs={max_abs:.3e} > 1e-4");
    }
}
