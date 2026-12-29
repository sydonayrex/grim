//! GPU parity test for `grim_ghost_raven_attn_kv4_devlen_wave` (Lever H).
//! Compares the 1-wave register-accumulated kernel against the reference
//! `grim_ghost_raven_attn_kv4_devlen` kernel across `seq = 1, 4` and
//! `kv_len = 16, 256, 2048` with `sinks`, `rel_q`, and `rel_proj_t`.

use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_tensor::{DType, Shape};

fn gpu_device() -> Option<std::sync::Arc<RocmDevice>> {
    if std::env::var("GRIM_GPU_TEST").ok().as_deref() != Some("1") {
        eprintln!("[skip] set GRIM_GPU_TEST=1 to run kv4_attn_wave_parity");
        return None;
    }
    Some(RocmDevice::shared(0))
}

#[test]
fn kv4_attn_wave_matches_reference() {
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let n_q = 24usize;
    let n_kv = 8usize;
    let hd = 128usize;
    let d_rel = 16usize;
    let rel_extent = 1024usize;
    let max_kv = 2048usize;
    let nblk = hd / 32;
    let kv_row_bytes = n_kv * nblk * 20;

    let mut seed = 0x1234_5678u32;
    let next_u32 = |s: &mut u32| -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    };
    let next_f = |s: &mut u32| -> f32 {
        ((next_u32(s) as i32) as f32) * (1.0 / 2_147_483_648.0) * 0.5
    };
    let next_b = |s: &mut u32| -> u8 {
        (next_u32(s) & 0xFF) as u8
    };

    let mut k_buf = vec![0u8; max_kv * kv_row_bytes];
    let mut v_buf = vec![0u8; max_kv * kv_row_bytes];
    for pos in 0..max_kv {
        for h in 0..n_kv {
            for b in 0..nblk {
                let off = pos * kv_row_bytes + (h * nblk + b) * 20;
                let ks = (next_f(&mut seed).abs() * 0.25 + 0.01).to_le_bytes();
                let vs = (next_f(&mut seed).abs() * 0.25 + 0.01).to_le_bytes();
                k_buf[off..off + 4].copy_from_slice(&ks);
                v_buf[off..off + 4].copy_from_slice(&vs);
                for j in 4..20 {
                    k_buf[off + j] = next_b(&mut seed);
                    v_buf[off + j] = next_b(&mut seed);
                }
            }
        }
    }
    let k_dev = RocmStorage::copy_from_host_raw_bytes(&k_buf, &Shape::new(vec![k_buf.len()]), DType::U8, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let v_dev = RocmStorage::copy_from_host_raw_bytes(&v_buf, &Shape::new(vec![v_buf.len()]), DType::U8, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let rel_proj: Vec<f32> = (0..rel_extent * d_rel).map(|_| next_f(&mut seed)).collect();
    let rel_proj_dev = RocmStorage::copy_from_host(&rel_proj, &Shape::new(vec![rel_extent, d_rel]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

    let attn_scale = 1.0f32 / (hd as f32).sqrt();
    for &seq in &[1usize, 4usize] {
        let q: Vec<f32> = (0..seq * n_q * hd).map(|_| next_f(&mut seed)).collect();
        let rel_q: Vec<f32> = (0..seq * n_q * d_rel).map(|_| next_f(&mut seed)).collect();
        let sinks: Vec<f32> = (0..seq * n_q).map(|_| next_f(&mut seed) * 2.0).collect();
        let q_dev = RocmStorage::copy_from_host(&q, &Shape::new(vec![seq, n_q, hd]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
        let rel_q_dev = RocmStorage::copy_from_host(&rel_q, &Shape::new(vec![seq, n_q, d_rel]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
        let sinks_dev = RocmStorage::copy_from_host(&sinks, &Shape::new(vec![seq, n_q]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

        for &kv_len in &[16usize, 256usize, 2048usize] {
            let kv_len_f = [f32::from_bits(kv_len as u32)];
            let len_dev = RocmStorage::copy_from_host(&kv_len_f, &Shape::new(vec![1]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            let out_ref = RocmStorage::copy_from_host(&vec![0.0f32; seq * n_q * hd], &Shape::new(vec![seq, n_q, hd]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            let out_wave = RocmStorage::copy_from_host(&vec![0.0f32; seq * n_q * hd], &Shape::new(vec![seq, n_q, hd]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

            // Reference
            unsafe { std::env::set_var("GRIM_KV4_ATTN_WAVE", "0"); }
            grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_attn_kv4_devlen_on_stream(
                &dev,
                q_dev.device_ptr_u64().unwrap(),
                k_dev.device_ptr_u64().unwrap(),
                v_dev.device_ptr_u64().unwrap(),
                len_dev.device_ptr_u64().unwrap(),
                out_ref.device_ptr_u64().unwrap(),
                seq as i32, n_q as i32, n_kv as i32, hd as i32, attn_scale,
                rel_q_dev.device_ptr_u64().unwrap(),
                rel_proj_dev.device_ptr_u64().unwrap(),
                sinks_dev.device_ptr_u64().unwrap(),
                0, d_rel as i32, rel_extent as i32, std::ptr::null_mut(),
            ).expect("ref launch");

            // Wave
            unsafe { std::env::set_var("GRIM_KV4_ATTN_WAVE", "1"); }
            grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_attn_kv4_devlen_on_stream(
                &dev,
                q_dev.device_ptr_u64().unwrap(),
                k_dev.device_ptr_u64().unwrap(),
                v_dev.device_ptr_u64().unwrap(),
                len_dev.device_ptr_u64().unwrap(),
                out_wave.device_ptr_u64().unwrap(),
                seq as i32, n_q as i32, n_kv as i32, hd as i32, attn_scale,
                rel_q_dev.device_ptr_u64().unwrap(),
                rel_proj_dev.device_ptr_u64().unwrap(),
                sinks_dev.device_ptr_u64().unwrap(),
                0, d_rel as i32, rel_extent as i32, std::ptr::null_mut(),
            ).expect("wave launch");
            dev.synchronize();

            let r: Vec<f32> = out_ref.copy_to_host().unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let w: Vec<f32> = out_wave.copy_to_host().unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let max_abs = r.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("[kv4_attn_wave] seq={seq} kv_len={kv_len}: max_abs={max_abs:.3e}");
            assert!(max_abs <= 1e-6, "seq={seq} kv_len={kv_len} max_abs={max_abs:.3e}");
        }
    }
}
