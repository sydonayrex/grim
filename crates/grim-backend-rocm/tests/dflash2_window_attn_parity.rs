//! Numerical parity of the vectorized ring-split DFlash2 split-KV window
//! attention kernel against a CPU reference on wrapped ring positions.
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --test dflash2_window_attn_parity -- --nocapture

use grim_backend_rocm::kernels::dflash2::launch_dflash2_window_attn_splitkv_devlen_on_stream;
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_tensor::{ArithType, DType, Shape, Storage};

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

fn cpu_ref(
    q: &[f32], kl: &[f32], vl: &[f32], kb: &[f32], vb: &[f32],
    seq_q: usize, win_cap: usize, ctx_len: usize, ring_head: usize,
    nh: usize, nkvh: usize, hd: usize,
) -> Vec<f32> {
    let q_dim = nh * hd;
    let kv_dim = nkvh * hd;
    let scale = (hd as f32).sqrt().recip();
    let mut out = vec![0.0f32; seq_q * q_dim];
    for t in 0..seq_q {
        for h in 0..nh {
            let kvh = h / (nh / nkvh);
            let q_row = &q[t * q_dim + h * hd..(t * q_dim + h * hd + hd)];
            let mut keys: Vec<(&[f32], &[f32])> = Vec::new();
            for s in 0..ctx_len {
                let slot = (ring_head + s) % win_cap;
                keys.push((&kl[slot * kv_dim + kvh * hd..slot * kv_dim + kvh * hd + hd],
                           &vl[slot * kv_dim + kvh * hd..slot * kv_dim + kvh * hd + hd]));
            }
            for s in 0..seq_q {
                keys.push((&kb[s * kv_dim + kvh * hd..s * kv_dim + kvh * hd + hd],
                           &vb[s * kv_dim + kvh * hd..s * kv_dim + kvh * hd + hd]));
            }
            let scores: Vec<f32> = keys.iter().map(|(k, _)| {
                q_row.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * scale
            }).collect();
            let max_s = scores.iter().copied().fold(-1e30f32, f32::max);
            let mut sum_e = 0.0f32;
            let mut acc = vec![0.0f32; hd];
            for (sc, (_, v)) in scores.iter().zip(keys.iter()) {
                let wt = (sc - max_s).exp();
                sum_e += wt;
                for d in 0..hd { acc[d] += wt * v[d]; }
            }
            if sum_e > 0.0f32 {
                let inv = 1.0f32 / sum_e;
                for d in 0..hd { out[t * q_dim + h * hd + d] = acc[d] * inv; }
            }
        }
    }
    out
}

#[test]
fn window_attn_matches_cpu_reference() {
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (seq_q, win_cap, nh, nkvh, hd) = (2usize, 64usize, 4usize, 2usize, 16usize);
    let q_dim = nh * hd;
    let kv_dim = nkvh * hd;
    let mut seed = 0x7161_2026u64;
    let q_h: Vec<f32> = (0..seq_q * q_dim).map(|_| rand_f32(&mut seed)).collect();
    let kl_h: Vec<f32> = (0..win_cap * kv_dim).map(|_| rand_f32(&mut seed)).collect();
    let vl_h: Vec<f32> = (0..win_cap * kv_dim).map(|_| rand_f32(&mut seed)).collect();
    let kb_h: Vec<f32> = (0..seq_q * kv_dim).map(|_| rand_f32(&mut seed)).collect();
    let vb_h: Vec<f32> = (0..seq_q * kv_dim).map(|_| rand_f32(&mut seed)).collect();

    let up = |data: &[f32], dims: Vec<usize>| {
        RocmStorage::copy_from_host(data, &Shape::new(dims), DType::F32, &dev.allocator_handle(), dev.ordinal())
            .expect("upload")
    };
    let q = up(&q_h, vec![seq_q, q_dim]);
    let kl = up(&kl_h, vec![win_cap, kv_dim]);
    let vl = up(&vl_h, vec![win_cap, kv_dim]);
    let kb = up(&kb_h, vec![seq_q, kv_dim]);
    let vb = up(&vb_h, vec![seq_q, kv_dim]);
    let out = up(&vec![0.0f32; seq_q * q_dim], vec![seq_q, q_dim]);
    let stream = dev.active_stream() as grim_hip_sys::hipStream_t;

    for (ctx_len, ring_head) in [(17usize, 0usize), (64, 0), (64, 40), (50, 60), (1, 63)] {
        let ctx_st = RocmStorage::copy_from_host_raw_bytes(
            &(ctx_len as i32).to_ne_bytes(), &Shape::new(vec![1]),
            DType { arith: ArithType::U32, storage: Storage::Native },
            &dev.allocator_handle(), dev.ordinal(),
        ).expect("ctx scalar");
        let rh_st = RocmStorage::copy_from_host_raw_bytes(
            &(ring_head as i32).to_ne_bytes(), &Shape::new(vec![1]),
            DType { arith: ArithType::U32, storage: Storage::Native },
            &dev.allocator_handle(), dev.ordinal(),
        ).expect("ring scalar");
        launch_dflash2_window_attn_splitkv_devlen_on_stream(
            &dev, q.device_ptr_u64().unwrap(), kl.device_ptr_u64().unwrap(),
            vl.device_ptr_u64().unwrap(), kb.device_ptr_u64().unwrap(),
            vb.device_ptr_u64().unwrap(), out.device_ptr_u64().unwrap(),
            seq_q as i32, win_cap as i32, ctx_st.device_ptr_u64().unwrap(),
            rh_st.device_ptr_u64().unwrap(), nh as i32, nkvh as i32, hd as i32, stream,
        ).expect("kernel launch");
        dev.synchronize();

        let want = cpu_ref(&q_h, &kl_h, &vl_h, &kb_h, &vb_h,
                           seq_q, win_cap, ctx_len, ring_head, nh, nkvh, hd);
        let got_bytes = out.copy_to_host().expect("d2h");
        let got: Vec<f32> = got_bytes.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let max_abs = want.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[winattn parity] ctx_len={ctx_len} ring_head={ring_head} max_abs={max_abs:.3e}");
        assert!(max_abs < 1e-5, "window attention parity failed: {max_abs}");
    }
}
