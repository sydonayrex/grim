//! One-launch raw KDA verify window (`grim_kda_step_window_raw`): a 2-row
//! window must be BITWISE identical, per row and for the recurrent state, to
//! two sequential single-row `launch_kda_delta_rule_raw_into` calls - including
//! the S snapshot taken after row 0 (the base row the MTP reject path commits).
//!
//! RDNA4-only (the kernel lives inside the gfx1200/gfx1201 guard).
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test --release \
//!      -p grim-backend-rocm --test kda_step_window_raw_parity -- --nocapture

use grim_backend_rocm::RocmDevice;
use grim_tensor::{ArithType, DType, MemoryOps, Shape, Storage};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn lcg_signed(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((s >> 33) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn host(s: &dyn grim_tensor::BackendStorage) -> Vec<f32> {
    grim_backend_rocm::as_rocm(s)
        .expect("RocmStorage")
        .copy_to_host()
        .expect("d2h")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn step_window_raw_is_bitwise_two_sequential() {
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let Some(dev) = gpu_device() else {
        eprintln!("[SKIP] requires GPU");
        return;
    };
    let f32ty = DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    };
    let up = |v: &[f32]| {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        MemoryOps::from_cpu_bytes(&dev, bytes, &Shape::new(vec![v.len()]), f32ty.clone())
            .expect("upload")
    };
    // Production geometry (the 35B config prints nv=32) plus the 27B's nv=48.
    for (nv, nk, hd) in [(32usize, 16usize, 128usize), (48, 16, 128)] {
        let val_dim = nv * hd;
        let conv_dim = (2 * nk + nv) * hd;
        let eps = 1e-6f32;
        let conv_v = lcg_signed(100, 2 * conv_dim, 0.3);
        let alpha_v = lcg_signed(200, 2 * nv, 0.4);
        let beta_v = lcg_signed(300, 2 * nv, 0.4);
        let conv = up(&conv_v);
        let alpha = up(&alpha_v);
        let beta = up(&beta_v);
        let dt_bias = up(&lcg_signed(400, nv, 0.3));
        let ssm_a = up(&lcg_signed(500, nv, 0.3));
        let zero_state = || up(&vec![0.0f32; nv * hd * hd]);

        // One 2-row window launch + the row-0 S snapshot.
        let s_win = zero_state();
        let acc_win = up(&vec![0.0f32; 2 * val_dim]);
        let s_out = up(&vec![0.0f32; nv * hd * hd]);
        dev.launch_kda_step_window_raw_into(
            grim_backend_rocm::as_rocm(conv.as_ref()).unwrap(),
            grim_backend_rocm::as_rocm(alpha.as_ref()).unwrap(),
            grim_backend_rocm::as_rocm(beta.as_ref()).unwrap(),
            grim_backend_rocm::as_rocm(dt_bias.as_ref()).unwrap(),
            grim_backend_rocm::as_rocm(ssm_a.as_ref()).unwrap(),
            grim_backend_rocm::as_rocm(s_win.as_ref()).unwrap(),
            grim_backend_rocm::as_rocm(acc_win.as_ref()).unwrap(),
            grim_backend_rocm::as_rocm(s_out.as_ref()).unwrap(),
            2,
            nv,
            nk,
            hd,
            eps,
        )
        .expect("window launch");

        // Two sequential single-row launches, capturing S after row 0.
        let s_ref = zero_state();
        let acc0 = up(&vec![0.0f32; val_dim]);
        let acc1 = up(&vec![0.0f32; val_dim]);
        // Row 1's reference inputs: the same buffers offset by one row. The
        // raw launcher takes no offset, so upload the row-1 slices.
        let conv1 = up(&conv_v[conv_dim..]);
        let alpha1 = up(&alpha_v[nv..]);
        let beta1 = up(&beta_v[nv..]);
        let conv_r = grim_backend_rocm::as_rocm(conv.as_ref()).unwrap();
        let alpha_r = grim_backend_rocm::as_rocm(alpha.as_ref()).unwrap();
        let beta_r = grim_backend_rocm::as_rocm(beta.as_ref()).unwrap();
        let conv1_r = grim_backend_rocm::as_rocm(conv1.as_ref()).unwrap();
        let alpha1_r = grim_backend_rocm::as_rocm(alpha1.as_ref()).unwrap();
        let beta1_r = grim_backend_rocm::as_rocm(beta1.as_ref()).unwrap();
        let dt_r = grim_backend_rocm::as_rocm(dt_bias.as_ref()).unwrap();
        let a_r = grim_backend_rocm::as_rocm(ssm_a.as_ref()).unwrap();
        let s_ref_r = grim_backend_rocm::as_rocm(s_ref.as_ref()).unwrap();
        dev.launch_kda_delta_rule_raw_into(
            conv_r,
            alpha_r,
            beta_r,
            dt_r,
            a_r,
            s_ref_r,
            grim_backend_rocm::as_rocm(acc0.as_ref()).unwrap(),
            nv,
            nk,
            hd,
            eps,
        )
        .expect("row 0");
        dev.synchronize();
        let s_mid = host(s_ref.as_ref());
        dev.launch_kda_delta_rule_raw_into(
            conv1_r,
            alpha1_r,
            beta1_r,
            dt_r,
            a_r,
            s_ref_r,
            grim_backend_rocm::as_rocm(acc1.as_ref()).unwrap(),
            nv,
            nk,
            hd,
            eps,
        )
        .expect("row 1");
        dev.synchronize();

        let win_acc = host(acc_win.as_ref());
        let a0 = host(acc0.as_ref());
        let a1 = host(acc1.as_ref());
        let out_s = host(s_out.as_ref());
        let win_s = host(s_win.as_ref());
        let ref_s = host(s_ref.as_ref());
        assert!(
            !bit_equal(&s_mid, &ref_s),
            "nv={nv}: fixture is vacuous - row 0 and row 1 left the same state"
        );
        assert!(
            bit_equal(&win_acc[..val_dim], &a0),
            "nv={nv}: acc row 0 != sequential"
        );
        assert!(
            bit_equal(&win_acc[val_dim..], &a1),
            "nv={nv}: acc row 1 != sequential"
        );
        assert!(
            bit_equal(&out_s, &s_mid),
            "nv={nv}: S snapshot is not the ROW-0 state"
        );
        assert!(bit_equal(&win_s, &ref_s), "nv={nv}: final S != sequential");
    }
}
