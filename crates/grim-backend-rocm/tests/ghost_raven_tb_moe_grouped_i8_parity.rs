//! GPU parity test comparing the expert-grouped int8 `grim_sdot4` trellis MoE
//! pipeline (`rot_t_tb_i8` + `tb_group_slots` + `tb_moe_grouped_i8_dot4`)
//! against the existing `f32` `neutrino_rot_t` + `tb_moe_grouped` across
//! all 5 trellis rates (`4..=8`), `gu`/`dn` shapes, `seq=1`, `seq=4` (duplicates),
//! and `seq=12` (`> 8` slots hitting the same expert to test chunking).
//!
//! RUN: GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 cargo test -p grim-backend-rocm \
//!      --features rocm --test ghost_raven_tb_moe_grouped_i8_parity -- --nocapture

use grim_backend_rocm::kernels::ghost_raven::{
    launch_ghost_raven_neutrino_rot_t_on_stream,
    launch_ghost_raven_neutrino_rot_t_tb_i8_on_stream,
    launch_ghost_raven_tb_group_slots_on_stream,
    launch_ghost_raven_tb_moe_grouped_i8_dot4_on_stream,
    launch_ghost_raven_tb_moe_grouped_on_stream,
};
use grim_backend_rocm::{RocmDevice, RocmStorage};
use grim_tensor::{DType, Shape};

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}

fn words_per_tile(rate: i32) -> usize {
    match rate {
        4 => 18,
        5 => 23,
        6 => 27,
        7 => 32,
        8 => 36,
        _ => panic!("bad rate"),
    }
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn test_ghost_raven_tb_moe_grouped_i8_parity() {
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let mut seed = 0x1357_2468u32;
    let mut next_u32 = || -> u32 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };

    // Build a 1024-entry int8x4 trellis codebook with values in [-100, 100].
    let mut codebook: Vec<u32> = Vec::with_capacity(1024);
    for _ in 0..1024 {
        let mut w = 0u32;
        for b in 0..4 {
            let v = ((next_u32() % 201) as i32 - 100) as i8 as u8;
            w |= (v as u32) << (b * 8);
        }
        codebook.push(w);
    }
    let cb_f32: Vec<f32> = codebook.iter().map(|&w| f32::from_bits(w)).collect();
    let cb_dev = RocmStorage::copy_from_host(
        &cb_f32,
        &Shape::new(vec![1024]),
        DType::F32,
        &dev.allocator_handle(),
        dev.ordinal(),
    )
    .expect("upload codebook");

    // 5 experts, one for each rate 4..=8; 128 output rows per expert.
    let n_exp = 5usize;
    let rows = 128usize;
    let k_top = 8usize;

    for (side_name, cols, q_dim, a_per_token) in [
        ("gu", 2304usize, 9usize, 1i32),
        ("dn", 1152usize, 9usize, 0i32),
    ] {
        let tiles_per_row = cols / 576;
        let row_groups = rows / 32;
        let mut tb_data: Vec<u32> = Vec::new();
        let mut tb_index: Vec<i32> = Vec::new();
        let mut tb_scale: Vec<f32> = Vec::new();

        for r_rate in 4..=8i32 {
            let wpt = words_per_tile(r_rate);
            tb_index.push(tb_data.len() as i32);
            tb_index.push(r_rate);
            let n_words = row_groups * 32 * tiles_per_row * wpt;
            for _ in 0..n_words {
                tb_data.push(next_u32());
            }
            for _ in 0..rows {
                tb_scale.push((0.005 + ((next_u32() % 100) as f32) * 0.0002) / 36.0);
            }
        }

        // Build deterministic sign vector and orthogonal-ish Q matrix (identity + small noise).
        let rot_sign: Vec<f32> = (0..cols)
            .map(|_| if (next_u32() & 1) == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut rot_q = vec![0.0f32; q_dim * q_dim];
        for i in 0..q_dim {
            rot_q[i * q_dim + i] = 1.0;
        }
        // Apply a couple of Givens rotations so Q is non-trivial and orthogonal.
        for (a, b, theta) in [(0, 1, 0.37f32), (2, 5, -0.52f32), (4, 8, 0.81f32)] {
            if a < q_dim && b < q_dim {
                let (s, c) = theta.sin_cos();
                for col in 0..q_dim {
                    let va = rot_q[a * q_dim + col];
                    let vb = rot_q[b * q_dim + col];
                    rot_q[a * q_dim + col] = c * va - s * vb;
                    rot_q[b * q_dim + col] = s * va + c * vb;
                }
            }
        }

        let tb_data_f32: Vec<f32> = tb_data.iter().map(|&w| f32::from_bits(w)).collect();
        let tb_idx_f32: Vec<f32> = tb_index.iter().map(|&w| f32::from_bits(w as u32)).collect();
        let tb_data_dev = RocmStorage::copy_from_host(&tb_data_f32, &Shape::new(vec![tb_data_f32.len()]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
        let tb_idx_dev = RocmStorage::copy_from_host(&tb_idx_f32, &Shape::new(vec![tb_idx_f32.len()]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
        let tb_sc_dev = RocmStorage::copy_from_host(&tb_scale, &Shape::new(vec![tb_scale.len()]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
        let rs_dev = RocmStorage::copy_from_host(&rot_sign, &Shape::new(vec![cols]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
        let rq_dev = RocmStorage::copy_from_host(&rot_q, &Shape::new(vec![q_dim * q_dim]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

        for seq in [1usize, 4usize, 12usize] {
            let total_k = seq * k_top;
            let n_x_rows = if a_per_token == 1 { seq } else { total_k };
            let repeat_k = if a_per_token == 1 { k_top } else { 1 };

            let x: Vec<f32> = (0..n_x_rows * cols)
                .map(|_| ((next_u32() % 2000) as f32 - 1000.0) * 0.002)
                .collect();
            let x_dev = RocmStorage::copy_from_host(&x, &Shape::new(vec![n_x_rows, cols]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

            // Force duplicates across tokens (and >8 hits on expert 2 when seq=12).
            let mut expert_ids: Vec<u32> = Vec::with_capacity(total_k);
            for s in 0..seq {
                for k in 0..k_top {
                    let e = if seq == 12 && k < 2 {
                        2u32 // 24 hits -> 3 full chunks of 8
                    } else {
                        ((s * 3 + k) % n_exp) as u32
                    };
                    expert_ids.push(e);
                }
            }
            let eid_f32: Vec<f32> = expert_ids.iter().map(|&w| f32::from_bits(w)).collect();
            let eid_dev = RocmStorage::copy_from_host(&eid_f32, &Shape::new(vec![total_k]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

            // 1. Reference f32 pipeline
            let a_rot_ref = RocmStorage::copy_from_host(&vec![0.0f32; total_k * cols], &Shape::new(vec![total_k, cols]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            let out_ref_dev = RocmStorage::copy_from_host(&vec![0.0f32; total_k * rows], &Shape::new(vec![total_k, rows]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            launch_ghost_raven_neutrino_rot_t_on_stream(
                &dev,
                x_dev.device_ptr_u64().unwrap(),
                rs_dev.device_ptr_u64().unwrap(),
                rq_dev.device_ptr_u64().unwrap(),
                a_rot_ref.device_ptr_u64().unwrap(),
                n_x_rows as i32,
                cols as i32,
                q_dim as i32,
                repeat_k as i32,
                std::ptr::null_mut(),
            )
            .expect("ref rot_t");
            launch_ghost_raven_tb_moe_grouped_on_stream(
                &dev,
                a_rot_ref.device_ptr_u64().unwrap(),
                tb_data_dev.device_ptr_u64().unwrap(),
                tb_idx_dev.device_ptr_u64().unwrap(),
                tb_sc_dev.device_ptr_u64().unwrap(),
                cb_dev.device_ptr_u64().unwrap(),
                eid_dev.device_ptr_u64().unwrap(),
                out_ref_dev.device_ptr_u64().unwrap(),
                total_k as i32,
                rows as i32,
                cols as i32,
                std::ptr::null_mut(),
            )
            .expect("ref tb_moe");

            // 2. New expert-grouped i8_dot4 pipeline
            let ge_dev = RocmStorage::copy_from_host(&vec![0.0f32; total_k], &Shape::new(vec![total_k]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            let gc_dev = RocmStorage::copy_from_host(&vec![0.0f32; total_k], &Shape::new(vec![total_k]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            let gs_dev = RocmStorage::copy_from_host(&vec![0.0f32; total_k * 8], &Shape::new(vec![total_k * 8]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            let gn_dev = RocmStorage::copy_from_host(&[0.0f32], &Shape::new(vec![1]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

            let i8_words = (n_x_rows * cols) / 4;
            let a_i8_dev = RocmStorage::copy_from_host(&vec![0.0f32; i8_words], &Shape::new(vec![i8_words]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            let a_sc_dev = RocmStorage::copy_from_host(&vec![0.0f32; n_x_rows * tiles_per_row], &Shape::new(vec![n_x_rows * tiles_per_row]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            let out_i8_dev = RocmStorage::copy_from_host(&vec![0.0f32; total_k * rows], &Shape::new(vec![total_k, rows]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

            launch_ghost_raven_tb_group_slots_on_stream(
                &dev,
                eid_dev.device_ptr_u64().unwrap(),
                ge_dev.device_ptr_u64().unwrap(),
                gc_dev.device_ptr_u64().unwrap(),
                gs_dev.device_ptr_u64().unwrap(),
                gn_dev.device_ptr_u64().unwrap(),
                total_k as i32,
                n_exp as i32,
                std::ptr::null_mut(),
            )
            .expect("tb_group_slots");
            launch_ghost_raven_neutrino_rot_t_tb_i8_on_stream(
                &dev,
                x_dev.device_ptr_u64().unwrap(),
                rs_dev.device_ptr_u64().unwrap(),
                rq_dev.device_ptr_u64().unwrap(),
                a_i8_dev.device_ptr_u64().unwrap(),
                a_sc_dev.device_ptr_u64().unwrap(),
                n_x_rows as i32,
                cols as i32,
                q_dim as i32,
                std::ptr::null_mut(),
            )
            .expect("rot_t_tb_i8");
            launch_ghost_raven_tb_moe_grouped_i8_dot4_on_stream(
                &dev,
                a_i8_dev.device_ptr_u64().unwrap(),
                a_sc_dev.device_ptr_u64().unwrap(),
                tb_data_dev.device_ptr_u64().unwrap(),
                tb_idx_dev.device_ptr_u64().unwrap(),
                tb_sc_dev.device_ptr_u64().unwrap(),
                cb_dev.device_ptr_u64().unwrap(),
                ge_dev.device_ptr_u64().unwrap(),
                gc_dev.device_ptr_u64().unwrap(),
                gs_dev.device_ptr_u64().unwrap(),
                gn_dev.device_ptr_u64().unwrap(),
                out_i8_dev.device_ptr_u64().unwrap(),
                k_top as i32,
                total_k as i32,
                rows as i32,
                cols as i32,
                a_per_token,
                std::ptr::null_mut(),
            )
            .expect("tb_moe_grouped_i8_dot4");
            let out_r4fast_dev = RocmStorage::copy_from_host(&vec![0.0f32; total_k * rows], &Shape::new(vec![total_k, rows]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_r4fast_on_stream(
                &dev,
                a_i8_dev.device_ptr_u64().unwrap(),
                a_sc_dev.device_ptr_u64().unwrap(),
                tb_data_dev.device_ptr_u64().unwrap(),
                tb_idx_dev.device_ptr_u64().unwrap(),
                tb_sc_dev.device_ptr_u64().unwrap(),
                cb_dev.device_ptr_u64().unwrap(),
                ge_dev.device_ptr_u64().unwrap(),
                gc_dev.device_ptr_u64().unwrap(),
                gs_dev.device_ptr_u64().unwrap(),
                gn_dev.device_ptr_u64().unwrap(),
                out_r4fast_dev.device_ptr_u64().unwrap(),
                k_top as i32,
                total_k as i32,
                rows as i32,
                cols as i32,
                a_per_token,
                std::ptr::null_mut(),
            )
            .expect("tb_moe_grouped_i8_dot4_r4fast");
            dev.synchronize();
            let got_i8_chk = out_i8_dev
                .copy_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>();
            let got_r4_chk = out_r4fast_dev
                .copy_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>();
            let max_r4_diff = got_i8_chk
                .iter()
                .zip(&got_r4_chk)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[tb_moe_r4fast] a_per_token={a_per_token} seq={seq}: max_abs_vs_i8={max_r4_diff:.3e}");
            assert!(
                max_r4_diff == 0.0,
                "r4fast must be bitwise equal to i8_dot4: max_diff={max_r4_diff:.3e}"
            );

            let out_ar_dev = RocmStorage::copy_from_host(&vec![0.0f32; total_k * rows], &Shape::new(vec![total_k, rows]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_allrates_on_stream(
                &dev,
                a_i8_dev.device_ptr_u64().unwrap(),
                a_sc_dev.device_ptr_u64().unwrap(),
                tb_data_dev.device_ptr_u64().unwrap(),
                tb_idx_dev.device_ptr_u64().unwrap(),
                tb_sc_dev.device_ptr_u64().unwrap(),
                cb_dev.device_ptr_u64().unwrap(),
                ge_dev.device_ptr_u64().unwrap(),
                gc_dev.device_ptr_u64().unwrap(),
                gs_dev.device_ptr_u64().unwrap(),
                gn_dev.device_ptr_u64().unwrap(),
                out_ar_dev.device_ptr_u64().unwrap(),
                k_top as i32,
                total_k as i32,
                rows as i32,
                cols as i32,
                a_per_token,
                std::ptr::null_mut(),
            )
            .expect("tb_moe_grouped_i8_dot4_allrates");
            dev.synchronize();
            let got_ar_chk = out_ar_dev
                .copy_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>();
            let max_ar_diff = got_i8_chk
                .iter()
                .zip(&got_ar_chk)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[tb_moe_allrates] a_per_token={a_per_token} seq={seq}: max_abs_vs_i8={max_ar_diff:.3e}");
            assert!(
                max_ar_diff == 0.0,
                "allrates must be bitwise equal to i8_dot4: max_diff={max_ar_diff:.3e}"
            );

            // S2 parity check: splittile vs allrates/i8_dot4
            let out_st_dev = RocmStorage::copy_from_host(&vec![0.0f32; total_k * rows], &Shape::new(vec![total_k, rows]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
            grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_tb_moe_grouped_i8_dot4_wg256_splittile_on_stream(
                &dev,
                a_i8_dev.device_ptr_u64().unwrap(),
                a_sc_dev.device_ptr_u64().unwrap(),
                tb_data_dev.device_ptr_u64().unwrap(),
                tb_idx_dev.device_ptr_u64().unwrap(),
                tb_sc_dev.device_ptr_u64().unwrap(),
                cb_dev.device_ptr_u64().unwrap(),
                ge_dev.device_ptr_u64().unwrap(),
                gc_dev.device_ptr_u64().unwrap(),
                gs_dev.device_ptr_u64().unwrap(),
                gn_dev.device_ptr_u64().unwrap(),
                out_st_dev.device_ptr_u64().unwrap(),
                k_top as i32,
                total_k as i32,
                rows as i32,
                cols as i32,
                a_per_token,
                std::ptr::null_mut(),
            )
            .expect("tb_moe_grouped_i8_dot4_wg256_splittile");
            dev.synchronize();
            let got_st_chk = out_st_dev
                .copy_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>();
            let max_st_diff = got_i8_chk
                .iter()
                .zip(&got_st_chk)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[tb_moe_splittile] a_per_token={a_per_token} seq={seq} (rows={rows} cols={cols} total_k={total_k}): max_abs_vs_i8={max_st_diff:.3e}");
            assert!(
                max_st_diff < 1e-5,
                "splittile mismatch vs i8_dot4: max_diff={max_st_diff:.3e}"
            );

            let y_ref = bytes_to_f32_vec(&out_ref_dev.copy_to_host().unwrap());
            let y_i8 = bytes_to_f32_vec(&out_i8_dev.copy_to_host().unwrap());

            let max_ref = y_ref.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
            let mut max_abs = 0.0f32;
            let mut worst_k = 0usize;
            for k in 0..total_k {
                let mut k_abs = 0.0f32;
                let mut k_ref = 0.0f32;
                for r in 0..rows {
                    let a = y_ref[k * rows + r];
                    let b = y_i8[k * rows + r];
                    let d = (a - b).abs();
                    if d > k_abs { k_abs = d; }
                    if a.abs() > k_ref { k_ref = a.abs(); }
                    if d > max_abs { max_abs = d; worst_k = k; }
                }
                if seq == 1 {
                    eprintln!("  slot k={k} e={} rate={}: k_abs={k_abs:.4e} k_ref={k_ref:.4e} y_ref0={:.4e} y_i80={:.4e}",
                        expert_ids[k], tb_index[expert_ids[k] as usize * 2 + 1],
                        y_ref[k * rows], y_i8[k * rows]);
                }
            }
            let rel = max_abs / max_ref;
            eprintln!("tb_moe_i8 {side_name} seq={seq} (total_k={total_k}): max_abs={max_abs:.4e} (worst_k={worst_k}) max_ref={max_ref:.4e} rel_to_peak={rel:.4e}");
            assert!(
                rel < 0.02,
                "FAIL {side_name} seq={seq}: max_abs={max_abs:.4e} max_ref={max_ref:.4e} rel={rel:.4e}"
            );
        }
    }
}

/// Exact CPU implementation of `decode_words` from `convert_neutrino2_to_gguf.py`:
/// ```python
/// end = (np.arange(STEPS) + 1) * rate + 16 * (rate & 1)
/// k = (end - 1) // 32
/// m = (((v[:, k - 1] << 32) | v[:, k]) >> (32 * (k + 1) - end)) & 0xFFFF
/// ```
fn cpu_decode_tile_weights(v: &[u32], rate: usize, codebook: &[u32]) -> [f32; 576] {
    let wpt = v.len();
    let mut out = [0.0f32; 576];
    let is_odd = rate & 1;
    for step in 0..144usize {
        let end = (step + 1) * rate + 16 * is_odd;
        let k = (end - 1) / 32;
        let k_prev = if k == 0 { wpt - 1 } else { k - 1 };
        let shift = 32 * (k + 1) - end;
        let win = ((v[k_prev] as u64) << 32) | (v[k] as u64);
        let mut m = ((win >> shift) & 0xFFFF) as u16;
        m ^= m >> 8;
        m = m.wrapping_mul(0x88B5);
        m ^= m >> 7;
        m = m.wrapping_mul(0xDB2D);
        m ^= m >> 9;
        let packed = codebook[(m & 1023) as usize];
        let rot = ((m >> 14) & 3) as usize;
        let signs = (m >> 10) & 0x0F;
        for i in 0..4usize {
            let lane_b = (i + rot) & 3;
            let raw = ((packed >> (lane_b * 8)) & 0xFF) as u8 as i8 as f32;
            out[step * 4 + i] = if ((signs >> i) & 1) != 0 { -raw } else { raw };
        }
    }
    out
}

#[test]
fn test_ghost_raven_tb_moe_vs_python_decode_words() {
    let Some(dev) = gpu_device() else { return };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let mut seed = 0xDECA_FBADu32;
    let mut next_u32 = || -> u32 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };

    let mut codebook: Vec<u32> = Vec::with_capacity(1024);
    for _ in 0..1024 {
        let mut w = 0u32;
        for b in 0..4 {
            let v = ((next_u32() % 201) as i32 - 100) as i8 as u8;
            w |= (v as u32) << (b * 8);
        }
        codebook.push(w);
    }
    let cb_f32: Vec<f32> = codebook.iter().map(|&w| f32::from_bits(w)).collect();
    let cb_dev = RocmStorage::copy_from_host(&cb_f32, &Shape::new(vec![1024]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

    // 5 experts, one per rate 4..=8; 64 rows, 576 cols (1 tile per row).
    let rows = 64usize;
    let cols = 576usize;
    let n_exp = 5usize;
    let mut tb_data: Vec<u32> = Vec::new();
    let mut tb_index: Vec<i32> = Vec::new();
    let mut tb_scale: Vec<f32> = Vec::new();

    for r_rate in 4..=8usize {
        let wpt = words_per_tile(r_rate as i32);
        tb_index.push(tb_data.len() as i32);
        tb_index.push(r_rate as i32);
        let base_len = tb_data.len();
        for _ in 0..(rows * wpt) {
            tb_data.push(next_u32());
        }
        // Odd rates repeat last 16 bits of tile in high half of word 0 (exact converter invariant).
        if (r_rate & 1) != 0 {
            for rg in 0..(rows / 32) {
                for rig in 0..32 {
                    let w_last = tb_data[base_len + rg * 32 * wpt + (wpt - 1) * 32 + rig];
                    let w0_idx = base_len + rg * 32 * wpt + rig;
                    tb_data[w0_idx] = (tb_data[w0_idx] & 0x0000_FFFF) | ((w_last & 0x0000_FFFF) << 16);
                }
            }
        }
        for _ in 0..rows {
            tb_scale.push((0.01 + ((next_u32() % 50) as f32) * 0.001) / 36.0);
        }
    }

    let x_rot: Vec<f32> = (0..n_exp * cols)
        .map(|_| ((next_u32() % 2000) as f32 - 1000.0) * 0.002)
        .collect();
    let expert_ids: Vec<u32> = (0..n_exp as u32).collect();

    // CPU reference via exact `decode_words` formula
    let mut y_cpu = vec![0.0f32; n_exp * rows];
    for e in 0..n_exp {
        let off = tb_index[e * 2] as usize;
        let rate = tb_index[e * 2 + 1] as usize;
        let wpt = words_per_tile(rate as i32);
        for r in 0..rows {
            let rg = r / 32;
            let rig = r % 32;
            let mut tile_words = Vec::with_capacity(wpt);
            for w in 0..wpt {
                tile_words.push(tb_data[off + rg * 32 * wpt + w * 32 + rig]);
            }
            let w_dec = cpu_decode_tile_weights(&tile_words, rate, &codebook);
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += w_dec[c] * x_rot[e * cols + c];
            }
            y_cpu[e * rows + r] = acc * tb_scale[e * rows + r];
        }
    }

    let tb_data_f32: Vec<f32> = tb_data.iter().map(|&w| f32::from_bits(w)).collect();
    let tb_idx_f32: Vec<f32> = tb_index.iter().map(|&w| f32::from_bits(w as u32)).collect();
    let eid_f32: Vec<f32> = expert_ids.iter().map(|&w| f32::from_bits(w)).collect();
    let tb_data_dev = RocmStorage::copy_from_host(&tb_data_f32, &Shape::new(vec![tb_data_f32.len()]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let tb_idx_dev = RocmStorage::copy_from_host(&tb_idx_f32, &Shape::new(vec![tb_idx_f32.len()]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let tb_sc_dev = RocmStorage::copy_from_host(&tb_scale, &Shape::new(vec![tb_scale.len()]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let x_dev = RocmStorage::copy_from_host(&x_rot, &Shape::new(vec![n_exp, cols]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let eid_dev = RocmStorage::copy_from_host(&eid_f32, &Shape::new(vec![n_exp]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let out_f32_dev = RocmStorage::copy_from_host(&vec![0.0f32; n_exp * rows], &Shape::new(vec![n_exp, rows]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

    launch_ghost_raven_tb_moe_grouped_on_stream(
        &dev,
        x_dev.device_ptr_u64().unwrap(),
        tb_data_dev.device_ptr_u64().unwrap(),
        tb_idx_dev.device_ptr_u64().unwrap(),
        tb_sc_dev.device_ptr_u64().unwrap(),
        cb_dev.device_ptr_u64().unwrap(),
        eid_dev.device_ptr_u64().unwrap(),
        out_f32_dev.device_ptr_u64().unwrap(),
        n_exp as i32,
        rows as i32,
        cols as i32,
        std::ptr::null_mut(),
    )
    .expect("f32 tb_moe");
    dev.synchronize();

    let y_gpu = bytes_to_f32_vec(&out_f32_dev.copy_to_host().unwrap());
    for e in 0..n_exp {
        let rate = tb_index[e * 2 + 1];
        let mut max_abs = 0.0f32;
        for r in 0..rows {
            let d = (y_gpu[e * rows + r] - y_cpu[e * rows + r]).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
        eprintln!("decode_words exact parity rate={rate}: max_abs={max_abs:.4e}");
        assert!(max_abs < 1e-4, "MISMATCH vs decode_words on rate={rate}: max_abs={max_abs:.4e}");
    }
}

#[test]
fn test_swiglu_rot_t_tb_i8_parity() {
    let dev = RocmDevice::shared(0);
    let n_rows = 24usize;
    let cols = 1152usize;
    let q_dim = 9usize;
    let n_tiles = cols / 576;
    let gate_cap = 30.0f32;
    let up_cap = 30.0f32;
    let mut seed = 0xC1_C2_C3_C4u64;
    let mut rand_f32 = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 33) as u32) as f32 / (u32::MAX as f32) * 2.0 - 1.0) * 4.0
    };
    let gu: Vec<f32> = (0..n_rows * 2 * cols).map(|_| rand_f32()).collect();
    let rs: Vec<f32> = (0..cols).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let mut rq = vec![0.0f32; q_dim * q_dim];
    for i in 0..q_dim {
        rq[i * q_dim + i] = 1.0;
    }
    let gu_dev = RocmStorage::copy_from_host(&gu, &Shape::new(vec![n_rows, 2 * cols]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let rs_dev = RocmStorage::copy_from_host(&rs, &Shape::new(vec![cols]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let rq_dev = RocmStorage::copy_from_host(&rq, &Shape::new(vec![q_dim, q_dim]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();

    // Reference: separate inkling2_moe_swiglu_softcap + rot_t_tb_i8
    let (h_ref, _) = dev
        .inkling2_moe_swiglu_softcap(&gu_dev, n_rows, cols, 1.0, gate_cap, up_cap, false)
        .expect("ref swiglu");
    let i8_words = (n_rows * cols) / 4;
    let ref_i8 = RocmStorage::alloc_gpu(&Shape::new(vec![i8_words]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let ref_sc = RocmStorage::alloc_gpu(&Shape::new(vec![n_rows * n_tiles]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    launch_ghost_raven_neutrino_rot_t_tb_i8_on_stream(
        &dev,
        h_ref.device_ptr().unwrap(),
        rs_dev.device_ptr_u64().unwrap(),
        rq_dev.device_ptr_u64().unwrap(),
        ref_i8.device_ptr_u64().unwrap(),
        ref_sc.device_ptr_u64().unwrap(),
        n_rows as i32,
        cols as i32,
        q_dim as i32,
        std::ptr::null_mut(),
    )
    .expect("ref rot_t_tb_i8");

    // Fused
    let fuse_i8 = RocmStorage::alloc_gpu(&Shape::new(vec![i8_words]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    let fuse_sc = RocmStorage::alloc_gpu(&Shape::new(vec![n_rows * n_tiles]), DType::F32, &dev.allocator_handle(), dev.ordinal()).unwrap();
    grim_backend_rocm::kernels::ghost_raven::launch_ghost_raven_neutrino_swiglu_rot_t_tb_i8_on_stream(
        &dev,
        gu_dev.device_ptr_u64().unwrap(),
        rs_dev.device_ptr_u64().unwrap(),
        rq_dev.device_ptr_u64().unwrap(),
        fuse_i8.device_ptr_u64().unwrap(),
        fuse_sc.device_ptr_u64().unwrap(),
        n_rows as i32,
        gate_cap,
        up_cap,
        cols as i32,
        q_dim as i32,
        std::ptr::null_mut(),
    )
    .expect("fused swiglu_rot_t_tb_i8");
    dev.synchronize();

    let r_i8 = ref_i8.copy_to_host().unwrap();
    let f_i8 = fuse_i8.copy_to_host().unwrap();
    let r_sc = bytes_to_f32_vec(&ref_sc.copy_to_host().unwrap());
    let f_sc = bytes_to_f32_vec(&fuse_sc.copy_to_host().unwrap());
    let max_sc = r_sc.iter().zip(&f_sc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_q = r_i8.iter().zip(&f_i8).map(|(&a, &b)| ((a as i8 as i32) - (b as i8 as i32)).abs()).max().unwrap_or(0);
    eprintln!("[swiglu_rot_t_tb_i8] max_sc_diff={max_sc:.3e} max_i8_diff={max_q}");
    assert!(max_sc <= 1e-5, "scale diff too large: {max_sc}");
    assert!(max_q <= 1, "i8 diff too large: {max_q}");
}
