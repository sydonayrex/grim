//! Bitwise kernel parity for the Qwen4 MoE GhostRaven / GhostCrow arm.
//!
//! `GRIM_QWEN4_GHOST_RAVEN` (default ON) routes Qwen4's per-expert pointer-table
//! bank through `grim_ghost_raven_qwen4_{iq4nl,q3k}_q81_moe_grouped`; explicit
//! `0` routes the identical decode through the dot4 mirror kernels
//! `grim_dot4_qwen4_{iq4nl,q3k}_q81_moe_grouped`. `GRIM_QWEN4_PAIR=1` replaces
//! the two IQ4_NL gate/up launches with
//! `grim_ghost_crow_qwen4_iq4nl_pair_q81_moe_grouped` and exposes the packed
//! W4 group-32 `grim_ghost_crow_w4_g32_pair_nk_row8_f32` pair launcher.
//!
//! Every assertion is bitwise (`to_bits()`, no epsilon).
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --release \
//!     --test qwen4_ghost_kernel_parity -- --ignored --nocapture --test-threads=1

use grim_backend_rocm::device::util::take_gpu_test_lock_logged;
use grim_backend_rocm::{gpu_test_enabled, RocmDevice, RocmStorage};
use grim_tensor::dtype::{ArithType, DType, Storage};
use grim_tensor::error::Result;
use grim_tensor::Shape;

const QWEN4_GHOST_FMT_IQ4NL: i32 = 7;
const QWEN4_GHOST_FMT_Q3K: i32 = 3;
const QWEN4_KQ_FMT_IQ4NL: i32 = 8;
const QWEN4_KQ_FMT_Q3K: i32 = 9;

fn gpu_device() -> Option<RocmDevice> {
    if !gpu_test_enabled() {
        return None;
    }
    RocmDevice::try_new(0).ok()
}

fn lcg(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * 0.1);
    }
    out
}

fn f32_dt() -> DType {
    DType::F32
}

fn u32_dt() -> DType {
    DType {
        arith: ArithType::U32,
        storage: Storage::Native,
    }
}

fn u8_dt() -> DType {
    DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    }
}

fn dev_f32(dev: &RocmDevice, v: &[f32], shape: Vec<usize>) -> RocmStorage {
    RocmStorage::copy_from_host(v, &Shape::new(shape), f32_dt(), &dev.allocator_handle(), 0)
        .expect("upload f32")
}

fn dev_u32(dev: &RocmDevice, v: &[u32]) -> RocmStorage {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    RocmStorage::copy_from_host_raw_bytes(
        &bytes,
        &Shape::new(vec![v.len()]),
        u32_dt(),
        &dev.allocator_handle(),
        0,
    )
    .expect("upload u32")
}

fn dev_bytes(dev: &RocmDevice, v: &[u8]) -> RocmStorage {
    RocmStorage::copy_from_host_raw_bytes(
        v,
        &Shape::new(vec![v.len()]),
        u8_dt(),
        &dev.allocator_handle(),
        0,
    )
    .expect("upload bytes")
}

fn dev_zeros(dev: &RocmDevice, shape: Vec<usize>, dt: DType) -> RocmStorage {
    let elem_bytes = if dt == f32_dt() { 4 } else { 1 };
    let bytes = shape.iter().product::<usize>() * elem_bytes;
    dev_bytes(dev, &vec![0u8; bytes])
}

fn host_f32(st: &RocmStorage) -> Vec<f32> {
    let bytes = st.copy_to_host().expect("copy_to_host");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_bitwise(tag: &str, ghost: &[f32], dot4: &[f32]) {
    assert_eq!(ghost.len(), dot4.len(), "{tag}: length mismatch");
    let first = ghost
        .iter()
        .zip(dot4)
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits());
    assert!(
        first.is_none(),
        "{tag}: first bitwise mismatch at index {} ({:e} vs {:e}, bits {:08x} vs {:08x})",
        first.unwrap().0,
        first.unwrap().1 .0,
        first.unwrap().1 .1,
        first.unwrap().1 .0.to_bits(),
        first.unwrap().1 .1.to_bits()
    );
}

/// One pointer-table expert bank: `[n_experts]` device buffers of `n * row_bytes`
/// packed weights plus the `[n_experts]` u64 pointer table expected by the
/// Qwen4 grouped kernels.
struct Bank {
    /// Keeps the expert weight buffers alive for the pointer table.
    _blobs: Vec<RocmStorage>,
    ptrs: RocmStorage,
    row_bytes: usize,
}

fn make_bank(dev: &RocmDevice, n_experts: usize, n: usize, k: usize, iq4nl: bool, seed: u64) -> Bank {
    let mut blobs = Vec::with_capacity(n_experts);
    let mut words = Vec::with_capacity(n_experts * 2);
    let mut row_bytes = 0usize;
    for e in 0..n_experts {
        let mut blob = Vec::new();
        for row in 0..n {
            let w = lcg(
                seed.wrapping_add((e * 65537 + row * 257) as u64),
                k,
            );
            let packed = if iq4nl {
                grim_quant::quant_iq4nl(&w).expect("quant_iq4nl")
            } else {
                grim_quant::quant_q3k(&w).expect("quant_q3k")
            };
            if row == 0 {
                row_bytes = packed.len();
            }
            assert_eq!(packed.len(), row_bytes, "uniform packed row width");
            blob.extend_from_slice(&packed);
        }
        let st = dev_bytes(dev, &blob);
        let ptr = st.device_ptr_checked().expect("device ptr");
        words.push(ptr as u32);
        words.push((ptr >> 32) as u32);
        blobs.push(st);
    }
    Bank {
        _blobs: blobs,
        ptrs: dev_u32(dev, &words),
        row_bytes,
    }
}

#[test]
fn qwen4_ghost_kernel_symbols_registered() {
    assert!(grim_backend_rocm::kernels::ghost_raven::GHOST_RAVEN_KERNELS
        .contains(&"grim_ghost_raven_qwen4_iq4nl_q81_moe_grouped"));
    assert!(grim_backend_rocm::kernels::ghost_raven::GHOST_RAVEN_KERNELS
        .contains(&"grim_dot4_qwen4_iq4nl_q81_moe_grouped"));
    assert!(grim_backend_rocm::kernels::ghost_raven::GHOST_RAVEN_KERNELS
        .contains(&"grim_ghost_raven_qwen4_q3k_q81_moe_grouped"));
    assert!(grim_backend_rocm::kernels::ghost_raven::GHOST_RAVEN_KERNELS
        .contains(&"grim_dot4_qwen4_q3k_q81_moe_grouped"));
    assert!(grim_backend_rocm::kernels::ghost_crow::GHOST_CROW_KERNELS
        .contains(&"grim_ghost_crow_qwen4_iq4nl_pair_q81_moe_grouped"));
    assert!(grim_backend_rocm::kernels::ghost_crow::GHOST_CROW_KERNELS
        .contains(&"grim_ghost_crow_w4_g32_pair_nk_row8_f32"));
}

/// Core IQ4NL / Q3K parity check: gate/up (shared Q8_1 activation), fused
/// SiLU+Q8_1, and down projection. GhostRaven (default) vs dot4 mirror.
#[allow(clippy::too_many_arguments)]
fn grouped_parity(iq4nl: bool) -> Result<()> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (2048usize, 512usize, 2usize, 2usize, 4usize);
    let ghost_fmt = if iq4nl { QWEN4_GHOST_FMT_IQ4NL } else { QWEN4_GHOST_FMT_Q3K };
    let kq_fmt = if iq4nl { QWEN4_KQ_FMT_IQ4NL } else { QWEN4_KQ_FMT_Q3K };

    let gate = make_bank(&dev, n_exp, inter, hidden, iq4nl, 0x1234);
    let up = make_bank(&dev, n_exp, inter, hidden, iq4nl, 0x5678);
    let down = make_bank(&dev, n_exp, hidden, inter, iq4nl, 0x9abc);
    let (block_elems, block_bytes) = if iq4nl { (32usize, 18usize) } else { (256usize, 110usize) };
    assert_eq!(gate.row_bytes, (inter / block_elems) * block_bytes);
    assert_eq!(down.row_bytes, (hidden / block_elems) * block_bytes);

    let x = dev_f32(&dev, &lcg(7, rows * hidden), vec![rows, hidden]);
    let x_q81 = dev_zeros(&dev, vec![rows * (hidden / 32) * 36], u8_dt());
    dev.launch_quantize_q8_1(&x, &x_q81, rows, hidden)?;

    let exp = dev_u32(
        &dev,
        &[
            0u32, 1, 1, 0, // row 0
            1u32, 0, 0, 1, // row 1
            0u32, 0, 1, 1, // row 2
            1u32, 1, 0, 0, // row 3
        ],
    );

    let total_slots = rows * top_k;
    let out_shape = vec![total_slots, inter];
    let (g_ghost, g_dot4, u_ghost, u_dot4) = (
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
    );

    dev.launch_ghost_raven_qwen4_moe_grouped(
        ghost_fmt, &x_q81, &gate.ptrs, &exp, &g_ghost, rows, top_k, inter, hidden, true,
    )?;
    dev.launch_dot4_moe_grouped_batched(
        kq_fmt, &x_q81, &gate.ptrs, &exp, &g_dot4, rows, top_k, inter, hidden, true,
    )?;
    dev.launch_ghost_raven_qwen4_moe_grouped(
        ghost_fmt, &x_q81, &up.ptrs, &exp, &u_ghost, rows, top_k, inter, hidden, true,
    )?;
    dev.launch_dot4_moe_grouped_batched(
        kq_fmt, &x_q81, &up.ptrs, &exp, &u_dot4, rows, top_k, inter, hidden, true,
    )?;
    dev.synchronize();
    assert_bitwise("gate", &host_f32(&g_ghost), &host_f32(&g_dot4));
    assert_bitwise("up", &host_f32(&u_ghost), &host_f32(&u_dot4));

    let act_q81 = dev_zeros(&dev, vec![total_slots * (inter / 32) * 36], u8_dt());
    dev.launch_silu_mul_quantize_q8_1(&g_ghost, &u_ghost, &act_q81, total_slots, inter)?;

    let d_shape = vec![total_slots, hidden];
    let d_ghost = dev_zeros(&dev, d_shape.clone(), f32_dt());
    let d_dot4 = dev_zeros(&dev, d_shape, f32_dt());
    dev.launch_ghost_raven_qwen4_moe_grouped(
        ghost_fmt, &act_q81, &down.ptrs, &exp, &d_ghost, rows, top_k, hidden, inter, false,
    )?;
    dev.launch_dot4_moe_grouped_batched(
        kq_fmt, &act_q81, &down.ptrs, &exp, &d_dot4, rows, top_k, hidden, inter, false,
    )?;
    dev.synchronize();
    assert_bitwise("down", &host_f32(&d_ghost), &host_f32(&d_dot4));
    Ok(())
}

#[test]
#[ignore = "needs a ROCm GPU; run with GRIM_GPU_TEST=1 ... --ignored"]
fn ghost_raven_qwen4_moe_matches_dot4_iq4nl() -> Result<()> {
    grouped_parity(true)
}

#[test]
#[ignore = "needs a ROCm GPU; run with GRIM_GPU_TEST=1 ... --ignored"]
fn ghost_raven_qwen4_moe_matches_dot4_q3k() -> Result<()> {
    grouped_parity(false)
}

#[test]
#[ignore = "needs a ROCm GPU; run with GRIM_GPU_TEST=1 ... --ignored"]
fn ghost_crow_qwen4_pair_matches_separate_iq4nl() -> Result<()> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (2048usize, 512usize, 2usize, 2usize, 4usize);

    let gate = make_bank(&dev, n_exp, inter, hidden, true, 0x1234);
    let up = make_bank(&dev, n_exp, inter, hidden, true, 0x5678);
    let x = dev_f32(&dev, &lcg(7, rows * hidden), vec![rows, hidden]);
    let x_q81 = dev_zeros(&dev, vec![rows * (hidden / 32) * 36], u8_dt());
    dev.launch_quantize_q8_1(&x, &x_q81, rows, hidden)?;
    let exp = dev_u32(
        &dev,
        &[0u32, 1, 1, 0, 1, 0, 0, 1],
    );

    let total_slots = rows * top_k;
    let out_shape = vec![total_slots, inter];
    let (g_pair, u_pair, g_sep, u_sep) = (
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
    );
    temp_env::with_var("GRIM_QWEN4_PAIR", Some("1"), || -> Result<()> {
        dev.launch_ghost_crow_qwen4_gate_up_pair(
            QWEN4_GHOST_FMT_IQ4NL,
            &x_q81,
            &gate.ptrs,
            &up.ptrs,
            &exp,
            &g_pair,
            &u_pair,
            rows,
            top_k,
            inter,
            hidden,
            true,
        )?;
        Ok(())
    })?;
    dev.launch_ghost_raven_qwen4_moe_grouped(
        QWEN4_GHOST_FMT_IQ4NL, &x_q81, &gate.ptrs, &exp, &g_sep, rows, top_k, inter, hidden, true,
    )?;
    dev.launch_ghost_raven_qwen4_moe_grouped(
        QWEN4_GHOST_FMT_IQ4NL, &x_q81, &up.ptrs, &exp, &u_sep, rows, top_k, inter, hidden, true,
    )?;
    dev.synchronize();
    assert_bitwise("gate (paired)", &host_f32(&g_pair), &host_f32(&g_sep));
    assert_bitwise("up (paired)", &host_f32(&u_pair), &host_f32(&u_sep));
    Ok(())
}

/// Bitwise host oracle for `grim_ghost_crow_w4_g32_pair_nk_row8_f32`:
/// each `u32` holds 8 nibbles `(q - 8) * group_scale`, FMA'd into the row
/// accumulators in the kernel's exact block/lane/reduction order.
fn w4_g32_pair_oracle(a: &[f32], qg: &[u32], qu: &[u32], sg: &[f32], su: &[f32], m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let k_u32 = k >> 3;
    let n_grp = k >> 5;
    let mut og = vec![0.0f32; m * n];
    let mut ou = vec![0.0f32; m * n];
    for col in 0..n {
        let mut acc_g = [0.0f32; 32];
        let mut acc_u = [0.0f32; 32];
        for lane in 0..32usize {
            let mut u = lane;
            while u < k_u32 {
                let wg = qg[col * k_u32 + u];
                let wu = qu[col * k_u32 + u];
                let gidx = u >> 2;
                let d_g = sg[col * n_grp + gidx];
                let d_u = su[col * n_grp + gidx];
                let i0 = u << 3;
                let mut gv = [0.0f32; 8];
                let mut uv = [0.0f32; 8];
                for t in 0..8 {
                    gv[t] = ((wg >> (t * 4)) & 0x0F) as f32 - 8.0f32;
                    uv[t] = ((wu >> (t * 4)) & 0x0F) as f32 - 8.0f32;
                    gv[t] *= d_g;
                    uv[t] *= d_u;
                }
                for r in 0..m.min(8) {
                    let ar = &a[r * k + i0..r * k + i0 + 8];
                    for t in 0..8 {
                        acc_g[lane] = ar[t].mul_add(gv[t], acc_g[lane]);
                        acc_u[lane] = ar[t].mul_add(uv[t], acc_u[lane]);
                    }
                }
                u += 32;
            }
            for off in [16usize, 8, 4, 2, 1] {
                if lane + off < 32 {
                    acc_g[lane] += acc_g[lane + off];
                    acc_u[lane] += acc_u[lane + off];
                }
            }
        }
        for r in 0..m.min(8) {
            og[r * n + col] = acc_g[0];
            ou[r * n + col] = acc_u[0];
        }
    }
    (og, ou)
}

#[test]
#[ignore = "needs a ROCm GPU; run with GRIM_GPU_TEST=1 ... --ignored"]
fn ghost_crow_w4_g32_pair_matches_host_oracle() -> Result<()> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let _lock = take_gpu_test_lock_logged();
    let (m, k, n) = (4usize, 256usize, 64usize);
    let a = lcg(11, m * k);
    let qg: Vec<u32> = (0..n * (k / 8))
        .map(|i| ((i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 32) as u32)
        .collect();
    let qu: Vec<u32> = (0..n * (k / 8))
        .map(|i| ((i as u64).wrapping_mul(0xbf58476d1ce4e5b9) >> 32) as u32)
        .collect();
    let sg = lcg(21, n * (k / 32));
    let su = lcg(31, n * (k / 32));

    let a_dev = dev_f32(&dev, &a, vec![m, k]);
    let qg_dev = dev_u32(&dev, &qg);
    let qu_dev = dev_u32(&dev, &qu);
    let sg_dev = dev_f32(&dev, &sg, vec![n * (k / 32)]);
    let su_dev = dev_f32(&dev, &su, vec![n * (k / 32)]);
    let og_dev = dev_zeros(&dev, vec![m, n], f32_dt());
    let ou_dev = dev_zeros(&dev, vec![m, n], f32_dt());

    temp_env::with_var("GRIM_QWEN4_PAIR", Some("1"), || -> Result<()> {
        dev.launch_ghost_crow_qwen4_w4_g32_pair(
            &a_dev, &qg_dev, &qu_dev, &sg_dev, &su_dev, &og_dev, &ou_dev, m, k, n,
        )
    })?;
    dev.synchronize();
    let (og_ref, ou_ref) = w4_g32_pair_oracle(&a, &qg, &qu, &sg, &su, m, k, n);
    assert_bitwise("w4_g32 gate", &host_f32(&og_dev), &og_ref);
    assert_bitwise("w4_g32 up", &host_f32(&ou_dev), &ou_ref);
    Ok(())
}
