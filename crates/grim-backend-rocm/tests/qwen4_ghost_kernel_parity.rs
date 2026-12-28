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
/// Qwen4 grouped kernels. Host bytes are retained for the independent dequant
/// oracle so it reads the exact packed rows the pointer table addresses.
struct Bank {
    /// Keeps the expert weight buffers alive for the pointer table.
    _blobs: Vec<RocmStorage>,
    /// Packed expert rows `[expert][row * row_bytes .. (row + 1) * row_bytes]`.
    blobs_host: Vec<Vec<u8>>,
    ptrs: RocmStorage,
    row_bytes: usize,
}

fn make_bank(dev: &RocmDevice, n_experts: usize, n: usize, k: usize, iq4nl: bool, seed: u64) -> Bank {
    let mut blobs = Vec::with_capacity(n_experts);
    let mut blobs_host = Vec::with_capacity(n_experts);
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
        blobs_host.push(blob);
    }
    Bank {
        _blobs: blobs,
        blobs_host,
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
    // gate/up pack rows of `hidden` weights; down packs rows of `inter` weights.
    assert_eq!(gate.row_bytes, (hidden / block_elems) * block_bytes);
    assert_eq!(down.row_bytes, (inter / block_elems) * block_bytes);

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
        // One accumulator per output row r (kernel keeps `acc_g[8]` / `acc_u[8]`).
        let mut acc_g = [[0.0f32; 32]; 8];
        let mut acc_u = [[0.0f32; 32]; 8];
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
                        acc_g[r][lane] = ar[t].mul_add(gv[t], acc_g[r][lane]);
                        acc_u[r][lane] = ar[t].mul_add(uv[t], acc_u[r][lane]);
                    }
                }
                u += 32;
            }
        }
        // `__shfl_down(16,8,4,2,1)` runs once AFTER every lane has accumulated
        // its own `u = lane; u += 32` slice (not per lane), for each row r.
        for r in 0..m.min(8) {
            for off in [16usize, 8, 4, 2, 1] {
                for lane in 0..(32 - off) {
                    acc_g[r][lane] += acc_g[r][lane + off];
                    acc_u[r][lane] += acc_u[r][lane + off];
                }
            }
            og[r * n + col] = acc_g[r][0];
            ou[r * n + col] = acc_u[r][0];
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

// ── Independent host-dequant oracle ──────────────────────────────────────────
//
// `grouped_parity` above compares GhostRaven against its dot4 mirror, which
// share one device helper body. The oracle below decodes the SAME packed
// pointer-table bytes on the host through `grim_quant::dequant_{iq4nl,q3k}`
// (canonical ggml layout), then mirrors the exact integer `grim_sdot4` chain,
// fp16 scale product and wave-32 xor-butterfly reduction. Both the packed
// decode (checked bitwise against `grim_quant`) and the dot-product result are
// independent of the device helper body, so a shared decoding bug cannot pass
// by agreeing with itself.

/// `iq4nl_table` / `kvalues_iq4nl` codebook, identical to
/// `grim_quant::iq_tables::KVALUES_IQ4NL` and `grim_kv4_iq4xs_valu_fast`.
const KVALUES_IQ4NL: [i32; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn f16_to_f32(h: u16) -> f32 {
    half::f16::from_bits(h).to_f32()
}

fn u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Exact integer `grim_sdot4` (V_DOT4_I32_IU8, signed x signed) over 4 packed
/// i8 lanes, accumulating in byte order 0..3.
fn sdot4_i32(a: i32, b: i32, c: i32) -> i32 {
    let mut acc = c;
    for shift in [0, 8, 16, 24] {
        let av = ((a >> shift) & 0xFF) as u8 as i8 as i32;
        let bv = ((b >> shift) & 0xFF) as u8 as i8 as i32;
        acc = acc.wrapping_add(av * bv);
    }
    acc
}

/// Pack 4 signed IQ4_NL codebook values from the 4 low nibbles of `q4`.
fn kv4_iq4nl(q4: u32) -> i32 {
    let mut out = 0u32;
    for t in 0..4 {
        let code = KVALUES_IQ4NL[((q4 >> (8 * t)) & 0x0F) as usize] as u8;
        out |= (code as u32) << (8 * t);
    }
    out as i32
}

/// Pack 4 signed i8 codes into the operand for `sdot4_i32`.
fn words_from_codes(codes: &[i8]) -> i32 {
    assert_eq!(codes.len(), 4);
    i32::from_le_bytes([
        codes[0] as u8,
        codes[1] as u8,
        codes[2] as u8,
        codes[3] as u8,
    ])
}

/// Wave-32 xor butterfly (`__shfl_xor` at offsets 16, 8, 4, 2, 1), returning
/// lane 0's reduction. Each step reads a snapshot of all lanes, matching SIMD
/// shuffle semantics (not in-place sequential updates).
fn shfl_xor_butterfly(acc: &[f32; 32]) -> f32 {
    let mut cur = *acc;
    for off in [16usize, 8, 4, 2, 1] {
        let mut next = [0.0f32; 32];
        for lane in 0..32 {
            next[lane] = cur[lane] + cur[lane ^ off];
        }
        cur = next;
    }
    cur[0]
}

/// Decode the 12-byte Q3_K `scales` field into 16 signed sub-block scales
/// (already minus 32), per `grim_quant::dequant_q3k`.
fn q3k_scales(block: &[u8]) -> [i32; 16] {
    let scales = &block[96..108];
    let aux0 = u32_at(scales, 0);
    let aux1 = u32_at(scales, 4);
    let tmp = u32_at(scales, 8);
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let aux = [
        (aux0 & KMASK2) | ((tmp & KMASK1) << 4),
        (aux1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((aux0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((aux1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let mut sc = [0i32; 16];
    for j in 0..4 {
        for b in 0..4 {
            sc[j * 4 + b] = ((aux[j] >> (8 * b)) & 0xFF) as u8 as i8 as i32 - 32;
        }
    }
    sc
}

/// Assert the host oracle's packed decode is bitwise the canonical
/// `grim_quant` dequantization before relying on it for dot-product parity.
fn verify_host_dequant(blobs_host: &[Vec<u8>], row_bytes: usize, n: usize, k: usize, iq4nl: bool) {
    for blob in blobs_host {
        let deq = if iq4nl {
            grim_quant::dequant_iq4nl(blob, n * k).expect("canonical dequant_iq4nl")
        } else {
            grim_quant::dequant_q3k(blob, n * k).expect("canonical dequant_q3k")
        };
        for row in 0..n {
            let b_row = &blob[row * row_bytes..(row + 1) * row_bytes];
            if iq4nl {
                for blk in 0..(k / 32) {
                    let b = &b_row[blk * 18..(blk + 1) * 18];
                    let d = f16_to_f32(u16_at(b, 0));
                    for j in 0..16 {
                        let pairs = [
                            (j, KVALUES_IQ4NL[(b[2 + j] & 0x0F) as usize]),
                            (j + 16, KVALUES_IQ4NL[(b[2 + j] >> 4) as usize]),
                        ];
                        for (idx, code) in pairs {
                            assert_eq!(
                                deq[row * k + blk * 32 + idx].to_bits(),
                                (d * (code as f32)).to_bits(),
                                "IQ4NL host decode mismatch at row={row} blk={blk} idx={idx}"
                            );
                        }
                    }
                }
            } else {
                for sb in 0..(k / 256) {
                    let b = &b_row[sb * 110..(sb + 1) * 110];
                    let d = f16_to_f32(u16_at(b, 108));
                    let sc = q3k_scales(b);
                    for sub in 0..8 {
                        let shift = 2 * (sub & 3);
                        let bit = 1u8 << sub;
                        // `qs[32..96]` splits into two 32-byte runs; each
                        // byte packs 4 weights at `shift = 2 * (sub & 3)`.
                        let qs_off = 32 + (sub >> 2) * 32;
                        for l in 0..32 {
                            let q_val = ((b[qs_off + l] >> shift) & 3) as i32;
                            let code = if b[l] & bit != 0 { q_val } else { q_val - 4 };
                            let sc_w = sc[2 * sub + usize::from(l >= 16)];
                            assert_eq!(
                                deq[row * k + sb * 256 + sub * 32 + l].to_bits(),
                                ((d * (sc_w as f32)) * (code as f32)).to_bits(),
                                "Q3_K host decode mismatch at row={row} sb={sb} sub={sub} l={l}: d={d} sc={sc_w} code={code} qs={:02x} hm={:02x} shift={shift} bit={bit:02x} sc_all={sc:?}",
                                b[qs_off + l], b[l]
                            );
                        }
                    }
                }
            }
        }
    }
}

fn oracle_a_idx(row: usize, sa_i: i32) -> usize {
    if sa_i > 1 {
        (row as i32 / sa_i) as usize
    } else if sa_i != 0 {
        0
    } else {
        row
    }
}

fn oracle_a4(a_blk: &[u8]) -> [i32; 8] {
    std::array::from_fn(|w| {
        i32::from_le_bytes(a_blk[4 + 4 * w..8 + 4 * w].try_into().expect("4 activation bytes"))
    })
}

/// Host oracle for the IQ4_NL pointer-table grouped kernel
/// (`grim_ghost_raven_qwen4_iq4nl_moe_grouped_body`).
#[allow(clippy::too_many_arguments)]
fn host_iq4nl_grouped(
    act_q81: &[u8],
    blobs_host: &[Vec<u8>],
    row_bytes: usize,
    exp: &[u32],
    out: &mut [f32],
    total_slots: usize,
    n: usize,
    k: usize,
    sa_i: i32,
) {
    let n_blocks = k / 32;
    let a_row_bytes = (k / 32) * 36;
    let col_stride = n_blocks * 18;
    assert_eq!(row_bytes, col_stride);
    for row in 0..total_slots {
        let b_row = &blobs_host[exp[row] as usize];
        let a_row = &act_q81[oracle_a_idx(row, sa_i) * a_row_bytes
            ..(oracle_a_idx(row, sa_i) + 1) * a_row_bytes];
        for col_base in (0..n).step_by(4) {
            let active_cols = (n - col_base).min(4);
            let mut acc = [[0.0f32; 32]; 4];
            for blk_base in (0..n_blocks).step_by(32) {
                for lane in 0..32usize {
                    let blk = blk_base + lane;
                    if blk >= n_blocks {
                        continue;
                    }
                    let a_blk = &a_row[blk * 36..(blk + 1) * 36];
                    let d_a = f16_to_f32(u16_at(a_blk, 0));
                    let a4 = oracle_a4(a_blk);
                    for j in 0..active_cols {
                        let off = (col_base + j) * col_stride + blk * 18;
                        let b_blk = &b_row[off..off + 18];
                        let d_w = f16_to_f32(u16_at(b_blk, 0));
                        let mut pos = 0i32;
                        for w in 0..4 {
                            let qw = u32_at(b_blk, 2 + 4 * w);
                            pos = sdot4_i32(a4[w], kv4_iq4nl(qw & 0x0F0F0F0F), pos);
                            pos = sdot4_i32(a4[w + 4], kv4_iq4nl((qw >> 4) & 0x0F0F0F0F), pos);
                        }
                        // hiprtc contracts `facc += d_w * d_a * (float)pos`
                        // into a single V_FMA (fused final mul + add).
                        acc[j][lane] = (d_w * d_a).mul_add(pos as f32, acc[j][lane]);
                    }
                }
            }
            for j in 0..active_cols {
                out[row * n + col_base + j] = shfl_xor_butterfly(&acc[j]);
            }
        }
    }
}

/// Host oracle for the Q3_K pointer-table grouped kernel
/// (`grim_ghost_raven_qwen4_q3k_moe_grouped_body`).
#[allow(clippy::too_many_arguments)]
fn host_q3k_grouped(
    act_q81: &[u8],
    blobs_host: &[Vec<u8>],
    row_bytes: usize,
    exp: &[u32],
    out: &mut [f32],
    total_slots: usize,
    n: usize,
    k: usize,
    sa_i: i32,
) {
    let n_sb = k / 256;
    let a_row_bytes = (k / 32) * 36;
    let col_stride = n_sb * 110;
    assert_eq!(row_bytes, col_stride);
    for row in 0..total_slots {
        let b_row = &blobs_host[exp[row] as usize];
        let a_idx = oracle_a_idx(row, sa_i);
        let a_row = &act_q81[a_idx * a_row_bytes..(a_idx + 1) * a_row_bytes];
        for col_base in (0..n).step_by(4) {
            let active_cols = (n - col_base).min(4);
            let mut acc = [[0.0f32; 32]; 4];
            for sb_base in (0..n_sb).step_by(4) {
                for lane in 0..32usize {
                    let s_id = lane >> 3;
                    let sub = lane & 7;
                    let sb = sb_base + s_id;
                    if sb >= n_sb {
                        continue;
                    }
                    let blk = sb * 8 + sub;
                    let a_blk = &a_row[blk * 36..(blk + 1) * 36];
                    let d_a = f16_to_f32(u16_at(a_blk, 0));
                    let a4 = oracle_a4(a_blk);
                    let shift = 2 * (sub & 3);
                    let bit = 1u8 << sub;
                    let qs_off = 32 + (sub >> 2) * 32;
                    for j in 0..active_cols {
                        let off = (col_base + j) * col_stride + sb * 110;
                        let b_sb = &b_row[off..off + 110];
                        let d = f16_to_f32(u16_at(b_sb, 108));
                        let sc = q3k_scales(b_sb);
                        let mut codes = [0i8; 32];
                        for l in 0..32 {
                            let q_val = ((b_sb[qs_off + l] >> shift) & 3) as i32;
                            codes[l] = if b_sb[l] & bit != 0 {
                                q_val as i8
                            } else {
                                (q_val - 4) as i8
                            };
                        }
                        let mut pos0 = 0i32;
                        for w in 0..4 {
                            pos0 = sdot4_i32(a4[w], words_from_codes(&codes[4 * w..4 * w + 4]), pos0);
                        }
                        let mut pos1 = 0i32;
                        for w in 0..4 {
                            pos1 = sdot4_i32(
                                a4[w + 4],
                                words_from_codes(&codes[16 + 4 * w..20 + 4 * w]),
                                pos1,
                            );
                        }
                        let sc0 = sc[2 * sub] as f32;
                        let sc1 = sc[2 * sub + 1] as f32;
                        // hiprtc contracts `facc += d * d_a * (...)` into a
                        // single V_FMA (fused final mul + add).
                        acc[j][lane] = (d * d_a)
                            .mul_add(sc0 * (pos0 as f32) + sc1 * (pos1 as f32), acc[j][lane]);
                    }
                }
            }
            for j in 0..active_cols {
                out[row * n + col_base + j] = shfl_xor_butterfly(&acc[j]);
            }
        }
    }
}

/// Independent host-dequant oracle gate for both Qwen4 GhostRaven formats.
/// Exercises the pointer-table ABI, multi-row shared activations (`shared_a =
/// true`) and per-slot down activations (`shared_a = false`), with bitwise
/// `to_bits()` assertions on gate, up and down.
fn host_dequant_oracle_parity(iq4nl: bool) -> Result<()> {
    let Some(dev) = gpu_device() else { return Ok(()); };
    let _lock = take_gpu_test_lock_logged();
    let (hidden, inter, n_exp, top_k, rows) = (2048usize, 256usize, 3usize, 2usize, 3usize);
    let ghost_fmt = if iq4nl {
        QWEN4_GHOST_FMT_IQ4NL
    } else {
        QWEN4_GHOST_FMT_Q3K
    };
    let gate = make_bank(&dev, n_exp, inter, hidden, iq4nl, 0x2468);
    let up = make_bank(&dev, n_exp, inter, hidden, iq4nl, 0x1357);
    let down = make_bank(&dev, n_exp, hidden, inter, iq4nl, 0x8642);
    let (block_elems, block_bytes) = if iq4nl { (32usize, 18usize) } else { (256usize, 110usize) };
    assert_eq!(gate.row_bytes, (hidden / block_elems) * block_bytes);
    assert_eq!(down.row_bytes, (inter / block_elems) * block_bytes);
    verify_host_dequant(&gate.blobs_host, gate.row_bytes, inter, hidden, iq4nl);
    verify_host_dequant(&up.blobs_host, up.row_bytes, inter, hidden, iq4nl);
    verify_host_dequant(&down.blobs_host, down.row_bytes, hidden, inter, iq4nl);

    let x = dev_f32(&dev, &lcg(19, rows * hidden), vec![rows, hidden]);
    let x_q81 = dev_zeros(&dev, vec![rows * (hidden / 32) * 36], u8_dt());
    dev.launch_quantize_q8_1(&x, &x_q81, rows, hidden)?;
    let exp_host = [0u32, 1, 2, 1, 0, 2];
    let exp = dev_u32(&dev, &exp_host);
    let x_q81_host = x_q81.copy_to_host().expect("copy x_q81");
    let total_slots = rows * top_k;
    // `shared_a = true` with rows > 1 resolves to `sa_i = top_k`; down uses
    // `shared_a = false` -> `sa_i = 0` (per-slot activation rows).
    let sa_gate_up = top_k as i32;
    let sa_down = 0i32;
    let mut g_ref = vec![0.0f32; total_slots * inter];
    let mut u_ref = vec![0.0f32; total_slots * inter];
    let mut d_ref = vec![0.0f32; total_slots * hidden];
    let oracle = if iq4nl {
        host_iq4nl_grouped
    } else {
        host_q3k_grouped
    };
    oracle(
        &x_q81_host,
        &gate.blobs_host,
        gate.row_bytes,
        &exp_host,
        &mut g_ref,
        total_slots,
        inter,
        hidden,
        sa_gate_up,
    );
    oracle(
        &x_q81_host,
        &up.blobs_host,
        up.row_bytes,
        &exp_host,
        &mut u_ref,
        total_slots,
        inter,
        hidden,
        sa_gate_up,
    );

    let out_shape = vec![total_slots, inter];
    let (g_ghost, u_ghost) = (
        dev_zeros(&dev, out_shape.clone(), f32_dt()),
        dev_zeros(&dev, out_shape, f32_dt()),
    );
    dev.launch_ghost_raven_qwen4_moe_grouped(
        ghost_fmt, &x_q81, &gate.ptrs, &exp, &g_ghost, rows, top_k, inter, hidden, true,
    )?;
    dev.launch_ghost_raven_qwen4_moe_grouped(
        ghost_fmt, &x_q81, &up.ptrs, &exp, &u_ghost, rows, top_k, inter, hidden, true,
    )?;
    dev.synchronize();
    assert_bitwise("host-dequant oracle gate", &host_f32(&g_ghost), &g_ref);
    assert_bitwise("host-dequant oracle up", &host_f32(&u_ghost), &u_ref);

    let act_q81 = dev_zeros(&dev, vec![total_slots * (inter / 32) * 36], u8_dt());
    dev.launch_silu_mul_quantize_q8_1(&g_ghost, &u_ghost, &act_q81, total_slots, inter)?;
    let act_q81_host = act_q81.copy_to_host().expect("copy act_q81");
    oracle(
        &act_q81_host,
        &down.blobs_host,
        down.row_bytes,
        &exp_host,
        &mut d_ref,
        total_slots,
        hidden,
        inter,
        sa_down,
    );
    let d_ghost = dev_zeros(&dev, vec![total_slots, hidden], f32_dt());
    dev.launch_ghost_raven_qwen4_moe_grouped(
        ghost_fmt, &act_q81, &down.ptrs, &exp, &d_ghost, rows, top_k, hidden, inter, false,
    )?;
    dev.synchronize();
    assert_bitwise("host-dequant oracle down", &host_f32(&d_ghost), &d_ref);
    Ok(())
}

#[test]
#[ignore = "needs a ROCm GPU; run with GRIM_GPU_TEST=1 ... --ignored"]
fn ghost_raven_qwen4_iq4nl_matches_host_dequant_oracle() -> Result<()> {
    host_dequant_oracle_parity(true)
}

#[test]
#[ignore = "needs a ROCm GPU; run with GRIM_GPU_TEST=1 ... --ignored"]
fn ghost_raven_qwen4_q3k_matches_host_dequant_oracle() -> Result<()> {
    host_dequant_oracle_parity(false)
}

/// Non-GPU sanity check of the host oracle itself: its packed decode must be
/// bitwise the canonical `grim_quant` dequantization, and its `sdot4` chain
/// must reproduce a naive dequantized dot product (within f32 accumulation
/// order, no epsilon on the decode itself).
#[test]
fn qwen4_ghost_host_oracle_decodes_and_dots_canonical_blocks() {
    fn quant_q81(x: &[f32]) -> Vec<u8> {
        assert_eq!(x.len() % 32, 0);
        let mut out = Vec::with_capacity(x.len() / 32 * 36);
        for blk in x.chunks_exact(32) {
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = half::f16::from_f32((amax / 127.0).max(1e-8));
            out.extend_from_slice(&d.to_bits().to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            for v in blk {
                let q = (v / d.to_f32()).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
        out
    }
    fn dequant_q81(packed: &[u8], len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        for (bi, chunk) in out.chunks_mut(32).enumerate() {
            let base = bi * 36;
            let d = f16_to_f32(u16_at(packed, base));
            for (i, o) in chunk.iter_mut().enumerate() {
                *o = d * (packed[base + 4 + i] as i8 as f32);
            }
        }
        out
    }

    let (n, k) = (4usize, 512usize);
    let acts = [lcg(42, k), lcg(77, k)];
    let act: Vec<u8> = acts.iter().flat_map(|a| quant_q81(a)).collect();
    let a_deq: Vec<Vec<f32>> = acts.iter().map(|a| dequant_q81(&quant_q81(a), k)).collect();
    let w = lcg(99, n * k);
    let exp = [0u32, 0, 0, 0];

    for iq4nl in [true, false] {
        let blob = if iq4nl {
            grim_quant::quant_iq4nl(&w).expect("quant_iq4nl")
        } else {
            grim_quant::quant_q3k(&w).expect("quant_q3k")
        };
        let row_bytes = blob.len() / n;
        verify_host_dequant(&[blob.clone()], row_bytes, n, k, iq4nl);
        let w_deq = if iq4nl {
            grim_quant::dequant_iq4nl(&blob, n * k).expect("dequant_iq4nl")
        } else {
            grim_quant::dequant_q3k(&blob, n * k).expect("dequant_q3k")
        };
        let oracle = if iq4nl {
            host_iq4nl_grouped
        } else {
            host_q3k_grouped
        };
        for &(sa_i, total_slots) in &[(0i32, 1usize), (2, 4), (1, 2)] {
            let mut got = vec![0.0f32; total_slots * n];
            oracle(&act, &[blob.clone()], row_bytes, &exp[..total_slots], &mut got, total_slots, n, k, sa_i);
            let scale = got.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
            for slot in 0..total_slots {
                let a_idx = oracle_a_idx(slot, sa_i);
                for row in 0..n {
                    let want: f32 = w_deq[row * k..(row + 1) * k]
                        .iter()
                        .zip(&a_deq[a_idx])
                        .map(|(wv, av)| wv * av)
                        .sum();
                    let val = got[slot * n + row];
                    let err = (val - want).abs() / scale;
                    assert!(
                        err < 1e-4,
                        "{} host oracle dot sa_i={sa_i} slot={slot} row={row}: got={val} want={want} rel={err:e}",
                        if iq4nl { "IQ4NL" } else { "Q3_K" }
                    );
                }
            }
        }
    }
}
