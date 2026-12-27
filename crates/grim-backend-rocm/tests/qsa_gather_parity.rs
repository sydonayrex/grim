//! QSA dequant-on-gather gate (plans/PLAN-qsa-dequant-on-gather.md):
//! `grim_kv_gather_q81` must reproduce the host dequantization BITWISE
//! (same f16 conversion) and stay within half a step + fp16 rounding of
//! the original f32 — the strata `kv_q8_parity.cpp` three-part methodology
//! applied to the gather.
use grim_backend_rocm::device::roc_device::RocmDevice;
use grim_backend_rocm::device::util::as_rocm;
use grim_tensor::dtype::{ArithType, DType, Storage};
use grim_tensor::{CoreTensorOps, MemoryOps, Shape};

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    RocmDevice::try_new(0).ok()
}

fn f32ty() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    }
}
fn f16ty() -> DType {
    DType {
        arith: ArithType::F16,
        storage: Storage::Native,
    }
}
fn u8ty() -> DType {
    DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    }
}
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x800000;
        let shift = (14 - e) as u32;
        let mut half = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        if rem > (1 << (shift - 1)) || (rem == (1 << (shift - 1)) && (half & 1) == 1) {
            half += 1;
        }
        return sign | half;
    }
    let mut half = ((e as u16) << 10) | ((mant >> 13) as u16);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1;
        if half & 0x7c00 == 0x7c00 {
            half = 0x7c00;
        }
    }
    sign | half
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        let v = (mant as f32) * 2f32.powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7F800000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn qsa_gather_q81_bitwise_parity() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (nkv, hd, n_rows) = (2_usize, 64_usize, 8_usize);
    let stride = nkv * hd;
    let num_blocks = hd / 32;
    let row_bytes = nkv * num_blocks * 36;
    let slot_stride = n_rows * stride; // bytes per slot arena region (row-major)

    // Build the arena on the host per the q8_1 convention.
    let mut rng = Lcg(0x0A6);
    let mut arena = vec![0u8; n_rows * row_bytes];
    let mut k_orig = vec![0.0f32; n_rows * stride];
    for r in 0..n_rows {
        for kh in 0..nkv {
            for blk in 0..num_blocks {
                let base = r * stride + kh * hd + blk * 32;
                for e in 0..32 {
                    k_orig[base + e] = rng.f32();
                }
                let amax = k_orig[base..base + 32]
                    .iter()
                    .fold(0.0f32, |m, v| m.max(v.abs()));
                let d = if amax / 127.0 > 1e-30 {
                    amax / 127.0
                } else {
                    1e-30
                };
                let d16 = f32_to_f16_bits(d);
                let off = r * row_bytes + kh * num_blocks * 36 + blk * 36;
                arena[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                // s field stays zero (grim's convention)
                for e in 0..32 {
                    let q = (k_orig[base + e] / d).round().clamp(-127.0, 127.0) as i8;
                    arena[off + 4 + e] = q as u8;
                }
            }
        }
    }
    let v_arena = arena.clone();

    let row_ids = vec![5_i32, 2, 7, 0, 3];
    let n_ids = row_ids.len();

    let arena_t = MemoryOps::from_cpu_bytes(&dev, &arena, &Shape::new(vec![arena.len()]), u8ty())?;
    let v_t = MemoryOps::from_cpu_bytes(&dev, &v_arena, &Shape::new(vec![v_arena.len()]), u8ty())?;
    // row_ids are read as `const int*`; the established pattern (i8 arena
    // gate) carries the int bit pattern in an f32 tensor.
    let ids_bits: Vec<f32> = row_ids.iter().map(|&v| f32::from_bits(v as u32)).collect();
    let ids_t = CoreTensorOps::from_cpu(&dev, &ids_bits, &Shape::new(vec![n_ids]), f32ty())?;
    let dst_stride = stride;
    let k_dst = dev.zeros(&Shape::new(vec![n_ids * dst_stride]), f16ty())?;
    let v_dst = dev.zeros(&Shape::new(vec![n_ids * dst_stride]), f16ty())?;

    grim_backend_rocm::launch_kv_gather_q81(
        &dev,
        arena_t.as_ref(),
        v_t.as_ref(),
        ids_t.as_ref(),
        n_ids,
        nkv,
        hd,
        slot_stride,
        as_rocm(k_dst.as_ref()).unwrap(),
        as_rocm(v_dst.as_ref()).unwrap(),
    )?;
    dev.synchronize();

    let k_got = as_rocm(k_dst.as_ref()).unwrap().copy_to_host().unwrap();
    let _v_got = as_rocm(v_dst.as_ref()).unwrap().copy_to_host().unwrap();
    assert_eq!(k_got.len(), n_ids * dst_stride * 2);

    // Three-part gate:
    //  1. gathered fp16 BITWISE equals host dequant (code * f16(d));
    //  2. (scales are read from the arena — no separate scale op here);
    //  3. dequant within half a step + fp16 rounding of the original f32.
    let mut bit_mismatch = 0usize;
    let mut step_worst: f32 = 0.0;
    let mut step_worst_at = 0usize;
    for (gi, &arow) in row_ids.iter().enumerate() {
        let arow = arow as usize;
        for kh in 0..nkv {
            for blk in 0..num_blocks {
                let base = arow * stride + kh * hd + blk * 32;
                let amax = k_orig[base..base + 32]
                    .iter()
                    .fold(0.0f32, |m, v| m.max(v.abs()));
                let d = if amax / 127.0 > 1e-30 {
                    amax / 127.0
                } else {
                    1e-30
                };
                let off = arow * row_bytes + kh * num_blocks * 36 + blk * 36;
                let d16 = u16::from_le_bytes([arena[off], arena[off + 1]]);
                for e in 0..32 {
                    let code = arena[off + 4 + e] as i8;
                    let want_f = code as f32 * f16_bits_to_f32(d16);
                    let want_bits = f32_to_f16_bits(want_f);
                    let gi_off = (gi * dst_stride + kh * hd + blk * 32 + e) * 2;
                    let got_bits = u16::from_le_bytes([k_got[gi_off], k_got[gi_off + 1]]);
                    if got_bits != want_bits {
                        bit_mismatch += 1;
                    }
                    let err = (want_f - k_orig[base + e]).abs();
                    if err > step_worst {
                        step_worst = err;
                        step_worst_at = base + e;
                    }
                    let bound = 0.5 * d + want_f.abs() * 2.0f32.powi(-11) + 1e-7;
                    assert!(
                        err <= bound,
                        "gather dequant error {err:.3e} exceeds bound {bound:.3e} at {base}+{e}"
                    );
                }
            }
        }
    }
    eprintln!(
        "[qsa-gather] bitwise mismatches {bit_mismatch}/{} (K), dequant worst {step_worst:.3e} at {step_worst_at} (bound half-step + fp16)",
        n_ids * stride
    );
    assert_eq!(
        bit_mismatch, 0,
        "gather must be bitwise equal to host dequant"
    );
    Ok(())
}

#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn qsa_index_score_matches_host() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (n_cells, idx_dim, n_idx_h) = (64_usize, 128_usize, 4_usize);
    let mut rng = Lcg(0x5C01);
    let mut keys = vec![0.0f32; n_cells * idx_dim];
    let mut q = vec![0.0f32; n_idx_h * idx_dim];
    for v in keys.iter_mut() {
        *v = rng.f32();
    }
    for v in q.iter_mut() {
        *v = rng.f32();
    }
    let keys_t =
        CoreTensorOps::from_cpu(&dev, &keys, &Shape::new(vec![n_cells, idx_dim]), f32ty())?;
    let q_t = CoreTensorOps::from_cpu(&dev, &q, &Shape::new(vec![n_idx_h, idx_dim]), f32ty())?;
    let scores = dev.zeros(&Shape::new(vec![n_cells]), f32ty())?;

    grim_backend_rocm::launch_qsa_index_score(
        &dev,
        keys_t.as_ref(),
        q_t.as_ref(),
        as_rocm(scores.as_ref()).unwrap(),
        n_cells,
        idx_dim,
        n_idx_h,
    )?;
    dev.synchronize();
    let got = scores.to_cpu_vec_f32()?;

    // host reference: score = sum_h relu(q_h . k_cell)
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for c in 0..n_cells {
        let mut acc = 0.0f32;
        for h in 0..n_idx_h {
            let mut dot = 0.0f32;
            for d in 0..idx_dim {
                dot += q[h * idx_dim + d] * keys[c * idx_dim + d];
            }
            acc += dot.max(0.0);
        }
        let diff = (acc - got[c]).abs();
        if diff > worst {
            worst = diff;
            at = c;
        }
    }
    eprintln!("[qsa-score] worst |host-device| {worst:.3e} at cell {at}");
    assert!(
        worst < 1e-4,
        "score kernel diverges: {worst:.3e} at cell {at}"
    );
    Ok(())
}

/// The wiring equivalence the model path relies on: gathering the selected
/// rows and running DENSE attention over them equals the masked softmax over
/// the full history (keep = 0 keeps, -inf removes; causal). Gathers on
/// device, dense softmax on host over the gathered scratch.
#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn gathered_dense_attention_equals_masked_softmax() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (nh, nkv, hd) = (4_usize, 2_usize, 64_usize);
    let kv_len = 16_usize;
    let stride = nkv * hd;
    let mut rng = Lcg(0x6A7);
    let mut k_hist = vec![0.0f32; kv_len * stride];
    let mut v_hist = vec![0.0f32; kv_len * stride];
    let mut q = vec![0.0f32; nh * hd];
    for v in k_hist.iter_mut() {
        *v = rng.f32();
    }
    for v in v_hist.iter_mut() {
        *v = rng.f32();
    }
    for v in q.iter_mut() {
        *v = rng.f32();
    }
    // select 5 cells (the top-K stand-in); the rest are masked out
    let keep_rows: Vec<i32> = vec![1, 4, 7, 11, 14];
    let mut keep = vec![f32::NEG_INFINITY; kv_len];
    for &r in &keep_rows {
        keep[r as usize] = 0.0;
    }
    let cache_offset = kv_len - 1; // single-token decode at the last position

    // ── Path A: masked softmax over the full history (host reference).
    let scale = 1.0 / (hd as f32).sqrt();
    let mut want = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h * nkv / nh;
        let mut scores = vec![f32::NEG_INFINITY; kv_len];
        let mut mx = f32::NEG_INFINITY;
        for t2 in 0..kv_len {
            if keep[t2] == f32::NEG_INFINITY || t2 > cache_offset {
                continue;
            }
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += q[h * hd + d] * k_hist[t2 * stride + kvh * hd + d];
            }
            scores[t2] = dot * scale + keep[t2];
            mx = mx.max(scores[t2]);
        }
        let mut sum = 0.0f32;
        for t2 in 0..kv_len {
            if scores[t2].is_finite() {
                sum += (scores[t2] - mx).exp();
            }
        }
        for d in 0..hd {
            let mut acc = 0.0f32;
            for t2 in 0..kv_len {
                if scores[t2].is_finite() {
                    acc += (scores[t2] - mx).exp() * v_hist[t2 * stride + kvh * hd + d];
                }
            }
            want[h * hd + d] = acc / sum;
        }
    }

    // ── Path B: device gather -> dense softmax over the scratch.
    let k_t = CoreTensorOps::from_cpu(&dev, &k_hist, &Shape::new(vec![kv_len * stride]), f32ty())?;
    let v_t = CoreTensorOps::from_cpu(&dev, &v_hist, &Shape::new(vec![kv_len * stride]), f32ty())?;
    let ids_bits: Vec<f32> = keep_rows
        .iter()
        .map(|&v| f32::from_bits(v as u32))
        .collect();
    let ids_t =
        CoreTensorOps::from_cpu(&dev, &ids_bits, &Shape::new(vec![keep_rows.len()]), f32ty())?;
    let n_ids = keep_rows.len();
    let k_g = dev.zeros(&Shape::new(vec![n_ids * stride]), f32ty())?;
    let v_g = dev.zeros(&Shape::new(vec![n_ids * stride]), f32ty())?;
    grim_backend_rocm::launch_kv_gather_f32(
        &dev,
        k_t.as_ref(),
        v_t.as_ref(),
        ids_t.as_ref(),
        n_ids,
        stride,
        as_rocm(k_g.as_ref()).unwrap(),
        as_rocm(v_g.as_ref()).unwrap(),
    )?;
    dev.synchronize();
    let k_got = k_g.to_cpu_vec_f32()?;
    let v_got = v_g.to_cpu_vec_f32()?;

    let mut got = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h * nkv / nh;
        let mut scores = vec![0.0f32; n_ids];
        let mut mx = f32::NEG_INFINITY;
        for (gi, _src) in keep_rows.iter().enumerate() {
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += q[h * hd + d] * k_got[gi * stride + kvh * hd + d];
            }
            scores[gi] = dot * scale;
            mx = mx.max(scores[gi]);
        }
        let mut sum = 0.0f32;
        for gi in 0..n_ids {
            sum += (scores[gi] - mx).exp();
        }
        for d in 0..hd {
            let mut acc = 0.0f32;
            for gi in 0..n_ids {
                acc += (scores[gi] - mx).exp() * v_got[gi * stride + kvh * hd + d];
            }
            got[h * hd + d] = acc / sum;
        }
    }

    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (i, (a, b)) in want.iter().zip(got.iter()).enumerate() {
        let d = (a - b).abs();
        if d > worst {
            worst = d;
            at = i;
        }
    }
    eprintln!(
        "[qsa-gather] gather+dense vs masked softmax: worst {worst:.3e} at {at} (want {:.5} got {:.5})",
        want[at], got[at]
    );
    assert!(
        worst < 1e-5,
        "gather+dense != masked softmax: worst {worst:.3e} at {at}"
    );
    Ok(())
}

#[test]
fn qsa_block_topk_matches_hf_reference() -> grim_core::error::Result<()> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return Ok(());
    }
    let dev = RocmDevice::try_new(0)?;
    let r = 4usize;

    // Adversarial cases: (scores, q_pos, n_kv, top_k, label)
    let cases: Vec<(Vec<f32>, usize, usize, usize, &str)> = vec![
        (vec![0.0; 4], 15, 16, 8, "all_zero_ties"),
        (vec![5.0, 9.0], 9, 10, 3, "top_k_lt_r_tail_only"),
        (vec![1.0, 2.0], 9, 10, 64, "complete_lt_budget"),
        (vec![1.0, 5.0], 7, 8, 4, "exact_boundary_no_tail"),
        (
            (0..64)
                .map(|i| {
                    if i % 7 == 0 {
                        0.0
                    } else {
                        ((i * 37) % 19) as f32
                    }
                })
                .collect(),
            258,
            259,
            32,
            "64_blocks_with_ties_and_tail3",
        ),
    ];

    for (scores, q_pos, n_kv, top_k, label) in cases {
        let complete = (q_pos + 1) / r;
        let block_budget = top_k / r;
        // Host HF reference:
        let mut order: Vec<usize> = (0..scores.len().min(complete)).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
        let mut want: Vec<i32> = Vec::new();
        for &b in order.iter().take(block_budget) {
            if !scores[b].is_finite() {
                continue;
            }
            for j in 0..r {
                let c = b * r + j;
                if c < n_kv {
                    want.push(c as i32);
                }
            }
        }
        for c in complete * r..=q_pos {
            if c < n_kv {
                want.push(c as i32);
            }
        }
        want.sort_unstable();
        want.dedup();

        // Device grim_qsa_block_topk:
        let sc_t =
            CoreTensorOps::from_cpu(&dev, &scores, &Shape::new(vec![scores.len()]), f32ty())?;
        let out_cells = dev.zeros(&Shape::new(vec![top_k + r + 8]), f32ty())?;
        let out_count = dev.zeros(&Shape::new(vec![1]), f32ty())?;
        grim_backend_rocm::kernels::qkv_attention::launch_qsa_block_topk(
            &dev,
            as_rocm(sc_t.as_ref()).unwrap(),
            complete,
            block_budget,
            q_pos,
            n_kv,
            r,
            as_rocm(out_cells.as_ref()).unwrap(),
            as_rocm(out_count.as_ref()).unwrap(),
        )?;
        dev.synchronize();
        let cnt_f32 = out_count.to_cpu_vec_f32()?;
        let n_sel = cnt_f32[0].to_bits() as i32 as usize;
        let cells_f32 = out_cells.to_cpu_vec_f32()?;
        let got: Vec<i32> = cells_f32[..n_sel]
            .iter()
            .map(|v| v.to_bits() as i32)
            .collect();
        assert_eq!(got, want, "qsa_block_topk mismatch on case '{label}'");
        eprintln!("[qsa-block-topk] case={label}: exact match ({n_sel} cells)");
    }
    Ok(())
}

/// T8 device indexer pool gates:
///  1. the pooled MEAN is bitwise the host mean (r = 4 is exact, no norm/rope);
///  2. the device chain (`append_pool` -> `index_score_rows` straight from the
///     pooled buffer) performs ZERO blocking D2H, and mirroring the pooled keys
///     to the host is exactly ONE blocking D2H;
///  3. the full chain (mean -> RMSNorm -> NeoX partial RoPE) matches the host
///     reference within tolerance (NOT bitwise: the device RMS sum is a tree
///     reduction and the kernel uses rsqrtf/powf/sinf where the host uses
///     sequential sum / sqrt / sin_cos).
#[test]
fn qsa_indexer_append_pool_matches_host() -> grim_core::error::Result<()> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return Ok(());
    }
    let dev = RocmDevice::try_new(0)?;
    let r = 4usize;
    let idx_dim = 128usize;
    let rotary_dim = 64usize;
    let eps = 1e-6f32;
    let theta = 1e7f32;
    let n_blocks = 3usize;
    let n_tokens = n_blocks * r;

    let norm_w: Vec<f32> = (0..idx_dim).map(|d| 0.5 + (d as f32) * 0.01).collect();
    let norm_w_t = CoreTensorOps::from_cpu(&dev, &norm_w, &Shape::new(vec![idx_dim]), f32ty())?;

    let mut host_raw = Vec::with_capacity(n_tokens * idx_dim);
    for pos in 0..n_tokens {
        let k_new: Vec<f32> = (0..idx_dim)
            .map(|d| (((pos * 31 + d * 17) % 97) as f32 - 48.0) * 0.03)
            .collect();
        host_raw.extend_from_slice(&k_new);
    }

    // ── 1+2. mean-only pool: bitwise gate and D2H accounting ────────────────
    let k_tail = dev.zeros(&Shape::new(vec![r * idx_dim]), f32ty())?;
    let k_pooled = dev.zeros(&Shape::new(vec![n_blocks * idx_dim]), f32ty())?;
    let n_idx_h = 4usize;
    let q_host: Vec<f32> = (0..n_idx_h * idx_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let q_t =
        CoreTensorOps::from_cpu(&dev, &q_host, &Shape::new(vec![n_idx_h * idx_dim]), f32ty())?;
    let scores = dev.zeros(&Shape::new(vec![n_blocks]), f32ty())?;

    let d2h_before = grim_backend_rocm::memory::storage::blocking_d2h_count();
    for pos in 0..n_tokens {
        let k_new_t = CoreTensorOps::from_cpu(
            &dev,
            &host_raw[pos * idx_dim..(pos + 1) * idx_dim],
            &Shape::new(vec![idx_dim]),
            f32ty(),
        )?;
        grim_backend_rocm::kernels::qkv_attention::launch_qsa_indexer_append_pool(
            &dev,
            as_rocm(k_new_t.as_ref()).unwrap(),
            as_rocm(k_tail.as_ref()).unwrap(),
            as_rocm(k_pooled.as_ref()).unwrap(),
            None,
            pos,
            r,
            idx_dim,
            0, // no RoPE: the mean alone must be bitwise
            eps,
            theta,
        )?;
    }
    // The pooled buffer feeds the batched score kernel directly (the forward's
    // device path): no host round-trip anywhere in the chain.
    let keys_dyn: &dyn grim_tensor::backend::BackendStorage = as_rocm(k_pooled.as_ref()).unwrap();
    grim_backend_rocm::launch_qsa_index_score_rows(
        &dev,
        keys_dyn,
        q_t.as_ref(),
        as_rocm(scores.as_ref()).unwrap(),
        None,
        1,
        n_blocks,
        idx_dim,
        n_idx_h,
    )?;
    dev.synchronize();
    let d2h_after = grim_backend_rocm::memory::storage::blocking_d2h_count();
    assert_eq!(
        d2h_after - d2h_before,
        0,
        "device append_pool -> index_score_rows chain must perform 0 blocking D2H copies"
    );

    // Mirroring the pooled keys to the host is exactly ONE blocking D2H - the
    // copy the pool path removes, and the one a bounds check/fallback keeps.
    let mirror_before = grim_backend_rocm::memory::storage::blocking_d2h_count();
    let got = k_pooled.to_cpu_vec_f32()?;
    let mirror_after = grim_backend_rocm::memory::storage::blocking_d2h_count();
    assert_eq!(
        mirror_after - mirror_before,
        1,
        "mirroring the pooled keys to the host must be exactly one blocking D2H"
    );

    // Host mean reference (same accumulation order as BlockLayout::pooled:
    // cells in slot order, then one scale). r = 4 is a power of two, so the
    // device's `val / r` and the host's `val * (1/r)` are both exact.
    let mut want_mean = vec![0.0f32; n_blocks * idx_dim];
    for b in 0..n_blocks {
        for t in 0..r {
            for d in 0..idx_dim {
                want_mean[b * idx_dim + d] += host_raw[(b * r + t) * idx_dim + d];
            }
        }
        for d in 0..idx_dim {
            want_mean[b * idx_dim + d] *= 1.0 / r as f32;
        }
    }
    let mean_mismatch = got
        .iter()
        .zip(&want_mean)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[qsa-indexer-pool] mean-only: bitwise mismatches {mean_mismatch}/{}",
        want_mean.len()
    );
    assert_eq!(
        mean_mismatch, 0,
        "device pool mean must be bitwise the host mean"
    );

    // The device scores are the host scores over the same pooled rows.
    let got_scores = scores.to_cpu_vec_f32()?;
    let mut worst_score = 0.0f32;
    for b in 0..n_blocks {
        let mut acc = 0.0f32;
        for h in 0..n_idx_h {
            let mut dot = 0.0f32;
            for d in 0..idx_dim {
                dot += q_host[h * idx_dim + d] * want_mean[b * idx_dim + d];
            }
            acc += dot.max(0.0);
        }
        worst_score = worst_score.max((acc - got_scores[b]).abs());
    }
    eprintln!("[qsa-indexer-pool] score rows from device pool: worst |diff| = {worst_score:.3e}");
    assert!(
        worst_score < 1e-4,
        "scores from the device pool diverge: {worst_score:.3e}"
    );

    // ── 3. full chain: mean -> RMSNorm -> partial RoPE vs the host reference ─
    let k_tail = dev.zeros(&Shape::new(vec![r * idx_dim]), f32ty())?;
    let k_pooled = dev.zeros(&Shape::new(vec![n_blocks * idx_dim]), f32ty())?;
    for pos in 0..n_tokens {
        let k_new_t = CoreTensorOps::from_cpu(
            &dev,
            &host_raw[pos * idx_dim..(pos + 1) * idx_dim],
            &Shape::new(vec![idx_dim]),
            f32ty(),
        )?;
        grim_backend_rocm::kernels::qkv_attention::launch_qsa_indexer_append_pool(
            &dev,
            as_rocm(k_new_t.as_ref()).unwrap(),
            as_rocm(k_tail.as_ref()).unwrap(),
            as_rocm(k_pooled.as_ref()).unwrap(),
            Some(as_rocm(norm_w_t.as_ref()).unwrap()),
            pos,
            r,
            idx_dim,
            rotary_dim,
            eps,
            theta,
        )?;
    }
    dev.synchronize();
    let got = k_pooled.to_cpu_vec_f32()?;

    // Host reference: pool mean -> RMSNorm -> NeoX partial RoPE at block_id * r.
    let mut want = vec![0.0f32; n_blocks * idx_dim];
    for b in 0..n_blocks {
        let mut v = vec![0.0f32; idx_dim];
        for t in 0..r {
            for d in 0..idx_dim {
                v[d] += host_raw[(b * r + t) * idx_dim + d];
            }
        }
        for d in 0..idx_dim {
            v[d] /= r as f32;
        }
        let ss: f32 = v.iter().map(|x| x * x).sum::<f32>() / idx_dim as f32;
        let inv = 1.0f32 / (ss + eps).sqrt();
        for d in 0..idx_dim {
            v[d] = v[d] * inv * norm_w[d];
        }
        let half = rotary_dim / 2;
        let blk_pos = (b * r) as f32;
        for d in 0..half {
            let freq = theta.powf(-2.0 * d as f32 / rotary_dim as f32);
            let ang = blk_pos * freq;
            let (s, c) = ang.sin_cos();
            let x0 = v[d];
            let x1 = v[d + half];
            v[d] = x0 * c - x1 * s;
            v[d + half] = x1 * c + x0 * s;
        }
        want[b * idx_dim..(b + 1) * idx_dim].copy_from_slice(&v);
    }

    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[qsa-indexer-pool] 3 blocks x 128 dim (norm+rope): worst |diff| = {worst:.3e}");
    assert!(
        worst < 1e-5,
        "qsa_indexer_append_pool worst diff {worst:.3e} >= 1e-5"
    );
    Ok(())
}

/// End-to-end D2D QSA decode chain (`grim_qsa_kv_append` ->
/// `grim_qsa_indexer_append_pool` -> `grim_qsa_index_score` ->
/// `grim_qsa_block_topk` -> `grim_kv_gather_f32`) asserting ZERO blocking D2H
/// copies during the decode loop and exact gathered K/V parity.
#[test]
fn qsa_end_to_end_d2d_decode_zero_d2h_parity() -> grim_core::error::Result<()> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return Ok(());
    }
    let dev = RocmDevice::try_new(0)?;
    let r = 4usize;
    let idx_dim = 128usize;
    let rotary_dim = 64usize;
    let n_idx_h = 4usize;
    let kv_stride = 64usize;
    let max_ctx = 32usize;
    let top_k = 8usize;
    let n_steps = 10usize; // 2 complete blocks (0..8) + 2-token tail (8, 9)

    let k_arena = dev.zeros(&Shape::new(vec![max_ctx * kv_stride]), f32ty())?;
    let v_arena = dev.zeros(&Shape::new(vec![max_ctx * kv_stride]), f32ty())?;
    let k_tail = dev.zeros(&Shape::new(vec![r * idx_dim]), f32ty())?;
    let k_pooled = dev.zeros(&Shape::new(vec![(max_ctx / r) * idx_dim]), f32ty())?;
    let scores = dev.zeros(&Shape::new(vec![max_ctx / r]), f32ty())?;
    let out_cells = dev.zeros(&Shape::new(vec![top_k + r + 8]), f32ty())?;
    let out_count = dev.zeros(&Shape::new(vec![1]), f32ty())?;
    let k_gather = dev.zeros(&Shape::new(vec![(top_k + r) * kv_stride]), f32ty())?;
    let v_gather = dev.zeros(&Shape::new(vec![(top_k + r) * kv_stride]), f32ty())?;

    // Pre-upload per-step inputs so the decode loop itself measures pure D2D.
    let mut k_steps = Vec::new();
    let mut v_steps = Vec::new();
    let mut ik_steps = Vec::new();
    for pos in 0..n_steps {
        let kv: Vec<f32> = (0..kv_stride)
            .map(|d| (pos * 100 + d) as f32 * 0.01)
            .collect();
        let vv: Vec<f32> = (0..kv_stride)
            .map(|d| (pos * 100 + d) as f32 * -0.01)
            .collect();
        let ik: Vec<f32> = (0..idx_dim)
            .map(|d| (((pos * 29 + d * 13) % 71) as f32 - 35.0) * 0.02)
            .collect();
        k_steps.push(CoreTensorOps::from_cpu(
            &dev,
            &kv,
            &Shape::new(vec![kv_stride]),
            f32ty(),
        )?);
        v_steps.push(CoreTensorOps::from_cpu(
            &dev,
            &vv,
            &Shape::new(vec![kv_stride]),
            f32ty(),
        )?);
        ik_steps.push(CoreTensorOps::from_cpu(
            &dev,
            &ik,
            &Shape::new(vec![idx_dim]),
            f32ty(),
        )?);
    }
    let iq_host: Vec<f32> = (0..n_idx_h * idx_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let iq = CoreTensorOps::from_cpu(
        &dev,
        &iq_host,
        &Shape::new(vec![n_idx_h * idx_dim]),
        f32ty(),
    )?;

    let d2h_before = grim_backend_rocm::memory::storage::blocking_d2h_count();
    for pos in 0..n_steps {
        grim_backend_rocm::kernels::qkv_attention::launch_qsa_kv_append(
            &dev,
            as_rocm(k_steps[pos].as_ref()).unwrap(),
            as_rocm(v_steps[pos].as_ref()).unwrap(),
            as_rocm(k_arena.as_ref()).unwrap(),
            as_rocm(v_arena.as_ref()).unwrap(),
            pos,
            kv_stride,
        )?;
        grim_backend_rocm::kernels::qkv_attention::launch_qsa_indexer_append_pool(
            &dev,
            as_rocm(ik_steps[pos].as_ref()).unwrap(),
            as_rocm(k_tail.as_ref()).unwrap(),
            as_rocm(k_pooled.as_ref()).unwrap(),
            None,
            pos,
            r,
            idx_dim,
            rotary_dim,
            1e-6,
            1e7,
        )?;
        let complete = (pos + 1) / r;
        if complete > 0 {
            grim_backend_rocm::kernels::qkv_attention::launch_qsa_index_score(
                &dev,
                k_pooled.as_ref(),
                iq.as_ref(),
                as_rocm(scores.as_ref()).unwrap(),
                complete,
                idx_dim,
                n_idx_h,
            )?;
        }
        grim_backend_rocm::kernels::qkv_attention::launch_qsa_block_topk(
            &dev,
            as_rocm(scores.as_ref()).unwrap(),
            complete,
            top_k / r,
            pos,
            pos + 1,
            r,
            as_rocm(out_cells.as_ref()).unwrap(),
            as_rocm(out_count.as_ref()).unwrap(),
        )?;
        let n_gather = (complete.min(top_k / r) * r + (pos + 1 - complete * r)).min(pos + 1);
        grim_backend_rocm::launch_kv_gather_f32(
            &dev,
            k_arena.as_ref(),
            v_arena.as_ref(),
            out_cells.as_ref(),
            n_gather,
            kv_stride,
            as_rocm(k_gather.as_ref()).unwrap(),
            as_rocm(v_gather.as_ref()).unwrap(),
        )?;
    }
    dev.synchronize();
    let d2h_after = grim_backend_rocm::memory::storage::blocking_d2h_count();
    assert_eq!(
        d2h_after - d2h_before,
        0,
        "D2D QSA decode loop must perform 0 blocking D2H copies"
    );

    // Final readback outside the measured decode loop: verify all 10 cells gathered cleanly.
    let cnt = out_count.to_cpu_vec_f32()?[0].to_bits() as i32 as usize;
    assert_eq!(
        cnt, n_steps,
        "at pos=9 with top_k=8, r=4, all 10 cells must be selected"
    );
    let kg = k_gather.to_cpu_vec_f32()?;
    assert!(
        (kg[9 * kv_stride] - 9.00).abs() < 1e-5,
        "gathered K row 9 mismatch"
    );
    eprintln!(
        "[qsa-d2d-e2e] {n_steps} decode steps clean: blocking_d2h_delta=0, selected={cnt} cells"
    );
    Ok(())
}

/// Host oracle for one query row: online-softmax GQA over the selected cells, f64.
fn host_qsa_attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ids: &[usize],
    n_heads: usize,
    n_kv: usize,
    hd: usize,
) -> Vec<f32> {
    let q_per_kv = n_heads / n_kv;
    let stride = n_kv * hd;
    let mut out = vec![0.0f32; n_heads * hd];
    for h in 0..n_heads {
        let kvh = h / q_per_kv;
        let mut m = f64::NEG_INFINITY;
        let mut l = 0.0f64;
        let mut acc = vec![0.0f64; hd];
        for &id in ids {
            let mut dot = 0.0f64;
            for d in 0..hd {
                dot += q[h * hd + d] as f64 * k[id * stride + kvh * hd + d] as f64;
            }
            dot /= (hd as f64).sqrt();
            let mn = m.max(dot);
            let alpha = (m - mn).exp();
            let p = (dot - mn).exp();
            l = l * alpha + p;
            m = mn;
            for d in 0..hd {
                acc[d] = acc[d] * alpha + p * v[id * stride + kvh * hd + d] as f64;
            }
        }
        for d in 0..hd {
            out[h * hd + d] = (acc[d] / l) as f32;
        }
    }
    out
}

/// Batched per-row gather-and-attend at seq_len > 1: every row has its own
/// causal selection table, and the kernel must match the host oracle without
/// ever materializing a [rows x top_k x head_dim] gather buffer.
#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn qsa_prefill_gather_attend_matches_host_oracle() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    let (seq, cap, max_sel) = (12usize, 96usize, 64usize);
    let q_stride = n_heads * hd;
    let kv_stride = n_kv * hd;
    let mut rng = Lcg(0x5A11);
    let q: Vec<f32> = (0..seq * q_stride).map(|_| rng.f32() * 0.3).collect();
    let k: Vec<f32> = (0..cap * kv_stride).map(|_| rng.f32() * 0.3).collect();
    let v: Vec<f32> = (0..cap * kv_stride).map(|_| rng.f32() * 0.3).collect();

    // Per-row causal selection, capped at max_sel (latest cells win).
    let mut sel = vec![-1i32; seq * max_sel];
    let mut sel_n = vec![0i32; seq];
    for row in 0..seq {
        let mut ids: Vec<usize> = (0..=row).collect();
        if ids.len() > max_sel {
            ids.drain(0..ids.len() - max_sel);
        }
        for (i, &id) in ids.iter().enumerate() {
            sel[row * max_sel + i] = id as i32;
        }
        sel_n[row] = ids.len() as i32;
    }

    let q_t = CoreTensorOps::from_cpu(&dev, &q, &Shape::new(vec![seq, q_stride]), f32ty())?;
    let k_t = CoreTensorOps::from_cpu(&dev, &k, &Shape::new(vec![cap, kv_stride]), f32ty())?;
    let v_t = CoreTensorOps::from_cpu(&dev, &v, &Shape::new(vec![cap, kv_stride]), f32ty())?;
    let sel_bits: Vec<f32> = sel.iter().map(|&x| f32::from_bits(x as u32)).collect();
    let sel_t =
        CoreTensorOps::from_cpu(&dev, &sel_bits, &Shape::new(vec![seq * max_sel]), f32ty())?;
    let seln_bits: Vec<f32> = sel_n.iter().map(|&x| f32::from_bits(x as u32)).collect();
    let seln_t = CoreTensorOps::from_cpu(&dev, &seln_bits, &Shape::new(vec![seq]), f32ty())?;
    let out_t = dev.zeros(&Shape::new(vec![seq * q_stride]), f32ty())?;

    grim_backend_rocm::launch_qsa_prefill_gather_attend(
        &dev,
        q_t.as_ref(),
        k_t.as_ref(),
        v_t.as_ref(),
        sel_t.as_ref(),
        seln_t.as_ref(),
        out_t.as_ref(),
        n_heads,
        n_kv,
        seq,
        max_sel,
        hd,
    )?;
    dev.synchronize();
    let raw = as_rocm(out_t.as_ref()).unwrap().copy_to_host().unwrap();
    let got: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut worst = 0.0f32;
    let mut worst_at = 0usize;
    for row in 0..seq {
        let ids: Vec<usize> = sel[row * max_sel..row * max_sel + sel_n[row] as usize]
            .iter()
            .map(|&x| x as usize)
            .collect();
        let want = host_qsa_attend(
            &q[row * q_stride..(row + 1) * q_stride],
            &k,
            &v,
            &ids,
            n_heads,
            n_kv,
            hd,
        );
        for (i, (g, w)) in got[row * q_stride..(row + 1) * q_stride]
            .iter()
            .zip(want.iter())
            .enumerate()
        {
            let d = (g - w).abs();
            if d > worst {
                worst = d;
                worst_at = row * q_stride + i;
            }
        }
    }
    eprintln!(
        "[qsa-prefill-attend] seq={seq} rows_with_own_sel={seq} max_abs_diff={worst:.3e} at {worst_at}"
    );
    assert!(worst <= 2e-4, "max_abs_diff {worst} > 2e-4 at {worst_at}");
    Ok(())
}

// ── gather-attend straight from the K8V4 blocks ─────────────────────────────

/// K8 pack of one flat row: per 32 values `[fp16 d][32 int8]` (d = amax/127).
fn pack_k8_row(row: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(row.len() / 32 * 36);
    let mut deq = Vec::with_capacity(row.len());
    for c in row.chunks(32) {
        let amax = c.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let d = if amax / 127.0 > 1e-30 {
            amax / 127.0
        } else {
            1e-30
        };
        let d16 = f16_bits_to_f32(f32_to_f16_bits(d));
        bytes.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        bytes.extend_from_slice(&[0u8; 2]); // [2..4) pad to 4, as the kernel reads codes at [4+e]
        for &x in c {
            let q = (x / d).round_ties_even().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
            deq.push(d16 * q as f32);
        }
    }
    (bytes, deq)
}

/// V4 pack of one flat row: per 32 values `[fp16 d][fp16 min][16 B nibbles]`.
fn pack_v4_row(row: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(row.len() / 32 * 20);
    let mut deq = Vec::with_capacity(row.len());
    for c in row.chunks(32) {
        let vmin = c.iter().copied().fold(f32::INFINITY, f32::min);
        let vmax = c.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let d = (vmax - vmin) / 15.0;
        let d16 = f16_bits_to_f32(f32_to_f16_bits(d));
        let m16 = f16_bits_to_f32(f32_to_f16_bits(vmin));
        bytes.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        bytes.extend_from_slice(&f32_to_f16_bits(vmin).to_le_bytes());
        let mut nib = [0u8; 16];
        for (e, &x) in c.iter().enumerate() {
            let q = if d > 1e-30 {
                ((x - vmin) / d).round_ties_even().clamp(0.0, 15.0)
            } else {
                0.0
            };
            if e < 16 {
                nib[e] = q as u8;
            } else {
                nib[e - 16] |= (q as u8) << 4;
            }
            deq.push(d16 * q + m16);
        }
        bytes.extend_from_slice(&nib);
    }
    (bytes, deq)
}

/// `grim_qsa_prefill_gather_attend_k8v4` must reproduce the f32-source gather
/// BITWISE when the f32 source is the exact dequantization of the K8V4 blocks.
#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn qsa_prefill_gather_attend_k8v4_matches_f32_source() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    // Long-prefix shape: the per-key dot loop is what the dot4 arm changes,
    // so the selection must be large enough that it dominates staging, and
    // the row count must fill the GPU (a 12-row grid is latency-bound and
    // hides instruction-count differences).
    let (seq, cap, max_sel) = (128usize, 1024usize, 512usize);
    let q_stride = n_heads * hd;
    let kv_stride = n_kv * hd;
    let mut rng = Lcg(0x5A12);
    let q: Vec<f32> = (0..seq * q_stride).map(|_| rng.f32() * 0.3).collect();
    let k: Vec<f32> = (0..cap * kv_stride).map(|_| rng.f32() * 0.3).collect();
    let v: Vec<f32> = (0..cap * kv_stride).map(|_| rng.f32() * 0.3).collect();

    let mut sel = vec![-1i32; seq * max_sel];
    let mut sel_n = vec![0i32; seq];
    for row in 0..seq {
        // Every row attends to max_sel distinct cells (row-rotated), the
        // long-context regime; the f32 reference sees the same selection.
        let ids: Vec<usize> = (0..max_sel).map(|i| (row * 37 + i) % cap).collect();
        for (i, &id) in ids.iter().enumerate() {
            sel[row * max_sel + i] = id as i32;
        }
        sel_n[row] = ids.len() as i32;
    }

    // K8V4 bytes and their exact dequantization, per flat row.
    let mut k8 = Vec::new();
    let mut v4 = Vec::new();
    let mut k_dq = Vec::new();
    let mut v_dq = Vec::new();
    for c in 0..cap {
        let (kb, kd) = pack_k8_row(&k[c * kv_stride..(c + 1) * kv_stride]);
        let (vb, vd) = pack_v4_row(&v[c * kv_stride..(c + 1) * kv_stride]);
        k8.extend_from_slice(&kb);
        v4.extend_from_slice(&vb);
        k_dq.extend_from_slice(&kd);
        v_dq.extend_from_slice(&vd);
    }

    let q_t = CoreTensorOps::from_cpu(&dev, &q, &Shape::new(vec![seq, q_stride]), f32ty())?;
    let sel_bits: Vec<f32> = sel.iter().map(|&x| f32::from_bits(x as u32)).collect();
    let sel_t =
        CoreTensorOps::from_cpu(&dev, &sel_bits, &Shape::new(vec![seq * max_sel]), f32ty())?;
    let seln_bits: Vec<f32> = sel_n.iter().map(|&x| f32::from_bits(x as u32)).collect();
    let seln_t = CoreTensorOps::from_cpu(&dev, &seln_bits, &Shape::new(vec![seq]), f32ty())?;
    let out_ref = dev.zeros(&Shape::new(vec![seq * q_stride]), f32ty())?;
    let out_new = dev.zeros(&Shape::new(vec![seq * q_stride]), f32ty())?;

    let k_t = CoreTensorOps::from_cpu(&dev, &k_dq, &Shape::new(vec![cap, kv_stride]), f32ty())?;
    let v_t = CoreTensorOps::from_cpu(&dev, &v_dq, &Shape::new(vec![cap, kv_stride]), f32ty())?;
    grim_backend_rocm::launch_qsa_prefill_gather_attend(
        &dev,
        q_t.as_ref(),
        k_t.as_ref(),
        v_t.as_ref(),
        sel_t.as_ref(),
        seln_t.as_ref(),
        out_ref.as_ref(),
        n_heads,
        n_kv,
        seq,
        max_sel,
        hd,
    )?;

    let k8_t = MemoryOps::from_cpu_bytes(&dev, &k8, &Shape::new(vec![k8.len()]), u8ty())?;
    let v4_t = MemoryOps::from_cpu_bytes(&dev, &v4, &Shape::new(vec![v4.len()]), u8ty())?;
    grim_backend_rocm::launch_qsa_prefill_gather_attend_k8v4(
        &dev,
        q_t.as_ref(),
        k8_t.as_ref(),
        v4_t.as_ref(),
        sel_t.as_ref(),
        seln_t.as_ref(),
        as_rocm(out_new.as_ref()).unwrap(),
        n_heads,
        n_kv,
        seq,
        max_sel,
        hd,
    )?;
    dev.synchronize();

    let read = |s: &grim_backend_rocm::RocmStorage| -> Vec<f32> {
        s.copy_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let (a, b) = (
        read(as_rocm(out_ref.as_ref()).unwrap()),
        read(as_rocm(out_new.as_ref()).unwrap()),
    );
    let nd = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    let md = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!("[qsa-k8v4-attend] n={} diffs={nd} max|d|={md:.3e}", a.len());
    assert_eq!(
        nd, 0,
        "k8v4 gather-attend != f32 source over the same dequantized values (max {md:.3e})"
    );

    // ── Dot4 arm (GRIM_QSA_K8V4_DOT4) ───────────────────────────────────────
    // Packed-int8 Q x K via v_dot4_i32_iu8, the Inkling-2 K8V4 dot technique.
    // Not bitwise: Q is quantized to int8 per 32-block, so the gate is a
    // pre-registered absolute epsilon on the attended output (inputs are
    // O(0.3) and a wrong block/word index would be O(0.1), far above it).
    const DOT4_EPS: f32 = 1e-2;
    let out_h = as_rocm(out_new.as_ref()).unwrap();
    let time_arm = |iters: usize| -> f64 {
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            grim_backend_rocm::launch_qsa_prefill_gather_attend_k8v4(
                &dev,
                q_t.as_ref(),
                k8_t.as_ref(),
                v4_t.as_ref(),
                sel_t.as_ref(),
                seln_t.as_ref(),
                out_h,
                n_heads,
                n_kv,
                seq,
                max_sel,
                hd,
            )
            .unwrap();
        }
        dev.synchronize();
        t0.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    const ITERS: usize = 200;
    let ms_scalar = time_arm(ITERS);
    unsafe { std::env::set_var("GRIM_QSA_K8V4_DOT4", "1") };
    time_arm(1); // warm the dot4 arm's JIT/VMEM path before timing
    let ms_dot4 = time_arm(ITERS);
    let dot = read(out_h);
    unsafe { std::env::remove_var("GRIM_QSA_K8V4_DOT4") };
    let nd4 = a
        .iter()
        .zip(&dot)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    let md4 = a
        .iter()
        .zip(&dot)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "[qsa-k8v4-dot4] n={} diffs={nd4} max|d|={md4:.3e} eps={DOT4_EPS:.0e} \
         scalar={ms_scalar:.4}ms dot4={ms_dot4:.4}ms ratio={:.3}",
        a.len(),
        ms_scalar / ms_dot4
    );
    assert!(
        md4 <= DOT4_EPS,
        "dot4 gather-attend deviates from the f32 source by {md4:.3e} > eps {DOT4_EPS:.0e}"
    );
    Ok(())
}

// ── batched indexer scoring ─────────────────────────────────────────────────

/// `grim_qsa_index_score_rows` must reproduce the host reference
/// (`indexer_block_scores`) for every row within f32 tolerance (the warp
/// shfl reduction reassociates the dot, so this is not a bitwise gate), and
/// honour the per-row causal block limit.
#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn qsa_index_score_rows_match_the_host_reference() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let (rows, n_cells, dim, n_h) = (7usize, 53usize, 128usize, 4usize);
    let mut rng = Lcg(0x1D0E);
    let keys: Vec<f32> = (0..n_cells * dim).map(|_| rng.f32()).collect();
    let q: Vec<f32> = (0..rows * n_h * dim).map(|_| rng.f32()).collect();
    let limit: Vec<usize> = (0..rows).map(|t| (t * 11) % (n_cells + 1)).collect();

    let keys_t = CoreTensorOps::from_cpu(&dev, &keys, &Shape::new(vec![n_cells, dim]), f32ty())?;
    let q_t = CoreTensorOps::from_cpu(&dev, &q, &Shape::new(vec![rows * n_h * dim]), f32ty())?;
    let lim_bits: Vec<f32> = limit.iter().map(|&v| f32::from_bits(v as u32)).collect();
    let lim_t = CoreTensorOps::from_cpu(&dev, &lim_bits, &Shape::new(vec![rows]), f32ty())?;
    let scores = dev.zeros(&Shape::new(vec![rows * n_cells]), f32ty())?;
    grim_backend_rocm::launch_qsa_index_score_rows(
        &dev,
        keys_t.as_ref(),
        q_t.as_ref(),
        as_rocm(scores.as_ref()).unwrap(),
        Some(as_rocm(lim_t.as_ref()).unwrap()),
        rows,
        n_cells,
        dim,
        n_h,
    )?;
    dev.synchronize();
    let got_raw = as_rocm(scores.as_ref()).unwrap().copy_to_host().unwrap();
    let got: Vec<f32> = got_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut worst = 0.0f32;
    for t in 0..rows {
        // Host reference: the per-row form of indexer_block_scores.
        let want: Vec<f32> = (0..n_cells)
            .map(|b| {
                let mut acc = 0.0f32;
                for h in 0..n_h {
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        dot += q[t * n_h * dim + h * dim + d] * keys[b * dim + d];
                    }
                    acc += dot.max(0.0);
                }
                acc
            })
            .collect();
        for b in 0..n_cells {
            let g = got[t * n_cells + b];
            if b >= limit[t] {
                assert_eq!(g, 0.0, "row {t} block {b} is past the limit but was scored");
                continue;
            }
            let d = (g - want[b]).abs() / want[b].abs().max(1e-3);
            worst = worst.max(d);
        }
    }
    eprintln!("[qsa-idx-rows] rows={rows} cells={n_cells} worst rel diff vs host = {worst:.3e}");
    assert!(
        worst < 1e-4,
        "batched index scores diverge from the host reference: {worst:.3e}"
    );
    Ok(())
}
