//! Full device-QSA capture-safe chain parity oracle (ROCm GPU tests only).
//!
//! Exercises the exact launch order used by `qsa_device_select_attend`:
//! `append_pool_devlen` -> `norm_rope_q` -> `index_score_devlen` ->
//! `block_topk_devlen` -> `gather_attend_k8v4_devidx`, with `len_dev` bumped
//! in-between just like `arena.append`, and compares against host
//! `qwen4exp_qsa` reference math for `seq_len` rows (including `seq_len > 1`).

use grim_core::error::{Error, Result as GrimResult};
use grim_tensor::{CoreTensorOps, Shape};

use grim_models_transformer::qwen4exp_qsa::{
    build_top_k_mask, indexer_block_scores, masked_gqa_attention, rms_norm_rows,
    select_compression_indices,
};

#[path = "qsa_k8v4_oracle.rs"]
mod qsa_k8v4_oracle;
use qsa_k8v4_oracle::{k8_round_trip, v4_round_trip};

fn read_f32(st: &grim_backend_rocm::RocmStorage, n: usize) -> GrimResult<Vec<f32>> {
    let bytes = st.copy_to_host()?;
    if bytes.len() < n * 4 {
        return Err(Error::Shape(format!(
            "oracle read_f32: {} B < {} B",
            bytes.len(),
            n * 4
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .take(n)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_i32(st: &grim_backend_rocm::RocmStorage, n: usize) -> GrimResult<Vec<i32>> {
    let bytes = st.copy_to_host()?;
    if bytes.len() < n * 4 {
        return Err(Error::Shape(format!(
            "oracle read_i32: {} B < {} B",
            bytes.len(),
            n * 4
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .take(n)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn rope_half(x: &mut [f32], base: usize, pos: f32, rotary_dim: usize, theta: f32) {
    let half = rotary_dim / 2;
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f32 / rotary_dim as f32);
        let (sin, cos) = (pos * freq).sin_cos();
        let x0 = x[base + i];
        let x1 = x[base + i + half];
        x[base + i] = x0 * cos - x1 * sin;
        x[base + i + half] = x0 * sin + x1 * cos;
    }
}

/// Host reference for `grim_ghost_raven_qsa_append_pool_devlen` over the first
/// `n_kv` raw indexer keys `[n_kv, idx_dim]`, returning the complete pooled rows
/// `[n_kv / r, idx_dim]` and the tail slots at position `pre = n_kv - seq_len`.
fn host_append_pool(
    keys: &[f32],
    n_kv: usize,
    pre: usize,
    idx_dim: usize,
    r: usize,
    norm_w: Option<&[f32]>,
    eps: f32,
    rotary_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut tail = vec![0.0f32; r * idx_dim];
    let mut tail_pre = vec![0.0f32; r * idx_dim];
    let mut pooled = vec![0.0f32; (n_kv / r) * idx_dim];
    for pos in 0..n_kv {
        tail[(pos % r) * idx_dim..(pos % r + 1) * idx_dim]
            .copy_from_slice(&keys[pos * idx_dim..(pos + 1) * idx_dim]);
        if (pos + 1) % r == 0 {
            let b = pos / r;
            let base = b * idx_dim;
            for d in 0..idx_dim {
                let mut val = 0.0f32;
                for j in 0..r {
                    val += tail[j * idx_dim + d];
                }
                pooled[base + d] = val / r as f32;
            }
            if let Some(w) = norm_w {
                rms_norm_rows(&mut pooled[base..base + idx_dim], idx_dim, w, eps);
            }
            rope_half(&mut pooled, base, (b * r) as f32, rotary_dim, theta);
        }
        if pos + 1 == pre {
            tail_pre.copy_from_slice(&tail);
        }
    }
    (pooled, tail_pre)
}

/// Host reference for `grim_ghost_raven_qsa_norm_rope_q`:
/// `[seq_len, n_idx_h, idx_dim]` RMSNorm + partial NeoX RoPE at live positions.
fn host_norm_rope_q(
    q_idx: &[f32],
    n_kv: usize,
    seq_len: usize,
    n_idx_h: usize,
    idx_dim: usize,
    norm_w: Option<&[f32]>,
    eps: f32,
    rotary_dim: usize,
    theta: f32,
) -> Vec<f32> {
    let mut out = q_idx.to_vec();
    for t in 0..seq_len {
        let pos = (n_kv - seq_len + t) as f32;
        for h in 0..n_idx_h {
            let base = (t * n_idx_h + h) * idx_dim;
            if let Some(w) = norm_w {
                rms_norm_rows(&mut out[base..base + idx_dim], idx_dim, w, eps);
            }
            rope_half(&mut out, base, pos, rotary_dim, theta);
        }
    }
    out
}

/// Runs the full capture-safe device-QSA chain on `dev` and asserts parity with
/// the host reference:
/// - pooled indexer keys, norm+RoPE queries and block scores within `1e-4`
///   (HIP libdevice `sqrtf`/`powf`/`sincosf` vs host libm);
/// - selected cell ids exact for every row;
/// - final gathered attention bitwise equal (`to_bits()`) to
///   `masked_gqa_attention` over the K8V4-round-tripped host K/V.
#[allow(clippy::too_many_arguments)]
pub fn qsa_device_chain_parity(
    dev: &grim_backend_rocm::RocmDevice,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    keys_idx: &[f32],
    q_idx: &[f32],
    norm_w: &[f32],
    n_kv: usize,
    seq_len: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    top_k: usize,
    r: usize,
    idx_dim: usize,
    n_idx_h: usize,
    rotary_dim: usize,
    eps: f32,
    theta: f32,
) -> GrimResult<()> {
    let kv_stride = kv_heads * head_dim;
    let q_dim = heads * head_dim;
    let pre = n_kv - seq_len;
    let width = top_k + r - 1;
    let max_blocks = n_kv / r + 1;
    let score_stride = max_blocks;
    let nblk = head_dim / 32;
    let k_bytes = n_kv * kv_heads * nblk * 36;
    let v_bytes = n_kv * kv_heads * nblk * 20;
    if q.len() < seq_len * q_dim
        || k.len() < n_kv * kv_stride
        || v.len() < n_kv * kv_stride
        || keys_idx.len() < n_kv * idx_dim
        || q_idx.len() < seq_len * n_idx_h * idx_dim
        || norm_w.len() < idx_dim
        || pre < r
        || rotary_dim == 0
        || rotary_dim > idx_dim
        || rotary_dim % 2 != 0
    {
        return Err(Error::Shape("qsa_device_chain_parity: invalid geometry".into()));
    }

    let (pooled_ref, tail_pre) = host_append_pool(
        keys_idx, n_kv, pre, idx_dim, r, Some(norm_w), eps, rotary_dim, theta,
    );
    let q_normed_ref = host_norm_rope_q(
        q_idx, n_kv, seq_len, n_idx_h, idx_dim, Some(norm_w), eps, rotary_dim, theta,
    );

    // Per-row host scores and exact QSA selection.
    let blk_of: Vec<i32> = (0..n_kv).map(|c| (c / r) as i32).collect();
    let mut host_sel: Vec<Vec<usize>> = Vec::with_capacity(seq_len);
    for t in 0..seq_len {
        let q_pos = pre + t;
        let complete = (q_pos + 1) / r;
        let scores_t = indexer_block_scores(
            &pooled_ref,
            &q_normed_ref[t * n_idx_h * idx_dim..],
            complete,
            n_idx_h,
            idx_dim,
            1,
        )?;
        host_sel.push(select_compression_indices(
            &scores_t, &blk_of, q_pos, n_kv, n_kv, r, top_k,
        ));
    }

    // Device buffers: persistent K8V4 arena + pre-primed indexer pool.
    let q_st = dev.from_cpu(&q[..seq_len * q_dim], &Shape::new(vec![seq_len, q_dim]), grim_tensor::DType::F32)?;
    let k_st = dev.from_cpu(k, &Shape::new(vec![n_kv * kv_stride]), grim_tensor::DType::F32)?;
    let v_st = dev.from_cpu(v, &Shape::new(vec![n_kv * kv_stride]), grim_tensor::DType::F32)?;
    let k_idx_new = dev.from_cpu(
        &keys_idx[pre * idx_dim..n_kv * idx_dim],
        &Shape::new(vec![seq_len, idx_dim]),
        grim_tensor::DType::F32,
    )?;
    let q_idx_st = dev.from_cpu(
        &q_idx[..seq_len * n_idx_h * idx_dim],
        &Shape::new(vec![seq_len * n_idx_h * idx_dim]),
        grim_tensor::DType::F32,
    )?;
    let norm_w_st = dev.from_cpu(norm_w, &Shape::new(vec![idx_dim]), grim_tensor::DType::F32)?;
    let tail_st = dev.alloc_f32_uninit(&Shape::new(vec![r * idx_dim]))?;
    tail_st.write_host_f32(&tail_pre)?;
    let complete_pre = pre / r;
    let mut pooled_init = vec![0.0f32; max_blocks * idx_dim];
    pooled_init[..complete_pre * idx_dim].copy_from_slice(&pooled_ref[..complete_pre * idx_dim]);
    let pooled_st = dev.alloc_f32_uninit(&Shape::new(vec![max_blocks * idx_dim]))?;
    pooled_st.write_host_f32(&pooled_init)?;
    let q_normed_st = dev.alloc_f32_uninit(&Shape::new(vec![seq_len * n_idx_h * idx_dim]))?;
    let scores_st = dev.alloc_f32_uninit(&Shape::new(vec![seq_len * score_stride]))?;
    let idx_st = dev.alloc_u8_uninit(seq_len * width * 4)?;
    idx_st.write_host_f32(&vec![f32::from_bits((-1i32) as u32); seq_len * width])?;
    let cnt_st = dev.alloc_u8_uninit(seq_len * 4)?;
    let len_st = dev.alloc_u8_uninit(4)?;
    // `len_dev` is an i32 cell bumped by `grim_bump_i32`, not an f32: write
    // the integer bit pattern so `grim_bump_i32_slots` advances `pre` by
    // `seq_len` instead of adding 1 to the IEEE-754 bits of `(float)pre`.
    len_st.write_host_f32(&[f32::from_bits(pre as i32 as u32)])?;

    let zeros = vec![0.0f32; (k_bytes.max(v_bytes) / 4).max(1)];
    let k8_st = dev.alloc_u8_uninit(k_bytes)?;
    let v4_st = dev.alloc_u8_uninit(v_bytes)?;
    k8_st.write_host_f32(&zeros[..k_bytes / 4])?;
    v4_st.write_host_f32(&zeros[..v_bytes / 4])?;
    let len0_st = dev.alloc_u8_uninit(4)?;
    len0_st.write_host_f32(&[0.0f32])?;
    let ring = grim_backend_rocm::KvRingPolicy::new(n_kv, 0);
    grim_backend_rocm::launch_kv_append_q81(
        dev, k_st.as_ref(), &len0_st, &k8_st, kv_stride, kv_heads, head_dim, n_kv, 1, k_bytes, ring,
    )
    .map_err(|e| Error::Backend(format!("chain oracle q81: {e}")))?;
    grim_backend_rocm::launch_kv_append_q41(
        dev, v_st.as_ref(), &len0_st, &v4_st, kv_stride, kv_heads, head_dim, n_kv, 1, v_bytes, ring,
    )
    .map_err(|e| Error::Backend(format!("chain oracle q41: {e}")))?;
    grim_backend_rocm::launch_bump_i32_slots(dev, &len0_st, n_kv, 1)
        .map_err(|e| Error::Backend(format!("chain oracle len0 bump: {e}")))?;
    // `arena.append` bumps `len_dev` before the devlen chain runs.
    grim_backend_rocm::launch_bump_i32_slots(dev, &len_st, seq_len, 1)
        .map_err(|e| Error::Backend(format!("chain oracle len bump: {e}")))?;

    grim_backend_rocm::launch_ghost_raven_qsa_append_pool_devlen(
        dev,
        k_idx_new.as_ref(),
        &tail_st,
        &pooled_st,
        Some(norm_w_st.as_ref()),
        &len_st,
        seq_len,
        r,
        idx_dim,
        rotary_dim,
        eps,
        theta,
    )
    .map_err(|e| Error::Backend(format!("chain oracle append pool: {e}")))?;
    grim_backend_rocm::launch_ghost_raven_qsa_norm_rope_q(
        dev,
        q_idx_st.as_ref(),
        Some(norm_w_st.as_ref()),
        &len_st,
        &q_normed_st,
        seq_len,
        n_idx_h,
        idx_dim,
        rotary_dim,
        eps,
        theta,
    )
    .map_err(|e| Error::Backend(format!("chain oracle norm rope q: {e}")))?;
    grim_backend_rocm::launch_ghost_raven_qsa_index_score_devlen(
        dev,
        &pooled_st,
        &q_normed_st,
        &scores_st,
        &len_st,
        seq_len,
        max_blocks,
        score_stride,
        r,
        idx_dim,
        n_idx_h,
    )
    .map_err(|e| Error::Backend(format!("chain oracle index score: {e}")))?;
    grim_backend_rocm::launch_ghost_raven_qsa_block_topk_devlen(
        dev,
        &scores_st,
        &len_st,
        &idx_st,
        &cnt_st,
        seq_len,
        score_stride,
        width,
        top_k,
        r,
    )
    .map_err(|e| Error::Backend(format!("chain oracle block topk: {e}")))?;
    dev.synchronize();

    let pooled_dev = read_f32(&pooled_st, max_blocks * idx_dim)?;
    let q_normed_dev = read_f32(&q_normed_st, seq_len * n_idx_h * idx_dim)?;
    let scores_dev = read_f32(&scores_st, seq_len * score_stride)?;
    let counts = read_i32(&cnt_st, seq_len)?;
    let idx_dev = read_i32(&idx_st, seq_len * width)?;
    let pooled_diff = max_abs_diff(&pooled_dev[..(n_kv / r) * idx_dim], &pooled_ref);
    let q_normed_diff = max_abs_diff(&q_normed_dev, &q_normed_ref);
    eprintln!(
        "[Q4-CHAIN] n_kv={n_kv} seq_len={seq_len} pooled_diff={pooled_diff:.3e} q_normed_diff={q_normed_diff:.3e}"
    );
    assert!(
        pooled_diff <= 1e-4 && q_normed_diff <= 1e-4,
        "capture-safe pool / norm+RoPE diverged from host reference"
    );
    for t in 0..seq_len {
        let complete = (pre + t + 1) / r;
        let scores_t = indexer_block_scores(
            &pooled_ref,
            &q_normed_ref[t * n_idx_h * idx_dim..],
            complete,
            n_idx_h,
            idx_dim,
            1,
        )?;
        let score_diff = max_abs_diff(
            &scores_dev[t * score_stride..t * score_stride + complete],
            &scores_t,
        );
        assert!(score_diff <= 1e-3, "row {t}: score_diff={score_diff}");
        let want = &host_sel[t];
        let got: Vec<usize> = idx_dev[t * width..t * width + counts[t] as usize]
            .iter()
            .map(|&c| c as usize)
            .collect();
        assert_eq!(
            got, want.as_slice(),
            "row {t} (q_pos={}): device selection != host select_compression_indices",
            pre + t
        );
        assert!(
            idx_dev[t * width + want.len()..(t + 1) * width]
                .iter()
                .all(|&c| c == -1),
            "row {t}: unused selection slots must be -1 padded"
        );
    }

    let out_ptr = dev.launch_ghost_raven_qsa_gather_attend_k8v4_devidx(
        q_st.as_ref(),
        &k8_st,
        &v4_st,
        &idx_st,
        width,
        width,
        &Shape::new(vec![seq_len, q_dim]),
        heads,
        kv_heads,
        head_dim,
    )?;
    dev.synchronize();
    // SAFETY: the launcher's output cell is process-lived and holds
    // `seq_len * q_dim` f32s.
    let dev_out =
        unsafe { std::slice::from_raw_parts(out_ptr as *const f32, seq_len * q_dim) }.to_vec();

    let k_dq = k8_round_trip(&k[..n_kv * kv_stride]);
    let v_dq = v4_round_trip(&v[..n_kv * kv_stride]);
    let mut host_out = Vec::with_capacity(seq_len * q_dim);
    for t in 0..seq_len {
        let mask = build_top_k_mask(n_kv, &host_sel[t], None)?;
        host_out.extend_from_slice(&masked_gqa_attention(
            &q[t * q_dim..(t + 1) * q_dim],
            &k_dq,
            &v_dq,
            heads,
            kv_heads,
            head_dim,
            1,
            n_kv,
            pre + t,
            &mask,
        )?);
    }
    assert_eq!(dev_out.len(), host_out.len());
    let mismatches = dev_out
        .iter()
        .zip(&host_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[Q4-CHAIN-PARITY] n_kv={n_kv} seq_len={seq_len} bitwise_mismatches={mismatches}/{}",
        host_out.len()
    );
    assert_eq!(
        mismatches, 0,
        "n_kv={n_kv} seq_len={seq_len}: device chain is not bitwise equal to host oracle"
    );
    Ok(())
}
