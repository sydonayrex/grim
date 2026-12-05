//! Live gfx1201 GPU gates for WS-A1 (Fused Norm+RoPE+Selective KV Append) and
//! WS-A2 (Device-only QSA block scorer + deterministic `(score DESC, idx ASC)` top-k).
//!
//! Run:
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TESTS=1 cargo test -p grim-backend-rocm --test ws_a_kernel_gates -- --include-ignored --test-threads=1

use grim_backend_rocm::memory::storage::RocmStorage;
use grim_backend_rocm::RocmDevice;
use grim_tensor::dtype::DType;
use grim_tensor::{BackendStorage, MemoryOps, Shape};

fn gpu_test_enabled() -> bool {
    matches!(
        std::env::var("GRIM_GPU_TEST").as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    ) || matches!(
        std::env::var("GRIM_RUN_GPU_TESTS").as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    )
}

fn as_rocm(b: &dyn BackendStorage) -> &RocmStorage {
    b.as_any().downcast_ref::<RocmStorage>().expect("RocmStorage")
}

fn upload_f32(dev: &RocmDevice, data: &[f32], shape: Vec<usize>) -> Box<dyn BackendStorage> {
    let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
    MemoryOps::from_cpu_bytes(dev, &bytes, &Shape::new(shape), DType::F32).expect("upload f32")
}

fn upload_i32(dev: &RocmDevice, data: &[i32], shape: Vec<usize>) -> Box<dyn BackendStorage> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    MemoryOps::from_cpu_bytes(dev, &bytes, &Shape::new(shape), DType::U32).expect("upload i32")
}

fn read_f32(s: &dyn BackendStorage) -> Vec<f32> {
    let raw = as_rocm(s).copy_to_host().expect("download f32");
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i32(s: &dyn BackendStorage) -> Vec<i32> {
    let raw = as_rocm(s).copy_to_host().expect("download i32");
    raw.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_ws_a1_fused_norm_rope_kv_selective_append_parity() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    let (batch, width, num_kv_heads, head_dim, rotary_dim, max_seq_len) =
        (2usize, 4usize, 2usize, 16usize, 8usize, 16usize);
    let num_lanes = 2usize;
    let eps = 1e-6f32;
    let rope_theta = 10000.0f32;

    let k_in: Vec<f32> = (0..batch * width * num_kv_heads * head_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();
    let v_in: Vec<f32> = (0..batch * width * num_kv_heads * head_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.2)
        .collect();
    let k_norm_w: Vec<f32> = (0..head_dim).map(|i| 0.9 + (i as f32) * 0.02).collect();

    // Seq 0 accepts 2 of 4 rows (pos 3,4) into lane 1; Seq 1 accepts 1 of 4 rows (pos 7) into lane 0.
    let positions = vec![3i32, 4, 5, 6, 7, 8, 9, 10];
    let counts = vec![2i32, 1];
    let lanes = vec![1i32, 0];

    let sentinel = -999.25f32;
    let cache_elems = num_lanes * max_seq_len * num_kv_heads * head_dim;
    let init_cache = vec![sentinel; cache_elems];

    let ki_d = upload_f32(&dev, &k_in, vec![batch, width, num_kv_heads, head_dim]);
    let vi_d = upload_f32(&dev, &v_in, vec![batch, width, num_kv_heads, head_dim]);
    let kn_d = upload_f32(&dev, &k_norm_w, vec![head_dim]);
    let pos_d = upload_i32(&dev, &positions, vec![batch, width]);
    let cnt_d = upload_i32(&dev, &counts, vec![batch]);
    let lane_d = upload_i32(&dev, &lanes, vec![batch]);
    let kc_d = upload_f32(&dev, &init_cache, vec![num_lanes, max_seq_len, num_kv_heads, head_dim]);
    let vc_d = upload_f32(&dev, &init_cache, vec![num_lanes, max_seq_len, num_kv_heads, head_dim]);

    dev.fused_norm_rope_kv_append_into(
        as_rocm(ki_d.as_ref()),
        as_rocm(vi_d.as_ref()),
        Some(as_rocm(kn_d.as_ref())),
        as_rocm(pos_d.as_ref()),
        as_rocm(cnt_d.as_ref()),
        as_rocm(lane_d.as_ref()),
        as_rocm(kc_d.as_ref()),
        as_rocm(vc_d.as_ref()),
        batch,
        width,
        num_kv_heads,
        head_dim,
        rotary_dim,
        max_seq_len,
        eps,
        rope_theta,
    )
    .expect("fused_norm_rope_kv_append_into");
    dev.synchronize();

    let got_kc = read_f32(kc_d.as_ref());
    let got_vc = read_f32(vc_d.as_ref());

    // Build exact CPU reference.
    let mut ref_kc = init_cache.clone();
    let mut ref_vc = init_cache.clone();
    for b in 0..batch {
        for w in 0..(counts[b] as usize) {
            let pos = positions[b * width + w] as usize;
            let lane = lanes[b] as usize;
            let slot = pos % max_seq_len;
            for h in 0..num_kv_heads {
                let in_base = ((b * width + w) * num_kv_heads + h) * head_dim;
                let dst_base = ((lane * max_seq_len + slot) * num_kv_heads + h) * head_dim;
                let ss: f32 = k_in[in_base..in_base + head_dim].iter().map(|x| x * x).sum();
                let inv_rms = 1.0 / (ss / head_dim as f32 + eps).sqrt();
                let normed: Vec<f32> = (0..head_dim)
                    .map(|d| k_in[in_base + d] * inv_rms * k_norm_w[d])
                    .collect();
                let half = rotary_dim / 2;
                for d in 0..head_dim {
                    ref_kc[dst_base + d] = if d < rotary_dim {
                        let pair = if d < half { d } else { d - half };
                        let freq = rope_theta.powf(-2.0 * pair as f32 / rotary_dim as f32);
                        let ang = pos as f32 * freq;
                        let (cs, sn) = (ang.cos(), ang.sin());
                        if d < half {
                            normed[pair] * cs - normed[pair + half] * sn
                        } else {
                            normed[pair] * sn + normed[pair + half] * cs
                        }
                    } else {
                        normed[d]
                    };
                    ref_vc[dst_base + d] = v_in[in_base + d];
                }
            }
        }
    }

    let max_k_err = got_kc.iter().zip(ref_kc.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_k_err < 1e-5, "WS-A1 k_cache max_err={max_k_err}");
    assert_eq!(got_vc, ref_vc, "WS-A1 v_cache must match bitwise (including untouched rejected slots)");
}

#[test]
#[ignore = "needs GRIM_GPU_TEST=1"]
fn gpu_ws_a2_qsa_block_score_and_deterministic_tie_breaking_topk() {
    if !gpu_test_enabled() {
        return;
    }
    let dev = RocmDevice::new(0);
    // n_kv = 18 with compress_ratio = 4 -> 5 blocks (block 4 is incomplete tail -> +1e9 bias).
    // Blocks 1 and 2 are identical to force exact score ties and prove (score DESC, idx ASC) tie-breaking!
    let (n_kv, idx_dim, n_idx_h, compress_ratio, max_cells, top_k) =
        (18usize, 8usize, 4usize, 4usize, 32usize, 10usize);
    let n_blocks = n_kv.div_ceil(compress_ratio);

    let mut pooled_k = vec![0.0f32; n_blocks * idx_dim];
    for b in 0..n_blocks {
        let src_b = if b == 2 { 1 } else { b }; // Force exact tie between block 1 and block 2!
        for d in 0..idx_dim {
            pooled_k[b * idx_dim + d] = ((src_b * 5 + d) as f32 - 6.0) * 0.1;
        }
    }
    let q_idx: Vec<f32> = (0..n_idx_h * idx_dim)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.2)
        .collect();

    let pk_d = upload_f32(&dev, &pooled_k, vec![n_blocks, idx_dim]);
    let qi_d = upload_f32(&dev, &q_idx, vec![n_idx_h, idx_dim]);
    let st_d = upload_i32(&dev, &[n_kv as i32], vec![1]);
    let cs_d = upload_f32(&dev, &vec![0.0f32; max_cells], vec![max_cells]);
    let ti_d = upload_i32(&dev, &vec![-1i32; top_k], vec![top_k]);

    dev.qsa_block_score_and_topk_into(
        as_rocm(pk_d.as_ref()),
        as_rocm(qi_d.as_ref()),
        None,
        as_rocm(st_d.as_ref()),
        as_rocm(cs_d.as_ref()),
        as_rocm(ti_d.as_ref()),
        idx_dim,
        n_idx_h,
        compress_ratio,
        max_cells,
        top_k,
    )
    .expect("qsa_block_score_and_topk_into");
    dev.synchronize();

    let got_scores = read_f32(cs_d.as_ref());
    let got_top = read_i32(ti_d.as_ref());

    // Exact CPU reference with total order (score DESC, cell_idx ASC).
    let mut ref_scores = vec![0.0f32; n_kv];
    for b in 0..n_blocks {
        let mut tot = 0.0f32;
        for h in 0..n_idx_h {
            let dot: f32 = (0..idx_dim)
                .map(|d| pooled_k[b * idx_dim + d] * q_idx[h * idx_dim + d])
                .sum();
            if dot > 0.0 {
                tot += dot;
            }
        }
        if b == n_blocks - 1 && n_kv % compress_ratio != 0 {
            tot += 1e9f32;
        }
        for r in 0..compress_ratio {
            let c = b * compress_ratio + r;
            if c < n_kv {
                ref_scores[c] = tot;
            }
        }
    }
    let max_s_err = got_scores[..n_kv]
        .iter()
        .zip(ref_scores.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_s_err < 1e-4, "WS-A2 cell_scores max_err={max_s_err}");

    let mut ranked: Vec<(f32, i32)> = ref_scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i as i32))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let ref_top: Vec<i32> = ranked.into_iter().take(top_k).map(|(_, i)| i).collect();
    assert_eq!(
        got_top, ref_top,
        "WS-A2 deterministic top-k must match host (score DESC, idx ASC) bitwise even on exact ties"
    );
}
