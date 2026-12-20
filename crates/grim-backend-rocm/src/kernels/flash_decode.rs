//! FlashDecoding (Split-KV Parallel Attention) for long-context single-token decode.
//! Divides the sequence dimension into `K_splits` independent thread blocks, computes partial online softmax statistics in.

pub const KERNEL_SOURCE: &str = r#"
extern "C" {

// FlashDecoding Stage 1: Partial Online Softmax per Sequence Chunk Grid: (num_heads, num_splits) Block:
// (128, 1) or (256, 1) - thread index d corresponds to head dimension.
__global__ void grim_flash_decode_stage1(
    const float* __restrict__ q,          // [num_heads, head_dim]
    const float* __restrict__ k_tensor,   // [kv_seq_len, num_kv_heads, head_dim]
    const float* __restrict__ v_tensor,   // [kv_seq_len, num_kv_heads, head_dim]
    float* __restrict__ mid_out,          // [num_splits, num_heads, head_dim]
    float* __restrict__ mid_max,          // [num_splits, num_heads]
    float* __restrict__ mid_sum,          // [num_splits, num_heads]
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int kv_seq_len,
    int num_splits,
    float inv_sqrt_d
) {
    const int h = blockIdx.x;        // query head index
    const int split_id = blockIdx.y; // sequence chunk split index
    const int d = threadIdx.x;       // head dimension lane

    if (h >= num_heads || split_id >= num_splits) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_h = h / q_per_kv;

    // Determine sequence slice for this split
    const int chunk_size = (kv_seq_len + num_splits - 1) / num_splits;
    const int start_j = split_id * chunk_size;
    const int end_j = min(kv_seq_len, start_j + chunk_size);

    if (start_j >= kv_seq_len) {
        if (d < head_dim) {
            int out_idx = (split_id * num_heads + h) * head_dim + d;
            mid_out[out_idx] = 0.0f;
        }
        if (d == 0) {
            mid_max[split_id * num_heads + h] = -1e20f;
            mid_sum[split_id * num_heads + h] = 0.0f;
        }
        return;
    }

    extern __shared__ float s_stage1_mem[];
    float* s_q = s_stage1_mem; // [head_dim]
    float* s_dot = s_stage1_mem + head_dim; // [blockDim.x]

    // Load Q into shared memory
    if (d < head_dim) {
        s_q[d] = q[h * head_dim + d];
    }
    __syncthreads();

    float running_max = -1e20f;
    float running_sum = 0.0f;
    float acc = 0.0f;

    for (int j = start_j; j < end_j; ++j) {
        const int kv_base = (j * num_kv_heads + kv_h) * head_dim;

        // Compute dot product Q . K[j] across threads in block
        float local_prod = (d < head_dim) ? (s_q[d] * k_tensor[kv_base + d]) : 0.0f;
        // In-wave reduction via butterfly shuffle
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_prod += __shfl_xor(local_prod, off);
        }
        const int wave_id = threadIdx.x >> 5;
        const int lane_id = threadIdx.x & 31;
        if (lane_id == 0) {
            s_dot[wave_id] = local_prod;
        }
        __syncthreads();

        if (threadIdx.x < 32) {
            const int num_waves = blockDim.x >> 5;
            float wave_sum = (threadIdx.x < num_waves) ? s_dot[threadIdx.x] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                wave_sum += __shfl_xor(wave_sum, off);
            }
            if (threadIdx.x == 0) {
                s_dot[0] = wave_sum;
            }
        }
        __syncthreads();
        float score = s_dot[0] * inv_sqrt_d;

        // Online softmax update
        float new_max = max(running_max, score);
        float alpha = expf(running_max - new_max);
        float beta = expf(score - new_max);

        running_sum = running_sum * alpha + beta;
        running_max = new_max;

        if (d < head_dim) {
            float v_val = v_tensor[kv_base + d];
            acc = acc * alpha + beta * v_val;
        }
    }

    if (d < head_dim) {
        int out_idx = (split_id * num_heads + h) * head_dim + d;
        mid_out[out_idx] = acc;
    }
    if (d == 0) {
        mid_max[split_id * num_heads + h] = running_max;
        mid_sum[split_id * num_heads + h] = running_sum;
    }
}

// FlashDecoding Stage 2: Merge Partials Across Sequence Splits
// Grid: (num_heads, 1) Block: (128, 1) or (256, 1)
__global__ void grim_flash_decode_stage2(
    const float* __restrict__ mid_out,  // [num_splits, num_heads, head_dim]
    const float* __restrict__ mid_max,  // [num_splits, num_heads]
    const float* __restrict__ mid_sum,  // [num_splits, num_heads]
    float* __restrict__ out,            // [num_heads, head_dim]
    int num_heads,
    int head_dim,
    int num_splits
) {
    const int h = blockIdx.x;  // query head
    const int d = threadIdx.x; // head dimension lane

    if (h >= num_heads) return;

    // Step 1: Find global maximum across splits
    float global_max = -1e20f;
    for (int s = 0; s < num_splits; ++s) {
        float m_s = mid_max[s * num_heads + h];
        if (m_s > global_max) {
            global_max = m_s;
        }
    }

    // Step 2: Compute global sum of exponentials
    float global_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float m_s = mid_max[s * num_heads + h];
        float l_s = mid_sum[s * num_heads + h];
        if (l_s > 0.0f) {
            global_sum += l_s * expf(m_s - global_max);
        }
    }

    // Step 3: Rescale and combine partial accumulators
    float final_acc = 0.0f;
    if (d < head_dim) {
        for (int s = 0; s < num_splits; ++s) {
            float m_s = mid_max[s * num_heads + h];
            float l_s = mid_sum[s * num_heads + h];
            if (l_s > 0.0f) {
                float factor = expf(m_s - global_max);
                int mid_idx = (s * num_heads + h) * head_dim + d;
                final_acc += mid_out[mid_idx] * factor;
            }
        }
        if (global_sum > 0.0f) {
            final_acc /= global_sum;
        }
        out[h * head_dim + d] = final_acc;
    }
}

// ── M-row FlashDecoding with a per-row KV length (GRIM_MTP_MROW_ATTN_KVLEN) ──
//
// Row r of an M-row verify window sits at absolute position
// `kv_seq_len - rows + r`, so its causal KV bound is
// `kv_r = kv_seq_len - rows + r + 1` - its OWN length, not the window-wide
// one. With `per_row != 0` each row also divides its range into the split
// count a SINGLE-row launch at that length would use (the static
// `(kv/256).clamp(2,64)` heuristic), and stage 2 merges exactly those splits
// in ascending order. The per-row partial-softmax triples and their merge
// order then reproduce the M=1 launch, which is what makes the window rows
// bitwise. `per_row == 0` keeps the window-wide split count for every row
// (each row still masks causally at its own bound: the pre-existing M-row
// behaviour).

// The split count for one row's own KV length, matching the host heuristic
// `flash_decode_split_count` under determinism (`(kv/256).clamp(2,64)`) and
// capped by the launch's split count.
__device__ __forceinline__ int grim_mrow_splits(int kv_r, int num_splits, int per_row) {
    if (!per_row) return num_splits;
    int sk = kv_r / 256;
    if (sk < 2) sk = 2;
    if (sk > num_splits) sk = num_splits;
    return sk;
}

// M-row stage 1. Grid: (num_heads, num_splits, rows) Block: (block_dim, 1)
__global__ void grim_flash_decode_stage1_mrows(
    const float* __restrict__ q,          // [rows, num_heads, head_dim]
    const float* __restrict__ k_tensor,   // [kv_seq_len, num_kv_heads, head_dim]
    const float* __restrict__ v_tensor,   // [kv_seq_len, num_kv_heads, head_dim]
    float* __restrict__ mid_out,          // [num_splits, rows, num_heads, head_dim]
    float* __restrict__ mid_max,          // [num_splits, rows, num_heads]
    float* __restrict__ mid_sum,          // [num_splits, rows, num_heads]
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int kv_seq_len,
    int num_splits,
    int rows,
    int per_row,
    float inv_sqrt_d
) {
    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int row = blockIdx.z;
    const int d = threadIdx.x;
    if (h >= num_heads || split_id >= num_splits || row >= rows) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_h = h / q_per_kv;

    const int kv_r = (kv_seq_len - rows + row + 1 < 0) ? 0 : (kv_seq_len - rows + row + 1);
    const int sk = grim_mrow_splits(kv_r, num_splits, per_row);
    const int chunk_size = (kv_r + sk - 1) / sk;
    const int start_j = split_id * chunk_size;
    const int end_j = (start_j + chunk_size < kv_r) ? (start_j + chunk_size) : kv_r;

    const int p_idx = (split_id * rows + row) * num_heads + h;
    if (split_id >= sk || start_j >= kv_r) {
        if (d < head_dim) {
            mid_out[p_idx * head_dim + d] = 0.0f;
        }
        if (d == 0) {
            mid_max[p_idx] = -1e20f;
            mid_sum[p_idx] = 0.0f;
        }
        return;
    }

    extern __shared__ float s_mrow_mem[];
    float* s_q = s_mrow_mem; // [head_dim]
    float* s_dot = s_mrow_mem + head_dim; // [blockDim.x]

    if (d < head_dim) {
        s_q[d] = q[(long long)row * num_heads * head_dim + h * head_dim + d];
    }
    __syncthreads();

    float running_max = -1e20f;
    float running_sum = 0.0f;
    float acc = 0.0f;

    for (int j = start_j; j < end_j; ++j) {
        const int kv_base = (j * num_kv_heads + kv_h) * head_dim;

        float local_prod = (d < head_dim) ? (s_q[d] * k_tensor[kv_base + d]) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_prod += __shfl_xor(local_prod, off);
        }
        const int wave_id = threadIdx.x >> 5;
        const int lane_id = threadIdx.x & 31;
        if (lane_id == 0) {
            s_dot[wave_id] = local_prod;
        }
        __syncthreads();

        if (threadIdx.x < 32) {
            const int num_waves = blockDim.x >> 5;
            float wave_sum = (threadIdx.x < num_waves) ? s_dot[threadIdx.x] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                wave_sum += __shfl_xor(wave_sum, off);
            }
            if (threadIdx.x == 0) {
                s_dot[0] = wave_sum;
            }
        }
        __syncthreads();
        float score = s_dot[0] * inv_sqrt_d;

        float new_max = max(running_max, score);
        float alpha = expf(running_max - new_max);
        float beta = expf(score - new_max);

        running_sum = running_sum * alpha + beta;
        running_max = new_max;

        if (d < head_dim) {
            float v_val = v_tensor[kv_base + d];
            acc = acc * alpha + beta * v_val;
        }
    }

    if (d < head_dim) {
        mid_out[p_idx * head_dim + d] = acc;
    }
    if (d == 0) {
        mid_max[p_idx] = running_max;
        mid_sum[p_idx] = running_sum;
    }
}

// M-row stage 2: per-row merge of the splits that belong to that row's own KV
// length, in ascending split order with the single-row stage 2's expressions.
// Grid: (num_heads, 1) Block: (block_dim, 1)
__global__ void grim_flash_decode_stage2_mrows(
    const float* __restrict__ mid_out,
    const float* __restrict__ mid_max,
    const float* __restrict__ mid_sum,
    float* __restrict__ out,            // [rows, num_heads, head_dim]
    int num_heads,
    int head_dim,
    int num_splits,
    int rows,
    int per_row,
    int kv_seq_len
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= num_heads) return;

    for (int row = 0; row < rows; ++row) {
        const int kv_r = (kv_seq_len - rows + row + 1 < 0) ? 0 : (kv_seq_len - rows + row + 1);
        const int sk = grim_mrow_splits(kv_r, num_splits, per_row);
        const int base = row * num_heads + h;

        float global_max = -1e20f;
        for (int s = 0; s < sk; ++s) {
            float m_s = mid_max[s * rows * num_heads + base];
            if (m_s > global_max) {
                global_max = m_s;
            }
        }

        float global_sum = 0.0f;
        for (int s = 0; s < sk; ++s) {
            float m_s = mid_max[s * rows * num_heads + base];
            float l_s = mid_sum[s * rows * num_heads + base];
            if (l_s > 0.0f) {
                global_sum += l_s * expf(m_s - global_max);
            }
        }

        float final_acc = 0.0f;
        if (d < head_dim) {
            for (int s = 0; s < sk; ++s) {
                float m_s = mid_max[s * rows * num_heads + base];
                float l_s = mid_sum[s * rows * num_heads + base];
                if (l_s > 0.0f) {
                    float factor = expf(m_s - global_max);
                    int mid_idx = ((s * rows + row) * num_heads + h) * head_dim + d;
                    final_acc += mid_out[mid_idx] * factor;
                }
            }
            if (global_sum > 0.0f) {
                final_acc /= global_sum;
            }
            out[(row * num_heads + h) * head_dim + d] = final_acc;
        }
    }
}

// ── Corrected Q8_1 GQA split-K decode for multi-slot CTAs ─────────────────
//
// grim_qkv_attention_dev_q81_gqa_splitk is wrong for a second verify row:
// (1) a wave slot beyond n_q kept js=je=0, poisoning the wave's [j_lo, j_hi)
//     union with 0;
// (2) every wave computed its own union, but sK/sV are CTA-shared and only
//     waves 0-2 load them, so a wave could consume a tile loaded for another
//     wave's range;
// (3) there was no barrier between the compute of one tile and the load of the
//     next (write-after-read).
// Here every slot's range is valid, the union is reduced across the CTA, and
// the tile is fenced before it is rewritten. Row r of a rows-row window has
// kv_r = kv_seq_len - rows + r + 1 and is partitioned exactly like a
// single-row launch at kv_r, so each row is BITWISE equal to that launch.
extern "C" __global__ void grim_qkv_attention_dev_q81_gqa_splitk_mrows(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    int num_heads,
    int num_kv_heads,
    int seq_len,
    int total,
    float inv_sqrt_d,
    int split_k
) {
    constexpr int HD = 256;
    constexpr int HEAD_BYTES = 288; // (256 / 32) * 36
    constexpr int JT = 4;
    constexpr int MAX_Q_PER_WAVE = 3;

    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int q_per_kv = num_heads / num_kv_heads;
    const int n_q = q_per_kv * seq_len;
    const long long row_bytes = (long long)num_kv_heads * HEAD_BYTES;
    const int total_h = seq_len * num_heads;

    float qreg[MAX_Q_PER_WAVE][8];
    float acc[MAX_Q_PER_WAVE][8];
    float rmax[MAX_Q_PER_WAVE];
    float rsum[MAX_Q_PER_WAVE];
    int js[MAX_Q_PER_WAVE];
    int je[MAX_Q_PER_WAVE];
    int my_lo = total;
    int my_hi = 0;
    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (8 * MAX_Q_PER_WAVE) + wave + m * 8;
        rmax[m] = -1e30f;
        rsum[m] = 0.0f;
        if (qi < n_q) {
            const int qr = qi / q_per_kv;
            const int h = kv_head * q_per_kv + (qi % q_per_kv);
            const int q_hi = total - (seq_len - 1 - qr);
            const int b_r = q_hi / split_k;
            const int r_r = q_hi % split_k;
            js[m] = split_id * b_r + (split_id < r_r ? split_id : r_r);
            je[m] = js[m] + b_r + (split_id < r_r ? 1 : 0);
            if (js[m] < my_lo) my_lo = js[m];
            if (je[m] > my_hi) my_hi = je[m];
            const float* q_row = q + ((long long)qr * num_heads + h) * HD;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                qreg[m][c] = q_row[c * 32 + lane];
                acc[m][c] = 0.0f;
            }
        } else {
            // Invalid slot: keep it out of the union (the old kernel left
            // js=je=0 here, which dragged j_lo to 0) and mask it below.
            js[m] = 0;
            je[m] = 0;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                qreg[m][c] = 0.0f;
                acc[m][c] = 0.0f;
            }
        }
    }

    // CTA-wide union: every wave must walk the same [j_lo, j_hi) range because
    // the tile and the loop barrier are shared by the whole block.
    __shared__ int s_jlo;
    __shared__ int s_jhi;
    if (tid == 0) {
        s_jlo = total;
        s_jhi = 0;
    }
    __syncthreads();
    if (lane == 0 && my_hi > my_lo) {
        atomicMin(&s_jlo, my_lo);
        atomicMax(&s_jhi, my_hi);
    }
    __syncthreads();
    const int j_lo = s_jlo;
    const int j_hi = s_jhi;

    __shared__ alignas(16) unsigned char sK[JT][HEAD_BYTES];
    __shared__ alignas(16) unsigned char sV[JT][HEAD_BYTES];
    // 288 B = 18 uint4 per token; 4 tokens = 72 uint4 total
    const int ld_t = tid / 18;
    const int ld_b = (tid % 18) * 16;

    for (int j0 = j_lo; j0 < j_hi; j0 += JT) {
        if (tid < 72) {
            const int j = j0 + ld_t;
            if (j < j_hi) {
                const long long off = (long long)j * row_bytes + (long long)kv_head * HEAD_BYTES + ld_b;
                *reinterpret_cast<uint4*>(&sK[ld_t][ld_b]) = *reinterpret_cast<const uint4*>(&k_arena[off]);
                *reinterpret_cast<uint4*>(&sV[ld_t][ld_b]) = *reinterpret_cast<const uint4*>(&v_arena[off]);
            }
        }
        __syncthreads();

        const int jt_cnt = (j0 + JT <= j_hi) ? JT : (j_hi - j0);
        for (int t = 0; t < jt_cnt; ++t) {
            float kv_k[8], kv_v[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const unsigned char* kb = &sK[t][c * 36];
                const unsigned char* vb = &sV[t][c * 36];
                const float dk = __half2float(*reinterpret_cast<const __half*>(kb));
                const float dv = __half2float(*reinterpret_cast<const __half*>(vb));
                kv_k[c] = dk * (float)(reinterpret_cast<const signed char*>(kb + 4)[lane]);
                kv_v[c] = dv * (float)(reinterpret_cast<const signed char*>(vb + 4)[lane]);
            }
            const int cur_j = j0 + t;
            #pragma unroll
            for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
                if (cur_j < js[m] || cur_j >= je[m]) continue;
                float score = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) score += qreg[m][c] * kv_k[c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) score += __shfl_xor(score, off);
                score *= inv_sqrt_d;
                const float m_new = fmaxf(rmax[m], score);
                const float sa = expf(rmax[m] - m_new);
                const float sb = expf(score - m_new);
                rmax[m] = m_new;
                rsum[m] = rsum[m] * sa + sb;
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc[m][c] = acc[m][c] * sa + sb * kv_v[c];
            }
        }
        // Fence the tile before the next iteration overwrites it.
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MAX_Q_PER_WAVE; ++m) {
        const int qi = blockIdx.z * (8 * MAX_Q_PER_WAVE) + wave + m * 8;
        if (qi >= n_q) continue;
        const int qr = qi / q_per_kv;
        const int h = kv_head * q_per_kv + (qi % q_per_kv);
        const int out_h = qr * num_heads + h;
        const int p_idx = split_id * total_h + out_h;
        if (lane == 0) {
            partial_max[p_idx] = rmax[m];
            partial_sum[p_idx] = rsum[m];
        }
        float* po = partial_out + (long long)p_idx * HD;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            po[c * 32 + lane] = acc[m][c];
        }
    }
}

} // extern "C"
"#;

/// Whether the M-row FlashDecoding arm gives each row its own KV length
/// (`GRIM_MTP_MROW_ATTN_KVLEN`, default 0). Read per call, never latched, so a
/// test or a per-model handle can toggle it between launches.
pub fn mtp_mrow_attn_kvlen_enabled() -> bool {
    match std::env::var("GRIM_MTP_MROW_ATTN_KVLEN") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | ""
        ),
        Err(_) => false,
    }
}

impl crate::RocmDevice {
    /// [`Self::launch_flash_decode_mrows_for_ab`] with the per-row arm taken
    /// from `GRIM_MTP_MROW_ATTN_KVLEN` (default 0 = window-wide split count).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_flash_decode_mrows(
        &self,
        q_storage: &crate::memory::storage::RocmStorage,
        k_storage: &crate::memory::storage::RocmStorage,
        v_storage: &crate::memory::storage::RocmStorage,
        out_storage: &crate::memory::storage::RocmStorage,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_seq_len: usize,
        rows: usize,
    ) -> grim_tensor::error::Result<*mut std::ffi::c_void> {
        self.launch_flash_decode_mrows_for_ab(
            q_storage,
            k_storage,
            v_storage,
            out_storage,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_seq_len,
            rows,
            mtp_mrow_attn_kvlen_enabled(),
        )
    }

    /// M-row FlashDecoding: one stage-1 launch for all `rows` query rows and a
    /// per-row stage-2 merge (`grim_flash_decode_stage1_mrows` /
    /// `grim_flash_decode_stage2_mrows`).
    ///
    /// `kv_seq_len` is the window-wide KV length (the LAST row's causal
    /// bound); row `r`'s own bound is `kv_seq_len - rows + r + 1`. With
    /// `per_row` each row is partitioned and merged with the split count a
    /// single-row launch at that length uses - so each row is bitwise equal to
    /// `launch_flash_decode` run alone at its own position. Without it every
    /// row keeps the window-wide split count.
    ///
    /// q is `[rows, num_heads, head_dim]`, k/v are
    /// `[kv_seq_len, num_kv_heads, head_dim]`, out is
    /// `[rows, num_heads, head_dim]` (flat row-major).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_flash_decode_mrows_for_ab(
        &self,
        q_storage: &crate::memory::storage::RocmStorage,
        k_storage: &crate::memory::storage::RocmStorage,
        v_storage: &crate::memory::storage::RocmStorage,
        out_storage: &crate::memory::storage::RocmStorage,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_seq_len: usize,
        rows: usize,
        per_row: bool,
    ) -> grim_tensor::error::Result<*mut std::ffi::c_void> {
        use grim_tensor::error::Error;

        if rows == 0 || kv_seq_len < rows {
            return Err(Error::Backend(format!(
                "flash_decode_mrows: rows={rows} must be >= 1 and <= kv_seq_len={kv_seq_len}"
            )));
        }
        let q_ptr = q_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("flash_decode_mrows: q has no device ptr".into()))?;
        let k_ptr = k_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("flash_decode_mrows: k has no device ptr".into()))?;
        let v_ptr = v_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("flash_decode_mrows: v has no device ptr".into()))?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("flash_decode_mrows: out has no device ptr".into()))?;

        // The same static heuristic the single-row launcher uses under
        // determinism; the cap is also this launch's split count.
        let num_splits = (kv_seq_len / 256).clamp(2, 64);
        let mid_out_storage = crate::memory::storage::RocmStorage::alloc_gpu(
            &grim_tensor::Shape::new(vec![num_splits, rows, num_heads, head_dim]),
            crate::dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let mid_scalar_shape = grim_tensor::Shape::new(vec![num_splits, rows, num_heads]);
        let mid_max_storage = crate::memory::storage::RocmStorage::alloc_gpu(
            &mid_scalar_shape,
            crate::dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let mid_sum_storage = crate::memory::storage::RocmStorage::alloc_gpu(
            &mid_scalar_shape,
            crate::dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let mut mid_out_ptr = crate::dev_ptr(&mid_out_storage)?;
        let mut mid_max_ptr = crate::dev_ptr(&mid_max_storage)?;
        let mut mid_sum_ptr = crate::dev_ptr(&mid_sum_storage)?;

        let block_dim = crate::HipDim3::new(head_dim.max(32).next_power_of_two() as u32, 1, 1);
        let grid_stage1 = crate::HipDim3::new(num_heads as u32, num_splits as u32, rows as u32);
        let grid_stage2 = crate::HipDim3::new(num_heads as u32, 1, 1);

        let mut qptr = q_ptr;
        let mut kptr = k_ptr;
        let mut vptr = v_ptr;
        let mut optr = out_ptr;
        let mut nh = num_heads as i32;
        let mut nkvh = num_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut klen = kv_seq_len as i32;
        let mut nsplits = num_splits as i32;
        let mut nrows = rows as i32;
        let mut per_row_i = per_row as i32;
        let mut inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

        let lds_stage1_bytes =
            (head_dim + block_dim.x as usize) * std::mem::size_of::<f32>();
        self.launch_compute_kernel_with_solution(
            "grim_flash_decode_stage1_mrows",
            grid_stage1,
            block_dim,
            &mut [
                crate::arg(&mut qptr),
                crate::arg(&mut kptr),
                crate::arg(&mut vptr),
                crate::arg(&mut mid_out_ptr),
                crate::arg(&mut mid_max_ptr),
                crate::arg(&mut mid_sum_ptr),
                crate::arg(&mut nh),
                crate::arg(&mut nkvh),
                crate::arg(&mut hd),
                crate::arg(&mut klen),
                crate::arg(&mut nsplits),
                crate::arg(&mut nrows),
                crate::arg(&mut per_row_i),
                crate::arg(&mut inv_sqrt_d),
            ],
            None,
            lds_stage1_bytes,
        )?;

        self.launch_compute_kernel(
            "grim_flash_decode_stage2_mrows",
            grid_stage2,
            block_dim,
            &mut [
                crate::arg(&mut mid_out_ptr),
                crate::arg(&mut mid_max_ptr),
                crate::arg(&mut mid_sum_ptr),
                crate::arg(&mut optr),
                crate::arg(&mut nh),
                crate::arg(&mut hd),
                crate::arg(&mut nsplits),
                crate::arg(&mut nrows),
                crate::arg(&mut per_row_i),
                crate::arg(&mut klen),
            ],
        )
    }

    /// Corrected multi-row Q8_1 GQA split-K decode
    /// (`grim_qkv_attention_dev_q81_gqa_splitk_mrows` + the shared
    /// `grim_qkv_attention_splitk_combine`).
    ///
    /// Serves `seq_len` query rows in one CTA per (split, kv head): each KV tile
    /// is read once for all q slots, and every row is partitioned exactly like
    /// a single-row launch at its own causal length, so row r is bitwise equal
    /// to a one-row launch at `kv_seq_len - seq_len + r + 1`.
    ///
    /// Scratch is pooled per (device, stream) with raw HIP pointers, never
    /// freed (a captured graph may still reference it) - the same lifetime
    /// contract as the eager split-K scratch in `qkv_attention.rs`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_qkv_attention_q81_gqa_splitk_mrows(
        &self,
        q_ptr: u64,
        k_ptr: u64,
        v_ptr: u64,
        o_ptr: u64,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        seq_len: i32,
        kv_seq_len: i32,
        inv_sqrt_d: f32,
    ) -> grim_tensor::error::Result<*mut std::ffi::c_void> {
        use grim_tensor::error::Error;

        const SPLIT_K: usize = 64;
        if head_dim != 256 {
            return Err(Error::Backend(format!(
                "q81 splitk mrows: head_dim must be 256 (kernel HD=256), got {head_dim}"
            )));
        }
        if !(1..=8).contains(&seq_len) {
            return Err(Error::Backend(format!(
                "q81 splitk mrows: seq_len={seq_len} outside 1..=8"
            )));
        }
        if num_kv_heads <= 0 || num_heads % num_kv_heads != 0 {
            return Err(Error::Backend(format!(
                "q81 splitk mrows: num_heads={num_heads} num_kv_heads={num_kv_heads}"
            )));
        }
        let total_h = seq_len as usize * num_heads as usize;
        let need_out = SPLIT_K * total_h * head_dim as usize * std::mem::size_of::<f32>();
        let need_ms = SPLIT_K * total_h * std::mem::size_of::<f32>();

        let key = (self.ordinal, self.active_stream() as u64);
        let mut pool = Q81_SPLITK_MROWS_POOL
            .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut p_out;
        let mut p_max;
        let mut p_sum;
        match pool.get(&key) {
            Some(s) if s.cap_h >= total_h => {
                p_out = s.out;
                p_max = s.max;
                p_sum = s.sum;
            }
            _ => {
                if self.is_capturing() {
                    return Err(Error::Backend(
                        "q81 splitk mrows: scratch not pre-warmed for capture".into(),
                    ));
                }
                let _g = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                let alloc = |bytes: usize| -> grim_tensor::error::Result<u64> {
                    let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
                    let rc = unsafe { crate::hipMalloc(&mut p, bytes) };
                    if rc != 0 {
                        return Err(Error::Backend(format!(
                            "q81 splitk mrows: hipMalloc({bytes}) failed: {rc}"
                        )));
                    }
                    Ok(p as u64)
                };
                p_out = alloc(need_out)?;
                p_max = alloc(need_ms)?;
                p_sum = alloc(need_ms)?;
                // Old pointers are kept, not freed: a captured graph may still
                // reference them.
                pool.insert(
                    key,
                    Q81SplitkMrowsScratch {
                        out: p_out,
                        max: p_max,
                        sum: p_sum,
                        cap_h: total_h,
                    },
                );
            }
        }
        drop(pool);

        let n_q = (num_heads / num_kv_heads) as usize * seq_len as usize;
        let mut q_p = q_ptr;
        let mut k_p = k_ptr;
        let mut v_p = v_ptr;
        let mut o_p = o_ptr;
        let mut nh = num_heads;
        let mut nkv = num_kv_heads;
        let mut sl = seq_len;
        let mut tot = kv_seq_len;
        let mut isd = inv_sqrt_d;
        let mut split_k_i = SPLIT_K as i32;
        let mut total_h_i = total_h as i32;
        let mut hd = head_dim;
        let mut om_p: u64 = 0;
        let mut os_p: u64 = 0;
        self.launch_compute_kernel(
            "grim_qkv_attention_dev_q81_gqa_splitk_mrows",
            crate::HipDim3::new(
                SPLIT_K as u32,
                nkv as u32,
                n_q.div_ceil(8 * 3).max(1) as u32,
            ),
            crate::HipDim3::new(256, 1, 1),
            &mut [
                crate::arg(&mut q_p),
                crate::arg(&mut k_p),
                crate::arg(&mut v_p),
                crate::arg(&mut p_out),
                crate::arg(&mut p_max),
                crate::arg(&mut p_sum),
                crate::arg(&mut nh),
                crate::arg(&mut nkv),
                crate::arg(&mut sl),
                crate::arg(&mut tot),
                crate::arg(&mut isd),
                crate::arg(&mut split_k_i),
            ],
        )?;
        self.launch_compute_kernel(
            "grim_qkv_attention_splitk_combine",
            crate::HipDim3::new(total_h as u32, 1, 1),
            crate::HipDim3::new(hd as u32, 1, 1),
            &mut [
                crate::arg(&mut p_out),
                crate::arg(&mut p_max),
                crate::arg(&mut p_sum),
                crate::arg(&mut o_p),
                crate::arg(&mut om_p),
                crate::arg(&mut os_p),
                crate::arg(&mut total_h_i),
                crate::arg(&mut hd),
                crate::arg(&mut split_k_i),
            ],
        )
    }
}

/// Pooled split-K scratch for [`RocmDevice::launch_qkv_attention_q81_gqa_splitk_mrows`].
struct Q81SplitkMrowsScratch {
    out: u64,
    max: u64,
    sum: u64,
    /// `seq_len * num_heads` the allocation covers.
    cap_h: usize,
}

/// Raw HIP pointers keyed by (device ordinal, stream) - never freed.
static Q81_SPLITK_MROWS_POOL: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<(usize, u64), Q81SplitkMrowsScratch>>,
> = std::sync::OnceLock::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_contains_flash_decode_stages() {
        assert!(KERNEL_SOURCE.contains("grim_flash_decode_stage1"));
        assert!(KERNEL_SOURCE.contains("grim_flash_decode_stage2"));
    }
}
