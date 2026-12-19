//! GPU-Accelerated Speculative Decoding Rejection Sampler for ROCm.
//! Performs device-side modified rejection sampling and residual distribution recovery sampling without host-device synchronization round-trips.

pub const KERNEL_SOURCE: &str = r#"
extern "C" {

// GPU Speculative Rejection Sampling Kernel Grid: (batch_size, 1) Block:
// (256, 1) - thread index mapped across vocab reduction
__global__ void grim_speculative_rejection_sample(
    const float* __restrict__ target_probs,   // [batch_size, num_draft_tokens + 1, vocab_size]
    const float* __restrict__ draft_probs,    // [batch_size, num_draft_tokens, vocab_size]
    const int* __restrict__ draft_tokens,     // [batch_size, num_draft_tokens]
    const float* __restrict__ uniform_rands,  // [batch_size, num_draft_tokens + 1]
    int* __restrict__ accepted_tokens,        // [batch_size, num_draft_tokens + 1]
    int* __restrict__ accepted_lens,          // [batch_size]
    int batch_size,
    int num_draft_tokens,
    int vocab_size
) {
    const int b = blockIdx.x; // batch index
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    if (b >= batch_size) return;

    // Single-thread coordinator for sequential draft verification
    if (tid == 0) {
        int accepted_count = 0;
        bool rejected = false;

        for (int k = 0; k < num_draft_tokens; ++k) {
            const int draft_tok = draft_tokens[b * num_draft_tokens + k];
            if (draft_tok < 0 || draft_tok >= vocab_size) {
                rejected = true;
                break;
            }

            const float p = target_probs[(b * (num_draft_tokens + 1) + k) * vocab_size + draft_tok];
            const float q = draft_probs[(b * num_draft_tokens + k) * vocab_size + draft_tok];
            const float r = uniform_rands[b * (num_draft_tokens + 1) + k];

            const float accept_prob = (q > 0.0f) ? fminf(1.0f, p / q) : 1.0f;

            if (r <= accept_prob) {
                // Accepted token
                accepted_tokens[b * (num_draft_tokens + 1) + accepted_count] = draft_tok;
                accepted_count++;
            } else {
                // Rejected at position k: sample from residual distribution max(0, P - Q)
                rejected = true;
                float sum_res = 0.0f;
                for (int v = 0; v < vocab_size; ++v) {
                    float pv = target_probs[(b * (num_draft_tokens + 1) + k) * vocab_size + v];
                    float qv = draft_probs[(b * num_draft_tokens + k) * vocab_size + v];
                    float diff = fmaxf(0.0f, pv - qv);
                    sum_res += diff;
                }

                float sample_r = uniform_rands[b * (num_draft_tokens + 1) + num_draft_tokens] * (sum_res > 0.0f ? sum_res : 1.0f);
                float cum_sum = 0.0f;
                int sampled_tok = 0;
                for (int v = 0; v < vocab_size; ++v) {
                    float pv = target_probs[(b * (num_draft_tokens + 1) + k) * vocab_size + v];
                    float qv = draft_probs[(b * num_draft_tokens + k) * vocab_size + v];
                    cum_sum += fmaxf(0.0f, pv - qv);
                    if (cum_sum >= sample_r) {
                        sampled_tok = v;
                        break;
                    }
                }
                accepted_tokens[b * (num_draft_tokens + 1) + accepted_count] = sampled_tok;
                accepted_count++;
                break;
            }
        }

        // If all draft tokens accepted, sample bonus token from target_probs[num_draft_tokens]
        if (!rejected) {
            float sample_r = uniform_rands[b * (num_draft_tokens + 1) + num_draft_tokens];
            float cum_sum = 0.0f;
            int bonus_tok = 0;
            for (int v = 0; v < vocab_size; ++v) {
                cum_sum += target_probs[(b * (num_draft_tokens + 1) + num_draft_tokens) * vocab_size + v];
                if (cum_sum >= sample_r) {
                    bonus_tok = v;
                    break;
                }
            }
            accepted_tokens[b * (num_draft_tokens + 1) + accepted_count] = bonus_tok;
            accepted_count++;
        }

        accepted_lens[b] = accepted_count;
    }
}

// GPU Direct Logits Argmax Sampler (Zero-CPU Greedy
// Token Selection) Grid: (batch_size, 1) Block: (256, 1)
__global__ void grim_sample_logits_argmax(
    const float* __restrict__ logits,  // [batch_size, vocab_size]
    int* __restrict__ out_tokens,       // [batch_size]
    int batch_size,
    int vocab_size
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= batch_size) return;

    const float* b_logits = &logits[b * vocab_size];

    __shared__ float s_max_val[256];
    __shared__ int s_max_idx[256];

    // -INFINITY (not -1e30) so a finite row below -1e30 still selects its max;
    // index 0 is the contract's answer for an all -inf / all-NaN row.
    float local_max = -INFINITY;
    int local_idx = 0;

    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float val = b_logits[v];
        if (val > local_max) {
            local_max = val;
            local_idx = v;
        }
    }

    s_max_val[tid] = local_max;
    s_max_idx[tid] = local_idx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            // Strict > keeps the lower tid on a tie, and tid != index order, so
            // ties must also compare the indices (contract: lowest index wins).
            if (s_max_val[tid + stride] > s_max_val[tid]
                || (s_max_val[tid + stride] == s_max_val[tid]
                    && s_max_idx[tid + stride] < s_max_idx[tid])) {
                s_max_val[tid] = s_max_val[tid + stride];
                s_max_idx[tid] = s_max_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_tokens[b] = s_max_idx[0];
    }
}

// float4-streaming, warp-first variant of grim_sample_logits_argmax (F2).
// Same row contract: lowest index on ties, NaN never selected, all -inf /
// all-NaN row -> index 0. Grid: (batch_size, 1) Block: (256, 1) - one block
// per row, so 8 warps of 32 lanes.
__global__ void grim_sample_logits_argmax_v4(
    const float* __restrict__ logits,  // [batch_size, vocab_size]
    int* __restrict__ out_tokens,       // [batch_size]
    int batch_size,
    int vocab_size
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= batch_size) return;

    const float* b_logits = &logits[b * vocab_size];

    // One slot per 32-lane logical warp (256 threads -> 8; 32 covers 1024).
    __shared__ float s_max_val[32];
    __shared__ int s_max_idx[32];

    float best = -INFINITY;
    int best_idx = 0;

    const int vec_n = vocab_size >> 2;
    if ((((unsigned long long)b_logits) & 15ull) == 0ull) {
        // float4 streaming: four consecutive logits per step, folded in
        // ASCENDING index order with a strict >, so a tie inside the thread
        // keeps the lowest index (same rule as the scalar walk).
        const float4* v_logits = reinterpret_cast<const float4*>(b_logits);
        for (int g = tid; g < vec_n; g += blockDim.x) {
            const float4 x = v_logits[g];
            const int base = g << 2;
            if (x.x > best) { best = x.x; best_idx = base; }
            if (x.y > best) { best = x.y; best_idx = base + 1; }
            if (x.z > best) { best = x.z; best_idx = base + 2; }
            if (x.w > best) { best = x.w; best_idx = base + 3; }
        }
        // Tail (vocab_size % 4): indices above every float4 element.
        for (int v = (vec_n << 2) + tid; v < vocab_size; v += blockDim.x) {
            const float x = b_logits[v];
            if (x > best) { best = x; best_idx = v; }
        }
    } else {
        // Row base not 16B-aligned: scalar walk (same as the original).
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            const float x = b_logits[v];
            if (x > best) { best = x; best_idx = v; }
        }
    }

    // Warp-first reduction: 5-step XOR butterfly carrying (value, index) with
    // equal value -> lower index. Width 32 is explicit so the butterfly is
    // correct even on a wave64 target; RDNA4's wave is already 32.
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best, off, 32);
        const int oi = __shfl_xor(best_idx, off, 32);
        if (ov > best || (ov == best && oi < best_idx)) {
            best = ov;
            best_idx = oi;
        }
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) {
        s_max_val[warp] = best;
        s_max_idx[warp] = best_idx;
    }
    __syncthreads();

    // Warp 0 reduces the per-warp leaders with the same rule. Lanes past the
    // warp count start at -inf/0 and can never outrank a real warp.
    if (warp == 0) {
        float wv = (lane < nwarps) ? s_max_val[lane] : -INFINITY;
        int wi = (lane < nwarps) ? s_max_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(wv, off, 32);
            const int oi = __shfl_xor(wi, off, 32);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) out_tokens[b] = wi;
    }
}

// GPU Stochastic Sampler (WI-X3): temperature + top-k filter + Gumbel-max sampled argmax, all on device.
// D2H transfers only the chosen token id.
__global__ void grim_sample_stochastic(
    const float* __restrict__ logits,   // [batch_size, vocab_size]
    int* __restrict__ out_tokens,       // [batch_size]
    float temperature,
    int top_k,
    unsigned long long seed,
    int batch_size,
    int vocab_size
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= batch_size) return;

    const float* b_logits = &logits[b * vocab_size];

    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    // Per-thread LCG stream (cheap, reproducible from `seed`).
    unsigned long long rng = seed * 6364136223846793005ULL
        + (unsigned long long)(b * blockDim.x + tid) * 1442695040888963407ULL;

    // Pass 1: top-k via threshold refinement. For top_k==0
    // (disabled) the threshold is -inf and every logit passes.
    float t_lo = -1e30f, t_hi = 1e30f;
    float threshold = -1e30f;
    if (top_k > 0 && top_k < vocab_size) {
        // Narrow the threshold until at least top_k logits pass. 64 iterations
        // of bisection over the float range is ample for logit magnitudes.
        for (int it = 0; it < 64; ++it) {
            float mid = 0.5f * (t_lo + t_hi);
            int count = 0;
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                if (b_logits[v] >= mid) count++;
            }
            // Block-wide sum of counts.
            s_val[tid] = (float)count;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) s_val[tid] += s_val[tid + stride];
                __syncthreads();
            }
            if ((int)s_val[0] >= top_k) t_lo = mid; else t_hi = mid;
            threshold = t_lo;
        }
    }

    // Pass 2: Gumbel-max over surviving candidates.
    // score(v) = logit(v)/temperature + gumbel_noise(v) The max of Gumbel-perturbed scores is a sample from softmax(logits/T).
    float local_best = -1e30f;
    int local_tok = 0;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float val = b_logits[v];
        if (val < threshold) continue;
        // Uniform in (0, 1] from LCG, then inverse-CDF to Gumbel.
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        float u = (float)((rng >> 11) & 0x1FFFFFFF) / (float)0x20000000;
        u = fmaxf(u, 1e-7f);
        float g = -logf(-logf(u));
        float score = val / fmaxf(temperature, 1e-6f) + g;
        if (score > local_best) {
            local_best = score;
            local_tok = v;
        }
    }

    s_val[tid] = local_best;
    s_idx[tid] = local_tok;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_tokens[b] = s_idx[0];
    }
}

// GPU Fused Tree Speculation Verifier (Medusa / Eagle Tree Verification) Evaluates tree candidates in parallel on-chip.
// Each warp/block evaluates one candidate tree path against target logits, extracting the longest accepted prefix.
__global__ void grim_speculative_tree_verify(
    const int* __restrict__ candidate_paths,      // [num_paths, max_path_len]
    const float* __restrict__ target_logits,       // [max_path_len, vocab_size]
    const int* __restrict__ path_lens,            // [num_paths]
    int* __restrict__ best_path_idx,              // [1] - selected optimal path
    int* __restrict__ best_accepted_len,          // [1] - number of accepted tokens
    int num_paths,
    int max_path_len,
    int vocab_size
) {
    // Single-block reduction: every path lives in one block so the shared
    // reduction is fully initialised and ties resolve deterministically to the
    // lowest path id. The previous multi-block version read uninitialised
    // shared memory on blocks other than block 0 and resolved ties via
    // atomicExch from arbitrary threads.
    __shared__ int s_len[256];
    __shared__ int s_idx[256];

    const int tid = threadIdx.x;
    const int path_id = tid;
    int accepted_len = 0;
    if (blockIdx.x == 0 && path_id < num_paths) {
        const int cur_path_len = path_lens[path_id];
        for (int step = 0; step < cur_path_len && step < max_path_len; ++step) {
            const int draft_tok = candidate_paths[path_id * max_path_len + step];
            float max_logit = -1e30f;
            int target_argmax = 0;
            const float* step_logits = &target_logits[step * vocab_size];
            for (int v = 0; v < vocab_size; ++v) {
                if (step_logits[v] > max_logit) {
                    max_logit = step_logits[v];
                    target_argmax = v;
                }
            }
            if (draft_tok == target_argmax) {
                accepted_len++;
            } else {
                break;
            }
        }
    }
    s_len[tid] = accepted_len;
    s_idx[tid] = (blockIdx.x == 0 && path_id < num_paths) ? path_id : 0x7fffffff;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            bool better = (s_len[tid + stride] > s_len[tid])
                || (s_len[tid + stride] == s_len[tid] && s_idx[tid + stride] < s_idx[tid]);
            if (better) {
                s_len[tid] = s_len[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (blockIdx.x == 0 && tid == 0) {
        atomicExch(best_accepted_len, s_len[0]);
        atomicExch(best_path_idx, s_idx[0] == 0x7fffffff ? 0 : s_idx[0]);
    }
}

} // extern "C"
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_contains_speculative_sampler() {
        assert!(KERNEL_SOURCE.contains("grim_speculative_rejection_sample"));
        assert!(KERNEL_SOURCE.contains("grim_sample_logits_argmax"));
        assert!(KERNEL_SOURCE.contains("grim_sample_stochastic"));
        assert!(KERNEL_SOURCE.contains("grim_speculative_tree_verify"));
    }
}
