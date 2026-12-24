//! GPU-Accelerated Speculative Decoding Rejection Sampler for ROCm.
//! Performs device-side modified rejection sampling and residual distribution recovery sampling without host-device synchronization round-trips.

pub const KERNEL_SOURCE: &str = r#"
extern "C" {

// Shared body of the rejection sampler. `accepted_tokens`/`accepted_lens` and
// `packed_out` are alternative outputs; either may be null. `packed_out` is
// [batch_size][1 + num_draft_tokens + 1] u32: accepted_len, then the emitted
// ids - so ONE device-to-host copy returns both.
__device__ __forceinline__ void grim_spec_rejection_body(
    const float* __restrict__ target_probs,   // [batch_size, num_draft_tokens + 1, vocab_size]
    const float* __restrict__ draft_probs,    // [batch_size, num_draft_tokens, vocab_size]
    const int* __restrict__ draft_tokens,     // [batch_size, num_draft_tokens]
    const float* __restrict__ uniform_rands,  // [batch_size, num_draft_tokens + 1]
    int* __restrict__ accepted_tokens,        // [batch_size, num_draft_tokens + 1] or null
    int* __restrict__ accepted_lens,          // [batch_size] or null
    unsigned int* __restrict__ packed_out,    // [batch_size][num_draft_tokens + 2] or null
    int batch_size,
    int num_draft_tokens,
    int vocab_size
) {
    const int at_stride = num_draft_tokens + 1;
    const int pk_stride = num_draft_tokens + 2;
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
                if (accepted_tokens) accepted_tokens[b * at_stride + accepted_count] = draft_tok;
                if (packed_out) packed_out[b * pk_stride + 1 + accepted_count] = (unsigned int)draft_tok;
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
                if (accepted_tokens) accepted_tokens[b * at_stride + accepted_count] = sampled_tok;
                if (packed_out) packed_out[b * pk_stride + 1 + accepted_count] = (unsigned int)sampled_tok;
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
            if (accepted_tokens) accepted_tokens[b * at_stride + accepted_count] = bonus_tok;
            if (packed_out) packed_out[b * pk_stride + 1 + accepted_count] = (unsigned int)bonus_tok;
            accepted_count++;
        }

        if (accepted_lens) accepted_lens[b] = accepted_count;
        if (packed_out) packed_out[b * pk_stride] = (unsigned int)accepted_count;
    }
}

// GPU Speculative Rejection Sampling Kernel Grid: (batch_size, 1) Block:
// (256, 1) - thread index mapped across vocab reduction
__global__ void grim_speculative_rejection_sample(
    const float* __restrict__ target_probs,
    const float* __restrict__ draft_probs,
    const int* __restrict__ draft_tokens,
    const float* __restrict__ uniform_rands,
    int* __restrict__ accepted_tokens,
    int* __restrict__ accepted_lens,
    int batch_size,
    int num_draft_tokens,
    int vocab_size
) {
    grim_spec_rejection_body(target_probs, draft_probs, draft_tokens, uniform_rands,
                             accepted_tokens, accepted_lens, 0,
                             batch_size, num_draft_tokens, vocab_size);
}

// Packed variant: `packed_out` carries accepted_len + the emitted ids, so the
// host reads the whole accept result with ONE device-to-host copy.
__global__ void grim_speculative_rejection_sample_packed(
    const float* __restrict__ target_probs,
    const float* __restrict__ draft_probs,
    const int* __restrict__ draft_tokens,
    const float* __restrict__ uniform_rands,
    unsigned int* __restrict__ packed_out,
    int batch_size,
    int num_draft_tokens,
    int vocab_size
) {
    grim_spec_rejection_body(target_probs, draft_probs, draft_tokens, uniform_rands,
                             0, 0, packed_out,
                             batch_size, num_draft_tokens, vocab_size);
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

// ── Speculative verify sampling transforms (device mirror of the host
// logits_to_probs chain) ────────────────────────────────────────────────────
// Per row of the M-row verify window, reproduce the host chain of
// `grim_core::sampler::logits_to_probs_with_params` (the chain
// grim-speculative::hooks::verify applies to p and q alike):
//   baseline (min_p <= 0): repeat penalty -> /T -> top-k mask -> softmax ->
//                          top-p truncate+renorm
//   min-p    (min_p >  0): repeat penalty -> T=1 softmax -> top-k ->
//                          renorm -> top-p -> renorm -> min-p floor ->
//                          renorm -> p^(1/T) -> renorm (degenerate guard:
//                          fall back to the unfiltered softmax)
// The output rows are probability rows the existing rejection samplers
// (grim_speculative_rejection_sample[_packed]) consume unchanged.
//
// Determinism contract: one workgroup of GRIM_SPEC_TF_BLOCK threads per row;
// every reduction is a fixed-stride shared-memory tree (or a fixed serial
// scan) — no atomics, no cross-workgroup accumulation, order independent of
// the row width — so results are run-to-run deterministic. Numeric tolerance
// vs the host reference (documented, tests/spec_sampling_transforms.rs):
// probabilities match within fp32 reassociation of the reduction trees plus
// expf/powf ulp differences (measured <= 2 ulp relative on the parity matrix);
// token-level decisions (argmax, accept, sampled id) match exactly whenever
// candidate probabilities are farther apart than that tolerance.
#define GRIM_SPEC_TF_BLOCK 256

// IEEE-monotone float -> u32 key: negative floats (incl. -0.0 handled by the
// loader's +0.0 canonicalization) map below non-negatives; within each sign
// the order is the float order. The host's partial_cmp treats -0.0 == +0.0,
// so the loader canonicalizes -0.0 to +0.0 before any key is taken.
__device__ __forceinline__ unsigned int grim_spec_f32_key(float f) {
    const unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float grim_spec_key_f32(unsigned int u) {
    // Inverse of grim_spec_f32_key: a set high bit means the key came from a
    // non-negative float (bits = u & 0x7FFFFFFF); a clear high bit means a
    // negative float (bits = ~u).
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
}

// Block-wide max. All threads call; every thread returns the same value.
// Fixed-stride tree, so the association is identical for any row width.
__device__ float grim_spec_block_max(float v, float* s, int tid) {
    s[tid] = v;
    __syncthreads();
    for (int stride = GRIM_SPEC_TF_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] = fmaxf(s[tid], s[tid + stride]);
        __syncthreads();
    }
    return s[0];
}

// Block-wide sum. All threads call; fixed-stride tree.
__device__ float grim_spec_block_sum(float v, float* s, int tid) {
    s[tid] = v;
    __syncthreads();
    for (int stride = GRIM_SPEC_TF_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    return s[0];
}

// Block-wide argmax, ties -> lowest index. All threads call.
__device__ void grim_spec_block_argmax(float v, int idx, float* sv, int* si, int tid) {
    sv[tid] = v;
    si[tid] = idx;
    __syncthreads();
    for (int stride = GRIM_SPEC_TF_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (sv[tid + stride] > sv[tid]
                || (sv[tid + stride] == sv[tid] && si[tid + stride] < si[tid])) {
                sv[tid] = sv[tid + stride];
                si[tid] = si[tid + stride];
            }
        }
        __syncthreads();
    }
}

// Exact kth-largest value of row[0..n) under the key order (no sorting):
// 32-step bisection over the u32 key domain against the monotone predicate
// count(key >= x) >= k. The converged lo is exactly the kth element's key,
// so ties at the threshold resolve the same way the host's stable descending
// sort does. All threads call; every thread returns the same float.
__device__ float grim_spec_kth_largest(const float* row, int n, int k, float* s, int tid) {
    unsigned int lo = 0u, hi = 0xFFFFFFFFu;  // P(lo) true (all keys >= 0), P(hi) false
    for (int it = 0; it < 32; ++it) {
        const unsigned int mid = lo + ((hi - lo) >> 1);
        float cnt = 0.0f;
        for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
            cnt += (grim_spec_f32_key(row[v]) >= mid) ? 1.0f : 0.0f;
        }
        const float total = grim_spec_block_sum(cnt, s, tid);
        if (total >= (float)k) lo = mid; else hi = mid;
    }
    return grim_spec_key_f32(lo);
}

// Host-identical top-k: keep the k highest values, ties at the threshold
// broken toward the LOWER index (the host sorts stably descending, so among
// equal values the earlier index survives). Masked slots are written
// `masked` (logits: -inf, probabilities: 0). All threads call.
__device__ void grim_spec_topk_mask(float* row, int* keep, int n, int k, float masked,
                                    float* s, int tid) {
    const float t = grim_spec_kth_largest(row, n, k, s, tid);
    const unsigned int tkey = grim_spec_f32_key(t);
    float g = 0.0f;
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
        g += (grim_spec_f32_key(row[v]) > tkey) ? 1.0f : 0.0f;
    }
    const int ties_rem = k - (int)grim_spec_block_sum(g, s, tid);
    // Decision pass reads only original values (writes happen after the barrier).
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
        const unsigned int key = grim_spec_f32_key(row[v]);
        if (key > tkey) { keep[v] = 1; continue; }
        if (key < tkey) { keep[v] = 0; continue; }
        int before = 0;
        for (int j = 0; j < v; ++j) {
            before += (grim_spec_f32_key(row[j]) == tkey) ? 1 : 0;
        }
        keep[v] = (before < ties_rem) ? 1 : 0;
    }
    __syncthreads();
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
        if (!keep[v]) row[v] = masked;
    }
    __syncthreads();
}

// Host-identical top-p (nucleus): keep every element whose exclusive prefix
// mass in the stable-descending order is < top_p (the cutoff element itself
// has prefix < top_p, everything after it has prefix >= top_p). Boundary
// ties: within a group of equal probabilities the index order decides, again
// matching the host's stable sort. When the total mass never reaches top_p
// the host keeps everything, and so does this (pre-checked). All threads call.
__device__ void grim_spec_topp_mask(const float* row, int* keep, int n, float top_p,
                                    float* s, int tid) {
    float local_total = 0.0f;
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) local_total += row[v];
    if (grim_spec_block_sum(local_total, s, tid) < top_p) {
        for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) keep[v] = 1;
        __syncthreads();
        return;
    }
    // Largest value b with mass({key >= b}) >= top_p: 32-step exact bisection.
    // mass({> b}) < top_p always, so only b's own tie group can straddle the cut.
    unsigned int lo = 0u, hi = 0xFFFFFFFFu;
    for (int it = 0; it < 32; ++it) {
        const unsigned int mid = lo + ((hi - lo) >> 1);
        float mass = 0.0f;
        for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
            const float p = row[v];
            mass += (grim_spec_f32_key(p) >= mid) ? p : 0.0f;
        }
        const float total = grim_spec_block_sum(mass, s, tid);
        if (total >= top_p) lo = mid; else hi = mid;
    }
    const unsigned int bkey = lo;
    float above = 0.0f;
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
        const float p = row[v];
        above += (grim_spec_f32_key(p) > bkey) ? p : 0.0f;
    }
    const float m_above = grim_spec_block_sum(above, s, tid);
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
        const unsigned int key = grim_spec_f32_key(row[v]);
        if (key > bkey) { keep[v] = 1; continue; }
        if (key < bkey) { keep[v] = 0; continue; }
        float prefix = 0.0f;
        for (int j = 0; j < v; ++j) {
            if (grim_spec_f32_key(row[j]) == bkey) prefix += row[j];
        }
        keep[v] = (m_above + prefix < top_p) ? 1 : 0;
    }
    __syncthreads();
}

// Host renormalize (no-op when the mass is zero or non-finite). All threads call.
__device__ void grim_spec_renorm(float* row, int n, float* s, int tid) {
    float local = 0.0f;
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) local += row[v];
    const float total = grim_spec_block_sum(local, s, tid);
    if (total > 0.0f && isfinite(total)) {
        for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) row[v] /= total;
    }
    __syncthreads();
}

// Numerically stable softmax of row into out, with the host's degenerate
// edges: a non-finite max (+inf dominance, all -inf) or a non-positive sum
// collapses to the one-hot argmax (lowest index on ties). All threads call.
__device__ void grim_spec_softmax_to(const float* row, float* out, int n,
                                     float* sv, int* si, int tid) {
    float local = -__builtin_huge_valf();
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) local = fmaxf(local, row[v]);
    const float mx = grim_spec_block_max(local, sv, tid);
    if (!isfinite(mx)) {
        float lv = -__builtin_huge_valf();
        int li = 0;
        for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
            if (row[v] > lv) { lv = row[v]; li = v; }
        }
        grim_spec_block_argmax(lv, li, sv, si, tid);
        for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
            out[v] = (v == si[0]) ? 1.0f : 0.0f;
        }
        return;
    }
    float local_e = 0.0f;
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
        const float x = row[v];
        local_e += (x == -__builtin_huge_valf()) ? 0.0f : expf(x - mx);
    }
    const float sum = grim_spec_block_sum(local_e, sv, tid);
    if (!(sum > 0.0f) || !isfinite(sum)) {
        float lv = -__builtin_huge_valf();
        int li = 0;
        for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
            if (row[v] > lv) { lv = row[v]; li = v; }
        }
        grim_spec_block_argmax(lv, li, sv, si, tid);
        for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
            out[v] = (v == si[0]) ? 1.0f : 0.0f;
        }
        return;
    }
    for (int v = tid; v < n; v += GRIM_SPEC_TF_BLOCK) {
        const float x = row[v];
        out[v] = (x == -__builtin_huge_valf()) ? 0.0f : expf(x - mx) / sum;
    }
}

// The transform chain itself. Grid: (rows, 1, 1), block: (256, 1, 1).
// `hist_ids` is CSR over UNIQUE per-row history ids (the launcher dedups,
// mirroring the host HashSet) and `penalty` > 1.0 gates the bias. NaN logits
// are treated as -inf (never selected), matching the host pipeline.
__global__ void grim_spec_transform_probs(
    const float* __restrict__ logits,          // [rows, vocab] verify window base
    float* __restrict__ probs,                 // [rows, vocab] out: probability rows
    float* __restrict__ scratch,               // [rows, vocab] workspace (penalised logits)
    int* __restrict__ keep,                    // [rows, vocab] workspace (0/1 flags)
    const unsigned int* __restrict__ hist_ids, // CSR unique history ids (all rows)
    const int* __restrict__ hist_offsets,      // [rows + 1]
    float penalty,
    float temperature,                         // <= 0 -> one-hot at the penalised argmax
    int top_k,                                 // 0 = disabled
    float top_p,                               // >= 1.0 = disabled
    float min_p,                               // <= 0 = disabled (launcher clamps to [0,1])
    int min_p_mode,                            // 0 = baseline chain, 1 = min-p chain
    int rows,
    int vocab)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;

    const float* lrow = logits + (unsigned long long)row * (unsigned long long)vocab;
    float* prow = probs + (unsigned long long)row * (unsigned long long)vocab;
    float* srow = scratch + (unsigned long long)row * (unsigned long long)vocab;
    int* krow = keep + (unsigned long long)row * (unsigned long long)vocab;
    __shared__ float s_val[GRIM_SPEC_TF_BLOCK];
    __shared__ int s_idx[GRIM_SPEC_TF_BLOCK];
    const float neg_inf = -__builtin_huge_valf();

    // Stage A: penalised logits. NaN -> -inf, -0.0 -> +0.0 (the host compares
    // floats where -0.0 == +0.0; the u32 key ordering needs one zero).
    for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
        float x = lrow[v];
        if (x != x) x = neg_inf;
        if (x == 0.0f) x = 0.0f;
        srow[v] = x;
    }
    __syncthreads();
    if (penalty > 1.0f) {
        const int h0 = hist_offsets[row], h1 = hist_offsets[row + 1];
        for (int i = h0 + tid; i < h1; i += GRIM_SPEC_TF_BLOCK) {
            const unsigned int u = hist_ids[i];
            if (u < (unsigned int)vocab) {
                const float l = srow[u];
                srow[u] = (l < 0.0f) ? l * penalty : l / penalty;
            }
        }
    }
    __syncthreads();

    // Greedy shortcut (T <= 0): the host chain is penalty then argmax one-hot.
    if (temperature <= 0.0f) {
        float lv = neg_inf;
        int li = 0;
        for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
            const float x = srow[v];
            const float key = (x == x) ? x : neg_inf;
            if (key > lv) { lv = key; li = v; }
        }
        grim_spec_block_argmax(lv, li, s_val, s_idx, tid);
        for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
            prow[v] = (v == s_idx[0]) ? 1.0f : 0.0f;
        }
        return;
    }

    const int baseline = (min_p_mode == 0);
    if (baseline) {
        // Stage B (baseline): /T, then top-k on the scaled logits.
        for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) srow[v] /= temperature;
        __syncthreads();
        if (top_k > 0 && top_k < vocab) {
            grim_spec_topk_mask(srow, krow, vocab, top_k, neg_inf, s_val, tid);
        }
        // Stage C: softmax over the (possibly masked) scaled logits.
        grim_spec_softmax_to(srow, prow, vocab, s_val, s_idx, tid);
    } else {
        // Stage B' (min-p chain): T=1 softmax over the penalised row, then
        // top-k on the probabilities (the host ranks by prob; ties still go
        // to the lower index, so this matches its stable sort).
        grim_spec_softmax_to(srow, prow, vocab, s_val, s_idx, tid);
        if (top_k > 0 && top_k < vocab) {
            grim_spec_topk_mask(prow, krow, vocab, top_k, 0.0f, s_val, tid);
            grim_spec_renorm(prow, vocab, s_val, tid);
        }
    }

    // Stage D (both chains): top-p truncate + renormalize.
    if (top_p < 1.0f) {
        if (top_p <= 0.0f) {
            // Host: the first element of the descending order (lowest-index max)
            // already crosses mass >= 0, so only it survives.
            float lv = neg_inf;
            int li = 0;
            for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
                if (prow[v] > lv) { lv = prow[v]; li = v; }
            }
            grim_spec_block_argmax(lv, li, s_val, s_idx, tid);
            for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
                prow[v] = (v == s_idx[0]) ? prow[v] : 0.0f;
            }
            __syncthreads();
        } else {
            grim_spec_topp_mask(prow, krow, vocab, top_p, s_val, tid);
            for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
                if (!krow[v]) prow[v] = 0.0f;
            }
            __syncthreads();
        }
        grim_spec_renorm(prow, vocab, s_val, tid);
    }

    // Stage E (min-p chain): min-p floor + renormalize.
    if (!baseline && min_p > 0.0f) {
        float local = 0.0f;
        for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) local = fmaxf(local, prow[v]);
        const float max_p = grim_spec_block_max(local, s_val, tid);
        if (max_p > 0.0f) {
            const float thr = min_p * max_p;
            for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
                krow[v] = (prow[v] < thr) ? 0 : 1;
            }
            __syncthreads();
            for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
                if (!krow[v]) prow[v] = 0.0f;
            }
            __syncthreads();
            grim_spec_renorm(prow, vocab, s_val, tid);
        }
    }

    // Stage F (min-p chain): temperature applied to the surviving distribution.
    if (!baseline && temperature != 1.0f) {
        for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
            if (prow[v] > 0.0f) prow[v] = powf(prow[v], 1.0f / temperature);
        }
        grim_spec_renorm(prow, vocab, s_val, tid);
    }

    // Degenerate guard (min-p chain mirrors the host): the filters can only
    // empty the row for non-finite input; fall back to the unfiltered T=1
    // softmax of the penalised row and re-apply temperature.
    if (!baseline) {
        float local = 0.0f;
        for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) local += prow[v];
        const float total = grim_spec_block_sum(local, s_val, tid);
        if (!(total > 0.0f)) {
            grim_spec_softmax_to(srow, prow, vocab, s_val, s_idx, tid);
            if (temperature != 1.0f) {
                for (int v = tid; v < vocab; v += GRIM_SPEC_TF_BLOCK) {
                    if (prow[v] > 0.0f) prow[v] = powf(prow[v], 1.0f / temperature);
                }
                grim_spec_renorm(prow, vocab, s_val, tid);
            }
        }
    }
}

// ── rp > 1.0 device greedy accept (mirrors host greedy_accept_penalized) ──
// Same contract as grim_spec_greedy_accept, but each row's argmax runs over
// the repeat-penalty-biased logits: the host penalises (unique) history ids
// before the argmax, x < 0 ? x*p : x/p, NaN never selected, ties -> lowest
// index. The penalised-id bitmap lives in shared memory (set semantics ==
// the host's HashSet dedup); vocab must be <= 32 * GRIM_SPEC_PEN_BM_WORDS.
#define GRIM_SPEC_PEN_BM_WORDS 8192  // covers vocab <= 262144

__global__ void grim_spec_greedy_accept_penalized(
    const float* __restrict__ logits,           // [k, vocab], first verify row at offset 0
    const int* __restrict__ draft,              // [k]
    int* __restrict__ out,                      // [k + 2]
    const unsigned int* __restrict__ hist_ids,  // CSR: per-row UNIQUE history ids
    const int* __restrict__ hist_offsets,       // [k + 1]
    float penalty,                              // > 1.0 when any row history is non-empty
    int k,
    int vocab)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= k) return;

    const float* r = logits + (unsigned long long)row * (unsigned long long)vocab;
    __shared__ unsigned int s_bm[GRIM_SPEC_PEN_BM_WORDS];

    const int bm_words = (vocab + 31) >> 5;
    for (int w = tid; w < bm_words; w += (int)blockDim.x) s_bm[w] = 0u;
    __syncthreads();
    const int h0 = hist_offsets[row], h1 = hist_offsets[row + 1];
    for (int i = h0 + tid; i < h1; i += (int)blockDim.x) {
        const unsigned int u = hist_ids[i];
        if (u < (unsigned int)vocab) {
            atomicOr(&s_bm[u >> 5], 1u << (u & 31));
        }
    }
    __syncthreads();

    const float neg_inf = -__builtin_huge_valf();
    float best = neg_inf;
    int best_idx = 0;
    for (int v = tid; v < vocab; v += (int)blockDim.x) {
        float x = r[v];
        if (s_bm[v >> 5] & (1u << (v & 31))) {
            x = (x < 0.0f) ? x * penalty : x / penalty;
        }
        const float key = (x == x) ? x : neg_inf;  // NaN -> -inf
        if (key > best) { best = key; best_idx = v; }
    }
    for (int off = (int)(warpSize >> 1); off > 0; off >>= 1) {
        const float ob = __shfl_down(best, off, warpSize);
        const int obi = __shfl_down(best_idx, off, warpSize);
        if (ob > best || (ob == best && obi < best_idx)) { best = ob; best_idx = obi; }
    }
    if (tid == 0) {
        out[2 + row] = best_idx;
        __threadfence();
        const int done = atomicAdd(&out[1], 1);
        if (done == k - 1) {
            int acc = 0;
            while (acc < k && out[2 + acc] == draft[acc]) ++acc;
            for (int i = 0; i < acc; ++i) out[2 + i] = draft[i];
            out[0] = acc;
            out[1] = 0;
        }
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
        assert!(KERNEL_SOURCE.contains("grim_speculative_rejection_sample_packed"));
        assert!(KERNEL_SOURCE.contains("grim_sample_logits_argmax"));
        assert!(KERNEL_SOURCE.contains("grim_sample_stochastic"));
        assert!(KERNEL_SOURCE.contains("grim_speculative_tree_verify"));
        // Verify sampling transforms + rp>1.0 penalised greedy accept.
        assert!(KERNEL_SOURCE.contains("grim_spec_transform_probs"));
        assert!(KERNEL_SOURCE.contains("grim_spec_greedy_accept_penalized"));
        assert!(KERNEL_SOURCE.contains("grim_spec_f32_key"));
        assert!(KERNEL_SOURCE.contains("grim_spec_kth_largest"));
        assert!(KERNEL_SOURCE.contains("grim_spec_topp_mask"));
        assert!(KERNEL_SOURCE.contains("grim_spec_topk_mask"));
        // No C++ templates in the aggregate extern "C" TU.
        assert!(!KERNEL_SOURCE.contains("template"));
    }
}
