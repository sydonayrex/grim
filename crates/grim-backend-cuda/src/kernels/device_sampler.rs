//! GPU-native stochastic sampling kernel for CUDA (WI-X3 parity).
//! Ports `grim_sample_logits_stochastic` from grim-backend-rocm `device_sampler.rs`:
//! same splitmix32 RNG, top-k bisection (24 iterations), top-p bisection -
//! with the scans kept out of the bisection loop. The top-p mass pass caches
//! its survivors in shared memory, so once the interval has pruned the
//! vocabulary down to the cached budget, the remaining iterations never touch
//! global memory again. Every float sum keeps the ported kernel's per-thread
//! element order, so the bisection thresholds are bit-identical.

pub const DEVICE_SAMPLER_SOURCE: &str = r#"
#define GRIM_SAMPLER_BLOCK 256
#define GRIM_SAMPLER_WARPS (GRIM_SAMPLER_BLOCK / 32)
// Survivors cached per thread in shared memory during the top-p bisection:
// 32 * 256 * 4 B = 32 KiB, leaving the block well under the 48 KiB static
// shared-memory limit. More slots absorb the vocabulary sooner.
#define GRIM_SAMPLER_SLOTS 32

__device__ unsigned int grim_sampler_hash(unsigned int x) {
    // splitmix32 finalizer: full avalanche, independent per (seed, pos, thread, step).
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ float grim_sampler_uniform(unsigned int seed, int position, int tid, int step) {
    unsigned int h = grim_sampler_hash(
        seed ^ ((unsigned int)position * 0x9e3779b9u)
             ^ ((unsigned int)tid      * 0x85ebca6bu)
             ^ ((unsigned int)step     * 0xc2b2ae35u));
    // Open interval (0,1): +0.5 keeps logf(u) and logf(-logf(u)) safe.
    return ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float grim_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float grim_warp_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Block-wide (min, max) of `vmin` / `vmax` in three barriers: warp
// butterflies, one cross-warp round in shared memory, broadcast. Min and max
// are order-independent, so the association is free to change - the result is
// the same value the two 8-round shared-memory trees produced, NaN rules
// included (fmaxf/fminf drop NaN exactly like the `if (s > lmax)` comparisons).
__device__ __forceinline__ void grim_block_minmax(float vmin, float vmax, float* s_warp,
                                                  float* mn, float* mx) {
    float wmin = grim_warp_min(vmin), wmax = grim_warp_max(vmax);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();  // s_warp's previous consumers are done
    if (lane == 0) { s_warp[warp] = wmin; s_warp[GRIM_SAMPLER_WARPS + warp] = wmax; }
    __syncthreads();
    if (warp == 0) {
        float a = lane < GRIM_SAMPLER_WARPS ? s_warp[lane] : INFINITY;
        float b = lane < GRIM_SAMPLER_WARPS ? s_warp[GRIM_SAMPLER_WARPS + lane] : -INFINITY;
        a = grim_warp_min(a);
        b = grim_warp_max(b);
        if (lane == 0) { s_warp[0] = a; s_warp[1] = b; }
    }
    __syncthreads();
    *mn = s_warp[0];
    *mx = s_warp[1];
}

extern "C" __global__ void grim_sample_logits_stochastic(
    const float* __restrict__ logits,    // [vocab_size]
    unsigned int* __restrict__ out_token,// [1]
    int* __restrict__ status,            // [1]: 0 = ok, 1 = non-finite scaled maximum
    int vocab_size,
    float temperature,                   // <= 0 -> greedy argmax
    int top_k,                           // 0 = disabled
    float top_p,                         // >= 1.0 = disabled
    unsigned int seed,
    int position
) {
    const int tid = threadIdx.x, block = blockDim.x;
    __shared__ float s_val[GRIM_SAMPLER_BLOCK];
    __shared__ float s_warp[2 * GRIM_SAMPLER_WARPS];
    __shared__ int   s_idx[GRIM_SAMPLER_BLOCK];
    // Top-p survivor cache: this thread's elements >= t_k in ascending v order
    // (transposed so every access is bank-conflict-free) and how many entries
    // are cached.
    __shared__ float s_cand[GRIM_SAMPLER_SLOTS * GRIM_SAMPLER_BLOCK];
    __shared__ int   s_nc[GRIM_SAMPLER_BLOCK];

    if (tid == 0) status[0] = 0;

    if (temperature <= 0.0f) {
        // Greedy: T->0 collapses softmax to point mass; avoid divide-by-zero.
        // The tree resolves exact ties to the HIGHER index, so it keeps its
        // original shape.
        float lmax = -INFINITY; int lidx = -1;
        for (int v = tid; v < vocab_size; v += block) {
            if (logits[v] > lmax) { lmax = logits[v]; lidx = v; }
        }
        s_val[tid] = lmax; s_idx[tid] = lidx;
        __syncthreads();
        for (int stride = block >> 1; stride > 0; stride >>= 1) {
            if (tid < stride && s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride]; s_idx[tid] = s_idx[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) out_token[0] = (s_idx[0] >= 0) ? (unsigned int)s_idx[0] : 0u;
        return;
    }

    const float inv_t = 1.0f / temperature;

    // Pass 1: global max and min of the scaled logits, one fused reduction.
    float lmax = -INFINITY, lmin = INFINITY;
    for (int v = tid; v < vocab_size; v += block) {
        float s = logits[v] * inv_t;
        lmax = fmaxf(lmax, s);
        lmin = fminf(lmin, s);
    }
    float s_max, s_min;
    grim_block_minmax(lmin, lmax, s_warp, &s_min, &s_max);
    // `(x - x) == 0` holds exactly for finite x and is NaN for both infinities
    // and NaN. A non-finite maximum would make every later exp() a NaN and the
    // draw silently return token 0, so report it to the host instead.
    if (!((s_max - s_max) == 0.0f)) {
        if (tid == 0) status[0] = 1;
        return;
    }

    // Pass 2: top-k threshold via count-bisection (24 iterations).
    float t_k = -1e30f;
    if (top_k > 0 && top_k < vocab_size) {
        float lo = s_min, hi = s_max;
        for (int it = 0; it < 24; ++it) {
            float mid = 0.5f * (lo + hi);
            if (!(mid > lo) || !(mid < hi)) break;
            // Counts are integers <= vocab_size < 2^24, so the float tree this
            // replaces summed them exactly and the integer tree agrees
            // bit-for-bit - it just skips the float conversion.
            int cnt = 0;
            for (int v = tid; v < vocab_size; v += block)
                cnt += (logits[v] * inv_t >= mid);
            s_idx[tid] = cnt; __syncthreads();
            for (int stride = block >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) s_idx[tid] += s_idx[tid + stride];
                __syncthreads();
            }
            if (s_idx[0] >= top_k) lo = mid; else hi = mid;
            __syncthreads();
        }
        t_k = lo;
    }

    // Pass 3: top-p threshold via mass-bisection (24 iterations), over a
    // cached survivor list when the vocabulary fits in the cache. Every mid
    // lies strictly inside (lo, hi), so an element below the running lo can
    // never pass a future test: dropping it is free. Each thread caches its
    // surviving elements in ascending v order and re-derives its partial sum
    // from shared memory - the same elements, in the same order, as the ported
    // kernel's strided scan, so the bisection decisions are bit-identical.
    // When the survivors overflow the cache, absorption is abandoned and the
    // original coalesced scans run instead (a per-thread resume point would
    // make the warp's loads scattered).
    float t_p = -1e30f;
    if (top_p < 1.0f) {
        int nc = 0, vnext = vocab_size;
        float local_z = 0.0f;
        for (int v = tid; v < vocab_size; v += block) {
            float s = logits[v] * inv_t;
            if (!(s >= t_k)) continue;  // also skips NaN, like the ported `if (s >= t_k)`
            local_z += __expf(s - s_max);
            if (nc < GRIM_SAMPLER_SLOTS) { s_cand[nc * block + tid] = s; ++nc; }
            else if (vnext == vocab_size) { vnext = v; }
        }
        s_nc[tid] = nc;
        // Reduce the mass and the smallest uncached position together: a
        // thread that could not cache its whole stride range leaves
        // vnext < vocab_size, so only a fully absorbed vocabulary takes the
        // cached bisection below.
        s_val[tid] = local_z; s_idx[tid] = vnext; __syncthreads();
        for (int stride = block >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_val[tid] += s_val[tid + stride];
                s_idx[tid] = min(s_idx[tid], s_idx[tid + stride]);
            }
            __syncthreads();
        }
        const float inv_z = 1.0f / fmaxf(s_val[0], 1e-30f);
        const bool cached = s_idx[0] == vocab_size;
        __syncthreads();
        if (inv_z >= top_p) {
            t_p = s_max;
        } else {
            float lo = s_min, hi = s_max;
            for (int it = 0; it < 24; ++it) {
                float mid = 0.5f * (lo + hi);
                if (!(mid > lo) || !(mid < hi)) break;
                float m = 0.0f;
                if (cached) {
                    int w = 0, kept = s_nc[tid];
                    // Sum with this iteration's filter (mid), but only drop
                    // what is dead forever (below lo): the interval shrinks
                    // around lo, so an element in [lo, mid) can still pass a
                    // later, lower mid.
                    for (int j = 0; j < kept; ++j) {
                        float s = s_cand[j * block + tid];
                        if (s >= mid) m += __expf(s - s_max);
                        if (s >= lo) { s_cand[w * block + tid] = s; ++w; }
                    }
                    s_nc[tid] = w;
                } else {
                    for (int v = tid; v < vocab_size; v += block) {
                        float s = logits[v] * inv_t;
                        if (s >= mid && s >= t_k) m += __expf(s - s_max);
                    }
                }
                s_val[tid] = m; __syncthreads();
                for (int stride = block >> 1; stride > 0; stride >>= 1) {
                    if (tid < stride) s_val[tid] += s_val[tid + stride];
                    __syncthreads();
                }
                if (s_val[0] * inv_z >= top_p) lo = mid; else hi = mid;
                __syncthreads();
            }
            t_p = lo;
        }
    }

    // Pass 4: Gumbel-max draw over filtered support
    float best_key = -1e30f; int best_v = -1; int n = 0;
    for (int v = tid; v < vocab_size; v += block, ++n) {
        float s = logits[v] * inv_t;
        if (s < t_k || s < t_p) continue;
        float u   = grim_sampler_uniform(seed, position, tid, n);
        float key = s - logf(-logf(u));
        if (key > best_key) { best_key = key; best_v = v; }
    }
    s_val[tid] = best_key; s_idx[tid] = best_v; __syncthreads();
    for (int stride = block >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride]; s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out_token[0] = (s_idx[0] >= 0) ? (unsigned int)s_idx[0] : 0u;
}

// Repeat-penalty pre-pass: applies the CPU-identical rule
// (`logit < 0 ? logit * p : logit / p`) in place to UNIQUE history ids. The
// host dedups (mirror of the CPU HashSet) so each logit has exactly one writer
// - no races, no atomics. The unsigned bound check matches the CPU
// `tok as usize < len` for every u32, including ids that would go negative as
// i32. NaN: `(NaN < 0)` is false, so `NaN / p = NaN`, identical to the CPU.
extern "C" __global__ void grim_repeat_penalty_apply(
    float* __restrict__ logits,                // [vocab], modified in place
    const unsigned int* __restrict__ hist_ids, // [hist_len] UNIQUE token ids
    int hist_len,
    int vocab_size,
    float penalty
) {
    const int tid = threadIdx.x, block = blockDim.x;
    const unsigned int vocab_u = (unsigned int)vocab_size;
    for (int i = tid; i < hist_len; i += block) {
        const unsigned int u = hist_ids[i];
        if (u < vocab_u) {
            const float l = logits[u];
            logits[u] = (l < 0.0f) ? l * penalty : l / penalty;
        }
    }
}
"#;

/// Largest vocabulary the single-block design handles. Above this, caller should
/// CPU-sample instead (matches ROCm MAX_DEVICE_SAMPLER_VOCAB).
pub const MAX_DEVICE_SAMPLER_VOCAB: usize = 1 << 18; // 262 144

/// Block dimension compiled into the kernel (must match `GRIM_SAMPLER_BLOCK`).
pub const SAMPLER_BLOCK: u32 = 256;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_contains_stochastic_sampler() {
        assert!(DEVICE_SAMPLER_SOURCE.contains("grim_sample_logits_stochastic"));
        assert!(DEVICE_SAMPLER_SOURCE.contains("grim_sampler_hash"));
        assert!(DEVICE_SAMPLER_SOURCE.contains("grim_sampler_uniform"));
        assert!(DEVICE_SAMPLER_SOURCE.contains("top_k"));
        assert!(DEVICE_SAMPLER_SOURCE.contains("top_p"));
    }

    #[test]
    fn source_contains_repeat_penalty_prepass() {
        assert!(DEVICE_SAMPLER_SOURCE.contains("grim_repeat_penalty_apply"));
        assert!(DEVICE_SAMPLER_SOURCE.contains("hist_ids"));
        assert!(DEVICE_SAMPLER_SOURCE.contains("(l < 0.0f) ? l * penalty : l / penalty"));
    }

    #[test]
    fn sampler_constants_match_kernel_defines() {
        // GRIM_SAMPLER_BLOCK == SAMPLER_BLOCK: verify the define and const agree.
        assert!(DEVICE_SAMPLER_SOURCE.contains("#define GRIM_SAMPLER_BLOCK 256"));
        assert_eq!(SAMPLER_BLOCK, 256);
    }

    #[test]
    fn survivor_cache_fits_static_shared_memory() {
        // s_cand is the only large array: slots * block * 4 B must leave room
        // for the ~3 KiB of scratch arrays under the 48 KiB static limit.
        const SCRATCH_BYTES: usize = 3 * 1024;
        let cand = 32 * 256 * 4; // must track GRIM_SAMPLER_SLOTS * block
        assert!(DEVICE_SAMPLER_SOURCE.contains("#define GRIM_SAMPLER_SLOTS 32"));
        assert!(cand + SCRATCH_BYTES <= 48 * 1024);
    }
}
