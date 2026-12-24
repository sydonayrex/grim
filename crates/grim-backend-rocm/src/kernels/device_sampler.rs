//! WI-X3: GPU-native stochastic sampling kernel for ROCm.
//! [`DEVICE_SAMPLER_KERNEL_SOURCE`] defines `grim_sample_logits_stochastic`: a single-block HIP kernel that applies temperature scaling, top-k and top-p filtering.

/// HIP C++ source for `grim_sample_logits_stochastic`. [see: `compute_kernel_source`, `launch_compute_kernel`]
pub const DEVICE_SAMPLER_KERNEL_SOURCE: &str = r#"
// WI-X3: GPU Stochastic Logits Sampler (temperature + top-k + top-p + Gumbel) Grid: (1, 1)   - one block samples one token from one logits row.
// Block: (256, 1) - threads stride across the vocab; all reductions are block-wide tree reductions.
#define GRIM_SAMPLER_BLOCK 1024

__device__ unsigned int grim_sampler_hash(unsigned int x) {
    // splitmix32-style finalizer: full avalanche per call, so each
    // (seed, position, thread, chunk) tuple draws an independent uniform.
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ float grim_sampler_uniform(unsigned int seed, int position, int tid, int step) {
    unsigned int h = grim_sampler_hash(
        seed ^ ((unsigned int)position * 0x9e3779b9u)
             ^ ((unsigned int)tid * 0x85ebca6bu)
             ^ ((unsigned int)step * 0xc2b2ae35u));
    // Map 24 bits to the OPEN interval (0, 1): +0.5 keeps every draw strictly
    // inside so logf(u) and logf(-logf(u)) never see an exact zero.
    return ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

extern "C" __global__ void grim_sample_logits_stochastic(
    const float* __restrict__ logits,        // [vocab_size] (one row)
    unsigned int* __restrict__ out_token,    // [1]
    int vocab_size,
    float temperature,                       // <= 0 -> exact greedy argmax
    int top_k,                               // 0 = disabled
    float top_p,                             // >= 1.0 = disabled
    unsigned int seed,
    int position                             // decode step, mixes the RNG stream
) {
    const int tid = threadIdx.x;
    const int block = blockDim.x;

    __shared__ float s_val[GRIM_SAMPLER_BLOCK];
    __shared__ int   s_idx[GRIM_SAMPLER_BLOCK];

    if (temperature <= 0.0f) {
        // Greedy shortcut: T->0 collapses softmax to a point mass, which the Gumbel-max trick reproduces only
        // in the infinite-noise limit - so take the exact argmax instead of dividing by zero.
        float local_max = -1e30f;
        int local_idx = -1;
        for (int v = tid; v < vocab_size; v += block) {
            if (logits[v] > local_max) {
                local_max = logits[v];
                local_idx = v;
            }
        }
        s_val[tid] = local_max;
        s_idx[tid] = local_idx;
        __syncthreads();
        for (int stride = block / 2; stride > 0; stride >>= 1) {
            if (tid < stride && s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            out_token[0] = (s_idx[0] >= 0) ? (unsigned int)s_idx[0] : 0u;
        }
        return;
    }

    const float inv_t = 1.0f / temperature;

    // ---- pass 1: max & min of the scaled logits ---------------------------
    float lmax = -1e30f;
    float lmin = 1e30f;
    for (int v = tid; v < vocab_size; v += block) {
        const float s = logits[v] * inv_t;
        if (s > lmax) lmax = s;
        if (s < lmin) lmin = s;
    }
    s_val[tid] = lmax;
    __syncthreads();
    for (int stride = block / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_val[tid] = fmaxf(s_val[tid], s_val[tid + stride]);
        }
        __syncthreads();
    }
    const float s_max = s_val[0];
    __syncthreads();
    s_val[tid] = lmin;
    __syncthreads();
    for (int stride = block / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_val[tid] = fminf(s_val[tid], s_val[tid + stride]);
        }
        __syncthreads();
    }
    const float s_min = s_val[0];
    __syncthreads();

    // ---- pass 2: top-k threshold (count-bisection over scaled-logit value).
    // Invariants: count(s >= lo) >= top_k ; count(s >= hi) <= top_k.
    float t_k = -1e30f; // -1e30 sentinel == "keep everything" when disabled
    if (top_k > 0 && top_k < vocab_size) {
        float lo = s_min;
        float hi = s_max;
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (!(mid > lo) || !(mid < hi)) break; // float resolution exhausted
            float cnt = 0.0f;
            for (int v = tid; v < vocab_size; v += block) {
                cnt += (logits[v] * inv_t >= mid) ? 1.0f : 0.0f;
            }
            s_val[tid] = cnt;
            __syncthreads();
            for (int stride = block / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    s_val[tid] += s_val[tid + stride];
                }
                __syncthreads();
            }
            if (s_val[0] >= (float)top_k) {
                lo = mid;
            } else {
                hi = mid;
            }
            __syncthreads(); // s_val is rewritten next iteration
        }
        t_k = lo;
    }

    // ---- pass 3: top-p threshold (mass-bisection over surviving set).
    // mass(x) = sum_{unmasked, s >= x} p(s), non-increasing in x.
    float t_p = -1e30f; // sentinel == "disabled"
    if (top_p < 1.0f) {
        float local_z = 0.0f;
        for (int v = tid; v < vocab_size; v += block) {
            const float s = logits[v] * inv_t;
            if (s >= t_k) {
                local_z += __expf(s - s_max);
            }
        }
        s_val[tid] = local_z;
        __syncthreads();
        for (int stride = block / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_val[tid] += s_val[tid + stride];
            }
            __syncthreads();
        }
        const float inv_z = 1.0f / fmaxf(s_val[0], 1e-30f);
        __syncthreads();
        if (inv_z >= top_p) {
            // The most-likely token alone already carries >= top_p of the
            // surviving mass: keep only the argmax, skip the sweep.
            t_p = s_max;
        } else {
            // Invariants: mass(lo) >= top_p (starts at 1.0 for lo = s_min);
            // mass(hi) < top_p (starts at p_max = inv_z for hi = s_max).
            float lo = s_min;
            float hi = s_max;
            #pragma unroll 1
            for (int it = 0; it < 8; ++it) {
                const float mid = 0.5f * (lo + hi);
                if (!(mid > lo) || !(mid < hi)) break;
                float m = 0.0f;
                for (int v = tid; v < vocab_size; v += block) {
                    const float s = logits[v] * inv_t;
                    if (s >= mid && s >= t_k) {
                        m += __expf(s - s_max);
                    }
                }
                s_val[tid] = m;
                __syncthreads();
                for (int stride = block / 2; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        s_val[tid] += s_val[tid + stride];
                    }
                    __syncthreads();
                }
                if (s_val[0] * inv_z >= top_p) {
                    lo = mid;
                } else {
                    hi = mid;
                }
                __syncthreads();
            }
            t_p = lo;
        }
    }

    // ---- pass 4: Gumbel-max multinomial draw over the filtered support ---- key_i = s_i + g_i with g ~ Gumbel(0,1) = -log(-log(u)).
    // argmax key is a sample from softmax(s) restricted to the unmasked tokens - no cumsum.
    float best_key = -1e30f;
    int best_v = -1;
    int n = 0;
    for (int v = tid; v < vocab_size; v += block, ++n) {
        const float s = logits[v] * inv_t;
        if (s < t_k || s < t_p) continue;
        const float u = grim_sampler_uniform(seed, position, tid, n);
        const float key = s - logf(-logf(u));
        if (key > best_key) {
            best_key = key;
            best_v = v;
        }
    }
    s_val[tid] = best_key;
    s_idx[tid] = best_v;
    __syncthreads();
    for (int stride = block / 2; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_token[0] = (s_idx[0] >= 0) ? (unsigned int)s_idx[0] : 0u;
    }
}

// ── Lane E Task 9: device-resident greedy accept ─────────────────────────
// Grid: (k, 1, 1) - one workgroup (one wave on RDNA4) per verify row.
// The row rule is the host `penalized_argmax_row` at repeat_penalty == 1.0:
// a strict `>` scan from index 0 with best = -inf, so ties pick the LOWEST
// index and NaN never wins (it behaves as -inf).
// out[0] = accepted prefix len, out[1] = workgroup completion counter
// (zero between launches; the last workgroup resets it), out[2 + i] = row i
// argmax, afterwards rewritten to the emitted ids (accepted drafts followed
// by the correcting argmax on reject). One launch, no host round trip.
#ifndef GRIM_SPEC_GREEDY_INF
#define GRIM_SPEC_GREEDY_INF (__builtin_huge_valf())
#endif

extern "C" __global__ void grim_spec_greedy_accept(
    const float* __restrict__ logits,   // [k, vocab], first verify row at offset 0
    const int* __restrict__ draft,      // [k]
    int* __restrict__ out,              // [k + 2]
    int k,
    int vocab
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= k) return;

    const float* r = logits + (unsigned long long)row * (unsigned long long)vocab;
    const float neg_inf = -GRIM_SPEC_GREEDY_INF;

    float best = neg_inf;
    int best_idx = 0;
    for (int v = tid; v < vocab; v += (int)blockDim.x) {
        const float x = r[v];
        const float key = (x == x) ? x : neg_inf;  // NaN -> -inf
        if (key > best) { best = key; best_idx = v; }
    }
    // Wave reduction: strict compare, tie -> lower index. `warpSize` keeps
    // the source correct under wave64, though the launcher gates to gfx12.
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
            // Every row argmax is visible: each workgroup fenced before its
            // atomic, and this one saw all k increments. Longest matching
            // draft prefix wins, exactly like the host loop.
            int acc = 0;
            while (acc < k && out[2 + acc] == draft[acc]) ++acc;
            for (int i = 0; i < acc; ++i) out[2 + i] = draft[i];
            out[0] = acc;
            out[1] = 0;  // reset for the next launch
        }
    }
}
"#;

/// B1 (PLAN-reduce-d2h-h2d): device-side repeat-penalty pre-pass.
/// Applies the CPU-identical penalty (`logit<0 ? logit*p : logit/p`) in place
/// to UNIQUE history ids. Host must dedup (mirror of CPU HashSet) so each
/// logit is touched by exactly one thread — no races, no atomics.
/// Unsigned bound check matches CPU `tok as usize < len` for ALL u32 inputs
/// (incl. huge ids that would go negative as i32). NaN: `(NaN<0)` false →
/// `NaN/p = NaN`, identical to CPU.
pub const DEVICE_REPEAT_PENALTY_SOURCE: &str = r#"
extern "C" __global__ void grim_repeat_penalty_apply(
    float* __restrict__ logits,                // [vocab], modified in place
    const unsigned int* __restrict__ hist_ids, // [hist_len] UNIQUE token ids
    int hist_len,
    int vocab_size,
    float penalty                            // > 1.0 guaranteed by launcher
) {
    const int tid = threadIdx.x;
    const int block = blockDim.x;
    const unsigned int vocab_u = (unsigned int)vocab_size;
    for (int i = tid; i < hist_len; i += block) {
        const unsigned int u = hist_ids[i];
        if (u < vocab_u) {
            const float l = logits[u];
            logits[u] = (l < 0.0f) ? l * penalty : l / penalty;
        }
    }
}

// ── Fused greedy sampler (GRIM_SAMPLER_FUSED) ─────────────────────────────
// One launch replaces the per-token chain
//   grim_repeat_penalty_apply -> grim_argmax_stage1 -> grim_argmax_stage2.
// Single workgroup: the barrier between the two phases is a plain
// __syncthreads (a grid-wide barrier is not available), and the argmax body
// is grim_argmax_stage1's scan + tree reduction at gridDim.x == 1
// (stage2 over one partial is the identity), so the selected index is
// bit-identical to the chain: lowest index wins a tie, NaN is never selected.
// The index is invariant to the thread mapping: every element is visited
// once, each thread keeps its lowest-indexed maximum, and the reduction
// prefers the lower index on equal values.
#ifndef GRIM_SAMPLER_BLOCK
#define GRIM_SAMPLER_BLOCK 1024
#endif

extern "C" __global__ void grim_sample_greedy_fused(
    float* __restrict__ logits,                // [vocab], penalized in place
    const unsigned int* __restrict__ hist_ids, // [hist_len] UNIQUE token ids
    int hist_len,
    int vocab_size,
    float penalty,                           // > 1.0 when hist_len > 0
    unsigned int* __restrict__ out_idx
) {
    __shared__ float s_val[GRIM_SAMPLER_BLOCK];
    __shared__ int   s_idx[GRIM_SAMPLER_BLOCK];

    const int tid = threadIdx.x;
    const int block = blockDim.x;
    const unsigned int vocab_u = (unsigned int)vocab_size;

    // Phase 1: the grim_repeat_penalty_apply body, unchanged.
    for (int i = tid; i < hist_len; i += block) {
        const unsigned int u = hist_ids[i];
        if (u < vocab_u) {
            const float l = logits[u];
            logits[u] = (l < 0.0f) ? l * penalty : l / penalty;
        }
    }
    __syncthreads();  // phase 2 must observe every penalized logit

    // Phase 2: the grim_argmax_stage1 body, unchanged, at one workgroup.
    float max_val = -1e38f;
    int max_idx = -1;
    for (int i = tid; i < vocab_size; i += block) {
        float val = logits[i];
        if (val != val) continue;  // NaN is never selected
        if (val > max_val || max_idx == -1) {
            max_val = val;
            max_idx = i;
        }
    }

    s_val[tid] = max_val;
    s_idx[tid] = max_idx;
    __syncthreads();

    for (int s = block / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const int o = tid + s;
            bool take = false;
            if (s_idx[o] != -1) {
                if (s_idx[tid] == -1) take = true;
                else if (s_val[o] > s_val[tid]) take = true;
                else if (s_val[o] == s_val[tid] && s_idx[o] < s_idx[tid]) take = true;
            }
            if (take) {
                s_val[tid] = s_val[o];
                s_idx[tid] = s_idx[o];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_idx[0] = (s_idx[0] >= 0) ? (unsigned int)s_idx[0] : 0u;
    }
}
"#;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use grim_tensor::dtype::{DType, Storage as DTypeStorage};
use grim_tensor::{ArithType, ElementwiseOps, Error, Shape};

use crate::{
    HipDim3, HipMemcpyKind, RocmDevice, RocmStorage, arg, check_hip, dev_ptr, hipMemcpyAsync,
    hipStreamSynchronize,
};
use grim_tensor::error::Result;

use crate::device::util::DeviceGuard;

/// Block size the kernel is compiled/launched with (must match
/// `GRIM_SAMPLER_BLOCK` in [`DEVICE_SAMPLER_KERNEL_SOURCE`]).
const SAMPLER_BLOCK: u32 = 1024;

// ── Fused greedy sampler selection (GRIM_SAMPLER_FUSED) ─────────────────────
// Default off: the per-token chain (penalty pre-pass -> stage1 -> stage2) is
// the default and the exact fallback. The flag only redirects the greedy
// ambient path, where the fused kernel is bit-identical by construction.

/// Why a per-token sampler call took the path it did. [`Self::Fused`] is the
/// fused kernel; every other variant is the explicit old chain, counted so a
/// fallback can never be silent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedSamplerReason {
    /// `GRIM_SAMPLER_FUSED=1`, greedy, and the chain's exact semantics are
    /// reproducible by the fused kernel.
    Fused,
    /// `GRIM_SAMPLER_FUSED` unset or not an opt-in value: the chain is the default.
    Disabled,
    /// `temperature > 0`: the stochastic chain is out of scope for this fusion.
    NonGreedy,
    /// Explicit-stream greedy: the old argmax (`grim_argmax_fused_u64`) breaks
    /// ties toward the HIGHEST index and can select NaN, while the fused
    /// kernel reproduces the stage1/stage2 rule (lowest index, NaN never
    /// selected), so the stream path keeps the chain.
    StreamTieRule,
}

/// Process-wide counts of each [`FusedSamplerReason`] for the A/B diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedSamplerCounts {
    pub fused: u64,
    pub disabled: u64,
    pub non_greedy: u64,
    pub stream_tie_rule: u64,
}

static FUSED_COUNT: AtomicU64 = AtomicU64::new(0);
static DISABLED_COUNT: AtomicU64 = AtomicU64::new(0);
static NON_GREEDY_COUNT: AtomicU64 = AtomicU64::new(0);
static STREAM_TIE_RULE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Snapshot of the selection counters since process start.
pub fn fused_sampler_counts() -> FusedSamplerCounts {
    FusedSamplerCounts {
        fused: FUSED_COUNT.load(Ordering::Relaxed),
        disabled: DISABLED_COUNT.load(Ordering::Relaxed),
        non_greedy: NON_GREEDY_COUNT.load(Ordering::Relaxed),
        stream_tie_rule: STREAM_TIE_RULE_COUNT.load(Ordering::Relaxed),
    }
}

fn fused_sampler_enabled() -> bool {
    matches!(
        std::env::var("GRIM_SAMPLER_FUSED").as_deref(),
        Ok("1" | "true" | "on")
    )
}

/// Which sampler path this call takes, recording the reason in the process
/// counters. Called once per sampler invocation on both paths.
pub fn fused_greedy_sampler_decision(greedy: bool, explicit_stream: bool) -> FusedSamplerReason {
    let reason = if !fused_sampler_enabled() {
        FusedSamplerReason::Disabled
    } else if !greedy {
        FusedSamplerReason::NonGreedy
    } else if explicit_stream {
        FusedSamplerReason::StreamTieRule
    } else {
        FusedSamplerReason::Fused
    };
    let counter = match reason {
        FusedSamplerReason::Fused => &FUSED_COUNT,
        FusedSamplerReason::Disabled => &DISABLED_COUNT,
        FusedSamplerReason::NonGreedy => &NON_GREEDY_COUNT,
        FusedSamplerReason::StreamTieRule => &STREAM_TIE_RULE_COUNT,
    };
    counter.fetch_add(1, Ordering::Relaxed);
    // One line per process when the flag is on but the chain still runs: the
    // counters attribute every remaining launch, this makes it visible.
    if !matches!(
        reason,
        FusedSamplerReason::Fused | FusedSamplerReason::Disabled
    ) {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[sampling] GRIM_SAMPLER_FUSED=1 but the chain runs: first reason {reason:?} (counted)"
            );
        }
    }
    reason
}

fn sampler_block_size() -> u32 {
    match std::env::var("GRIM_SAMPLER_BLOCK").as_deref() {
        Ok("256") => 256,
        Ok("512") => 512,
        _ => SAMPLER_BLOCK,
    }
}

/// Largest vocabulary accepted by the device sampler.
/// Beyond this the LDS / register budget of the single-block design degrades and callers should.
pub const MAX_DEVICE_SAMPLER_VOCAB: usize = 1 << 18; // 262144

/// Shared implementation behind [`sample_logits_on_device`] /
/// [`sample_logits_on_device_at`]. Returns the sampled token id.
fn sample_impl(
    device: &RocmDevice,
    logits_ptr: u64,
    vocab: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u32,
    position: u32,
    explicit_stream: Option<*mut c_void>,
) -> Result<u32> {
    let mut buf_guard = match device.sampler_out_buf.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if buf_guard.is_none() {
        *buf_guard = Some(RocmStorage::alloc_gpu(
            &Shape::new(vec![1usize]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
            &device.allocator,
            device.ordinal,
        )?);
    }
    let out_storage = buf_guard
        .as_ref()
        .ok_or_else(|| Error::Backend("sampler out_storage guard is None".into()))?;
    let out_ptr = dev_ptr(out_storage)?;

    let mut logits_arg = logits_ptr;
    let mut out_arg = out_ptr;
    let mut vocab_i = vocab as i32;
    let mut temp = temperature;
    let mut topk = top_k;
    let mut topp = top_p;
    let mut seed_u = seed;
    let mut pos = position as i32;

    // Pin the thread to the owning device for the launch + D2H copy so the
    // async copy lands in the right HIP context on multi-GPU boxes.
    let _dev_guard = DeviceGuard::set(device.ordinal as i32);
    let sampler_block = sampler_block_size();

    // G1: when the caller knows the producer stream (post-graph-replay
    // sampling), launch + readback on THAT stream — ambient `active_stream()`
    // during replay does NOT equal `graph.stream` by any enforced invariant.
    // Requires the kernel pre-resolved (any prior eager launch of it, which
    // every session with eager decode gets); `Err` → caller's ambient fallback
    // (after a producer-stream sync).
    let stream = if let Some(s) = explicit_stream {
        let r = device.launch_compute_kernel_on_stream(
            "grim_sample_logits_stochastic",
            HipDim3::new(1, 1, 1),
            HipDim3::new(sampler_block, 1, 1),
            &mut [
                arg(&mut logits_arg),
                arg(&mut out_arg),
                arg(&mut vocab_i),
                arg(&mut temp),
                arg(&mut topk),
                arg(&mut topp),
                arg(&mut seed_u),
                arg(&mut pos),
            ],
            s,
            0,
        );
        match r {
            Ok(_) => s,
            Err(e) if format!("{e}").contains("not pre-resolved") => {
                warmup_kernel(device, WarmupKind::Sampler)?;
                device.launch_compute_kernel_on_stream(
                    "grim_sample_logits_stochastic",
                    HipDim3::new(1, 1, 1),
                    HipDim3::new(sampler_block, 1, 1),
                    &mut [
                        arg(&mut logits_arg),
                        arg(&mut out_arg),
                        arg(&mut vocab_i),
                        arg(&mut temp),
                        arg(&mut topk),
                        arg(&mut topp),
                        arg(&mut seed_u),
                        arg(&mut pos),
                    ],
                    s,
                    0,
                )?;
                s
            }
            Err(e) => return Err(e),
        }
    } else {
        // Ambient path: active stream (unchanged from before G1).
        device.launch_compute_kernel(
            "grim_sample_logits_stochastic",
            HipDim3::new(1, 1, 1),
            HipDim3::new(sampler_block, 1, 1),
            &mut [
                arg(&mut logits_arg),
                arg(&mut out_arg),
                arg(&mut vocab_i),
                arg(&mut temp),
                arg(&mut topk),
                arg(&mut topp),
                arg(&mut seed_u),
                arg(&mut pos),
            ],
        )?
    };

    // D2H ONLY the 4-byte token id, ordered on the launch stream.
    let mut host_token: u32 = 0;
    check_hip("grim_sample_logits_stochastic D2H", unsafe {
        hipMemcpyAsync(
            &mut host_token as *mut u32 as *mut c_void,
            out_arg as *mut c_void,
            4,
            HipMemcpyKind::DeviceToHost,
            stream,
        )
    })?;
    check_hip("grim_sample_logits_stochastic sync", unsafe {
        hipStreamSynchronize(stream)
    })?;

    Ok(host_token)
}

/// Validate shape/vocab and return the device pointer, or `None` when the
/// caller must fall back to CPU sampling (`Ok(None)` contract).
fn validate_input(logits: &RocmStorage, vocab: usize, temperature: f32, top_p: f32) -> Option<u64> {
    validate_input_span(
        logits.device_ptr_u64(),
        logits.bytes(),
        vocab,
        temperature,
        top_p,
    )
}

/// Span-level validation shared by the plain-storage and view-backed entry
/// points. `ptr` is the base device pointer, `bytes` the logical length.
fn validate_input_span(
    ptr: Option<u64>,
    bytes: usize,
    vocab: usize,
    temperature: f32,
    top_p: f32,
) -> Option<u64> {
    if vocab == 0 || vocab > MAX_DEVICE_SAMPLER_VOCAB {
        return None;
    }
    // The engine's logits table can be wider than the model vocab; callers
    // slice to the LAST `vocab` entries host-side, so require the tail to fit.
    if bytes < vocab * std::mem::size_of::<f32>() {
        return None;
    }
    if !temperature.is_finite() || !top_p.is_finite() || temperature < 0.0 {
        return None;
    }
    // Offset to the LAST `vocab` entries: the engine's logits table may be wider than the
    // model vocab (65536-wide), and host-side CPU sampling slices the tail - mirror that exactly on device.
    let tail_offset = bytes - vocab * std::mem::size_of::<f32>();
    ptr.filter(|_| true).map(|base| base + tail_offset as u64)
}

/// View-backed sampling entry: accepts any backend storage (plain
/// `RocmStorage` or `RocmStorageView`) and samples the LAST `vocab` entries.
/// Mirrors [`sample_logits_on_device_at`] contract exactly.
#[allow(clippy::too_many_arguments)]
pub fn sample_logits_on_device_storage_at(
    device: &RocmDevice,
    logits: &dyn grim_tensor::backend::BackendStorage,
    vocab: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
    position: u32,
) -> Result<Option<u32>> {
    let (ptr, bytes) = storage_device_span(logits)?;
    let Some(base) = validate_input_span(Some(ptr), bytes, vocab, temperature, top_p) else {
        return Ok(None);
    };
    Ok(Some(sample_impl(
        device,
        base,
        vocab,
        temperature,
        top_k,
        top_p,
        (seed & 0xffff_ffff) as u32,
        position,
        None,
    )?))
}

/// View-backed penalty-aware sampling entry (mirrors
/// [`sample_logits_on_device_with_penalty_at`]).
#[allow(clippy::too_many_arguments)]
pub fn sample_logits_on_device_storage_penalty_at(
    device: &RocmDevice,
    logits: &dyn grim_tensor::backend::BackendStorage,
    vocab: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
    position: u32,
    repeat_penalty: f32,
    history: &[u32],
) -> Result<Option<u32>> {
    let (ptr, bytes) = storage_device_span(logits)?;
    let Some(base) = validate_input_span(Some(ptr), bytes, vocab, temperature, top_p) else {
        return Ok(None);
    };
    // Same body as `sample_logits_on_device_with_penalty_at`, but seeded
    // from the span instead of a &RocmStorage (the greedy shortcut uses the
    // ptr-based argmax entry, not the storage one).
    if fused_greedy_sampler_decision(temperature <= 0.0, false) == FusedSamplerReason::Fused {
        return Ok(Some(sample_greedy_fused_on_device(
            device,
            base,
            vocab,
            history,
            repeat_penalty,
        )?));
    }
    if repeat_penalty > 1.0 && !history.is_empty() {
        let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
        let mut uniq = Vec::with_capacity(history.len().min(1024));
        for &t in history {
            if seen.insert(t) {
                uniq.push(t);
            }
        }
        if !uniq.is_empty() {
            if let Err(e) =
                apply_repeat_penalty_on_device(device, base, vocab, &uniq, repeat_penalty)
            {
                use std::sync::atomic::{AtomicBool, Ordering};
                static WARNED_PENALTY: AtomicBool = AtomicBool::new(false);
                if !WARNED_PENALTY.swap(true, Ordering::Relaxed) {
                    eprintln!("[grim] repeat-penalty pre-pass miss ({e}); CPU fallback");
                }
                return Err(e);
            }
        }
    }
    if temperature <= 0.0 {
        return Ok(Some(device.gpu_argmax_ptr_on_stream(
            base,
            vocab,
            std::ptr::null_mut(),
        )?));
    }
    Ok(Some(sample_impl(
        device,
        base,
        vocab,
        temperature,
        top_k,
        top_p,
        (seed & 0xffff_ffff) as u32,
        position,
        None,
    )?))
}

/// WI-X3: sample one token from a logits row entirely on the GPU.
/// Applies `temperature`, `top_k` (0 = disabled) and `top_p` (>= 1.0 = disabled) filtering plus multinomial.
pub fn sample_logits_on_device(
    device: &RocmDevice,
    logits: &RocmStorage,
    vocab: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
) -> Result<Option<u32>> {
    let Some(ptr) = validate_input(logits, vocab, temperature, top_p) else {
        return Ok(None);
    };
    Ok(Some(sample_impl(
        device,
        ptr,
        vocab,
        temperature,
        top_k,
        top_p,
        seed as u32,
        (seed >> 32) as u32,
        None,
    )?))
}

/// WI-X3: same as [`sample_logits_on_device`] with the RNG stream position
/// passed explicitly instead of packed into the high 32 bits of `seed`.
/// Device pointer + byte length for a storage that may be a plain
/// `RocmStorage` OR a `RocmStorageView` over one (D2D-first scheduler
/// logits: the batched lane hands out per-row views sharing one snapshot
/// slot). This is the seam that keeps view-backed logits on the device
/// sampler instead of silently degrading to the CPU fallback.
pub fn storage_device_span(s: &dyn grim_tensor::backend::BackendStorage) -> Result<(u64, usize)> {
    if let Some(view) = s.as_any().downcast_ref::<crate::RocmStorageView>() {
        // BackendStorage::device_ptr is Some(parent_base + byte_offset).
        let ptr = s
            .device_ptr()
            .ok_or_else(|| Error::Backend("view has no device ptr".into()))?;
        // Logits views are always native f32 rows in the scheduler lanes;
        // the shape accessor lives on the BackendStorage trait.
        let len = grim_tensor::backend::BackendStorage::shape(view).elem_count()
            * std::mem::size_of::<f32>();
        return Ok((ptr, len));
    }
    let rs = s
        .as_any()
        .downcast_ref::<RocmStorage>()
        .ok_or_else(|| Error::Backend("expected RocmStorage or RocmStorageView".into()))?;
    let ptr = rs
        .device_ptr_u64()
        .filter(|_| rs.device_ptr_is_valid())
        .ok_or_else(|| Error::Backend("storage has no valid device ptr".into()))?;
    Ok((ptr, rs.bytes()))
}

#[allow(clippy::too_many_arguments)]
pub fn sample_logits_on_device_at(
    device: &RocmDevice,
    logits: &RocmStorage,
    vocab: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
    position: u32,
) -> Result<Option<u32>> {
    let Some(ptr) = validate_input(logits, vocab, temperature, top_p) else {
        return Ok(None);
    };
    Ok(Some(sample_impl(
        device,
        ptr,
        vocab,
        temperature,
        top_k,
        top_p,
        (seed & 0xffff_ffff) as u32,
        position,
        None,
    )?))
}

/// B1 (PLAN-reduce-d2h-h2d): penalty-aware sampling. Host-dedups `history`
/// (mirror of CPU HashSet), uploads unique ids, runs
/// `grim_repeat_penalty_apply` as a same-stream pre-pass, then samples.
/// NOTE: the penalty mutates the [vocab] logits tail IN PLACE on device —
/// safe because every decode step fully overwrites the buffer before sampling.
/// Returns `Ok(None)` under the same `validate_input` contract as the
/// penalty-free entry points (caller falls back to CPU).
#[allow(clippy::too_many_arguments)]
pub fn sample_logits_on_device_with_penalty(
    device: &RocmDevice,
    logits: &RocmStorage,
    vocab: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
    repeat_penalty: f32,
    history: &[u32],
) -> Result<Option<u32>> {
    sample_logits_on_device_with_penalty_at(
        device,
        logits,
        vocab,
        temperature,
        top_k,
        top_p,
        seed,
        (seed >> 32) as u32,
        repeat_penalty,
        history,
    )
}

/// B1: explicit-position variant (mirrors `sample_logits_on_device_at`).
#[allow(clippy::too_many_arguments)]
pub fn sample_logits_on_device_with_penalty_at(
    device: &RocmDevice,
    logits: &RocmStorage,
    vocab: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
    position: u32,
    repeat_penalty: f32,
    history: &[u32],
) -> Result<Option<u32>> {
    let Some(ptr) = validate_input(logits, vocab, temperature, top_p) else {
        return Ok(None);
    };
    // GRIM_SAMPLER_FUSED=1 + greedy: one launch replaces the penalty pre-pass
    // and the two-stage argmax. Every other case records its reason and runs
    // the chain below unchanged.
    if fused_greedy_sampler_decision(temperature <= 0.0, false) == FusedSamplerReason::Fused {
        return Ok(Some(sample_greedy_fused_on_device(
            device,
            ptr,
            vocab,
            history,
            repeat_penalty,
        )?));
    }
    if repeat_penalty > 1.0 && !history.is_empty() {
        let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
        let mut uniq = Vec::with_capacity(history.len().min(1024));
        for &t in history {
            if seen.insert(t) {
                uniq.push(t);
            }
        }
        if !uniq.is_empty() {
            // Miss → Err → caller CPU-fallback. Warn once (per process) so a
            // broken pre-pass can never silently degrade every token.
            if let Err(e) =
                apply_repeat_penalty_on_device(device, ptr, vocab, &uniq, repeat_penalty)
            {
                use std::sync::atomic::{AtomicBool, Ordering};
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    eprintln!("[grim] repeat-penalty pre-pass miss ({e}); CPU fallback");
                }
                return Err(e);
            }
        }
    }
    // Greedy shortcut mirrors `SamplingOps::sample_on_device`: exact argmax
    // over penalty-modified logits (CPU applies penalty before argmax too).
    if temperature <= 0.0 {
        return Ok(Some(device.argmax(logits)?));
    }
    Ok(Some(sample_impl(
        device,
        ptr,
        vocab,
        temperature,
        top_k,
        top_p,
        (seed & 0xffff_ffff) as u32,
        position,
        None,
    )?))
}

/// Host dedup, mirror of the CPU HashSet: a token repeated in the history is
/// penalized once (duplicates would double-apply on device).
fn unique_history(history: &[u32]) -> Vec<u32> {
    let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
    let mut uniq = Vec::with_capacity(history.len().min(1024));
    for &t in history {
        if seen.insert(t) {
            uniq.push(t);
        }
    }
    uniq
}

/// Upload host-deduped history ids into the persistent penalty buffer,
/// growing it on demand. The returned guard keeps the buffer alive across the
/// caller's kernel launch (a concurrent growth would otherwise free storage an
/// in-flight kernel still reads; the growth path also synchronizes first).
/// Returns a null pointer when there is nothing to penalize.
fn upload_penalty_history<'a>(
    device: &'a RocmDevice,
    hist_ids: &[u32],
) -> Result<(std::sync::MutexGuard<'a, Option<RocmStorage>>, u64)> {
    let mut guard = match device.penalty_hist_buf.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if hist_ids.is_empty() {
        return Ok((guard, 0));
    }
    let needed = hist_ids.len();
    let cap = guard.as_ref().map(|s| s.bytes() / 4).unwrap_or(0);
    if guard.is_none() || cap < needed {
        let grow = needed.max(64).next_power_of_two();
        // The old buffer may still be read by the previous step's
        // grim_repeat_penalty_apply kernel queued on this stream. Freeing
        // device memory under an in-flight read faults the GPU — synchronize
        // before the drop. Growth crosses a power-of-two capacity at most
        // ~log2(ctx) times per session, so this sync is negligible.
        device.synchronize();
        *guard = Some(RocmStorage::alloc_gpu(
            &Shape::new(vec![grow]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
            &device.allocator,
            device.ordinal,
        )?);
    }
    let hist_ptr = {
        let hist_storage = guard
            .as_ref()
            .ok_or_else(|| Error::Backend("sampler hist_storage guard is None".into()))?;
        // Bit-preserving u32 view as f32 words for the byte-copy upload.
        // SAFETY: u32/f32 identical size+align; len counted in 4-byte elements.
        let words: &[f32] =
            unsafe { std::slice::from_raw_parts(hist_ids.as_ptr() as *const f32, needed) };
        device
            .write_f32_into_async(hist_storage, &words[..needed.min(hist_storage.bytes() / 4)])?;
        dev_ptr(hist_storage)?
    };
    Ok((guard, hist_ptr))
}

/// B1 (PLAN-reduce-d2h-h2d): device-side repeat-penalty pre-pass.
/// `logits_ptr` must point at the [vocab] f32 tail (same pointer
/// `validate_input` returns). `hist_ids` must be UNIQUE (host-deduped, mirror
/// of the CPU HashSet) — duplicates would double-apply. No-op when
/// `penalty <= 1.0` or `hist_ids` is empty (matches CPU early-out).
/// Same-stream launch: call BEFORE the sampler kernel, no sync needed.
pub fn apply_repeat_penalty_on_device(
    device: &RocmDevice,
    logits_ptr: u64,
    vocab: usize,
    hist_ids: &[u32],
    penalty: f32,
) -> Result<()> {
    if penalty <= 1.0 || hist_ids.is_empty() || vocab == 0 {
        return Ok(());
    }
    let (_hist_guard, hist_ptr) = upload_penalty_history(device, hist_ids)?;

    let _dev_guard = DeviceGuard::set(device.ordinal as i32);
    let mut logits_arg = logits_ptr;
    let mut hist_arg = hist_ptr;
    let mut len_i = hist_ids.len() as i32;
    let mut vocab_i = vocab as i32;
    let mut pen = penalty;
    device.launch_compute_kernel(
        "grim_repeat_penalty_apply",
        HipDim3::new(1, 1, 1),
        HipDim3::new(SAMPLER_BLOCK, 1, 1),
        &mut [
            arg(&mut logits_arg),
            arg(&mut hist_arg),
            arg(&mut len_i),
            arg(&mut vocab_i),
            arg(&mut pen),
        ],
    )?;
    Ok(())
}

// Keep `Error` in scope for future error-path extensions; silence unused warn.
#[allow(unused)]
fn _error_type_witness(_: Error) {}

/// Launch the fused greedy sampler (repeat penalty + argmax over the vocab in
/// one launch) and read back the selected token.
///
/// Bit-identical to `grim_repeat_penalty_apply` -> `grim_argmax_stage1` ->
/// `grim_argmax_stage2`: the kernel applies the same penalty expression to the
/// same unique ids in place, then runs stage1's scan and tree reduction with a
/// single workgroup (stage2 over one partial is the identity). The post-call
/// logits state matches the chain's as well, since the penalty is still
/// written in place. Ambient stream only: the explicit-stream greedy path
/// keeps the chain (its old argmax tie rule differs, see
/// [`FusedSamplerReason::StreamTieRule`]).
pub fn sample_greedy_fused_on_device(
    device: &RocmDevice,
    logits_ptr: u64,
    vocab: usize,
    hist_ids: &[u32],
    penalty: f32,
) -> Result<u32> {
    if vocab == 0 {
        return Err(Error::Backend("fused sampler: empty vocab".into()));
    }
    // Below 1.0 the penalty is a no-op, matching the pre-pass early-out.
    let uniq = unique_history(hist_ids);
    let hist: &[u32] = if penalty > 1.0 { &uniq } else { &[] };
    let (_hist_guard, hist_ptr) = upload_penalty_history(device, hist)?;

    let mut buf_guard = match device.sampler_out_buf.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if buf_guard.is_none() {
        *buf_guard = Some(RocmStorage::alloc_gpu(
            &Shape::new(vec![1usize]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
            &device.allocator,
            device.ordinal,
        )?);
    }
    let out_storage = buf_guard
        .as_ref()
        .ok_or_else(|| Error::Backend("fused sampler out_storage guard is None".into()))?;
    let out_ptr = dev_ptr(out_storage)?;

    let _dev_guard = DeviceGuard::set(device.ordinal as i32);
    let mut logits_arg = logits_ptr;
    let mut hist_arg = hist_ptr;
    let mut len_i = hist.len() as i32;
    let mut vocab_i = vocab as i32;
    let mut pen = penalty;
    let mut out_arg = out_ptr;
    device.launch_compute_kernel(
        "grim_sample_greedy_fused",
        HipDim3::new(1, 1, 1),
        HipDim3::new(sampler_block_size(), 1, 1),
        &mut [
            arg(&mut logits_arg),
            arg(&mut hist_arg),
            arg(&mut len_i),
            arg(&mut vocab_i),
            arg(&mut pen),
            arg(&mut out_arg),
        ],
    )?;

    let mut host_token: u32 = 0;
    let stream = device.active_stream();
    check_hip("grim_sample_greedy_fused D2H", unsafe {
        crate::memory::storage::count_blocking_d2h();
        hipMemcpyAsync(
            &mut host_token as *mut u32 as *mut c_void,
            out_ptr as *mut c_void,
            std::mem::size_of::<u32>(),
            HipMemcpyKind::DeviceToHost,
            stream,
        )
    })?;
    check_hip("grim_sample_greedy_fused sync", unsafe {
        hipStreamSynchronize(stream)
    })?;
    Ok(host_token)
}

/// G1 helper: one throwaway launch of a kernel so
/// `launch_compute_kernel_on_stream` can resolve it (the on-stream fast path
/// refuses to JIT mid-call). Allocates a 1-element scratch of the given
/// kernel's input kind and launches ambient (active stream), ordered
/// whenever it runs (ambient, no producer-stream work pending).
fn warmup_kernel(device: &RocmDevice, kind: WarmupKind) -> Result<()> {
    let scratch_f = RocmStorage::alloc_gpu(
        &Shape::new(vec![32]),
        DType {
            arith: ArithType::F32,
            storage: DTypeStorage::Native,
        },
        &device.allocator,
        device.ordinal,
    )?;
    let ptr = dev_ptr(&scratch_f)?;
    let _dev_guard = DeviceGuard::set(device.ordinal as i32);
    match kind {
        WarmupKind::PenaltyPrepass => {
            let ids = RocmStorage::alloc_gpu(
                &Shape::new(vec![32]),
                DType {
                    arith: ArithType::U32,
                    storage: DTypeStorage::Native,
                },
                &device.allocator,
                device.ordinal,
            )?;
            let id_ptr = dev_ptr(&ids)?;
            let mut lp = ptr;
            let mut ip = id_ptr;
            let mut len_i = 1i32;
            let mut v_i = 32i32;
            let mut p = 1.0f32;
            device.launch_compute_kernel(
                "grim_repeat_penalty_apply",
                HipDim3::new(1, 1, 1),
                HipDim3::new(SAMPLER_BLOCK, 1, 1),
                &mut [
                    arg(&mut lp),
                    arg(&mut ip),
                    arg(&mut len_i),
                    arg(&mut v_i),
                    arg(&mut p),
                ],
            )?;
        }
        WarmupKind::Sampler => {
            let sampler_block = sampler_block_size();
            let out = RocmStorage::alloc_gpu(
                &Shape::new(vec![1]),
                DType {
                    arith: ArithType::U32,
                    storage: DTypeStorage::Native,
                },
                &device.allocator,
                device.ordinal,
            )?;
            let op = dev_ptr(&out)?;
            let mut lp = ptr;
            let mut op = op;
            let mut v_i = 32i32;
            let mut temp = 0.0f32;
            let mut tk = 0i32;
            let mut tp = 1.0f32;
            let mut sd = 0u32;
            let mut pos = 0i32;
            device.launch_compute_kernel(
                "grim_sample_logits_stochastic",
                HipDim3::new(1, 1, 1),
                HipDim3::new(sampler_block, 1, 1),
                &mut [
                    arg(&mut lp),
                    arg(&mut op),
                    arg(&mut v_i),
                    arg(&mut temp),
                    arg(&mut tk),
                    arg(&mut tp),
                    arg(&mut sd),
                    arg(&mut pos),
                ],
            )?;
        }
    }
    Ok(())
}

enum WarmupKind {
    PenaltyPrepass,
    Sampler,
}

/// G1: B1 pre-pass on an explicit stream (post-graph-replay ordering).
/// `Err` → caller falls back (ambient or CPU). Requires the penalty kernel
/// pre-resolved (any prior eager launch).
pub fn apply_repeat_penalty_on_device_stream(
    device: &RocmDevice,
    logits_ptr: u64,
    vocab: usize,
    hist_ids: &[u32],
    penalty: f32,
    stream: *mut c_void,
) -> Result<()> {
    if penalty <= 1.0 || hist_ids.is_empty() || vocab == 0 {
        return Ok(());
    }
    let needed = hist_ids.len();
    let mut guard = match device.penalty_hist_buf.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    let cap = guard.as_ref().map(|s| s.bytes() / 4).unwrap_or(0);
    if guard.is_none() || cap < needed {
        let grow = needed.max(64).next_power_of_two();
        // The old buffer may still be read by the previous step's
        // grim_repeat_penalty_apply kernel queued on this stream. Freeing
        // device memory under an in-flight read faults the GPU — synchronize
        // before the drop. Growth crosses a power-of-two capacity at most
        // ~log2(ctx) times per session, so this sync is negligible.
        device.synchronize();
        *guard = Some(RocmStorage::alloc_gpu(
            &Shape::new(vec![grow]),
            DType {
                arith: ArithType::U32,
                storage: DTypeStorage::Native,
            },
            &device.allocator,
            device.ordinal,
        )?);
    }
    let hist_storage = guard
        .as_ref()
        .ok_or_else(|| Error::Backend("sampler hist_storage guard is None".into()))?;
    // SAFETY: u32/f32 identical size+align; len counted in 4-byte elements.
    let words: &[f32] =
        unsafe { std::slice::from_raw_parts(hist_ids.as_ptr() as *const f32, needed) };
    let _dev_guard = DeviceGuard::set(device.ordinal as i32);
    hist_storage.write_host_f32_async(&words[..needed.min(hist_storage.bytes() / 4)], stream)?;
    let hist_ptr = dev_ptr(hist_storage)?;

    let mut logits_arg = logits_ptr;
    let mut hist_arg = hist_ptr;
    let mut len_i = hist_ids.len() as i32;
    let mut vocab_i = vocab as i32;
    let mut pen = penalty;
    let r = device.launch_compute_kernel_on_stream(
        "grim_repeat_penalty_apply",
        HipDim3::new(1, 1, 1),
        HipDim3::new(SAMPLER_BLOCK, 1, 1),
        &mut [
            arg(&mut logits_arg),
            arg(&mut hist_arg),
            arg(&mut len_i),
            arg(&mut vocab_i),
            arg(&mut pen),
        ],
        stream,
        0,
    );
    let r = match r {
        Ok(x) => Ok(x),
        Err(e) if format!("{e}").contains("not pre-resolved") => {
            warmup_kernel(device, WarmupKind::PenaltyPrepass)?;
            device.launch_compute_kernel_on_stream(
                "grim_repeat_penalty_apply",
                HipDim3::new(1, 1, 1),
                HipDim3::new(SAMPLER_BLOCK, 1, 1),
                &mut [
                    arg(&mut logits_arg),
                    arg(&mut hist_arg),
                    arg(&mut len_i),
                    arg(&mut vocab_i),
                    arg(&mut pen),
                ],
                stream,
                0,
            )
        }
        Err(e) => Err(e),
    };
    r?;
    Ok(())
}

/// G1: B1 + explicit stream, both penalty pre-pass AND sampler launch on
/// `stream`. Returns `Ok(None)` via `validate_input` like the ambient entry.
#[allow(clippy::too_many_arguments)]
pub fn sample_logits_on_device_with_penalty_at_stream(
    device: &RocmDevice,
    logits: &RocmStorage,
    vocab: usize,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    seed: u64,
    position: u32,
    repeat_penalty: f32,
    history: &[u32],
    stream: *mut c_void,
) -> Result<Option<u32>> {
    let Some(ptr) = validate_input(logits, vocab, temperature, top_p) else {
        return Ok(None);
    };
    // The fused kernel reproduces the stage1/stage2 tie rule, not this path's
    // `grim_argmax_fused_u64` rule (highest index, NaN may win), so the
    // explicit-stream path always keeps the chain. Record the decision anyway
    // so the A/B can attribute its launches.
    let stream_reason = fused_greedy_sampler_decision(temperature <= 0.0, true);
    debug_assert_ne!(stream_reason, FusedSamplerReason::Fused);
    if repeat_penalty > 1.0 && !history.is_empty() {
        let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
        let mut uniq = Vec::with_capacity(history.len().min(1024));
        for &t in history {
            if seen.insert(t) {
                uniq.push(t);
            }
        }
        if !uniq.is_empty() {
            apply_repeat_penalty_on_device_stream(
                device,
                ptr,
                vocab,
                &uniq,
                repeat_penalty,
                stream,
            )?;
        }
    }
    if temperature <= 0.0 {
        let multi_wg = !matches!(
            std::env::var("GRIM_MULTI_WG_ARGMAX").as_deref(),
            Ok("0" | "false" | "off")
        );
        if multi_wg {
            return Ok(Some(device.gpu_argmax_ptr_on_stream(ptr, vocab, stream)?));
        }
        // Greedy: sampler kernel handles temp<=0 branch; pass through for
        // stream-ordered correctness (ambient argmax would run unordered).
        return Ok(Some(sample_impl(
            device,
            ptr,
            vocab,
            temperature,
            top_k,
            top_p,
            (seed & 0xffff_ffff) as u32,
            position,
            Some(stream),
        )?));
    }
    Ok(Some(sample_impl(
        device,
        ptr,
        vocab,
        temperature,
        top_k,
        top_p,
        (seed & 0xffff_ffff) as u32,
        position,
        Some(stream),
    )?))
}

// ── Double-buffered pinned logits fallback (WI-X3) ─────────────────────────
//
// When the device sampler cannot absorb the request's sampling semantics
// (constrained grammar, GRIM_CPU_SAMPLER=1), the CPU still needs the logits.
// The naive path calls `to_cpu_vec_f32()` which allocates a Vec<f32> per step
// and does a blocking synchronous D2H copy.
//
// PinnedLogitsBuf replaces that: it holds two pinned (page-locked) host
// buffers sized for the maximum vocabulary.  Each call to
// `read_logits_to_pinned` issues an async DMA into slot[ping], synchronises
// on that copy's stream, and returns a &[f32] into pinned memory — zero heap
// allocation on the hot path.  The caller pings between slots so the GPU can
// overlap the next kernel with the prior copy (future: overlap with stream).

use crate::memory::pinned::RocmPinnedBuffer;

/// Double-buffered page-locked host buffer for vocab-sized logit readback.
/// Allocate once at session start; reuse across every decode step.
pub struct PinnedLogitsBuf {
    bufs: [RocmPinnedBuffer<f32>; 2],
    ping: usize,
}

impl PinnedLogitsBuf {
    /// Allocate two pinned host buffers each capable of holding `max_vocab` f32 elements.
    /// Pinned to `ordinal` (scythe2/GRAVE: hipHostMalloc is a raw seam).
    pub fn alloc_on(ordinal: usize, max_vocab: usize) -> Result<Self> {
        let _guard = crate::device::util::DeviceGuard::set(ordinal as i32);
        Ok(Self {
            bufs: [
                RocmPinnedBuffer::alloc(max_vocab)?,
                RocmPinnedBuffer::alloc(max_vocab)?,
            ],
            ping: 0,
        })
    }

    /// D2H copy the last `vocab` elements of `logits` into the active pinned slot.
    /// Synchronises on the copy before returning so the slice is CPU-readable.
    /// Advances the ping index for the next call.
    ///
    /// Returns a slice into pinned memory — valid until the next call to this fn.
    pub fn read_logits_to_pinned(
        &mut self,
        device: &RocmDevice,
        logits: &RocmStorage,
        vocab: usize,
    ) -> Result<&[f32]> {
        let slot = self.ping;
        self.ping ^= 1;

        // Validate: need at least vocab * 4 bytes on device.
        let needed_bytes = vocab * std::mem::size_of::<f32>();
        if logits.bytes() < needed_bytes {
            return Err(grim_tensor::error::Error::Backend(format!(
                "PinnedLogitsBuf::read: logits too small ({} bytes) for vocab {vocab}",
                logits.bytes()
            )));
        }
        if self.bufs[slot].len() < vocab {
            return Err(grim_tensor::error::Error::Backend(format!(
                "PinnedLogitsBuf::read: pinned slot too small ({} elems) for vocab {vocab}",
                self.bufs[slot].len()
            )));
        }

        // Offset into the tail: the engine's logit table can be wider than vocab.
        let tail_offset = logits.bytes() - needed_bytes;
        let src_ptr = {
            let base = logits.device_ptr_u64().ok_or_else(|| {
                grim_tensor::error::Error::Backend(
                    "PinnedLogitsBuf::read: logits has no device ptr".into(),
                )
            })?;
            (base + tail_offset as u64) as *const c_void
        };
        let dst_ptr = self.bufs[slot].as_mut_ptr() as *mut c_void;

        // Pin thread to owning device so the DMA lands in the right HIP context.
        let _guard = DeviceGuard::set(device.ordinal as i32);
        let stream = device.active_stream();

        check_hip("PinnedLogitsBuf hipMemcpyAsync D2H", unsafe {
            hipMemcpyAsync(
                dst_ptr,
                src_ptr,
                needed_bytes,
                HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        check_hip("PinnedLogitsBuf hipStreamSynchronize", unsafe {
            hipStreamSynchronize(stream)
        })?;

        Ok(&self.bufs[slot].as_slice()[..vocab])
    }
}

/// CPU mirror of `grim_sample_greedy_fused`: same phase order (penalty in
/// place, barrier, strided scan), same per-thread scan rule and same guarded
/// tree reduction, executed with the kernel's thread mapping. A change to the
/// kernel's scan or reduction rule must be mirrored here or the oracle test
/// fails - that is the point of the duplication, and why it lives only in
/// test builds.
#[cfg(test)]
pub(crate) fn emulate_fused_kernel_cpu(
    logits: &mut [f32],
    hist_uniq: &[u32],
    penalty: f32,
    block: usize,
) -> u32 {
    let vocab = logits.len();
    // Phase 1: the grim_repeat_penalty_apply body.
    for &t in hist_uniq {
        let u = t as usize;
        if u < vocab {
            let l = logits[u];
            logits[u] = if l < 0.0 { l * penalty } else { l / penalty };
        }
    }
    // Phase 2: per-thread scan (grim_argmax_stage1's rule).
    let mut s_val = vec![-1e38f32; block];
    let mut s_idx = vec![-1i32; block];
    for tid in 0..block {
        let mut max_val = -1e38f32;
        let mut max_idx: i32 = -1;
        let mut i = tid;
        while i < vocab {
            let val = logits[i];
            if val != val {
                i += block;
                continue; // NaN is never selected
            }
            if val > max_val || max_idx == -1 {
                max_val = val;
                max_idx = i as i32;
            }
            i += block;
        }
        s_val[tid] = max_val;
        s_idx[tid] = max_idx;
    }
    // Tree reduction, exactly stage1's guarded rule (lowest index wins).
    let mut s = block / 2;
    while s > 0 {
        for tid in 0..s {
            let o = tid + s;
            let mut take = false;
            if s_idx[o] != -1 {
                if s_idx[tid] == -1 {
                    take = true;
                } else if s_val[o] > s_val[tid] {
                    take = true;
                } else if s_val[o] == s_val[tid] && s_idx[o] < s_idx[tid] {
                    take = true;
                }
            }
            if take {
                s_val[tid] = s_val[o];
                s_idx[tid] = s_idx[o];
            }
        }
        s >>= 1;
    }
    if s_idx[0] >= 0 { s_idx[0] as u32 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::{
        FusedSamplerReason, emulate_fused_kernel_cpu, fused_greedy_sampler_decision,
        fused_sampler_counts, sampler_block_size,
    };
    use grim_tensor::apply_repeat_penalty;

    /// The fused greedy sampler must ride in the same aggregate translation
    /// unit as the chain it replaces: `launch_compute_kernel` resolves names
    /// only from that TU, so a kernel defined elsewhere is a first-launch
    /// `hipModuleGetFunction` miss, not a compile error.
    #[test]
    fn fused_greedy_kernel_is_in_the_sampler_tu() {
        let src = format!(
            "{}{}",
            super::DEVICE_SAMPLER_KERNEL_SOURCE,
            super::DEVICE_REPEAT_PENALTY_SOURCE
        );
        assert!(
            src.contains("grim_sample_greedy_fused"),
            "fused greedy sampler kernel missing from the aggregate sampler TU"
        );
    }

    /// The documented tie rule of the chain (`grim_argmax_stage1` ->
    /// `grim_argmax_stage2`): the lowest index wins, NaN never wins. Mirrors
    /// `tests/repeat_penalty_parity.rs::cpu_argmax_first`.
    fn cpu_argmax_first(v: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, &x) in v.iter().enumerate() {
            if x > v[best] {
                best = i;
            }
        }
        best as u32
    }

    /// Host dedup, mirroring the launcher contract (unique ids reach device).
    fn dedup(history: &[u32]) -> Vec<u32> {
        let mut seen = std::collections::HashSet::with_capacity(history.len().min(1024));
        let mut uniq = Vec::with_capacity(history.len().min(1024));
        for &t in history {
            if seen.insert(t) {
                uniq.push(t);
            }
        }
        uniq
    }

    /// The sequential chain on the CPU: the shared penalty rule
    /// (`grim_tensor::apply_repeat_penalty`, the one the device pre-pass must
    /// agree with) followed by the stage1/stage2 argmax rule.
    fn sequential_chain(base: &[f32], penalty: f32, history: &[u32]) -> (Vec<f32>, u32) {
        let penalized = apply_repeat_penalty(base, penalty, history);
        let token = cpu_argmax_first(&penalized);
        (penalized, token)
    }

    /// Shape of the synthetic logits: each kind exercises one hazard class.
    #[derive(Clone, Copy, Debug)]
    enum LogitsKind {
        /// Random, with -inf, +inf, NaN and zero at fixed indices.
        Hazards,
        /// An exact tie for the maximum at two distant indices.
        TieAtMax,
        /// Every index equal: only the tie rule decides.
        AllEqual,
        /// Every value negative, with a tie for the maximum among negatives.
        AllNegative,
    }

    fn base_logits(kind: LogitsKind, vocab: usize) -> Vec<f32> {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || {
            state = state
                .wrapping_mul(0x5851_F42D_4C95_7F2D)
                .wrapping_add(0x1405_7B7E_F767_814F);
            ((state >> 33) as f32) / (u32::MAX as f32) * 20.0 - 10.0
        };
        let mut v: Vec<f32> = (0..vocab).map(|_| next()).collect();
        match kind {
            LogitsKind::Hazards => {
                v[1 % vocab] = f32::NEG_INFINITY;
                v[3 % vocab] = f32::INFINITY;
                v[5 % vocab] = f32::NAN;
                v[7 % vocab] = 0.0;
            }
            LogitsKind::TieAtMax => {
                for x in v.iter_mut() {
                    *x = x.min(4.0);
                }
                v[vocab / 3] = 9.75;
                v[vocab - 1] = 9.75;
            }
            LogitsKind::AllEqual => v.fill(1.5),
            LogitsKind::AllNegative => {
                for x in v.iter_mut() {
                    *x = -x.abs() - 1.0;
                }
                v[vocab / 3] = -0.5;
                v[vocab - 1] = -0.5;
            }
        }
        v
    }

    /// (kind, vocab, penalty, history) cases: rp=1.0, rp=1.1, ties, negatives,
    /// NaN/inf indices, duplicate and out-of-range history ids, and vocab
    /// sizes spanning "smaller than one block" to "larger than one block".
    fn oracle_cases() -> Vec<(LogitsKind, usize, f32, Vec<u32>)> {
        use LogitsKind::*;
        vec![
            (Hazards, 17, 1.0, vec![0, 3, 3, 16]),
            (Hazards, 17, 1.1, vec![0, 3, 16, 999]),
            (Hazards, 1024, 1.1, vec![0, 511, 1023]),
            (Hazards, 1025, 1.1, vec![1, 1024]),
            (Hazards, 5000, 1.1, vec![0, 2500, 4999, 12]),
            (Hazards, 5000, 2.0, vec![7, 7, 7]),
            // Penalty touches the +inf, NaN, -inf and zero hazard indices.
            (Hazards, 5000, 1.1, vec![1, 3, 5, 7]),
            // Longer than one block of history: every thread of phase 1 works.
            (Hazards, 5000, 1.1, (0..2048u32).collect()),
            // The production vocabulary.
            (Hazards, 150_000, 1.1, vec![0, 500, 149_999]),
            (
                Hazards,
                150_000,
                1.05,
                (0..4096u32).map(|i| (i * 37) % 150_000).collect(),
            ),
            // The documented device-sampler cap.
            (
                Hazards,
                super::MAX_DEVICE_SAMPLER_VOCAB,
                1.1,
                vec![1, 3, 5, 7],
            ),
            // Exact ties: the lowest index must win, penalized or not.
            (TieAtMax, 4096, 1.1, vec![]),
            (TieAtMax, 4096, 1.1, vec![4095]),
            (TieAtMax, 5000, 1.1, vec![1666, 4999]),
            (AllEqual, 4096, 1.1, vec![2048]),
            (AllEqual, 1025, 1.0, vec![0, 1024]),
            (AllNegative, 5000, 1.1, vec![1666]),
            (AllNegative, 5000, 2.5, vec![0, 4999]),
        ]
    }

    #[test]
    fn fused_kernel_emulation_matches_sequential_chain() {
        for (kind, vocab, penalty, history) in oracle_cases() {
            let base = base_logits(kind, vocab);
            let uniq = dedup(&history);
            for block in [256usize, 1024] {
                let mut fused_logits = base.clone();
                let fused = emulate_fused_kernel_cpu(&mut fused_logits, &uniq, penalty, block);
                let (want_logits, want) = sequential_chain(&base, penalty, &history);
                assert_eq!(
                    fused,
                    want,
                    "token mismatch kind={kind:?} vocab={vocab} p={penalty} block={block} hist={}",
                    history.len()
                );
                for (i, (&g, &w)) in fused_logits.iter().zip(want_logits.iter()).enumerate() {
                    assert!(
                        g.to_bits() == w.to_bits(),
                        "penalized logit mismatch kind={kind:?} vocab={vocab} p={penalty} block={block} [{i}]: got {g} want {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn all_equal_logits_pick_the_lowest_index() {
        // A tie at every index is the strongest form of the tie rule; a `>=`
        // scan or a high-index reduction returns vocab-1 here.
        let vocab = 4096usize;
        let base = vec![1.5f32; vocab];
        let mut fused_logits = base.clone();
        let fused = emulate_fused_kernel_cpu(&mut fused_logits, &[2048], 1.1, 1024);
        assert_eq!(fused, 0);
        assert_eq!(
            fused,
            cpu_argmax_first(&apply_repeat_penalty(&base, 1.1, &[2048]))
        );
    }

    #[test]
    fn fused_sampler_selection_is_opt_in_and_counted() {
        temp_env::with_var("GRIM_SAMPLER_FUSED", None::<&str>, || {
            assert_eq!(
                fused_greedy_sampler_decision(true, false),
                FusedSamplerReason::Disabled,
                "unset flag must keep the chain as the default"
            );
        });
        temp_env::with_var("GRIM_SAMPLER_FUSED", Some("0"), || {
            assert_eq!(
                fused_greedy_sampler_decision(true, false),
                FusedSamplerReason::Disabled
            );
        });
        temp_env::with_var("GRIM_SAMPLER_FUSED", Some("1"), || {
            let before = fused_sampler_counts();
            assert_eq!(
                fused_greedy_sampler_decision(true, false),
                FusedSamplerReason::Fused
            );
            // Non-greedy transforms are not fused: the old chain stays, with
            // an explicit counted reason instead of a silent fallback.
            assert_eq!(
                fused_greedy_sampler_decision(false, false),
                FusedSamplerReason::NonGreedy
            );
            // The explicit-stream greedy path's old argmax (highest index,
            // NaN may win) cannot be reproduced bit-identically.
            assert_eq!(
                fused_greedy_sampler_decision(true, true),
                FusedSamplerReason::StreamTieRule
            );
            let after = fused_sampler_counts();
            assert_eq!(after.fused - before.fused, 1);
            assert_eq!(after.non_greedy - before.non_greedy, 1);
            assert_eq!(after.stream_tie_rule - before.stream_tie_rule, 1);
            assert_eq!(after.disabled - before.disabled, 0);
        });
    }

    /// The fused kernel must preserve the exact phase order (penalty, barrier,
    /// argmax) and the exact penalty expression. A reordering silently changes
    /// the result on every token with a penalized argmax.
    #[test]
    fn fused_kernel_preserves_phase_order_and_penalty_math() {
        let src = super::DEVICE_REPEAT_PENALTY_SOURCE;
        let kernel = src
            .find("grim_sample_greedy_fused")
            .expect("fused kernel present");
        let body = &src[kernel..];
        let penalty = body
            .find("logits[u] = (l < 0.0f) ? l * penalty : l / penalty;")
            .expect("penalty expression");
        let barrier = body
            .find("__syncthreads();  // phase 2 must observe every penalized logit")
            .expect("phase barrier");
        let scan = body
            .find("if (val > max_val || max_idx == -1)")
            .expect("stage1 scan rule");
        assert!(
            penalty < barrier && barrier < scan,
            "fused kernel must be penalty -> barrier -> argmax (got {penalty} {barrier} {scan})"
        );
    }

    #[test]
    fn sampler_block_size_honors_opt_in_values() {
        temp_env::with_var("GRIM_SAMPLER_BLOCK", Some("256"), || {
            assert_eq!(sampler_block_size(), 256);
        });
        temp_env::with_var("GRIM_SAMPLER_BLOCK", Some("512"), || {
            assert_eq!(sampler_block_size(), 512);
        });
        temp_env::with_var("GRIM_SAMPLER_BLOCK", None::<&str>, || {
            assert_eq!(sampler_block_size(), 1024);
        });
    }
}
