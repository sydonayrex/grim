//! HIP/C++ source for the six compute ops (add / mul / mul_scalar / sqrt / [see: `extern "C"`, `hipModuleGetFunction`]

/// HIP source for the six non-QKV compute kernels. [see: `crate::compute_kernel_source`]
pub const OTHER_KERNEL_SOURCE: &str = r#"
extern "C" __global__ void grim_add(float* a, float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    c[i] = a[i] + b[i];
}

extern "C" __global__ void grim_sub(float* a, float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] - b[i];
}

extern "C" __global__ void grim_mul(float* a, float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    c[i] = a[i] * b[i];
}

extern "C" __global__ void grim_mul_scalar(const float* x, float s, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] * s;
}

// Per-row vector scale: out[r, c] = scale[r] * x[r, c] (row-major).
// The device-resident primitive for per-token gating (Xing4.0 hyper-connections).
extern "C" __global__ void grim_row_scale(const float* x, const float* scale, float* out,
                                          int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols;
    out[i] = x[i] * scale[r];
}

extern "C" __global__ void grim_add_scalar(const float* x, float s, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] + s;
}

// Contiguous row-range copy: dst[(start + r) * cols + c] = src[r * cols + c].
// Backs the narrow_rows / write_rows sub-block addressing primitives.
// Row-range copy, one block per row, threads walking the row: no integer
// division or modulo. (The flat-index form compiles to a float-reciprocal
// divide, which is both slower and a correctness hazard.)
//
// `grim_row_copy`      : dst[r]           = src[start + r]   (read a row range out)
// `grim_row_copy_into` : dst[start + r]   = src[r]           (write a row range in)
// The two directions are separate kernels because the *source* and the
// *destination* carry the offset in each case, and the output buffer of the
// read form is exactly rows*cols floats.
extern "C" __global__ void grim_row_copy(const float* src, float* dst,
                                         int start, int rows, int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const long long src_base = (long long)(start + r) * cols;
    const long long dst_base = (long long)r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dst[dst_base + c] = src[src_base + c];
    }
}

// Column-range copy, one block per row: out[r, c] = src[r * src_cols + start + c].
extern "C" __global__ void grim_col_copy(const float* src, float* dst,
                                         int start, int rows, int src_cols, int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const long long src_base = (long long)r * src_cols + start;
    const long long dst_base = (long long)r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dst[dst_base + c] = src[src_base + c];
    }
}

// in: dst[(start + r) * dst_cols + c] = src[r * cols + c]
extern "C" __global__ void grim_col_copy_into(const float* src, float* dst,
                                              int start, int rows, int dst_cols, int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const long long src_base = (long long)r * cols;
    // `start` is a COLUMN offset here, not a row offset (contrast grim_row_copy_into).
    const long long dst_base = (long long)r * dst_cols + start;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dst[dst_base + c] = src[src_base + c];
    }
}

extern "C" __global__ void grim_row_copy_into(const float* src, float* dst,
                                              int start, int rows, int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const long long src_base = (long long)r * cols;
    const long long dst_base = (long long)(start + r) * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dst[dst_base + c] = src[src_base + c];
    }
}

// Xing4.0 manifold hyper-connection gates — one block per token.
//
// Input `proj` is the [seq, mix] projection with mix = (2 + hc) * hc laid out
// as [pre(hc) | post(hc) | comb(hc*hc)]; `base` is [mix] and `scale` is [3]
// (pre / post / comb multipliers). Writes the collapse gate `pre` [seq, hc], the
// stream-write gate `post` [seq, hc] (already 2*sigmoid), and the Sinkhorn
// combiner `comb` [seq, hc*hc].
//
// The whole gate math is fused here because it is a fixed 4x4 (hc=4) per token:
// the Sinkhorn iterations need per-token row/column reductions over hc*hc
// values, which no dim-wise reduction primitive exposes. Keeping it in one
// block per token leaves the [seq, hc*hc] projection resident and avoids a
// D2H/H2D round-trip of the gates on every layer.
//
// `hc` is a template-style runtime arg but the launch uses 4; the block covers
// MAX_HC*MAX_HC entries so a smaller hc still indexes in-bounds.
#define MHC_MAX_HC 8
extern "C" __global__ void grim_mhc_gates(const float* __restrict__ proj,
                                          const float* __restrict__ base,
                                          const float* __restrict__ scale,
                                          float* __restrict__ pre_out,
                                          float* __restrict__ post_out,
                                          float* __restrict__ comb_out,
                                          int seq, int hc, int iters,
                                          float hc_eps, float clamp_min, float clamp_max) {
    const int tok = blockIdx.x;
    if (tok >= seq) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int mix = (2 + hc) * hc;
    const float* prow = proj + (long long)tok * mix;

    // pre = sigmoid(w * scale[0] + base); post = 2 * sigmoid(w * scale[1] + base)
    for (int h = tid; h < hc; h += nthreads) {
        pre_out[(long long)h * seq + tok] =
            1.0f / (1.0f + expf(-(prow[h] * scale[0] + base[h])));
        post_out[(long long)h * seq + tok] =
            2.0f / (1.0f + expf(-(prow[hc + h] * scale[1] + base[hc + h])));
    }

    // Combiner logits -> clamp -> exp (row-max stabilized), then Sinkhorn.
    __shared__ float c[MHC_MAX_HC * MHC_MAX_HC];
    __shared__ float s_red[MHC_MAX_HC * MHC_MAX_HC];
    const int comb_off = 2 * hc;
    float m = -1e30f;
    for (int k = tid; k < hc * hc; k += nthreads) {
        float v = prow[comb_off + k] * scale[2] + base[comb_off + k];
        if (v < clamp_min) v = clamp_min;
        if (v > clamp_max) v = clamp_max;
        c[k] = v;
        if (v > m) m = v;
    }
    // Block-reduce the per-token row max through a separate buffer so `c`
    // keeps its clamped logits until the exp pass.
    s_red[tid] = m;
    __syncthreads();
    for (int stride = (nthreads >> 1); stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] = fmaxf(s_red[tid], s_red[tid + stride]);
        __syncthreads();
    }
    const float mx = s_red[0];
    for (int k = tid; k < hc * hc; k += nthreads) {
        c[k] = expf(c[k] - mx);
    }
    __syncthreads();

    for (int it = 0; it < iters; ++it) {
        // Row normalize.
        for (int r = tid; r < hc; r += nthreads) {
            float s = 0.0f;
            for (int i = 0; i < hc; ++i) s += c[r * hc + i];
            const float d = s + hc_eps;
            for (int i = 0; i < hc; ++i) c[r * hc + i] /= d;
        }
        __syncthreads();
        // Column normalize.
        for (int i = tid; i < hc; i += nthreads) {
            float s = 0.0f;
            for (int r = 0; r < hc; ++r) s += c[r * hc + i];
            const float d = s + hc_eps;
            for (int r = 0; r < hc; ++r) c[r * hc + i] /= d;
        }
        __syncthreads();
    }

    // Emit stream-major / token-last: comb_out[(h_out * hc + h_in) * seq + tok].
    // That makes every downstream per-(stream, source-stream) weight vector a
    // contiguous row slice, so the write-back needs no gather.
    for (int k = tid; k < hc * hc; k += nthreads) {
        comb_out[(long long)k * seq + tok] = c[k];
    }
}

// Fused AXPY: out = a + s * b (e.g. residual + residual_multiplier * branch)
extern "C" __global__ void grim_axpy(const float* a, float s, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + s * b[i];
}


extern "C" __global__ void grim_sqrt(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = sqrtf(x[i]);
}

// Broadcast a per-channel vector [dk] across heads -> [nh, dk]. Used by the
// on-device GDL-2 gate path so the erase/write/decay gates (one dk-vector per
// token, shared across all heads per the GDL-2 spec) reach the fused kernel's
// [slot, dk] layout without a host round-trip.
extern "C" __global__ void grim_broadcast_heads(const float* in, float* out, int dk, int nh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dk * nh;
    if (idx >= total) return;
    out[idx] = in[idx % dk];
}

// GQA head-repeat: expand K/V from [nkv, hd] to [nh, hd] by repeating each
// KV head kv_group times (kv_h = h / kv_group). One launch handles both K and V.
extern "C" __global__ void grim_head_repeat(
    const float* k_in, const float* v_in,
    float* k_out, float* v_out,
    int nkv, int nh, int kv_group, int hd
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nh * hd;
    if (idx >= total) return;
    int h = idx / hd;
    int d = idx % hd;
    int kv_h = h / kv_group;
    k_out[idx] = k_in[kv_h * hd + d];
    v_out[idx] = v_in[kv_h * hd + d];
}

extern "C" __global__ void grim_recip(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = 1.0f / x[i];
}

extern "C" __global__ void grim_silu(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    out[i] = v / (1.0f + expf(-v));
}

extern "C" __global__ void grim_sigmoid(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    out[i] = 1.0f / (1.0f + expf(-v));
}

extern "C" __global__ void grim_sigmoid_mul(const float* gate, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gate[i];
    float s = 1.0f / (1.0f + expf(-v));
    out[i] *= s;
}

// GeLU (tanh approximation): out = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
extern "C" __global__ void grim_gelu(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x_val = x[i];
    const float sqrt_2_over_pi = 0.7978845608028654f;
    float tanh_in = sqrt_2_over_pi * (x_val + 0.044715f * x_val * x_val * x_val);
    out[i] = 0.5f * x_val * (1.0f + tanhf(tanh_in));
}

// GeLU-tanh gated activation: out = (0.5 * gate * (1 + tanh(sqrt(2/pi) * (gate + 0.044715 * gate^3)))) * up
extern "C" __global__ void grim_gelu_tanh_mul(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x_val = gate[i];
    const float sqrt_2_over_pi = 0.7978845608028654f;
    float tanh_in = sqrt_2_over_pi * (x_val + 0.044715f * x_val * x_val * x_val);
    float gelu = 0.5f * x_val * (1.0f + tanhf(tanh_in));
    out[i] = gelu * up[i];
}

// In-place or out-of-place tanh softcapping: out = cap * tanh(x / cap)
extern "C" __global__ void grim_tanh_softcap(const float* x, float cap, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = cap * tanhf(x[i] / cap);
}

// ── GPU Reductions: sum, max, argmax (tree reduction with shared memory) ──

#define GRIM_REDUCE_BLOCK 256

extern "C" __global__ void grim_reduce_sum_stage1(const float* __restrict__ x, float* __restrict__ partials, int n) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    float acc = 0.0f;
    for (int i = gid; i < n; i += stride) {
        acc += x[i];
    }

    __shared__ float s_data[GRIM_REDUCE_BLOCK];
    s_data[tid] = acc;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partials[blockIdx.x] = s_data[0];
    }
}

extern "C" __global__ void grim_reduce_sum_stage2(const float* __restrict__ partials, float* __restrict__ out, int num_partials) {
    const int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < num_partials; i += blockDim.x) {
        acc += partials[i];
    }

    __shared__ float s_data[GRIM_REDUCE_BLOCK];
    s_data[tid] = acc;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[0] = s_data[0];
    }
}

extern "C" __global__ void grim_reduce_max_stage1(const float* __restrict__ x, float* __restrict__ partials, int n) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    float acc = -1e38f;
    for (int i = gid; i < n; i += stride) {
        float val = x[i];
        if (val > acc || acc == -1e38f) {
            acc = val;
        }
    }

    __shared__ float s_data[GRIM_REDUCE_BLOCK];
    s_data[tid] = acc;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_data[tid + s] > s_data[tid]) {
                s_data[tid] = s_data[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        partials[blockIdx.x] = s_data[0];
    }
}

extern "C" __global__ void grim_reduce_max_stage2(const float* __restrict__ partials, float* __restrict__ out, int num_partials) {
    const int tid = threadIdx.x;
    float acc = -1e38f;
    for (int i = tid; i < num_partials; i += blockDim.x) {
        float val = partials[i];
        if (val > acc || acc == -1e38f) {
            acc = val;
        }
    }

    __shared__ float s_data[GRIM_REDUCE_BLOCK];
    s_data[tid] = acc;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_data[tid + s] > s_data[tid]) {
                s_data[tid] = s_data[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[0] = s_data[0];
    }
}

extern "C" __global__ void grim_argmax_stage1(
    const float* __restrict__ x,
    float* __restrict__ partial_vals,
    unsigned int* __restrict__ partial_idxs,
    int n
) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    float max_val = -1e38f;
    int max_idx = -1;

    for (int i = gid; i < n; i += stride) {
        float val = x[i];
        if (val != val) continue; // NaN is never selected
        // First index wins a tie, matching the M=1 greedy sampler.
        if (val > max_val || max_idx == -1) {
            max_val = val;
            max_idx = i;
        }
    }

    __shared__ float s_val[GRIM_REDUCE_BLOCK];
    __shared__ int   s_idx[GRIM_REDUCE_BLOCK];
    s_val[tid] = max_val;
    s_idx[tid] = max_idx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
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
        partial_vals[blockIdx.x] = s_val[0];
        partial_idxs[blockIdx.x] = (s_idx[0] >= 0) ? (unsigned int)s_idx[0] : 0u;
    }
}

extern "C" __global__ void grim_argmax_fused_u64(
    const float* __restrict__ x,
    unsigned long long* __restrict__ out_u64,
    int n
) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    float max_val = -1e38f;
    int max_idx = -1;

    for (int i = gid; i < n; i += stride) {
        float val = x[i];
        if (val >= max_val || max_idx == -1) {
            max_val = val;
            max_idx = i;
        }
    }

    __shared__ float s_val[GRIM_REDUCE_BLOCK];
    __shared__ int   s_idx[GRIM_REDUCE_BLOCK];
    s_val[tid] = max_val;
    s_idx[tid] = max_idx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] > s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0 && s_idx[0] >= 0) {
        unsigned int bits = __float_as_uint(s_val[0]);
        unsigned int ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        unsigned long long packed = ((unsigned long long)ordered << 32) | (unsigned int)s_idx[0];
        atomicMax(out_u64, packed);
    }
}

extern "C" __global__ void grim_argmax_stage2(
    const float* __restrict__ partial_vals,
    const unsigned int* __restrict__ partial_idxs,
    unsigned int* __restrict__ out_idx,
    int num_partials
) {
    const int tid = threadIdx.x;
    float max_val = -1e38f;
    int max_idx = -1;

    for (int i = tid; i < num_partials; i += blockDim.x) {
        float val = partial_vals[i];
        unsigned int idx = partial_idxs[i];
        if (val != val) continue; // NaN is never selected
        // First index wins a tie, matching the M=1 greedy sampler.
        if (val > max_val || max_idx == -1) {
            max_val = val;
            max_idx = (int)idx;
        }
    }

    __shared__ float s_val[GRIM_REDUCE_BLOCK];
    __shared__ int   s_idx[GRIM_REDUCE_BLOCK];
    s_val[tid] = max_val;
    s_idx[tid] = max_idx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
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

// ── SPEED-ROC: FP32 → FP16 Activation Quantization ──────────────────────────
// Converts FP32 activations to FP16 in-place for WMMA GEMM input.
// Reduces activation memory bandwidth by 2× (4 bytes → 2 bytes per element).

extern "C" __global__ void grim_quantize_fp16(
    const float* __restrict__ src,
    _Float16* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = (_Float16)src[i];
}

// FP16 → FP32 dequantization (for output conversion if needed).
extern "C" __global__ void grim_dequantize_fp16(
    const _Float16* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = (float)src[i];
}

// ── On-device Fused Optimizer Step Kernels ───────────────────────────────────

extern "C" __global__ void grim_fused_adamw_step(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1,
    float bc2,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float grad = g[i];
    float m_val = beta1 * m[i] + (1.0f - beta1) * grad;
    float v_val = beta2 * v[i] + (1.0f - beta2) * grad * grad;

    m[i] = m_val;
    v[i] = v_val;

    float m_hat = m_val / bc1;
    float v_hat = v_val / bc2;
    float param_val = p[i];

    p[i] = param_val - lr * ((m_hat / (sqrtf(v_hat) + eps)) + weight_decay * param_val);
}

extern "C" __global__ void grim_fused_lion_step(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ exp_avg,
    float lr,
    float beta1,
    float beta2,
    float weight_decay,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float grad = g[i];
    float exp_val = exp_avg[i];

    float update = beta1 * exp_val + (1.0f - beta1) * grad;
    float sign_update = (update > 0.0f) ? 1.0f : ((update < 0.0f) ? -1.0f : 0.0f);

    exp_avg[i] = beta2 * exp_val + (1.0f - beta2) * grad;
    float param_val = p[i];

    p[i] = param_val - lr * (sign_update + weight_decay * param_val);
}

extern "C" __global__ void grim_fused_madam_step(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float gamma,
    float weight_decay,
    float bc1,
    float bc2,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float grad = g[i];
    float m_val = beta1 * m[i] + (1.0f - beta1) * grad;
    float v_val = beta2 * v[i] + (1.0f - beta2) * grad * grad;

    m[i] = m_val;
    v[i] = v_val;

    float m_hat = m_val / bc1;
    float v_hat = v_val / bc2;

    float denom = sqrtf(v_hat) + eps;
    float mult_scale = 1.0f / (1.0f + gamma * (fabsf(grad) / denom));
    float step_val = (m_hat / denom) * mult_scale;
    float param_val = p[i];

    p[i] = param_val - lr * (step_val + weight_decay * param_val);
}

// In-memory transpose of a contiguous [a, b] f32 matrix to [b, a].
// Patch-indexed: each thread writes OUT[j*a + i] = IN[i*b + j], so the transposed output.
extern "C" __global__ void grim_transpose_2d_f32(const float* __restrict__ in,
                                                 float* __restrict__ out,
                                                 int a, int b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = a * b;
    if (idx >= total) return;
    int i = idx / b;  // row in [a, b]
    int j = idx - i * b;  // col in [a, b]
    // out is [b, a] row-major: out[j * a + i] holds in[i * b + j].
    out[j * a + i] = in[i * b + j];
}

// Convert a column-major [rows, cols] matrix to row-major [rows, cols].
// The candidate uses this after BLASLt's canonical column-major output.
extern "C" __global__ void grim_col_major_to_row_major_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int rows,
    int cols,
    int ld) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int row = idx / cols;
    int col = idx - row * cols;
    out[idx] = in[(long long)col * ld + row];
}

extern "C" __global__ void grim_rope(const float* x, const unsigned int* positions,
                                     float* out,
                                     int b, int s, int d, int half, float base,
                                     int interleaved) {
    // One thread per (batch, step, dim-half-pair) element.
    // Pairing follows RopeConfig.interleaved: GPT-J style (x[2i], x[2i+1]) when set - the CPU reference convention, used.
    int total = b * s * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int bi = idx / (s * half);
    int rem = idx - bi * (s * half);
    int si = rem / half;
    int i = rem - si * half;
    float pos = (float)positions[si];
    // Compute frequency in double precision matching CPU reference
    // (CPU precomputes cos/sin in f64 then stores as f32 in cache).
    double freq_d = 1.0 / pow((double)base, (2.0 * (double)i) / (double)d);
    double val_d = (double)pos * freq_d;
    float sin_val = (float)sin(val_d);
    float cos_val = (float)cos(val_d);
    int base_idx = (bi * s + si) * d;
    int a_idx = interleaved ? (base_idx + 2 * i) : (base_idx + i);
    int b_idx = interleaved ? (base_idx + 2 * i + 1) : (base_idx + half + i);
    float x1 = x[a_idx];
    float x2 = x[b_idx];
    out[a_idx] = x1 * cos_val - x2 * sin_val;
    out[b_idx] = x2 * cos_val + x1 * sin_val;
}

// Item 2: device-base RoPE for the decode path. Reads the base position per
// batch slot from device memory (`pos_base[bi]`; legacy callers pass a [1]
// buffer — bi is 0 there) and derives each step's position as `base+si`
// internally — so the host never builds and uploads a per-layer per-token
// `positions[]` Vec. Same fp32 rotation math as `grim_rope`; only the position
// source changes. `steps` (s) is the number of query positions per slot (1 for
// decode); each is rotated by base+si.
extern "C" __global__ void grim_rope_dev_base(const float* x, const unsigned int* pos_base,
                                               float* out,
                                               int b, int s, int d, int half, float base,
                                               int interleaved, int num_heads, int rotary_dim) {
    // One thread per (batch, step, dim-half-pair); every head of that step is
    // handled by the same thread. `s` is the flattened query length =
    // num_heads * steps. Position, frequency, sin and cos depend only on
    // (step, i), so they are computed once and reused across heads: this is
    // bit-identical to the old one-thread-per-(head, element) version, with
    // num_heads times fewer f64 transcendentals (the kernel was f64-SFU bound
    // at ~20 GB/s).
    //
    // Partial rotary: only the first `rotary_dim` dims rotate (pairs
    // (i, i+rhalf) NeoX / (2i, 2i+1) interleaved, frequencies use the FULL d
    // exactly like `grim_rope_yarn`); dims [rotary_dim, d) pass through.
    // rotary_dim >= d reproduces the old full-width behavior exactly.
    int rhalf = rotary_dim / 2;
    if (rhalf > half) rhalf = half;
    if (rhalf < 0) rhalf = 0;
    const int nh = (num_heads > 0) ? num_heads : 1;
    const int steps = s / nh;
    int total = b * steps * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int bi = idx / (steps * half);
    int rem = idx - bi * (steps * half);
    int step_idx = rem / half;
    int i = rem - step_idx * half;
    if (i < rhalf) {
        float pos = (float)(pos_base[bi] + (unsigned int)step_idx);
        // Compute frequency in double precision matching CPU reference
        // (CPU precomputes cos/sin in f64 then stores as f32 in cache).
        // ggml semantics (verified against the llama.cpp reference on
        // Bonsai-27B, 2026-11-06): the frequency exponent denominator is the
        // ROTARY dimension count (2*rhalf = rotary_dim), NOT the full head
        // dim. Full-rotary models coincide; partial rotary (rotary_dim <
        // head_dim, e.g. Bonsai 64-of-256) skews every angle by up to
        // head_dim/rotary_dim when `d` is used.
        double freq_d = 1.0 / pow((double)base, (2.0 * (double)i) / (double)(2 * rhalf));
        double val_d = (double)pos * freq_d;
        float sin_val = (float)sin(val_d);
        float cos_val = (float)cos(val_d);
        for (int h = 0; h < nh; ++h) {
            int base_idx = (bi * s + step_idx * nh + h) * d;
            if (interleaved) {
                // Pair is adjacent: one 8-B load instead of two strided ones.
                float2 v = *(const float2*)(x + base_idx + 2 * i);
                out[base_idx + 2 * i] = v.x * cos_val - v.y * sin_val;
                out[base_idx + 2 * i + 1] = v.y * cos_val + v.x * sin_val;
            } else {
                int a_idx = base_idx + i;
                int b_idx = base_idx + rhalf + i;
                float x1 = x[a_idx];
                float x2 = x[b_idx];
                out[a_idx] = x1 * cos_val - x2 * sin_val;
                out[b_idx] = x2 * cos_val + x1 * sin_val;
            }
        }
    } else {
        // Passthrough tail: 2 elements per thread covers [2*rhalf, d) exactly.
        int e0 = 2 * rhalf + 2 * (i - rhalf);
        for (int h = 0; h < nh; ++h) {
            int base_idx = (bi * s + step_idx * nh + h) * d;
            out[base_idx + e0] = x[base_idx + e0];
            out[base_idx + e0 + 1] = x[base_idx + e0 + 1];
        }
    }
}

// PLAN-decode-throughput-restore: fused QK-norm + device-base RoPE. Same math
// as grim_rope_dev_base, but applies the per-head RMS QK-norm (gamma + eps)
// BEFORE the rotation, in the same pass: each warp covers exactly one head row
// (half == 32 == warpSize), so the row's sum of squares is a warp shuffle
// reduce. Reads its own pair before any write — safe in place.
extern "C" __global__ void grim_qk_rope_dev_base(const float* x, const unsigned int* pos_base,
                                                 const float* gamma,
                                                 float* out,
                                                 int b, int s, int d, int half, float base,
                                                 int interleaved, int num_heads, float eps) {
    int total = b * s * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int bi = idx / (s * half);
    int rem = idx - bi * (s * half);
    int si = rem / half;
    int i = rem - si * half;
    int step_idx = (num_heads > 0) ? (si / num_heads) : si;
    float pos = (float)(pos_base[bi] + (unsigned int)step_idx);
    float freq = 1.0f / powf(base, (2.0f * (float)i) / (float)d);
    float val = pos * freq;
    float sin_val = sinf(val);
    float cos_val = cosf(val);
    int base_idx = (bi * s + si) * d;
    int a_idx = interleaved ? (base_idx + 2 * i) : (base_idx + i);
    int b_idx = interleaved ? (base_idx + 2 * i + 1) : (base_idx + half + i);
    float x1 = x[a_idx];
    float x2 = x[b_idx];

    // Per-head RMS scale: warp reduce over the row's pairs. Requires
    // half == warpSize (32) so each warp is exactly one head row and every
    // lane is active; the launcher rejects other configs.
    float ss = x1 * x1 + x2 * x2;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, off);
    float inv_rms = rsqrtf(ss / (float)d + eps);
    x1 *= gamma[a_idx - base_idx];
    x2 *= gamma[b_idx - base_idx];
    x1 *= inv_rms;
    x2 *= inv_rms;

    out[a_idx] = x1 * cos_val - x2 * sin_val;
    out[b_idx] = x2 * cos_val + x1 * sin_val;
}

// Radiance-style 1-block-per-head fused QK-norm + partial RoPE for head_dim ∈ {64, 128, 256}.
// Grid: (b * s, 1, 1), Block: (d, 1, 1) where d ∈ {64, 128, 256}.
// Pre-loads rotary partner before the block RMS reduction so in-place out == x is safe.
extern "C" __global__ void grim_qk_rope_wide_dev_base(
    const float* x,
    const unsigned int* pos_base,
    const float* gamma,
    float* out,
    int b, int s, int d, int rotary_dim, float base,
    int interleaved, int num_heads, float eps)
{
    __shared__ float s_red[8];
    const int row = blockIdx.x;
    if (row >= b * s) return;
    const int bi = row / s;
    const int si = row - bi * s;
    const int tid = threadIdx.x;
    if (tid >= d) return;

    const int step_idx = (num_heads > 0) ? (si / num_heads) : si;
    const float pos = (float)(pos_base[bi] + (unsigned int)step_idx);
    const int base_idx = row * d;

    const int r_half = rotary_dim >> 1;
    const bool in_rot = (tid < rotary_dim);
    int pair_i = 0;
    bool is_second = false;
    int partner_tid = tid;
    if (in_rot) {
        if (interleaved) {
            pair_i = tid >> 1;
            is_second = (tid & 1) != 0;
            partner_tid = tid ^ 1;
        } else {
            is_second = (tid >= r_half);
            pair_i = is_second ? (tid - r_half) : tid;
            partner_tid = is_second ? (tid - r_half) : (tid + r_half);
        }
    }

    // Pre-load own element and partner element (L1-hot) before reduction.
    const float x_self = x[base_idx + tid];
    const float g_self = gamma[tid];
    const float x_part = x[base_idx + partner_tid];
    const float g_part = gamma[partner_tid];

    // Warp + block reduction for sum of squares across d lanes (wave32-safe).
    float ss = x_self * x_self;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, off);
    }
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n_waves = d >> 5;
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();

    float total_ss = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < n_waves) total_ss += s_red[w];
    }
    const float inv_rms = rsqrtf(total_ss / (float)d + eps);
    const float n_self = x_self * g_self * inv_rms;

    if (!in_rot) {
        out[base_idx + tid] = n_self;
        return;
    }

    const float n_part = x_part * g_part * inv_rms;
    const float freq = 1.0f / powf(base, (2.0f * (float)pair_i) / (float)rotary_dim);
    const float angle = pos * freq;
    const float sin_v = sinf(angle);
    const float cos_v = cosf(angle);

    out[base_idx + tid] = is_second
        ? (n_self * cos_v + n_part * sin_v)
        : (n_self * cos_v - n_part * sin_v);
}

// SPEED-DOT-OPFUSE (Phase 4a): fused RMSNorm + RoPE for Q/K paths.
// Normalizes x with per-channel weights + eps, then applies RoPE rotation in the same kernel.
// Avoids materializing the intermediate normalized tensor in HBM.
extern "C" __global__ void grim_rmsnorm_rope(const float* __restrict__ x,
                                             const float* __restrict__ norm_weight,
                                             const unsigned int* __restrict__ positions,
                                             float* __restrict__ out,
                                             float eps,
                                             int b, int s, int d, int half, float base,
                                             int interleaved) {
    int total = b * s * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int bi = idx / (s * half);
    int rem = idx - bi * (s * half);
    int si = rem / half;
    int i = rem - si * half;

    int base_idx = (bi * s + si) * d;

    // First, compute RMSNorm scale across head_dim d for this vector
    float ss = 0.0f;
    for (int k = 0; k < d; ++k) {
        float val = x[base_idx + k];
        ss += val * val;
    }
    float inv_rms = 1.0f / sqrtf(ss / (float)d + eps);

    float pos = (float)positions[si];
    float freq = 1.0f / powf(base, (2.0f * (float)i) / (float)d);
    float val = pos * freq;
    float sin_val = sinf(val);
    float cos_val = cosf(val);

    int a_idx = interleaved ? (base_idx + 2 * i) : (base_idx + i);
    int b_idx = interleaved ? (base_idx + 2 * i + 1) : (base_idx + half + i);

    int a_local = interleaved ? (2 * i) : i;
    int b_local = interleaved ? (2 * i + 1) : (half + i);

    float w1 = norm_weight ? norm_weight[a_local] : 1.0f;
    float w2 = norm_weight ? norm_weight[b_local] : 1.0f;

    float x1 = x[a_idx] * inv_rms * w1;
    float x2 = x[b_idx] * inv_rms * w2;

    out[a_idx] = x1 * cos_val - x2 * sin_val;
    out[b_idx] = x2 * cos_val + x1 * sin_val;
}

// Fused Re-RoPE (Position Retargeting) kernel.
// Un-rotates Key vectors from old_positions and re-rotates them to new_positions in a single pass via.
extern "C" __global__ void grim_rerope(const float* k,
                                       const unsigned int* old_positions,
                                       const unsigned int* new_positions,
                                       float* out,
                                       int b, int s, int d, int half, float base,
                                       int interleaved) {
    int total = b * s * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int bi = idx / (s * half);
    int rem = idx - bi * (s * half);
    int si = rem / half;
    int i = rem - si * half;
    float p_old = (float)old_positions[si];
    float p_new = (float)new_positions[si];
    float freq = 1.0f / powf(base, (2.0f * (float)i) / (float)d);

    float val_old = p_old * freq;
    float old_cos = cosf(val_old);
    float old_sin = sinf(val_old);

    float val_new = p_new * freq;
    float new_cos = cosf(val_new);
    float new_sin = sinf(val_new);

    int base_idx = (bi * s + si) * d;
    int a_idx = interleaved ? (base_idx + 2 * i) : (base_idx + i);
    int b_idx = interleaved ? (base_idx + 2 * i + 1) : (base_idx + half + i);

    float k1_rot = k[a_idx];
    float k2_rot = k[b_idx];

    // 1. Un-rotate: inverse 2D rotation [cos, sin; -sin, cos]
    float k1_orig = k1_rot * old_cos + k2_rot * old_sin;
    float k2_orig = -k1_rot * old_sin + k2_rot * old_cos;

    // 2. Re-rotate: forward 2D rotation [cos, -sin; sin, cos]
    out[a_idx] = k1_orig * new_cos - k2_orig * new_sin;
    out[b_idx] = k2_orig * new_cos + k1_orig * new_sin;
}

// Partial-rotary + YaRN kernel. Handles rotary_dim <= d (partial) and pre-computed YaRN-ramp frequencies.
extern "C" __global__ void grim_rope_yarn(
    const float* __restrict__ x,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ inv_freq,
    float* __restrict__ out,
    int b, int s, int d, int rotary_half, float mscale, int interleaved
) {
    // Pass 1: rotate the [0, rotary_half) pairs.
    int total = b * s * rotary_half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int bi = idx / (s * rotary_half);
        int rem = idx - bi * (s * rotary_half);
        int si = rem / rotary_half;
        int i  = rem - si * rotary_half;
        float pos = (float)positions[si];
        float val = pos * inv_freq[i];
        float sin_val = sinf(val) * mscale;
        float cos_val = cosf(val) * mscale;
        int base_idx = (bi * s + si) * d;
        // Pairing follows RopeConfig.interleaved (see grim_rope). CPU
        // `Rope::forward` — the oracle — is interleaved (x[2i], x[2i+1]).
        int a_idx = interleaved ? (base_idx + 2 * i) : (base_idx + i);
        int b_idx = interleaved ? (base_idx + 2 * i + 1) : (base_idx + rotary_half + i);
        float x1 = x[a_idx];
        float x2 = x[b_idx];
    out[a_idx] = x1 * cos_val - x2 * sin_val;
    out[b_idx] = x2 * cos_val + x1 * sin_val;
}

    // Pass 2: copy the non-rotary dims [2*rotary_half, d) verbatim.
    // We reuse the same thread pool; threads with idx in [0, b*s*(d-2*rotary_half)) handle the copy.
    int copy_start = 2 * rotary_half;
    int copy_len   = d - copy_start;  // may be 0 for full rotary
    if (copy_len > 0) {
        int total2 = b * s * copy_len;
        if (idx < total2) {
            int bi = idx / (s * copy_len);
            int rem = idx - bi * (s * copy_len);
            int si = rem / copy_len;
            int ci = rem - si * copy_len;  // offset within the non-rotary tail
            int src_idx = (bi * s + si) * d + copy_start + ci;
            out[src_idx] = x[src_idx];
        }
    }
}

// grim_rope_yarn with the position taken from positions[0] and broadcast to
// every row. The HIP decode graph holds ONE device u32 for the current step
// (write_pos_async), not a per-row position array — an _into launcher with
// this kernel is what makes the yarn-correct rotation capture-safe.
extern "C" __global__ void grim_rope_yarn_pos0(
    const float* __restrict__ x,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ inv_freq,
    float* __restrict__ out,
    int b, int s, int d, int rotary_half, float mscale, int interleaved
) {
    int total = b * s * rotary_half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float pos = (float)positions[0];
    if (idx < total) {
        int bi = idx / (s * rotary_half);
        int rem = idx - bi * (s * rotary_half);
        int si = rem / rotary_half;
        int i  = rem - si * rotary_half;
        float val = pos * inv_freq[i];
        float sin_val = sinf(val) * mscale;
        float cos_val = cosf(val) * mscale;
        int base_idx = (bi * s + si) * d;
        // Pairing follows RopeConfig.interleaved (see grim_rope). CPU
        // `Rope::forward` — the oracle — is interleaved (x[2i], x[2i+1]).
        int a_idx = interleaved ? (base_idx + 2 * i) : (base_idx + i);
        int b_idx = interleaved ? (base_idx + 2 * i + 1) : (base_idx + rotary_half + i);
        float x1 = x[a_idx];
        float x2 = x[b_idx];
    out[a_idx] = x1 * cos_val - x2 * sin_val;
    out[b_idx] = x2 * cos_val + x1 * sin_val;
}

    // Pass 2: copy the non-rotary dims [2*rotary_half, d) verbatim.
    int copy_start = 2 * rotary_half;
    int copy_len   = d - copy_start;
    if (copy_len > 0) {
        int total2 = b * s * copy_len;
        if (idx < total2) {
            int bi = idx / (s * copy_len);
            int rem = idx - bi * (s * copy_len);
            int si = rem / copy_len;
            int ci = rem - si * copy_len;
            int src_idx = (bi * s + si) * d + copy_start + ci;
            out[src_idx] = x[src_idx];
        }
    }
}

// PLAN 4 Task 4: QK-rope + KV-append fusion for the K/V pair. Rotates K rows
// (QK-norm + NeoX RoPE, bit-identical to grim_qk_rope_dev_base) and appends
// the rotated K rows AND the raw V rows to their arenas at pos_dev
// (bit-identical to two grim_kv_append launches: same offsets, same f16
// conversion). Thread mapping is pair-identical to qk_rope so the norm
// shuffle reduction is order-exact; all arena writes are order-independent
// (one writer per address). Q rope stays separate (no append); bump stays
// after attention (which reads pre-bump total_dev).
extern "C" __global__ void grim_qk_rope_append_kv(
    const float* k, const unsigned int* pos_base, const float* gamma_k,
    const float* v,
    float* k_out, float* k_arena, float* v_arena,
    int b, int s, int d, int half, float base, int interleaved,
    int nkv_heads, float eps,
    int kv_stride, int steps, int arena_slot_stride, int f16) {
    int total = b * s * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int bi = idx / (s * half);
    int rem = idx - bi * (s * half);
    int si = rem / half;
    int i = rem - si * half;
    int step_idx = si / nkv_heads;
    float pos = (float)(pos_base[bi] + (unsigned int)step_idx);
    float freq = 1.0f / powf(base, (2.0f * (float)i) / (float)d);
    float val = pos * freq;
    float sin_val = sinf(val);
    float cos_val = cosf(val);
    int base_idx = (bi * s + si) * d;
    int a_idx = interleaved ? (base_idx + 2 * i) : (base_idx + i);
    int b_idx = interleaved ? (base_idx + 2 * i + 1) : (base_idx + half + i);
    float x1 = k[a_idx];
    float x2 = k[b_idx];

    // Per-head RMS scale: identical mapping and order to qk_rope.
    float ss = x1 * x1 + x2 * x2;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffffffffffffULL, ss, off);
    float inv_rms = rsqrtf(ss / (float)d + eps);
    x1 *= gamma_k[a_idx - base_idx];
    x2 *= gamma_k[b_idx - base_idx];
    x1 *= inv_rms;
    x2 *= inv_rms;

    float r1 = x1 * cos_val - x2 * sin_val;
    float r2 = x2 * cos_val + x1 * sin_val;
    k_out[a_idx] = r1;
    k_out[b_idx] = r2;

    // Append rotated K pair + raw V pair at the on-device offset, replicating
    // grim_kv_append addressing (off = slot*slot_stride + past*stride + local).
    // si rows are (step,kv_head) pairs: local = si*hd + e = step*kv_stride +
    // khi*hd + e, so the head term must be added explicitly.
    int past = (int)pos_base[bi];
    int khi = si - step_idx * nkv_heads;
    long long row_off = (long long)bi * arena_slot_stride + (long long)(past + step_idx) * kv_stride + (long long)khi * d;
    int e1 = a_idx - base_idx;
    int e2 = b_idx - base_idx;
    if (f16) {
        unsigned short* a16 = (unsigned short*)k_arena;
        unsigned short* v16 = (unsigned short*)v_arena;
        a16[row_off + e1] = f32_to_fp16_bits_device(r1);
        a16[row_off + e2] = f32_to_fp16_bits_device(r2);
        v16[row_off + e1] = f32_to_fp16_bits_device(v[a_idx]);
        v16[row_off + e2] = f32_to_fp16_bits_device(v[b_idx]);
    } else {
        k_arena[row_off + e1] = r1;
        k_arena[row_off + e2] = r2;
        v_arena[row_off + e1] = v[a_idx];
        v_arena[row_off + e2] = v[b_idx];
    }
}

extern "C" __global__ void grim_broadcast_bias(const float* bias, float* out,
                                               int batch, int out_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * out_dim;
    if (idx >= total) return;
    int col = idx % out_dim;
    out[idx] = bias[col];
}

extern "C" __global__ void grim_scale_bias_epilogue(
    float* out, const float* a_scale, const float* b_scale,
    const float* bias, int batch, int out_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * out_dim;
    if (idx >= total) return;
    int i = idx / out_dim;  // token
    int j = idx - i * out_dim;  // output channel
    float s = 1.0f;
    if (a_scale) s *= a_scale[i];
    if (b_scale) s *= b_scale[j];
    float v = out[idx] * s;
    if (bias) v += bias[j];
    out[idx] = v;
}


extern "C" __global__ void grim_silu_mul(float* gate, float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float s = g / (1.0f + expf(-g));
    out[i] = s * up[i];
}

extern "C" __global__ void grim_silu_mul_backward(
    float* e, float* g, float* dw, float* df, float* de, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float ei = e[i];
    float sig = 1.0f / (1.0f + expf(-ei));      // sigmoid(e)
    float silu_e = ei * sig;                      // silu(e) = e * sigmoid(e)
    float d_silu = sig * (1.0f + ei * (1.0f - sig)); // silu'(e) = sigmoid(e) * (1 + e*(1-sigmoid(e)))

    df[i] = silu_e * dw[i];                      // dL/dg = silu(e) * dL/dy
    de[i] = d_silu * g[i] * dw[i];               // dL/de = silu'(e) * g * dL/dy
}

// On-device all_reduce accumulator: out[i] = sum_k inputs[k][i].
// `inputs` is a device array of `n_inputs` device pointers (each points to `n_elements` floats on the device).
extern "C" __global__ void grim_all_reduce_accum(
    float* out,
    const float* const* inputs,
    int n_inputs,
    int n_elements
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elements) return;
    float acc = 0.0f;
    for (int k = 0; k < n_inputs; ++k) {
        acc += inputs[k][i];
    }
    out[i] = acc;
}

// On-device all_reduce accumulator for F16: out[i] = sum_k inputs[k][i], accumulated in float.
extern "C" __global__ void grim_all_reduce_accum_f16(
    __half* out,
    const __half* const* inputs,
    int n_inputs,
    int n_elements
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elements) return;
    float acc = 0.0f;
    for (int k = 0; k < n_inputs; ++k) {
        acc += __half2float(inputs[k][i]);
    }
    out[i] = __float2half(acc);
}

// On-device all_reduce accumulator for BF16: out[i] = sum_k inputs[k][i], accumulated in float.
extern "C" __global__ void grim_all_reduce_accum_bf16(
    hip_bfloat16* out,
    const hip_bfloat16* const* inputs,
    int n_inputs,
    int n_elements
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elements) return;
    float acc = 0.0f;
    for (int k = 0; k < n_inputs; ++k) {
        acc += float(inputs[k][i]);
    }
    out[i] = hip_bfloat16(acc);
}

// SPEED-ROC-10: multi-tensor (foreach) fused AdamW step. One launch updates
// every parameter tensor in the step: p/g/m/v are device arrays of per-tensor
// pointers, `offsets` is a device [n_tensors+1] prefix-sum of element counts
// over the concatenated virtual buffer, and each thread binary-searches its
// flat index to a tensor. Same update math as grim_fused_adamw_step.
extern "C" __global__ void grim_fused_adamw_step_foreach(
    float* const* __restrict__ p_list,
    float* const* __restrict__ g_list,
    float* const* __restrict__ m_list,
    float* const* __restrict__ v_list,
    const int* __restrict__ offsets,
    int n_tensors,
    long long total,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1,
    float bc2
) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        int lo = 0, hi = n_tensors - 1, t = -1;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            if (i >= (long long)offsets[mid + 1]) lo = mid + 1;
            else if (i < (long long)offsets[mid]) hi = mid - 1;
            else { t = mid; break; }
        }
        if (t < 0) continue;

        const long long local = i - (long long)offsets[t];
        float* p = p_list[t];
        const float* g = g_list[t];
        float* m = m_list[t];
        float* v = v_list[t];

        const float grad = g[local];
        const float m_val = beta1 * m[local] + (1.0f - beta1) * grad;
        const float v_val = beta2 * v[local] + (1.0f - beta2) * grad * grad;
        m[local] = m_val;
        v[local] = v_val;

        const float m_hat = m_val / bc1;
        const float v_hat = v_val / bc2;
        const float param_val = p[local];
        p[local] = param_val - lr * ((m_hat / (sqrtf(v_hat) + eps)) + weight_decay * param_val);
    }
}

// Warp-per-row RMS norm: one warp owns a row; the sum of squares reduces with 5 __shfl_xor butterflies (no barriers).
// Grouped FP32 RMS match: out[g, d] = src[g, d] * (sqrt(mean(ref[g]^2) + eps) / sqrt(mean(src[g]^2) + eps)).
extern "C" __global__ void __launch_bounds__(256)
grim_rms_match_f32(const float* __restrict__ src, const float* __restrict__ ref,
                   float* __restrict__ out, int group_len, float eps, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int groups = total / group_len;
    if (warp_id >= groups) return;
    const float* s_row = src + (size_t)warp_id * group_len;
    const float* r_row = ref + (size_t)warp_id * group_len;
    float* o_row = out + (size_t)warp_id * group_len;
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    float ss = 0.0f;
    float rs = 0.0f;
    if (lane == 0) {
        for (int col = 0; col < group_len; col++) {
            const float sv = s_row[col];
            const float rv = r_row[col];
            ss += sv * sv;
            rs += rv * rv;
        }
    }
    ss = __shfl_sync(shfl_mask, ss, 0);
    rs = __shfl_sync(shfl_mask, rs, 0);
    const float scale = sqrtf(rs / (float)group_len + eps) / sqrtf(ss / (float)group_len + eps);
    for (int col = lane; col < group_len; col += 32) {
        o_row[col] = s_row[col] * scale;
    }
}

// Capture-safe loop cross-pass blend kernel:
// mode == 0 (WorkspaceEntry): out[i] = a[i] + w_b[col] * (b[i] - a[i]) + w_c[col] * c[i]
// mode == 1 (CrossPassMixer): out[i] = a[i] + w_b[col] * a[i] + w_c[col] * c[i]
// mode == 2 (LoopCD-Hidden):  out[i] = a[i] + omega * (a[i] - b[i])
extern "C" __global__ void __launch_bounds__(256)
grim_loop_blend_f32(const float* __restrict__ a,
                    const float* __restrict__ b,
                    const float* __restrict__ c,
                    const float* __restrict__ w_b,
                    const float* __restrict__ w_c,
                    float* __restrict__ out,
                    int cols, int total, int mode, float omega) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int col = idx % cols;
    const float av = a[idx];
    if (mode == 0) {
        out[idx] = av + w_b[col] * (b[idx] - av) + w_c[col] * c[idx];
    } else if (mode == 1) {
        out[idx] = av + w_b[col] * av + w_c[col] * c[idx];
    } else {
        out[idx] = av + omega * (av - b[idx]);
    }
}

// The previous one-thread-per- element form made EVERY thread walk the whole row - O(row_len^2) loads.
extern "C" __global__ void __launch_bounds__(256)
grim_rms_norm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
              int row_len, float eps, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    float* o_row = out + (size_t)warp_id * row_len;

    // Warp-parallel sum of squares: each lane accumulates its strided subset,
    // then a shuffle tree combines the 32 partials. The earlier version kept
    // the CPU reference's serial order on lane 0 for bit-exactness; that was
    // 5.4x slower and the owner accepted the last-bit numerics change
    // (2026-12-18) in favour of bandwidth. Batch invariance still holds: the
    // reduction order is per-row and does not depend on how many rows launch.
    float ss = 0.0f;
    #pragma unroll 8
    for (int col = lane; col < row_len; col += 32) {
        const float v = x_row[col];
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off);
    }
    // Match CPU reference: `inv = 1.0 / sqrt(ss/dim + eps)` then `x * inv * w`
    // (not `rms = sqrt(...)` then `x * w / rms` — these differ by 1 ulp in f32).
    float inv_rms = 1.0f / sqrtf(ss / (float)row_len + eps);
    for (int col = lane; col < row_len; col += 128) {
        const int c1 = col + 32;
        const int c2 = col + 64;
        const int c3 = col + 96;
        o_row[col] = x_row[col] * inv_rms * w[col];
        if (c1 < row_len) o_row[c1] = x_row[c1] * inv_rms * w[c1];
        if (c2 < row_len) o_row[c2] = x_row[c2] * inv_rms * w[c2];
        if (c3 < row_len) o_row[c3] = x_row[c3] * inv_rms * w[c3];
    }
}

// Decode-only RMS norm for m=1 (single row) with wide row_len: an entire 256-thread block
// (8 warps) cooperates on the single row. Each lane accumulates across stride 256.
// Reduction order has been aligned to stride-128 matching grim_rms_norm (Task 0.5),
// preserving bit-exact parity across standalone decode norms and fused prologues.
extern "C" __global__ void __launch_bounds__(256)
grim_rms_norm_decode(const float* x, const float* __restrict__ w, float* out,
                     int row_len, float eps) {
    __shared__ float s_warp_sums[8];
    __shared__ float s_rms;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const long long row_off = (long long)blockIdx.x * row_len;
    const float* x_row = x + row_off;
    float* out_row = out + row_off;

    float local_ss = 0.0f;
    for (int col = tid; col < row_len; col += 256) {
        const float v = x_row[col];
        local_ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_ss += __shfl_xor(local_ss, off);
    }
    if (lane == 0) {
        s_warp_sums[warp_id] = local_ss;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ss = (lane < 8) ? s_warp_sums[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            ss += __shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_rms = 1.0f / sqrtf(ss / (float)row_len + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_rms;
    for (int col = tid; col < row_len; col += 256) {
        out_row[col] = x_row[col] * inv_rms * w[col];
    }
}

// Elementwise-INT8 weight variants of the norm kernels: the weight is a
// ForestRaven framed blob resident on-device — codes at blob+8, per-WEIGHT-row
// f32 scales at blob + 8 + codes_len + 8 (offsets computable host-side because
// Int8PerChannel is 1 byte/element; no D2H at dispatch). For 1-D norm weights
// there is one scale, shared by every x row (broadcast).
extern "C" __global__ void __launch_bounds__(256)
grim_rms_norm_i8(const float* __restrict__ x, const signed char* __restrict__ codes,
                 const float* __restrict__ scales, float* __restrict__ out,
                 int row_len, float eps, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    float* o_row = out + (size_t)warp_id * row_len;
    const float w_scale = scales[0];
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;

    float ss = 0.0f;
    // Same 4-wide unroll and same summation order as `grim_rms_norm` (see the
    // comment there): identical output, unhidden-load latency removed. The
    // fast loop + scalar tail likewise collapse into one predicated step —
    // out-of-range loads read 0.0 and `ss + 0.0f` is an exact identity.
    for (int col = lane; col < row_len; col += 128) {
        const int c1 = col + 32;
        const int c2 = col + 64;
        const int c3 = col + 96;
        const float v0 = x_row[col];
        const float v1 = (c1 < row_len) ? x_row[c1] : 0.0f;
        const float v2 = (c2 < row_len) ? x_row[c2] : 0.0f;
        const float v3 = (c3 < row_len) ? x_row[c3] : 0.0f;
        ss += v0 * v0;
        ss += v1 * v1;
        ss += v2 * v2;
        ss += v3 * v3;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(shfl_mask, ss, off);
    float rms = sqrtf(ss / (float)row_len + eps);
    for (int col = lane; col < row_len; col += 128) {
        const int c1 = col + 32;
        const int c2 = col + 64;
        const int c3 = col + 96;
        o_row[col] = x_row[col] * (w_scale * (float)codes[col]) / rms;
        if (c1 < row_len) o_row[c1] = x_row[c1] * (w_scale * (float)codes[c1]) / rms;
        if (c2 < row_len) o_row[c2] = x_row[c2] * (w_scale * (float)codes[c2]) / rms;
        if (c3 < row_len) o_row[c3] = x_row[c3] * (w_scale * (float)codes[c3]) / rms;
    }
}

// Elementwise-INT8 expand: framed blob (codes @+8, single f32 scale at
// +8+k+8) -> f32 weight. Serves the fused rmsnorm_matmul for packed norm
// weights: expand once, then the unchanged fused kernel runs on f32.
// k_i8 = element count; blob_len is a paranoia bound (codes must lie
// entirely inside it).
extern "C" __global__ void grim_int8_expand_row(
    const signed char* __restrict__ codes, const float* __restrict__ scale,
    float* __restrict__ out, int k_i8, int blob_len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k_i8) return;
    // codes start at blob+8; the last code byte is at 8+k-1, and blob_len
    // must cover 8+k+8+4 (scale) at minimum.
    if (8 + k_i8 + 12 > blob_len) return;
    out[i] = scale[0] * (float)codes[i];
}

// LayerNorm with elementwise-INT8 weight and bias (both framed blobs, one
// scale each; bias codes pointer may be NULL for an unbiased norm).
extern "C" __global__ void __launch_bounds__(256)
grim_layer_norm_i8(const float* __restrict__ x, const signed char* __restrict__ w_codes,
                   const float* __restrict__ w_scales, const signed char* __restrict__ b_codes,
                   const float* __restrict__ b_scales, float* __restrict__ out,
                   int row_len, float eps, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    float* o_row = out + (size_t)warp_id * row_len;
    const float w_scale = w_scales[0];
    const float b_scale = b_scales ? b_scales[0] : 0.0f;
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;

    float mean = 0.0f;
    for (int col = lane; col < row_len; col += 32) mean += x_row[col];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mean += __shfl_xor_sync(shfl_mask, mean, off);
    mean /= (float)row_len;
    float var = 0.0f;
    for (int col = lane; col < row_len; col += 32) {
        float d = x_row[col] - mean;
        var += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(shfl_mask, var, off);
    float rstd = rsqrtf(var / (float)row_len + eps);
    for (int col = lane; col < row_len; col += 32) {
        float v = (x_row[col] - mean) * rstd;
        float wv = w_scale * (float)w_codes[col];
        float bv = b_codes ? b_scale * (float)b_codes[col] : 0.0f;
        o_row[col] = v * wv + bv;
    }
}

// Warp-per-row LayerNorm (mean/variance, unlike RMS norm); bias pointer may be NULL.
// Used by per-head Q/K norms (Chameleon swin_norm) inside decode-graph capture.
extern "C" __global__ void __launch_bounds__(256)
grim_layer_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                float* __restrict__ out, int row_len, float eps, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    float* o_row = out + (size_t)warp_id * row_len;
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;

    float sum = 0.0f;
    for (int col = lane; col < row_len; col += 32) {
        sum += x_row[col];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(shfl_mask, sum, off);
    const float mean = sum / (float)row_len;

    float var = 0.0f;
    for (int col = lane; col < row_len; col += 32) {
        float d = x_row[col] - mean;
        var += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        var += __shfl_xor_sync(shfl_mask, var, off);
    const float inv_std = rsqrtf(var / (float)row_len + eps);

    for (int col = lane; col < row_len; col += 32) {
        float val = (x_row[col] - mean) * inv_std * w[col];
        if (b != (const float*)0) val += b[col];
        o_row[col] = val;
    }
}

// Warp-per-row fused residual-add + RMS norm (same 4-wide unroll and reduction structure as grim_rms_norm).
extern "C" __global__ void __launch_bounds__(256)
grim_add_rms_norm(const float* x, const float* residual,
                  const float* __restrict__ w, float* y_out, float* norm_out,
                  int row_len, float eps, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    const float* r_row = residual + (size_t)warp_id * row_len;
    float* y_row = y_out + (size_t)warp_id * row_len;
    float* n_row = norm_out + (size_t)warp_id * row_len;
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;

    // Pass 1: y = x + residual (write-through) + sequential sum of squares on lane 0
    // matching grim_rms_norm reduction order bit-for-bit.
    for (int col = lane; col < row_len; col += 32) {
        y_row[col] = x_row[col] + r_row[col];
    }
    float ss = 0.0f;
    if (lane == 0) {
        for (int col = 0; col < row_len; col++) {
            const float y = y_row[col];
            ss += y * y;
        }
    }
    ss = __shfl_sync(shfl_mask, ss, 0);
    float inv_rms = 1.0f / sqrtf(ss / (float)row_len + eps);
    // Pass 2: normalize (y_row is L1/L2-hot from pass 1).
    for (int col = lane; col < row_len; col += 32) {
        n_row[col] = y_row[col] * inv_rms * w[col];
    }
}

// Decode-only fused residual-add + RMS norm for m=1 (single row) with wide row_len (>= 1024):
// an entire 256-thread block (8 warps) cooperates on the single row with the EXACT same
// 4-wide unroll (stride 1024, offsets +256/+512/+768) and warp+LDS reduction tree as
// grim_rms_norm_decode, preserving bit-exact parity (`to_bits()`) against the split
// `add_into` + `rms_norm_into` path.
// NOTE: `y_out` and `norm_out` may alias (`y_out == norm_out` on layer 63's Residual 2 +
// output_norm fusion where both point to `head_input`), or `r` and `norm_out` may alias
// (`r == norm_out` on Residual 1 where both point to `norm_buf[layer_idx]`). Do NOT mark
// output pointers `__restrict__`.
extern "C" __global__ void __launch_bounds__(256)
grim_add_rms_norm_decode(const float* x, const float* residual,
                         const float* __restrict__ w, float* y_out, float* norm_out,
                         int row_len, float eps) {
    __shared__ float s_warp_sums[8];
    __shared__ float s_rms;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const long long row_off = (long long)blockIdx.x * row_len;
    const float* x_row = x + row_off;
    const float* res_row = residual + row_off;
    float* y_row = y_out + row_off;
    float* norm_row = norm_out + row_off;

    float local_ss = 0.0f;
    for (int col = tid; col < row_len; col += 256) {
        const float y = x_row[col] + res_row[col];
        y_row[col] = y;
        local_ss += y * y;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_ss += __shfl_xor(local_ss, off);
    }
    if (lane == 0) {
        s_warp_sums[warp_id] = local_ss;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ss = (lane < 8) ? s_warp_sums[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            ss += __shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_rms = 1.0f / sqrtf(ss / (float)row_len + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_rms;
    for (int col = tid; col < row_len; col += 256) {
        norm_row[col] = y_row[col] * inv_rms * w[col];
    }
}

// Task 2.6: fused RMSNorm -> q8_1 quantize epilogue (DUAL output). Pass 1 is
// the EXACT grim_rms_norm_decode stride-128 4-wide reduction (out_f32
// byte-identical by construction); pass 2 walks consecutive 32-column blocks
// per WARP so the q8_1 amax butterfly is warp-local — the same fmaxf
// reduction order-free max as grim_quantize_q8_1, the same d = amax/127,
// inv_d guard, round() codes and f16 d/s header. out_f32 values use the
// identical expression `x[col] * w[col] / rms`, so the f32 stream matches the
// standalone norm bit for bit regardless of the changed write order.
extern "C" __global__ void __launch_bounds__(256)
grim_rms_norm_quant_q81_dual(const float* x, const float* __restrict__ w, float* out,
                             unsigned char* out_q81, int row_len, float eps) {
    __shared__ float s_lane_sums[32];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    const int n_q_blocks = (row_len + 31) / 32;
    const long long f32_off = (long long)blockIdx.x * row_len;
    const long long q81_off = (long long)blockIdx.x * n_q_blocks * 36;
    const float* x_row = x + f32_off;
    float* out_row = out + f32_off;
    unsigned char* out_q81_row = out_q81 + q81_off;

    float local_ss = 0.0f;
    for (int col = tid; col < row_len; col += 256) {
        const float v = x_row[col];
        local_ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_ss += __shfl_xor(local_ss, off);
    }
    if (lane == 0) {
        s_lane_sums[warp_id] = local_ss;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ss = (lane < 8) ? s_lane_sums[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            ss += __shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_lane_sums[0] = 1.0f / sqrtf(ss / (float)row_len + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_lane_sums[0];
    for (int blk = warp_id; blk < n_q_blocks; blk += 8) {
        const int col = blk * 32 + lane;
        const bool live = col < row_len;
        const float v = live ? (x_row[col] * inv_rms * w[col]) : 0.0f;
        if (live) out_row[col] = v;

        float amax = __builtin_fabsf(v);
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, mask));

        const float d = (amax > 1e-9f) ? (amax / 127.0f) : 0.0f;
        float q_flt = (d > 0.0f) ? __builtin_roundf(v / d) : 0.0f;
        if (q_flt > 127.0f) q_flt = 127.0f;
        if (q_flt < -127.0f) q_flt = -127.0f;
        const signed char qi = (signed char)q_flt;

        float fsum = (float)qi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            fsum += __shfl_xor_sync(shfl_mask, fsum, mask);

        unsigned char* row_dst = out_q81_row + (long long)blk * 36;
        if (lane == 0) {
            // Strata #606 overflow guard: clamp scale and sum to finite half range (-65504 to 65504)
            const float d_finite = (d > 65504.0f) ? 65504.0f : d;
            const float s_val = fsum * d;
            const float s_finite = (s_val > 65504.0f) ? 65504.0f : ((s_val < -65504.0f) ? -65504.0f : s_val);
            _Float16 hd = (_Float16)d_finite;
            _Float16 hs = (_Float16)s_finite;
            unsigned short wd, ws;
            __builtin_memcpy(&wd, &hd, 2);
            __builtin_memcpy(&ws, &hs, 2);
            row_dst[0] = (unsigned char)(wd & 0xFF);
            row_dst[1] = (unsigned char)(wd >> 8);
            row_dst[2] = (unsigned char)(ws & 0xFF);
            row_dst[3] = (unsigned char)(ws >> 8);
        }
        row_dst[4 + lane] = (unsigned char)qi;
    }
}

// Fused SiLU(gate) * up -> Q8_1 quantize: avoids writing/re-reading [rows, row_len] F32 intermediate.
extern "C" __global__ void __launch_bounds__(256)
grim_silu_mul_quant_q81(const float* __restrict__ gate, const float* __restrict__ up,
                        unsigned char* __restrict__ out_q81, int row_len, int rows) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = blockIdx.x * 8 + warp_in_block;
    const int n_q_blocks = row_len / 32;
    const int total_blocks = rows * n_q_blocks;
    if (global_warp >= total_blocks) return;

    const int col_base = global_warp * 32;
    const int idx = col_base + lane;
    const float g = gate[idx];
    const float v = (g / (1.0f + expf(-g))) * up[idx];

    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    float amax = __builtin_fabsf(v);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, mask));

    const float d = (amax > 1e-9f) ? (amax / 127.0f) : 0.0f;
    float q_flt = (d > 0.0f) ? __builtin_roundf(v / d) : 0.0f;
    if (q_flt > 127.0f) q_flt = 127.0f;
    if (q_flt < -127.0f) q_flt = -127.0f;
    const signed char qi = (signed char)q_flt;

    float fsum = (float)qi;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        fsum += __shfl_xor_sync(shfl_mask, fsum, mask);

    unsigned char* dst = out_q81 + (long long)global_warp * 36;
    if (lane == 0) {
        const float d_finite = (d > 65504.0f) ? 65504.0f : d;
        const float s_val = fsum * d;
        const float s_finite = (s_val > 65504.0f) ? 65504.0f : ((s_val < -65504.0f) ? -65504.0f : s_val);
        _Float16 hd = (_Float16)d_finite;
        _Float16 hs = (_Float16)s_finite;
        unsigned short wd, ws;
        __builtin_memcpy(&wd, &hd, 2);
        __builtin_memcpy(&ws, &hs, 2);
        dst[0] = (unsigned char)(wd & 0xFF);
        dst[1] = (unsigned char)(wd >> 8);
        dst[2] = (unsigned char)(ws & 0xFF);
        dst[3] = (unsigned char)(ws >> 8);
    }
    dst[4 + lane] = (unsigned char)qi;
}

// Task 2.6: fused add+RMSNorm -> q8_1 quantize epilogue (DUAL output). Pass 1
// and the rms reduction are the EXACT grim_add_rms_norm_decode sequence (y_out
// stride-256 pre-barrier, warp-0 stride-128 fmaf reduction), so out_f32 is
// byte-identical to the split path. Pass 3 walks warp-local 32-column blocks
// for the q8_1 side, reading the already-published y_out — aliasing-safe
// because every column is read and written by the SAME lane.
extern "C" __global__ void __launch_bounds__(256)
grim_add_rms_norm_quant_q81_dual(const float* x, const float* residual,
                                 const float* __restrict__ w, float* y_out, float* norm_out,
                                 unsigned char* out_q81, int row_len, float eps) {
    __shared__ float s_warp_sums[8];
    __shared__ float s_rms;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;
    const int n_q_blocks = (row_len + 31) / 32;
    const long long f32_off = (long long)blockIdx.x * row_len;
    const long long q81_off = (long long)blockIdx.x * n_q_blocks * 36;
    const float* x_row = x + f32_off;
    const float* res_row = residual + f32_off;
    float* y_row = y_out + f32_off;
    float* norm_row = norm_out + f32_off;
    unsigned char* out_q81_row = out_q81 + q81_off;

    float y_reg[32];
    float local_ss = 0.0f;
    int n_iter = 0;
    for (int blk = warp_id; blk < n_q_blocks; blk += 8) {
        const int col = blk * 32 + lane;
        const float y = (col < row_len) ? (x_row[col] + res_row[col]) : 0.0f;
        if (col < row_len) y_row[col] = y;
        if (n_iter < 32) y_reg[n_iter] = y;
        n_iter++;
        local_ss += y * y;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_ss += __shfl_xor(local_ss, off);
    }
    if (lane == 0) {
        s_warp_sums[warp_id] = local_ss;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ss = (lane < 8) ? s_warp_sums[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            ss += __shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_rms = 1.0f / sqrtf(ss / (float)row_len + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_rms;
    int it = 0;
    for (int blk = warp_id; blk < n_q_blocks; blk += 8) {
        const int col = blk * 32 + lane;
        const bool live = col < row_len;
        const float y = (it < 32) ? y_reg[it] : (live ? y_row[col] : 0.0f);
        it++;
        const float v = live ? (y * inv_rms * w[col]) : 0.0f;
        if (live) norm_row[col] = v;

        float amax = __builtin_fabsf(v);
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, mask));

        const float d = (amax > 1e-9f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (amax > 1e-9f) ? (127.0f / amax) : 0.0f;
        float q_flt = __builtin_roundf(v * inv_d);
        if (q_flt > 127.0f) q_flt = 127.0f;
        if (q_flt < -127.0f) q_flt = -127.0f;
        const signed char qi = (signed char)q_flt;

        float fsum = (float)qi;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            fsum += __shfl_xor_sync(shfl_mask, fsum, mask);

        unsigned char* row_dst = out_q81_row + (long long)blk * 36;
        if (lane == 0) {
            // Strata #606 overflow guard: clamp scale and sum to finite half range (-65504 to 65504)
            const float d_finite = (d > 65504.0f) ? 65504.0f : d;
            const float s_val = fsum * d;
            const float s_finite = (s_val > 65504.0f) ? 65504.0f : ((s_val < -65504.0f) ? -65504.0f : s_val);
            _Float16 hd = (_Float16)d_finite;
            _Float16 hs = (_Float16)s_finite;
            unsigned short wd, ws;
            __builtin_memcpy(&wd, &hd, 2);
            __builtin_memcpy(&ws, &hs, 2);
            *(unsigned int*)row_dst = (unsigned int)wd | ((unsigned int)ws << 16);
        }
        row_dst[4 + lane] = (unsigned char)qi;
    }
}

// Warp-per-row online softmax (shuffle max + shuffle sum).
extern "C" __global__ void __launch_bounds__(256)
grim_softmax(const float* __restrict__ x, float* __restrict__ out, int row_len, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    float* o_row = out + (size_t)warp_id * row_len;

    // Lane 0 finds the row max sequentially (matching CPU reference order),
    // then broadcasts to the warp. Replaces __shfl_xor_sync tree max which
    // reassociates f32 comparisons across lanes.
    // Warp-parallel max: max has no rounding, so any reduction order gives the
    // same value (NaN inputs are handled by fmaxf's semantics).
    float maxv = -1e30f;
    for (int col = lane; col < row_len; col += 32) {
        maxv = fmaxf(maxv, x_row[col]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        maxv = fmaxf(maxv, __shfl_xor(maxv, off));
    }
    float sum = 0.0f;
    // Warp-parallel exp-sum with a shuffle tree. The serial reference-order sum
    // on lane 0 was the throughput floor; the owner accepted the last-bit
    // numerics change (2026-12-18). Per-row order is fixed, so rows remain
    // batch-invariant.
    #pragma unroll 4
    for (int col = lane; col < row_len; col += 32) {
        sum += expf(x_row[col] - maxv);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor(sum, off);
    }
    float inv = 1.0f / sum;
    #pragma unroll 4
    for (int col = lane; col < row_len; col += 32) {
        o_row[col] = expf(x_row[col] - maxv) * inv;
    }
}

extern "C" __global__ void grim_embedding(float* weight, float* out,
                                           int* indices, int dim, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx / dim;
    int j = idx % dim;
    out[idx] = weight[indices[i] * dim + j];
}

// Q4_K row gather: out[i, :] = dequantized row indices[i].
//
// Keeps a large-vocabulary embedding table packed on device. `dim` must be a
// whole number of 256-element super-blocks (5120 = 20 blocks), so every row
// starts at a block boundary and the address math stays exact.
//
// The leaf decode is the same `dequant_q4k_element` the weight path uses, so
// there is exactly one Q4_K decoder to trust. Blocks are 144 bytes.
// Graph-capturable Q4_K embedding gather.
//
// Same shape as `grim_embedding_q4k`, but it takes the row count so it can
// BOUND-CHECK the device-resident index. This one runs inside a captured
// graph, where the host cannot validate the token ids (reading them back would
// sync and break capture), so the guard has to live in the kernel. The eager
// `embedding_q4k` checks on the host instead; this keeps that safety on the
// graph path rather than trading it for capture.
//
// An out-of-range id writes 0.0 rather than reading outside the table, so a
// bad token degrades the output instead of faulting the device.
extern "C" __global__ void grim_embedding_q4k_gather(
    const unsigned char* packed, float* out, int* indices, int dim, int total, int rows) {
    const int QK_BLOCK = 256;
    const int QK_BLOCK_BYTES = 144;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx / dim;
    int j = idx % dim;
    int row = indices[i];
    if (row < 0 || row >= rows) {
        out[idx] = 0.0f;
        return;
    }
    long long e = (long long)row * (long long)dim + (long long)j;
    const unsigned char* blk = packed + (e / QK_BLOCK) * QK_BLOCK_BYTES;
    out[idx] = dequant_q4k_element(blk, (int)(e % QK_BLOCK));
}

extern "C" __global__ void grim_embedding_q4k(const unsigned char* packed, float* out,
                                              int* indices, int dim, int total) {
    const int QK_BLOCK = 256;
    const int QK_BLOCK_BYTES = 144;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx / dim;
    int j = idx % dim;
    long long row = (long long)indices[i] * (long long)dim + (long long)j;
    const unsigned char* blk = packed + (row / QK_BLOCK) * QK_BLOCK_BYTES;
    out[idx] = dequant_q4k_element(blk, (int)(row % QK_BLOCK));
}

extern "C" __global__ void grim_rmsnorm_matmul(
    float* x, float* w_norm, float* weight_mat, float* out,
    int m, int n, int k, float eps
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;

    float ss = 0.0f;
    for (int j = 0; j < k; ++j) {
        float val = x[row * k + j];
        ss += val * val;
    }
    float rms = sqrtf(ss / (float)k + eps);

    float sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float x_norm = x[row * k + j] * w_norm[j] / rms;
        float w_val = weight_mat[j * n + col];
        sum += x_norm * w_val;
    }
    out[row * n + col] = sum;
}

extern "C" __global__ void grim_split_k_reduction(
    const _Float16* __restrict__ partials,
    _Float16* __restrict__ out,
    int m, int n, int split_k)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * n;
    if (idx >= total) return;

    float sum = 0.0f;
    for (int k = 0; k < split_k; ++k) {
        sum += (float)partials[k * total + idx];
    }
    out[idx] = (_Float16)sum;
}

// Split-K partial reduction, dtype-specialized.
// The f16 kernel above is the historical entry point; F32 and BF16 GEMMs must reduce.
extern "C" __global__ void grim_split_k_reduction_f32(
    const float* __restrict__ partials,
    float* __restrict__ out,
    int m, int n, int split_k)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * n;
    if (idx >= total) return;

    float sum = 0.0f;
    for (int k = 0; k < split_k; ++k) {
        sum += partials[k * total + idx];
    }
    out[idx] = sum;
}

extern "C" __global__ void grim_split_k_reduction_bf16(
    const unsigned short* __restrict__ partials,
    unsigned short* __restrict__ out,
    int m, int n, int split_k)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * n;
    if (idx >= total) return;

    float sum = 0.0f;
    for (int k = 0; k < split_k; ++k) {
        // bf16 -> f32 is a 16-bit left shift of the bit pattern.
        unsigned int bits = ((unsigned int)partials[k * total + idx]) << 16;
        sum += __uint_as_float(bits);
    }
    // f32 -> bf16 with round-to-nearest-even.
    unsigned int s = __float_as_uint(sum);
    unsigned int rounded = (s + 0x7fffu + ((s >> 16) & 1u)) >> 16;
    out[idx] = (unsigned short)rounded;
}

// PLAN-kernel-launch-reduction Phase C: fused ShortConv step. The in_proj
// GEMV output is [batch, 3*channels] laid out b|x|c per row; this kernel reads
// b/c/x directly from that buffer (no slice copies), computes bx = b*x in
// registers, runs the causal conv with in-place state update, and applies the
// c gate on the output: y = (conv(bx) . c). One launch replaces
// (3 slice copies + mul + conv + mul).
// GRAVE Phase 1: elementwise f32 -> f16 conversion for prefill writes into
// the f16 KV arena (replaces the plain D2D byte copy, which would corrupt).
extern "C" __global__ void grim_f32_to_f16(
    const float* __restrict__ src, unsigned short* __restrict__ dst,
    int src_off, int dst_off, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[dst_off + i] = f32_to_fp16_bits_device(src[src_off + i]);
}

extern "C" __global__ void grim_short_conv1d_fused_step(
    const float* proj, const float* weight, float* conv_state,
    float* y_out, int batch, int channels, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (idx >= total) return;
    int b = idx / channels;
    int c = idx % channels;
    const float* row = proj + (long long)b * 3 * channels;

    float b_v = row[c];
    float c_v = row[channels + c];
    float x_v = row[2 * channels + c];
    float bx = b_v * x_v;

    int state_offset = (b * channels + c) * (kernel_size - 1);
    float sum = bx * weight[c * kernel_size + (kernel_size - 1)];
    for (int k = 0; k < kernel_size - 1; ++k) {
        sum += conv_state[state_offset + k] * weight[c * kernel_size + k];
    }
    y_out[idx] = sum * c_v;

    // Shift state buffer left and insert the new bx sample.
    for (int k = 0; k < kernel_size - 2; ++k) {
        conv_state[state_offset + k] = conv_state[state_offset + k + 1];
    }
    if (kernel_size > 1) {
        conv_state[state_offset + kernel_size - 2] = bx;
    }
}

// Universal GPU-side D2D copy kernel: bypasses driver hipMemcpy restrictions on virtual/unified memory
extern "C" __global__ void grim_copy_bytes(void* dst, const void* src, unsigned long long num_bytes) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    // 8-byte transfers if aligned, else byte by byte
    if ((((unsigned long long)dst | (unsigned long long)src | num_bytes) & 7ULL) == 0ULL) {
        unsigned long long* d64 = (unsigned long long*)dst;
        const unsigned long long* s64 = (const unsigned long long*)src;
        unsigned long long n64 = num_bytes / 8ULL;
        for (unsigned long long i = idx; i < n64; i += stride) {
            d64[i] = s64[i];
        }
    } else {
        unsigned char* d8 = (unsigned char*)dst;
        const unsigned char* s8 = (const unsigned char*)src;
        for (unsigned long long i = idx; i < num_bytes; i += stride) {
            d8[i] = s8[i];
        }
    }
}

// Device-callable core of `grim_short_conv1d_causal_step`: one channel's causal
// short-conv step, including the state shift. Extracted so the persistent ring's
// RECURRENT arm can run it inline instead of launching a separate kernel — the
// same pattern `grim_moe_fused_grouped_device` gives `OP_MOE`.
//
// `idx` is the flat (batch, channel) index; the state offset is
// `idx * (kernel_size - 1)` because the kernel writes it per channel, not per
// (batch, channel) pair. The body is byte-for-byte the kernel's own.
__device__ __forceinline__ void short_conv1d_causal_step_dev(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ conv_state,
    float* __restrict__ out,
    int idx, int channels, int kernel_size) {
    const int c = idx % channels;
    float val = x[idx];
    int state_offset = idx * (kernel_size - 1);
    float sum = val * weight[c * kernel_size + (kernel_size - 1)];
    for (int k = 0; k < kernel_size - 1; ++k) {
        sum += conv_state[state_offset + k] * weight[c * kernel_size + k];
    }
    if (bias) {
        sum += bias[c];
    }
    out[idx] = sum;

    // Shift state buffer left and insert new input
    for (int k = 0; k < kernel_size - 2; ++k) {
        conv_state[state_offset + k] = conv_state[state_offset + k + 1];
    }
    if (kernel_size > 1) {
        conv_state[state_offset + kernel_size - 2] = val;
    }
}

extern "C" __global__ void grim_short_conv1d_causal_step(
    const float* x, const float* weight, const float* bias,
    float* conv_state, float* out, int batch, int channels, int kernel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * channels) return;
    short_conv1d_causal_step_dev(x, weight, bias, conv_state, out, idx, channels, kernel_size);
}

// Causal short conv scan across time steps t in 0..seq_len for prefill / multi-token steps.
// 1 thread per channel c. Correctly shifts and maintains conv_state across the sequence on GPU.
extern "C" __global__ void grim_short_conv1d_scan(
    const float* x_seq, const float* weight, const float* bias,
    float* conv_state, float* out_seq, int seq_len, int channels, int kernel_size
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    // KDA-fix: the previous version shifted the GLOBAL ring in place per
    // token; the hipRTC gfx1201 build of that loop miscompiled — the ring
    // after N tokens corresponded to N-1 tokens' updates with the newest
    // sample dropped (conv chain gate: token 0 exact, token 1+ wrong, ring
    // = [x_t, s_1, s_2] instead of [s_1, s_2, x_t]). Stage the ring in
    // dynamic LDS, compute every token against the local copy, and write it
    // back once: correctness no longer depends on the overlap order of a
    // global shift loop.
    extern __shared__ float ring_local[];
    float* lring = ring_local + threadIdx.x * (kernel_size - 1);
    int state_offset = c * (kernel_size - 1);
    float b_val = bias ? bias[c] : 0.0f;
    float last_w = weight[c * kernel_size + (kernel_size - 1)];
    for (int k = 0; k < kernel_size - 1; ++k) {
        lring[k] = conv_state[state_offset + k];
    }

    for (int t = 0; t < seq_len; ++t) {
        float val = x_seq[t * channels + c];
        float sum = val * last_w;
        for (int k = 0; k < kernel_size - 1; ++k) {
            sum += lring[k] * weight[c * kernel_size + k];
        }
        if (bias) sum += b_val; // same expression as the step kernel: no +0.0 on -0.0
        out_seq[t * channels + c] = sum;

        for (int k = 0; k < kernel_size - 2; ++k) {
            lring[k] = lring[k + 1];
        }
        lring[kernel_size - 2] = val;
    }

    for (int k = 0; k < kernel_size - 1; ++k) {
        conv_state[state_offset + k] = lring[k];
    }
}

// WhiteRaven / Raven format: FP8 E4M3 weights (stored as uint8_t byte array).
// Raven: V_DOT4_F32_FP8_FP8 / WhiteRaven: V_WMMA_F32_16X16X16_FP8_FP8.
// Dequantize in-register: E4M3 unpack (1 sign, 4 exponent with bias 7, 3 mantissa).
__device__ inline float dequant_fp8_e4m3(uint8_t byte) {
    if (byte == 0x7F || byte == 0xFF) return 0.0f; // NaN/Inf
    int sign = (byte >> 7) & 1;
    int exp = (byte >> 3) & 0x0F;
    int mant = byte & 0x07;
    float f;
    if (exp == 0) {
        // subnormal: 2^(-6) * (mant / 8) = mant * 2^(-9)
        f = (float)mant * 0x1p-9f;
    } else {
        // normal: 2^(exp - 7) * (1 + mant / 8) = (8 + mant) * 2^(exp - 10)
        f = (float)(8 + mant) * __builtin_bit_cast(float, (unsigned int)(exp - 10 + 127) << 23);
    }
    return sign ? -f : f;
}

extern "C" __global__ void grim_short_conv1d_fp8_step(
    const float* x, const uint8_t* weight_fp8, const float* scale, const float* bias,
    float* conv_state, float* out, int batch, int channels, int kernel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (idx >= total) return;
    int b = idx / channels;
    int c = idx % channels;

    float s = scale ? scale[c] : 1.0f;
    float val = x[idx];
    int state_offset = (b * channels + c) * (kernel_size - 1);
    float last_w = dequant_fp8_e4m3(weight_fp8[c * kernel_size + (kernel_size - 1)]) * s;
    float sum = val * last_w;
    for (int k = 0; k < kernel_size - 1; ++k) {
        float wk = dequant_fp8_e4m3(weight_fp8[c * kernel_size + k]) * s;
        sum += conv_state[state_offset + k] * wk;
    }
    if (bias) {
        sum += bias[c];
    }
    out[idx] = sum;

    for (int k = 0; k < kernel_size - 2; ++k) {
        conv_state[state_offset + k] = conv_state[state_offset + k + 1];
    }
    if (kernel_size > 1) {
        conv_state[state_offset + kernel_size - 2] = val;
    }
}

// ForestRaven format: Q8_0 / INT8 signed 8-bit quantized weights with per-channel or per-block scale.
// Computes dot with FP32 conv state: w = scale * int8_code.
extern "C" __global__ void grim_short_conv1d_forestraven_step(
    const float* x, const int8_t* weight_i8, const float* scale, const float* bias,
    float* conv_state, float* out, int batch, int channels, int kernel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (idx >= total) return;
    int b = idx / channels;
    int c = idx % channels;

    float s = scale ? scale[c] : 1.0f;
    float val = x[idx];
    int state_offset = (b * channels + c) * (kernel_size - 1);
    float last_w = (float)weight_i8[c * kernel_size + (kernel_size - 1)] * s;
    float sum = val * last_w;
    for (int k = 0; k < kernel_size - 1; ++k) {
        float wk = (float)weight_i8[c * kernel_size + k] * s;
        sum += conv_state[state_offset + k] * wk;
    }
    if (bias) {
        sum += bias[c];
    }
    out[idx] = sum;

    for (int k = 0; k < kernel_size - 2; ++k) {
        conv_state[state_offset + k] = conv_state[state_offset + k + 1];
    }
    if (kernel_size > 1) {
        conv_state[state_offset + kernel_size - 2] = val;
    }
}

// Crow format: Q4_K GGML super-block (or signed 4-bit block quantized).
// 4-bit nibbles with scale and min/zero offset per channel or block.
extern "C" __global__ void grim_short_conv1d_crow_q4k_step(
    const float* x, const uint8_t* weight_q4, const float* scales, const float* mins,
    const float* bias, float* conv_state, float* out, int batch, int channels, int kernel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (idx >= total) return;
    int b = idx / channels;
    int c = idx % channels;

    float d = scales ? scales[c] : 1.0f;
    float m = mins ? mins[c] : 0.0f;
    float val = x[idx];
    int state_offset = (b * channels + c) * (kernel_size - 1);

    auto get_tap = [&](int tap) -> float {
        int flat_tap = c * kernel_size + tap;
        uint8_t byte = weight_q4[flat_tap / 2];
        uint8_t nibble = (flat_tap % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
        return d * (float)nibble - m;
    };

    float last_w = get_tap(kernel_size - 1);
    float sum = val * last_w;
    for (int k = 0; k < kernel_size - 1; ++k) {
        sum += conv_state[state_offset + k] * get_tap(k);
    }
    if (bias) {
        sum += bias[c];
    }
    out[idx] = sum;

    for (int k = 0; k < kernel_size - 2; ++k) {
        conv_state[state_offset + k] = conv_state[state_offset + k + 1];
    }
    if (kernel_size > 1) {
        conv_state[state_offset + kernel_size - 2] = val;
    }
}

// WhiteCrow format: Unsigned INT4 weights (packed 2 nibbles per byte or 8 nibbles per u32)
// with scale and zero-point.
// w_unpacked = scale * (nibble - zero)
extern "C" __global__ void grim_short_conv1d_iu4_step(
    const float* x, const uint8_t* weight_packed, const float* scale, const uint8_t* zero,
    const float* bias, float* conv_state, float* out, int batch, int channels, int kernel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (idx >= total) return;
    int b = idx / channels;
    int c = idx % channels;

    float sc = scale ? scale[c] : 1.0f;
    float zp = zero ? (float)zero[c] : 0.0f;
    float val = x[idx];
    int state_offset = (b * channels + c) * (kernel_size - 1);

    auto get_tap = [&](int tap) -> float {
        int flat_tap = c * kernel_size + tap;
        uint8_t byte = weight_packed[flat_tap / 2];
        uint8_t nibble = (flat_tap % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
        return sc * ((float)nibble - zp);
    };

    float last_w = get_tap(kernel_size - 1);
    float sum = val * last_w;
    for (int k = 0; k < kernel_size - 1; ++k) {
        sum += conv_state[state_offset + k] * get_tap(k);
    }
    if (bias) {
        sum += bias[c];
    }
    out[idx] = sum;

    for (int k = 0; k < kernel_size - 2; ++k) {
        conv_state[state_offset + k] = conv_state[state_offset + k + 1];
    }
    if (kernel_size > 1) {
        conv_state[state_offset + kernel_size - 2] = val;
    }
}

// Gated DeltaNet, one step per row of the value dimension.
//
// Published update (ICLR 2025, Eq. 10), matching the CPU reference in
// `grim-backend-cpu/src/device.rs`:
//
//     decay = exp(a_gate)
//     pred  = sum_k k * (decay * S)     <- decay applied BEFORE the dot
//     delta = beta * (v - pred)         <- beta scales the FULL delta term
//     S_new = decay * S + k * delta
//     out   = sum_k q * S_new
//
// The previous version diverged on all three points: it used sigmoid(a_gate)
// instead of exp, omitted decay from the key dot (so the error term was computed
// against a stale state), and folded beta inside as `v - beta*(k.S)` so beta
// never scaled the v term. Each is a different recurrence, not a rounding
// difference, and with a non-zero initial state the divergence is large — see
// tests/kda_delta_rule_parity.rs, which had no numeric coverage anywhere before.
//
// NOTE the decayed read: `decay * S_state[...]` must be used for BOTH the
// prediction and the carried state, so the decayed row is computed once and
// reused rather than recomputed inside the second loop.
extern "C" __global__ void grim_kda_gated_delta_rule_step(
    const float* q, const float* k, const float* v, const float* beta,
    const float* a_gate, float* S_state, float* out,
    int d_k, int d_v
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= d_v) return;

    // beta and a_gate are PER-CALL SCALARS, not per-row: the CPU reference
    // reads data()[0] for both. The previous kernel indexed them as
    // beta[row] / a_gate[row], so every row past 0 read past the end of a
    // one-element buffer and ran the recurrence on garbage. Row 0 happened to
    // be correct, which is why nothing caught it: there were no numeric tests.
    const float decay = expf(a_gate[0]);
    const float beta_val = beta[0];
    float* s_row = S_state + (long long)row * d_k;

    // pred = sum_k k * (decay * S)
    float pred = 0.0f;
    for (int col = 0; col < d_k; ++col) {
        pred += k[col] * (decay * s_row[col]);
    }

    // delta = beta * (v - pred): beta scales the whole delta term.
    const float delta = beta_val * (v[row] - pred);

    float y_val = 0.0f;
    for (int col = 0; col < d_k; ++col) {
        const float new_s = decay * s_row[col] + k[col] * delta;
        s_row[col] = new_s;
        y_val += q[col] * new_s;
    }
    out[row] = y_val;
}


// Batched Gated DeltaNet (KDA) decode step over EVERY value head of one token.
//
// `grim_kda_gated_delta_rule_step` above is the same recurrence for a single
// head, which forces one launch and one pair of slice views per head. This
// version takes the whole head loop so a decode token costs two launches per
// layer instead of 2 * num_value_heads, and so the [n_v][d_v][d_k] state can
// stay resident on the device rather than being read back each token.
//
// One thread per (value head, state row) pair. A thread owns row `j` of one
// head's row-major [d_v][d_k] state, so the delta rule needs no cross-thread
// communication - the same `d_k`/`d_v` split the CPU reference uses.
//
// The head output's RMS norm DOES reduce over d_v, and that value is not known
// until every row of the head has been updated, so this kernel writes the raw
// per-row accumulator and `grim_kda_head_norm_gate` finishes the head.
//
// The reference runs `ggml_silu` over the conv stream and only then takes the
// q/k/v views, so the SiLU is applied here on read: the same function, without
// a whole-stream elementwise launch per layer per token.
//
// Stream layout is [K key_dim][K key_dim][V value_dim] (llama.cpp qwen35.cpp);
// the key head for value head h is h % num_k (`ggml_repeat_4d` tiles the key
// heads across the value heads), and q and v are the SAME value-stream slice.
__device__ inline float kda_silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ inline float kda_softplus_dev(float x) {
    // Mirrors the host `kda_softplus` branch for bit-comparable behaviour:
    // exp(x) overflows well before ln_1p does, and the small-x tail is
    // exactly exp(x) to within f32 precision.
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// Device-callable core of `grim_kda_gated_delta_rule_batched`: one
// (value head h, output column j) of the batched gated delta rule — the L2 norm
// of the q/k streams, the decay/gate arithmetic, the state update and the head
// output. Extracted so the persistent ring's RECURRENT arm can run it inline
// instead of launching a separate kernel. The body is byte-for-byte the kernel's.
__device__ __forceinline__ void kda_delta_rule_batched_dev(
    const float* conv_out, const float* alpha, const float* beta,
    const float* dt_bias, const float* ssm_a,
    float* S, float* acc,
    int idx, int num_v, int num_k, int head_dim, float eps,
    float* S_out = nullptr,
    // Optional per-row window rows for the off-graph commit plane
    // (grim_gdn_commit_ssm_n): normalised k [num_k, head_dim], raw silu(v)
    // [num_v, head_dim], decay [num_v], beta [num_v]. Null = not recorded.
    float* nk_out = nullptr, float* v_out = nullptr,
    float* decay_out = nullptr, float* beta_out = nullptr
) {
    int h = idx / head_dim;
    int j = idx - h * head_dim;

    // The conv stream is [q | k | v], NOT [k | k | v]. q and k are each
    // num_k heads wide and tile out to num_v heads (llama.cpp's
    // ggml_repeat_4d); v is num_v heads wide. llama.cpp qwen35.cpp:404-424 puts
    // q_conv at byte offset 0, k_conv at key_dim and v_conv at 2*key_dim; vLLM
    // qwen_gdn_linear_attn.py:704 states the same "[q, k, v, z] order".
    int key_dim = num_k * head_dim;
    const float* q_raw = conv_out + (h % num_k) * head_dim;
    const float* k_raw = conv_out + key_dim + (h % num_k) * head_dim;
    const float* v_raw = conv_out + 2 * key_dim + h * head_dim;

    // gate = softplus(alpha + dt_bias) * ssm_a, beta = sigmoid(beta).
    float gate = kda_softplus_dev(alpha[h] + dt_bias[h]) * ssm_a[h];
    float beta_val = 1.0f / (1.0f + expf(-beta[h]));
    float decay = expf(gate);
    if (decay_out && j == 0) decay_out[h] = decay;
    if (beta_out && j == 0) beta_out[h] = beta_val;
    if (v_out) v_out[h * head_dim + j] = kda_silu_dev(v_raw[j]);

    // build_gdn_l2_norm on both k and q, per head.
    //
    // 4-WIDE UNROLL, SAME ORDER (bit-identical): the three loops below each walk
    // head_dim serially, and every iteration's load feeds its own accumulation —
    // an unhidden-latency chain per iteration, repeated three times, with
    // kda_silu_dev (an expf) recomputed 5x per element. Measured 77.6 us per
    // launch x 24 launches = 1.86 ms/token. Grouping four independent loads per
    // iteration keeps the accumulation order and every per-element formula
    // exactly as written.
    float kss = 0.0f, qss = 0.0f;
    int i = 0;
    for (; i + 3 < head_dim; i += 4) {
        const float k0 = kda_silu_dev(k_raw[i]);
        const float k1 = kda_silu_dev(k_raw[i + 1]);
        const float k2 = kda_silu_dev(k_raw[i + 2]);
        const float k3 = kda_silu_dev(k_raw[i + 3]);
        const float q0 = kda_silu_dev(q_raw[i]);
        const float q1 = kda_silu_dev(q_raw[i + 1]);
        const float q2 = kda_silu_dev(q_raw[i + 2]);
        const float q3 = kda_silu_dev(q_raw[i + 3]);
        kss += k0 * k0;
        kss += k1 * k1;
        kss += k2 * k2;
        kss += k3 * k3;
        qss += q0 * q0;
        qss += q1 * q1;
        qss += q2 * q2;
        qss += q3 * q3;
    }
    for (; i < head_dim; ++i) {
        float kk = kda_silu_dev(k_raw[i]);
        float qq = kda_silu_dev(q_raw[i]);
        kss += kk * kk;
        qss += qq * qq;
    }
    float kden = sqrtf(kss + eps);
    float qden = sqrtf(qss + eps);

    float* s_row = S + ((long long)h * head_dim + j) * head_dim;
    float* s_row_out = (S_out ? S_out : S) + ((long long)h * head_dim + j) * head_dim;

    // pred = sum_k k * (decay * S)   -- decay BEFORE the dot.
    float pred = 0.0f;
    i = 0;
    for (; i + 3 < head_dim; i += 4) {
        const float s0 = decay * s_row[i];
        const float s1 = decay * s_row[i + 1];
        const float s2 = decay * s_row[i + 2];
        const float s3 = decay * s_row[i + 3];
        const float k0 = kda_silu_dev(k_raw[i]);
        const float k1 = kda_silu_dev(k_raw[i + 1]);
        const float k2 = kda_silu_dev(k_raw[i + 2]);
        const float k3 = kda_silu_dev(k_raw[i + 3]);
        pred += ((kden > 0.0f) ? k0 / kden : k0) * s0;
        pred += ((kden > 0.0f) ? k1 / kden : k1) * s1;
        pred += ((kden > 0.0f) ? k2 / kden : k2) * s2;
        pred += ((kden > 0.0f) ? k3 / kden : k3) * s3;
    }
    for (; i < head_dim; ++i) {
        float kk = (kden > 0.0f) ? kda_silu_dev(k_raw[i]) / kden : kda_silu_dev(k_raw[i]);
        pred += kk * (decay * s_row[i]);
    }
    // delta = beta * (v - pred): beta scales the whole delta term.
    float delta = beta_val * (kda_silu_dev(v_raw[j]) - pred);

    float a = 0.0f;
    i = 0;
    for (; i + 3 < head_dim; i += 4) {
        const float k0 = kda_silu_dev(k_raw[i]);
        const float k1 = kda_silu_dev(k_raw[i + 1]);
        const float k2 = kda_silu_dev(k_raw[i + 2]);
        const float k3 = kda_silu_dev(k_raw[i + 3]);
        const float q0 = kda_silu_dev(q_raw[i]);
        const float q1 = kda_silu_dev(q_raw[i + 1]);
        const float q2 = kda_silu_dev(q_raw[i + 2]);
        const float q3 = kda_silu_dev(q_raw[i + 3]);
        const float nk0 = (kden > 0.0f) ? k0 / kden : k0;
        const float nk1 = (kden > 0.0f) ? k1 / kden : k1;
        const float nk2 = (kden > 0.0f) ? k2 / kden : k2;
        const float nk3 = (kden > 0.0f) ? k3 / kden : k3;
        const float nq0 = (qden > 0.0f) ? q0 / qden : q0;
        const float nq1 = (qden > 0.0f) ? q1 / qden : q1;
        const float nq2 = (qden > 0.0f) ? q2 / qden : q2;
        const float nq3 = (qden > 0.0f) ? q3 / qden : q3;
        if (nk_out && j == 0 && h < num_k) {
            nk_out[h * head_dim + i] = nk0;
            nk_out[h * head_dim + i + 1] = nk1;
            nk_out[h * head_dim + i + 2] = nk2;
            nk_out[h * head_dim + i + 3] = nk3;
        }
        const float s0 = decay * s_row[i] + nk0 * delta;
        const float s1 = decay * s_row[i + 1] + nk1 * delta;
        const float s2 = decay * s_row[i + 2] + nk2 * delta;
        const float s3 = decay * s_row[i + 3] + nk3 * delta;
        s_row_out[i] = s0;
        s_row_out[i + 1] = s1;
        s_row_out[i + 2] = s2;
        s_row_out[i + 3] = s3;
        a += nq0 * s0;
        a += nq1 * s1;
        a += nq2 * s2;
        a += nq3 * s3;
    }
    for (; i < head_dim; ++i) {
        float kk = (kden > 0.0f) ? kda_silu_dev(k_raw[i]) / kden : kda_silu_dev(k_raw[i]);
        float qq = (qden > 0.0f) ? kda_silu_dev(q_raw[i]) / qden : kda_silu_dev(q_raw[i]);
        float s = decay * s_row[i] + kk * delta;
        if (nk_out && j == 0 && h < num_k) nk_out[h * head_dim + i] = kk;
        s_row_out[i] = s;
        a += qq * s;
    }
    // The reference scales the head output by 1/sqrt(S_v): `const float scale =
    // 1.0f / sqrtf((float) S_v);` and `attn_data[col] = attn_col * scale` in
    // gated_delta_net.cu:281. The chunked path folds the same factor into the
    // query instead (delta-net-base.cpp:47). The gated RMS norm downstream
    // cancels most of it, but not exactly, because of its eps.
    acc[idx] = a * rsqrtf((float) head_dim);
}

extern "C" __global__ void grim_kda_gated_delta_rule_batched(
    const float* conv_out, const float* alpha, const float* beta,
    const float* dt_bias, const float* ssm_a,
    float* S, float* acc,
    int num_v, int num_k, int head_dim, float eps,
    float* nk_out, float* v_out, float* decay_out, float* beta_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_v * head_dim) return;
    kda_delta_rule_batched_dev(
        conv_out, alpha, beta, dt_bias, ssm_a, S, acc,
        idx, num_v, num_k, head_dim, eps, nullptr, nk_out, v_out, decay_out, beta_out
    );
}

// Second half of the batched KDA step: one thread per value head reduces its
// d_v accumulators, then applies the reference's `build_norm_gated` - RMS over
// the whole head, the ssm_norm weight, then the silu(z) gate.
// Device-callable core of `grim_kda_head_norm_gate`: one value head's RMS norm,
// `norm_weight` scale and silu(z) gate. Extracted for the persistent ring's
// RECURRENT arm; the body is byte-for-byte the kernel's.
__device__ __forceinline__ void kda_head_norm_gate_dev(
    const float* acc, const float* norm_weight, const float* z,
    float* out, int h, int num_v, int head_dim, float eps, int has_z
) {

    // 4-WIDE UNROLL, SAME ORDER (bit-identical): one thread per head meant 256
    // serial dependent load->FMA iterations for the sum of squares and 256 more
    // (each with an `expf`) for the gate — measured 71.9 us per launch at
    // num_v=16, i.e. 16 live threads in a single block, 24 launches per decoded
    // token. Grouping four independent loads per iteration hides the latency
    // without touching the accumulation order or the per-element formula.
    const float* acc_h = acc + (size_t)h * head_dim;
    float* out_h = out + (size_t)h * head_dim;
    const float* z_h = has_z ? z + (size_t)h * head_dim : z;

    float ss = 0.0f;
    int i = 0;
    for (; i + 3 < head_dim; i += 4) {
        const float a0 = acc_h[i];
        const float a1 = acc_h[i + 1];
        const float a2 = acc_h[i + 2];
        const float a3 = acc_h[i + 3];
        ss += a0 * a0;
        ss += a1 * a1;
        ss += a2 * a2;
        ss += a3 * a3;
    }
    for (; i < head_dim; ++i) {
        const float a = acc_h[i];
        ss += a * a;
    }
    float inv_rms = 1.0f / sqrtf(ss / head_dim + eps);

    for (i = 0; i + 3 < head_dim; i += 4) {
        float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f, g3 = 1.0f;
        if (has_z) {
            const float z0 = z_h[i];
            const float z1 = z_h[i + 1];
            const float z2 = z_h[i + 2];
            const float z3 = z_h[i + 3];
            g0 = z0 / (1.0f + expf(-z0));
            g1 = z1 / (1.0f + expf(-z1));
            g2 = z2 / (1.0f + expf(-z2));
            g3 = z3 / (1.0f + expf(-z3));
        }
        out_h[i] = acc_h[i] * inv_rms * norm_weight[i] * g0;
        out_h[i + 1] = acc_h[i + 1] * inv_rms * norm_weight[i + 1] * g1;
        out_h[i + 2] = acc_h[i + 2] * inv_rms * norm_weight[i + 2] * g2;
        out_h[i + 3] = acc_h[i + 3] * inv_rms * norm_weight[i + 3] * g3;
    }
    for (; i < head_dim; ++i) {
        float g = 1.0f;
        if (has_z) {
            float zv = z_h[i];
            g = zv / (1.0f + expf(-zv));
        }
        out_h[i] = acc_h[i] * inv_rms * norm_weight[i] * g;
    }
}

extern "C" __global__ void grim_kda_head_norm_gate(
    const float* acc, const float* norm_weight, const float* z,
    float* out, int num_v, int head_dim, float eps, int has_z
) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= num_v) return;
    kda_head_norm_gate_dev(acc, norm_weight, z, out, h, num_v, head_dim, eps, has_z);
}

// Fused KDA Gated Delta Rule + parallel Head RMSNorm + SiLU(z) gate:
// 1 block per value head (`grid.x = num_v`, `block.x = head_dim` <= 256).
// Eliminates `grim_kda_head_norm_gate` launch and replaces its 1-thread-per-head
// serial loop with a block-parallel warp reduction.
extern "C" __global__ void __launch_bounds__(256) grim_kda_gated_delta_rule_norm_gate(
    const float* conv_out, const float* alpha, const float* beta,
    const float* dt_bias, const float* ssm_a,
    float* S, float* S_out, float* acc,
    const float* norm_weight, const float* z, float* out,
    int num_v, int num_k, int head_dim, float eps, int has_z
) {
    __shared__ float s_warp_sums[8];
    __shared__ float s_warp_sums2[8];
    __shared__ float s_inv_rms;
    __shared__ float q_s[128];
    __shared__ float k_s[128];
    __shared__ float v_s[128];
    __shared__ float acc_s[128];
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= num_v || d >= head_dim) return;
    const int idx = h * head_dim + d;
    const int warp_id = d >> 5;
    const int lane = d & 31;

    float a;
    if (head_dim == 128) {
        // Fast 100% coalesced wave32-per-row path (1-pass S load/store, 1x SiLU expf per elem).
        const int key_dim = num_k * 128;
        const float* q_raw = conv_out + (h % num_k) * 128;
        const float* k_raw = conv_out + key_dim + (h % num_k) * 128;
        const float* v_raw = conv_out + 2 * key_dim + h * 128;

        const float qv = kda_silu_dev(q_raw[d]);
        const float kv = kda_silu_dev(k_raw[d]);
        v_s[d] = kda_silu_dev(v_raw[d]);

        float qss = qv * qv;
        float kss = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qss += __shfl_xor(qss, off);
            kss += __shfl_xor(kss, off);
        }
        if (lane == 0) {
            s_warp_sums[warp_id] = qss;
            s_warp_sums2[warp_id] = kss;
        }
        __syncthreads();
        if (warp_id == 0) {
            float qt = (lane < 4) ? s_warp_sums[lane] : 0.0f;
            float kt = (lane < 4) ? s_warp_sums2[lane] : 0.0f;
            qt += __shfl_xor(qt, 2); qt += __shfl_xor(qt, 1);
            kt += __shfl_xor(kt, 2); kt += __shfl_xor(kt, 1);
            if (lane == 0) {
                s_warp_sums[0] = rsqrtf(qt + eps);
                s_warp_sums2[0] = rsqrtf(kt + eps);
            }
        }
        __syncthreads();
        const float q_inv = s_warp_sums[0] * 0.08838834764831845f; // * rsqrtf(128.0f)
        const float k_inv = s_warp_sums2[0];
        q_s[d] = qv * q_inv;
        k_s[d] = kv * k_inv;
        __syncthreads();

        const float gate = kda_softplus_dev(alpha[h] + dt_bias[h]) * ssm_a[h];
        const float beta_val = 1.0f / (1.0f + expf(-beta[h]));
        const float decay = expf(gate);

        const float k0 = k_s[lane], k1 = k_s[lane + 32], k2 = k_s[lane + 64], k3 = k_s[lane + 96];
        const float q0 = q_s[lane], q1 = q_s[lane + 32], q2 = q_s[lane + 64], q3 = q_s[lane + 96];
        float* S_dst_base = (S_out ? S_out : S) + (long long)h * 16384;
        float* S_src_base = S + (long long)h * 16384;

        const int j_start = warp_id * 32;
        for (int j = j_start; j < j_start + 32; ++j) {
            float* s_row = S_src_base + j * 128;
            float* s_out_row = S_dst_base + j * 128;
            float s0 = decay * s_row[lane];
            float s1 = decay * s_row[lane + 32];
            float s2 = decay * s_row[lane + 64];
            float s3 = decay * s_row[lane + 96];
            float pred = fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor(pred, off);
            const float delta = beta_val * (v_s[j] - pred);
            s0 = fmaf(k0, delta, s0);
            s1 = fmaf(k1, delta, s1);
            s2 = fmaf(k2, delta, s2);
            s3 = fmaf(k3, delta, s3);
            s_out_row[lane]      = s0;
            s_out_row[lane + 32] = s1;
            s_out_row[lane + 64] = s2;
            s_out_row[lane + 96] = s3;
            float y = fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) y += __shfl_xor(y, off);
            if (lane == 0) {
                acc_s[j] = y;
                acc[h * 128 + j] = y;
            }
        }
        __syncthreads();
        a = acc_s[d];
    } else {
        kda_delta_rule_batched_dev(
            conv_out, alpha, beta, dt_bias, ssm_a, S, acc,
            idx, num_v, num_k, head_dim, eps, S_out
        );
        a = acc[idx];
    }

    float ss = a * a;
    const int num_warps = (head_dim + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off);
    }
    if (lane == 0) {
        s_warp_sums[warp_id] = ss;
    }
    __syncthreads();

    if (warp_id == 0) {
        float tot = (lane < num_warps) ? s_warp_sums[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor(tot, off);
        }
        if (lane == 0) {
            s_inv_rms = 1.0f / sqrtf(tot / (float)head_dim + eps);
        }
    }
    __syncthreads();

    float g = 1.0f;
    if (has_z) {
        const float zv = z[idx];
        g = zv / (1.0f + expf(-zv));
    }
    out[idx] = a * s_inv_rms * norm_weight[d] * g;
}

// Strided 2D split of `[rows, 2 * half_cols]` into `dst_a [rows, half_cols]` and `dst_b [rows, half_cols]`.
extern "C" __global__ void __launch_bounds__(256) grim_split_2d_halves(
    const float* __restrict__ src,
    float* __restrict__ dst_a,
    float* __restrict__ dst_b,
    int rows,
    int half_cols
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * half_cols;
    if (idx >= total) return;
    const int r = idx / half_cols;
    const int c = idx - r * half_cols;
    const long long src_base = (long long)r * (2 * half_cols);
    dst_a[idx] = src[src_base + c];
    dst_b[idx] = src[src_base + half_cols + c];
}

// SPEED-KDA-FUSE: Single cooperative launch fusing short-conv causal step,
// batched gated delta rule, and head norm gating into one dispatch.
// Eliminates 2 kernel launches per layer and synchronizes across stages via shared barrier.
extern "C" __global__ void __launch_bounds__(256) grim_kda_fused_step(
    const float* __restrict__ conv_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_bias,
    float* __restrict__ conv_state,
    float* __restrict__ conv_out,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm,
    const float* __restrict__ z,
    float* __restrict__ state,
    float* __restrict__ acc,
    float* __restrict__ branch,
    int batch,
    int channels,
    int kernel_size,
    int num_v,
    int num_k,
    int head_dim,
    float eps,
    int has_z
) {
    // Stage 1: Short-conv causal step
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < batch * channels; idx += gridDim.x * blockDim.x) {
        short_conv1d_causal_step_dev(conv_in, conv_w, conv_bias, conv_state, conv_out, idx, channels, kernel_size);
    }
    __syncthreads();

    // Stage 2: Batched KDA gated delta rule
    const int total = num_v * head_dim;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        kda_delta_rule_batched_dev(conv_out, alpha, beta, dt_bias, ssm_a, state, acc, idx, num_v, num_k, head_dim, eps);
    }
    __syncthreads();

    // Stage 3: Gated head norm
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < num_v; h += gridDim.x * blockDim.x) {
        kda_head_norm_gate_dev(acc, ssm_norm, z, branch, h, num_v, head_dim, eps, has_z);
    }
}

// GPU KDA Recurrent Prefill scan kernel for seq_len > 1.
// Runs across all value heads and recurrent state rows over time t in 0..seq_len.
// Conv stream layout per token: [q (num_k * head_dim) | k (num_k * head_dim) | v (num_v * head_dim)].
// v2 of the scan: one BLOCK per value head, thread j owns state row j.
//
// Why a rewrite (measured 2026-10-10, tests/kda_scan_bench.rs: 681.8 ms per
// launch at the 9B geometry, seq=4056): v1 launches one thread per
// (head, row) and every row-thread of a head RECOMPUTES the same k/q SiLU
// norms each token — 3*head_dim^2 transcendental evaluations per head per
// token where ~3*head_dim suffices — and the head norm runs as a serial
// j==0 tail pass over all tokens on 32 threads after the main loop. v2
// computes each SiLU once, reduces the norms with warp shuffles + shared
// memory, and fuses the head norm into the token loop.
//
// launch contract: grid = (num_v), block = (head_dim), head_dim <= 1024.
// No thread exits before the barriers: when head_dim < 32 the warp
// reductions run over a partial warp, which is fine — every lane of warp 0
// exists and participates.

__device__ inline float kda_block_sum(float v, float* s_red) {
    // full-warp shuffle reduction, then one value per warp into s_red,
    // then warp 0 finishes. Callers must __syncthreads() before reading.
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int nwarp = (blockDim.x + 31) >> 5;
        float w = (lane < nwarp) ? s_red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            w += __shfl_xor(w, off);
        if (lane == 0) s_red[0] = w;
    }
    __syncthreads();
    float out = s_red[0];
    __syncthreads();
    return out;
}

extern "C" __global__ void grim_kda_gated_delta_rule_scan_v2(
    const float* conv_out_seq,
    const float* alpha_seq,
    const float* beta_seq,
    const float* dt_bias,
    const float* ssm_a,
    const float* norm_weight,
    const float* z_seq,
    float* S,
    float* out_seq,
    int seq_len, int num_v, int num_k, int head_dim, float eps, int has_z,
    float* nk_win, float* v_win, float* decay_win, float* beta_win)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;

    __shared__ float s_nk[1024];
    __shared__ float s_nq[1024];
    __shared__ float s_vv[1024];
    __shared__ float s_red[32];

    const int key_dim = num_k * head_dim;
    const int value_dim = num_v * head_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    float* s_row = S + ((long long)h * head_dim + j) * head_dim;
    const float rstd_d = rsqrtf((float)head_dim);

    for (int t = 0; t < seq_len; ++t) {
        const float* conv_tok = conv_out_seq + (long long)t * conv_dim;
        const float* q_raw = conv_tok + (h % num_k) * head_dim;
        const float* k_raw = conv_tok + key_dim + (h % num_k) * head_dim;
        const float* v_raw = conv_tok + 2 * key_dim + h * head_dim;

        const float kk = kda_silu_dev(k_raw[j]);
        const float qq = kda_silu_dev(q_raw[j]);
        const float vv = kda_silu_dev(v_raw[j]);

        // per-head scalars, computed redundantly per thread (3 transcendentals;
        // cheaper than broadcasting through shared memory with a barrier)
        float alpha_t = alpha_seq[t * num_v + h];
        float beta_t = beta_seq[t * num_v + h];
        float gate = kda_softplus_dev(alpha_t + dt_bias[h]) * ssm_a[h];
        float beta_val = 1.0f / (1.0f + expf(-beta_t));
        float decay = expf(gate);

        float kden = sqrtf(kda_block_sum(kk * kk, s_red) + eps);
        float qden = sqrtf(kda_block_sum(qq * qq, s_red) + eps);

        s_nk[j] = (kden > 0.0f) ? kk / kden : kk;
        s_nq[j] = (qden > 0.0f) ? qq / qden : qq;
        s_vv[j] = vv;
        // Commit-plane rows, same convention as kda_delta_rule_batched_dev:
        // normalised k, silu(v), decay and beta per head.
        if (nk_win && h < num_k) nk_win[(long long)t * num_k * head_dim + h * head_dim + j] = s_nk[j];
        if (v_win) v_win[(long long)t * num_v * head_dim + h * head_dim + j] = s_vv[j];
        if (decay_win && j == 0) decay_win[(long long)t * num_v + h] = decay;
        if (beta_win && j == 0) beta_win[(long long)t * num_v + h] = beta_val;
        __syncthreads();

        float pred = 0.0f;
        for (int i = 0; i < head_dim; ++i)
            pred += s_nk[i] * (decay * s_row[i]);
        float delta = beta_val * (s_vv[j] - pred);

        float a = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            float s2 = decay * s_row[i] + s_nk[i] * delta;
            s_row[i] = s2;
            a += s_nq[i] * s2;
        }
        const float a_scaled = a * rstd_d;
        out_seq[(long long)t * value_dim + h * head_dim + j] = a_scaled;

        // fused head norm: rms over the head's rows, then scale+gate
        float ss = kda_block_sum(a_scaled * a_scaled, s_red);
        const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
        float g = 1.0f;
        if (has_z && z_seq) {
            const float zv = z_seq[(long long)t * value_dim + h * head_dim + j];
            g = zv / (1.0f + expf(-zv));
        }
        out_seq[(long long)t * value_dim + h * head_dim + j] =
            a_scaled * inv_rms * norm_weight[j] * g;
        // s_nk/s_nq/s_vv/s_red are rewritten next token; the barrier inside
        // kda_block_sum orders this token's reads already, but the s_nk
        // writes at the top of the next iteration race with this token's
        // pred/update reads without this one.
        __syncthreads();
    }
}

// ============================================================================
// Chunked GDN (CH=64) 3-stage prefill kernels (v5_chunk64)
// Ported from Strata's CH=64 WY/Gram decomposition (`cumsum` -> `kkt` -> `fwd`),
// matching Grim's `v3_reg128` FP32 arithmetic across all ROCm architectures.
// ============================================================================

// Fast speculative multi-token conv-history commit (ported from Basalt `gdn_commit.cuh`):
// Advances `conv_state` (`[channels, k_minus_1]`) by `n_accept` accepted tokens from
// `qkv_window` (`[n_accept, channels]`) in a single GPU launch (zero D2H/H2D).
// ============================================================================
// NVFP4 / E2M1 4-bit KV cache pack + fused GQA decode attend (Basalt kv_fp4)
// Group size = 16 elements -> 8 packed bytes (2 nibbles/byte) + 1 f32 scale.
// E2M1 magnitude LUT: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 = sign.
// ============================================================================

__device__ __forceinline__ float fp4_e2m1_dequant(unsigned int nibble) {
    const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ unsigned int fp4_e2m1_quant(float x) {
    unsigned int sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    unsigned int code;
    if (ax < 0.25f) code = 0u;
    else if (ax < 0.75f) code = 1u;
    else if (ax < 1.25f) code = 2u;
    else if (ax < 1.75f) code = 3u;
    else if (ax < 2.50f) code = 4u;
    else if (ax < 3.50f) code = 5u;
    else if (ax < 5.00f) code = 6u;
    else code = 7u;
    return sign | code;
}

// Quantize & append `n_rows` FP32 rows (`[n_rows, kv_dim]`) into ring/arena starting at `start_row`.
// One thread per 16-element group (`total_groups = n_rows * (kv_dim / 16)`).
extern "C" __global__ void grim_kv_append_fp4_e2m1(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst_packed,
    float* __restrict__ dst_scales,
    int n_rows,
    int kv_dim,
    int start_row)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int groups_per_row = kv_dim >> 4;
    int total_groups = n_rows * groups_per_row;
    if (g >= total_groups) return;

    int r = g / groups_per_row;
    int grp = g - r * groups_per_row;
    const float* x = src + ((long long)r * kv_dim + (grp << 4));

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float ax = fabsf(x[i]);
        if (ax > amax) amax = ax;
    }
    float scale = (amax > 1e-12f) ? (amax / 6.0f) : 1.0f;
    float inv_scale = (amax > 1e-12f) ? (6.0f / amax) : 0.0f;

    long long dst_row = (long long)(start_row + r);
    dst_scales[dst_row * groups_per_row + grp] = scale;
    unsigned char* out_b = dst_packed + dst_row * (kv_dim >> 1) + (grp << 3);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int lo = fp4_e2m1_quant(x[2 * i] * inv_scale);
        unsigned int hi = fp4_e2m1_quant(x[2 * i + 1] * inv_scale);
        out_b[i] = (unsigned char)((hi << 4) | lo);
    }
}

// Fused GQA single-query decode attention over E2M1 FP4 KV cache (online softmax, FP32 accum).
// Grid: `(num_heads, 1, 1)`, Block: `head_dim` (supports `head_dim <= 256`, e.g. 128 or 256).
extern "C" __global__ void grim_kv_attend_fp4_e2m1(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_packed,
    const float* __restrict__ k_scales,
    const unsigned char* __restrict__ v_packed,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float inv_sqrt_d)
{
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= num_heads || d >= head_dim) return;

    int kvh = (h * num_kv_heads) / num_heads;
    int kv_dim = num_kv_heads * head_dim;
    int groups_per_row = kv_dim >> 4;
    int byte_row_stride = kv_dim >> 1;
    int head_byte_off = (kvh * head_dim) >> 1;
    int head_grp_off = (kvh * head_dim) >> 4;

    float q_d = q[h * head_dim + d];
    __shared__ float s_red[32];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    int byte_in_head = d >> 1;
    int is_hi = d & 1;
    int grp_in_head = d >> 4;

    for (int t = 0; t < seq_len; ++t) {
        long long k_byte_idx = (long long)t * byte_row_stride + head_byte_off + byte_in_head;
        unsigned int k_byte = (unsigned int)k_packed[k_byte_idx];
        unsigned int k_nib = is_hi ? (k_byte >> 4) : (k_byte & 0xFu);
        float k_sc = k_scales[(long long)t * groups_per_row + head_grp_off + grp_in_head];
        float k_val = fp4_e2m1_dequant(k_nib) * k_sc;

        float dot = kda_block_sum(q_d * k_val, s_red) * inv_sqrt_d;

        float m_new = fmaxf(m_max, dot);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        unsigned int v_byte = (unsigned int)v_packed[k_byte_idx];
        unsigned int v_nib = is_hi ? (v_byte >> 4) : (v_byte & 0xFu);
        float v_sc = v_scales[(long long)t * groups_per_row + head_grp_off + grp_in_head];
        float v_val = fp4_e2m1_dequant(v_nib) * v_sc;

        acc = acc * exp_old + exp_cur * v_val;
        m_max = m_new;
    }

    out[h * head_dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Pack top-k router `(exp_ids[k], weights[k] * scale)` into a single contiguous `[2 * k]` u32
// device buffer so host readback is 1 D2H copy instead of 2 (Tandem `LLAMA_MOE_RB_PACK`).
extern "C" __global__ void grim_pack_router_u32_f32(
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ weights,
    unsigned int* __restrict__ packed_out,
    int k,
    float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) {
        packed_out[i] = exp_ids[i];
        packed_out[k + i] = __float_as_uint(weights[i] * scale);
    }
}

// Fast speculative multi-token SSM-state commit (ported from Basalt `gdn_commit.cuh`):
// Advances `ssm_state` (`[num_v, 128, 128]`) by `n_accept` accepted tokens using pre-normalized
// `nk_win` (`[n_accept, num_k, 128]`), `v_win` (`[n_accept, num_v, 128]`),
// `decay_win` (`[n_accept, num_v]`), and `beta_win` (`[n_accept, num_v]`) in 1 GPU launch.
extern "C" __global__ void grim_gdn_commit_ssm_n(
    float* __restrict__ S,
    const float* __restrict__ nk_win,
    const float* __restrict__ v_win,
    const float* __restrict__ decay_win,
    const float* __restrict__ beta_win,
    int num_v,
    int num_k,
    int n_accept)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127
    if (h >= num_v || j >= 128 || n_accept <= 0) return;

    const int kh = h % num_k;
    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll 8
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    for (int t = 0; t < n_accept; ++t) {
        const float* nk_t = nk_win + ((long long)t * num_k + kh) * 128;
        const float vv = v_win[((long long)t * num_v + h) * 128 + j];
        const float dec = decay_win[(long long)t * num_v + h];
        const float b = beta_win[(long long)t * num_v + h];
        // 4-WIDE UNROLL, SAME ORDER as kda_delta_rule_batched_dev: the scan and
        // this commit must round identically or the replayed state drifts by
        // ulps (measured 3.7e-9 with the old loop shapes).
        float pred = 0.0f;
        int i = 0;
        for (; i + 3 < 128; i += 4) {
            const float s0 = dec * s_reg[i];
            const float s1 = dec * s_reg[i + 1];
            const float s2 = dec * s_reg[i + 2];
            const float s3 = dec * s_reg[i + 3];
            pred += nk_t[i] * s0;
            pred += nk_t[i + 1] * s1;
            pred += nk_t[i + 2] * s2;
            pred += nk_t[i + 3] * s3;
        }
        for (; i < 128; ++i) {
            pred += nk_t[i] * (dec * s_reg[i]);
        }
        const float delta = b * (vv - pred);
        i = 0;
        for (; i + 3 < 128; i += 4) {
            const float s0 = dec * s_reg[i] + nk_t[i] * delta;
            const float s1 = dec * s_reg[i + 1] + nk_t[i + 1] * delta;
            const float s2 = dec * s_reg[i + 2] + nk_t[i + 2] * delta;
            const float s3 = dec * s_reg[i + 3] + nk_t[i + 3] * delta;
            s_reg[i] = s0;
            s_reg[i + 1] = s1;
            s_reg[i + 2] = s2;
            s_reg[i + 3] = s3;
        }
        for (; i < 128; ++i) {
            s_reg[i] = dec * s_reg[i] + nk_t[i] * delta;
        }
    }

    #pragma unroll 8
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}

extern "C" __global__ void grim_gdn_commit_conv_n(
    float* __restrict__ conv_state,
    const float* __restrict__ qkv_window,
    int channels,
    int k_minus_1,
    int n_accept)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || n_accept <= 0 || k_minus_1 <= 0) return;

    // Temporary register ring (k_minus_1 <= 8 covers all standard short-conv kernels).
    float next_hist[8];
    int km1 = (k_minus_1 <= 8) ? k_minus_1 : 8;
    for (int j = 0; j < km1; ++j) {
        int src = n_accept + j;
        if (src < km1) {
            next_hist[j] = conv_state[(long long)c * km1 + src];
        } else {
            next_hist[j] = qkv_window[(long long)(src - km1) * channels + c];
        }
    }
    for (int j = 0; j < km1; ++j) {
        conv_state[(long long)c * km1 + j] = next_hist[j];
    }
}

extern "C" __global__ void grim_scale_silu_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    float scale,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx] * scale;
        out[idx] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void grim_sigmoid_weighted_stream_reduce_f32(
    const float* __restrict__ x_norm,
    const float* __restrict__ mix,
    float* __restrict__ out,
    int seq_len,
    int hc_count,
    int hidden_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * hidden_size;
    if (idx >= total) return;
    int t = idx / hidden_size;
    int d = idx - t * hidden_size;
    int wide = hc_count * hidden_size;
    int base = t * wide + d;
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        int off = base + c * hidden_size;
        float w = 1.0f / (1.0f + expf(-mix[off]));
        acc += w * x_norm[off];
    }
    out[idx] = acc / (float)hc_count;
}

extern "C" __global__ void grim_mul_row_scalar_f32(
    const float* __restrict__ x,
    const float* __restrict__ row_scales,
    float* __restrict__ out,
    int rows,
    int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx / cols;
        out[idx] = x[idx] * row_scales[r];
    }
}

extern "C" __global__ void grim_grouped_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int num_groups,
    int group_size,
    float eps)
{
    int g = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x;
    int total = num_groups * group_size;
    const float* x_row = x + r * total + g * group_size;
    const float* w_grp = w + g * group_size;
    float* out_row = out + r * total + g * group_size;

    float sum_sq = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        float v = x_row[i];
        sum_sq += v * v;
    }
    __shared__ float smem[256];
    smem[tid] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)group_size + eps);
    for (int i = tid; i < group_size; i += blockDim.x) {
        out_row[i] = x_row[i] * inv_rms * w_grp[i];
    }
}

extern "C" __global__ void grim_hc_inject_f32(
    const float* __restrict__ prev_residual,
    const float* __restrict__ inject_proj,
    const float* __restrict__ branch,
    float* __restrict__ out,
    int seq_len,
    int hc_count,
    int hidden_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int wide = hc_count * hidden_size;
    int total = seq_len * wide;
    if (idx >= total) return;
    int t = idx / wide;
    int rem = idx - t * wide;
    int c = rem / hidden_size;
    int d = rem - c * hidden_size;
    float s = inject_proj[t * hc_count + c] / (float)hc_count;
    float w = 2.0f / (1.0f + expf(-s));
    out[idx] = prev_residual[idx] + w * branch[t * hidden_size + d];
}

// Single-row (decode) PLE gate: for each hc stream c in [0, hc_count),
// s = dot(key[c], query[c]) / sqrt(hidden_size),
// gate = sqrt(max(|s|, 1e-6)) * sign(s), sig = 1 / (1 + exp(-gate)),
// gated[c * hidden_size + i] = sig * value[i].
// Grid: (hc_count, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void grim_ple_gate_f32(
    const float* __restrict__ key,
    const float* __restrict__ query,
    const float* __restrict__ value,
    float* __restrict__ gated,
    int hc_count,
    int hidden_size)
{
    int c = blockIdx.x;
    if (c >= hc_count) return;
    int tid = threadIdx.x;
    int off = c * hidden_size;
    float acc = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        acc += key[off + i] * query[off + i];
    }
    __shared__ float smem[256];
    smem[tid] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float s = smem[0] * rsqrtf((float)hidden_size);
    float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float gate = sqrtf(fmaxf(fabsf(s), 1e-6f)) * sign;
    float sig = 1.0f / (1.0f + expf(-gate));
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        gated[off + i] = sig * value[i];
    }
}

// Single-row (decode) PLE dilated conv + residual add:
// state has shape [hist_rows, hc_dim] where hist_rows = (conv_kernel - 1) * conv_dilation.
// Computes silu(sum_{j=0..K-2} w[c*K+j] * state[(j*dilation)*hc_dim + c] + w[c*K+(K-1)] * conv_in[c])
// + gated[c], writes to out[c], and shifts state left by 1 row with conv_in[c] at the end.
extern "C" __global__ void grim_ple_dilated_conv_step_f32(
    const float* __restrict__ gated,
    const float* __restrict__ conv_in,
    float* __restrict__ state,
    const float* __restrict__ conv_w,
    float* __restrict__ out,
    int hc_dim,
    int conv_kernel,
    int conv_dilation)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    int hist_rows = (conv_kernel - 1) * conv_dilation;
    float acc = 0.0f;
    for (int j = 0; j < conv_kernel - 1; ++j) {
        acc += conv_w[c * conv_kernel + j] * state[(j * conv_dilation) * hc_dim + c];
    }
    float cur = conv_in[c];
    acc += conv_w[c * conv_kernel + (conv_kernel - 1)] * cur;
    float silu_acc = acc / (1.0f + expf(-acc));
    out[c] = gated[c] + silu_acc;
    for (int r = 0; r < hist_rows - 1; ++r) {
        state[r * hc_dim + c] = state[(r + 1) * hc_dim + c];
    }
    if (hist_rows > 0) {
        state[(hist_rows - 1) * hc_dim + c] = cur;
    }
}

// Fused SiLU(gate) * up -> Q8_1 quantization (36 B per 32 elements: half d, half s, int8_t qs[32]).
// Grid: (rows * (cols / 32), 1, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) grim_silu_mul_quantize_q8_1_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    unsigned char* __restrict__ dst_q81,
    int rows,
    int cols)
{
    const int blk = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int blocks_per_row = cols >> 5;
    const int total_blocks = rows * blocks_per_row;
    if (blk >= total_blocks) return;
    const int idx = (blk << 5) + lane;
    const float g = gate[idx];
    const float val = (g / (1.0f + expf(-g))) * up[idx];
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    amax = fmaxf(amax, __shfl_xor(amax, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * id);
    q = max(-127, min(127, q));
    float sum = (float)q;
    sum += __shfl_xor(sum, 16);
    sum += __shfl_xor(sum, 8);
    sum += __shfl_xor(sum, 4);
    sum += __shfl_xor(sum, 2);
    sum += __shfl_xor(sum, 1);
    unsigned char* out = dst_q81 + (unsigned long long)blk * 36ULL;
    if (lane == 0) {
        *(__half*)(out) = __float2half(d);
        *(__half*)(out + 2) = __float2half(d * sum);
    }
    ((signed char*)(out + 4))[lane] = (signed char)q;
}

extern "C" __global__ void grim_gdn_chunk64_prep_cumsum(
    const float* __restrict__ alpha_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gcum_out,
    float* __restrict__ beta_out,
    int seq_len, int num_v)
{
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int lt = threadIdx.x; // 0..63
    const int t = ch * 64 + lt;

    __shared__ float sh[64];
    float g = 0.0f;
    float b = 0.0f;
    if (t < seq_len) {
        const long long idx = (long long)t * num_v + h;
        g = kda_softplus_dev(alpha_seq[idx] + dt_bias[h]) * ssm_a[h];
        b = 1.0f / (1.0f + expf(-beta_seq[idx]));
        beta_out[idx] = b;
    }
    sh[lt] = g;
    __syncthreads();

    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const float add = (lt >= off) ? sh[lt - off] : 0.0f;
        __syncthreads();
        sh[lt] += add;
        __syncthreads();
    }
    if (t < seq_len) {
        gcum_out[(long long)t * num_v + h] = sh[lt];
    }
}

extern "C" __global__ void grim_gdn_chunk64_kkt(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    float* __restrict__ A_out,
    float* __restrict__ P_out,
    float* __restrict__ nq_out,
    float* __restrict__ nk_out,
    int seq_len, int num_v, int num_k, float eps)
{
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int j = threadIdx.x; // 0..127
    const int base_t = ch * 64;
    const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;
    if (len <= 0) return;

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const int kh_off = (h % num_k) * 128;

    __shared__ float s_red[32];
    // RDNA2/3/4 hard static LDS limit is 64 KiB (65,536 B).
    // Keep full ks[64][129] (33,024 B) + half-tiled qs[32][129] (16,512 B) = 50,176 B total.
    __shared__ float ks[64][129];
    __shared__ float qs[32][129];
    __shared__ float g_sh[64];
    __shared__ float b_sh[64];

    if (j < len) {
        const long long idx = (long long)(base_t + j) * num_v + h;
        g_sh[j] = gcum_seq[idx];
        b_sh[j] = beta_sig_seq[idx];
    }
    __syncthreads();

    // Normalize Q and K for each token in the chunk; cache all K and first 32 Q rows in LDS.
    const long long ch_woff = ((long long)ch * num_v + h) * (64 * 128);
    for (int lt = 0; lt < len; ++lt) {
        const float* conv_tok = conv_out_seq + (long long)(base_t + lt) * conv_dim;
        const float qq = kda_silu_dev(conv_tok[kh_off + j]);
        const float kk = kda_silu_dev(conv_tok[key_dim + kh_off + j]);
        const float qden = sqrtf(kda_block_sum(qq * qq, s_red) + eps);
        const float kden = sqrtf(kda_block_sum(kk * kk, s_red) + eps);
        const float nq = (qden > 0.0f) ? (qq / qden) : qq;
        const float nk = (kden > 0.0f) ? (kk / kden) : kk;
        if (lt < 32) {
            qs[lt][j] = nq;
        }
        ks[lt][j] = nk;
        const long long woff = ch_woff + lt * 128 + j;
        nq_out[woff] = nq;
        nk_out[woff] = nk;
    }
    __syncthreads();

    // Compute 64x64 Gram matrices A (strict lower) and P (lower triangular) in two 32-row halves.
    float* A_ch = A_out + ((long long)ch * num_v + h) * (64 * 64);
    float* P_ch = P_out + ((long long)ch * num_v + h) * (64 * 64);
    for (int half = 0; half < 2; ++half) {
        const int t_start = half * 32;
        if (half == 1 && len > 32) {
            for (int lt = 32; lt < len; ++lt) {
                qs[lt - 32][j] = nq_out[ch_woff + lt * 128 + j];
            }
            __syncthreads();
        }
        for (int local_idx = j; local_idx < 32 * 64; local_idx += 128) {
            const int lt = local_idx >> 6;
            const int t = t_start + lt;
            const int s = local_idx & 63;
            const int idx = t * 64 + s;
            if (t < len && s <= t) {
                const float dec = expf(g_sh[t] - g_sh[s]);
                float dot_qk = 0.0f;
                float dot_kk = 0.0f;
                #pragma unroll 8
                for (int d = 0; d < 128; ++d) {
                    dot_qk += qs[lt][d] * ks[s][d];
                    if (s < t) {
                        dot_kk += ks[t][d] * ks[s][d];
                    }
                }
                P_ch[idx] = dec * dot_qk;
                A_ch[idx] = (s < t) ? (b_sh[t] * dec * dot_kk) : 0.0f;
            } else {
                P_ch[idx] = 0.0f;
                A_ch[idx] = 0.0f;
            }
        }
        if (half == 0) {
            __syncthreads();
        }
    }
}

// RDNA4 (gfx1200/gfx1201) WMMA12 variant of `grim_gdn_chunk64_kkt`:
// Stores normalized Q and K in FP16 LDS (16 KiB + 16 KiB = 32 KiB total, half of RDNA's 64 KiB limit)
// and computes the 10 lower-triangular 16x16 Gram tiles of A and P with hardware
// `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` (FP16 operands, FP32 accumulators).
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef _Float16 gdn_h8 __attribute__((ext_vector_type(8)));
typedef float    gdn_f8 __attribute__((ext_vector_type(8)));

extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk64_kkt_wmma12(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    float* __restrict__ A_out,
    float* __restrict__ P_out,
    float* __restrict__ nq_out,
    float* __restrict__ nk_out,
    int seq_len, int num_v, int num_k, float eps)
{
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int j = threadIdx.x; // 0..127
    const int base_t = ch * 64;
    const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;
    if (len <= 0) return;

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const int kh_off = (h % num_k) * 128;

    __shared__ float s_red[32];
    __shared__ _Float16 ks16[64][128];
    __shared__ _Float16 qs16[64][128];
    __shared__ float g_sh[64];
    __shared__ float b_sh[64];

    if (j < len) {
        const long long idx = (long long)(base_t + j) * num_v + h;
        g_sh[j] = gcum_seq[idx];
        b_sh[j] = beta_sig_seq[idx];
    } else if (j < 64) {
        g_sh[j] = 0.0f;
        b_sh[j] = 0.0f;
    }
    __syncthreads();

    const long long ch_woff = ((long long)ch * num_v + h) * (64 * 128);
    for (int lt = 0; lt < 64; ++lt) {
        if (lt < len) {
            const float* conv_tok = conv_out_seq + (long long)(base_t + lt) * conv_dim;
            const float qq = kda_silu_dev(conv_tok[kh_off + j]);
            const float kk = kda_silu_dev(conv_tok[key_dim + kh_off + j]);
            const float qden = sqrtf(kda_block_sum(qq * qq, s_red) + eps);
            const float kden = sqrtf(kda_block_sum(kk * kk, s_red) + eps);
            const float nq = (qden > 0.0f) ? (qq / qden) : qq;
            const float nk = (kden > 0.0f) ? (kk / kden) : kk;
            qs16[lt][j] = (_Float16)nq;
            ks16[lt][j] = (_Float16)nk;
            const long long woff = ch_woff + lt * 128 + j;
            nq_out[woff] = nq;
            nk_out[woff] = nk;
        } else {
            qs16[lt][j] = (_Float16)0.0f;
            ks16[lt][j] = (_Float16)0.0f;
        }
    }
    __syncthreads();

    float* A_ch = A_out + ((long long)ch * num_v + h) * (64 * 64);
    float* P_ch = P_out + ((long long)ch * num_v + h) * (64 * 64);

    // 4 wave32s iterate over all 16 16x16 tiles (tb, sb).
    const int wave = j >> 5;
    const int lane = j & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4; // 0 or 1

    for (int tile = wave; tile < 16; tile += 4) {
        const int tb = tile >> 2;
        const int sb = tile & 3;
        if (sb > tb) {
            // Upper-triangular tile: zero out.
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int row = tb * 16 + l_hi * 8 + v;
                const int col = sb * 16 + l_rc;
                const int idx = row * 64 + col;
                P_ch[idx] = 0.0f;
                A_ch[idx] = 0.0f;
            }
            continue;
        }

        gdn_f8 acc_p = {0, 0, 0, 0, 0, 0, 0, 0};
        gdn_f8 acc_a = {0, 0, 0, 0, 0, 0, 0, 0};
        const int row_in = tb * 16 + l_rc;
        const int col_in = sb * 16 + l_rc;

        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int k_off = kb * 16 + l_hi * 8;
            const gdn_h8 a_q = *reinterpret_cast<const gdn_h8*>(&qs16[row_in][k_off]);
            const gdn_h8 a_k = *reinterpret_cast<const gdn_h8*>(&ks16[row_in][k_off]);
            const gdn_h8 b_k = *reinterpret_cast<const gdn_h8*>(&ks16[col_in][k_off]);
            acc_p = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_q, b_k, acc_p);
            acc_a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k, b_k, acc_a);
        }

        const int col = sb * 16 + l_rc;
        const float g_col = g_sh[col];
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = tb * 16 + l_hi * 8 + v;
            const int idx = row * 64 + col;
            if (row < len && col <= row) {
                const float dec = expf(g_sh[row] - g_col);
                P_ch[idx] = dec * acc_p[v];
                A_ch[idx] = (col < row) ? (b_sh[row] * dec * acc_a[v]) : 0.0f;
            } else {
                P_ch[idx] = 0.0f;
                A_ch[idx] = 0.0f;
            }
        }
    }
}
#endif

extern "C" __global__ void grim_gdn_chunk64_fwd(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    const float* __restrict__ A_all,
    const float* __restrict__ P_all,
    const float* __restrict__ nq_all,
    const float* __restrict__ nk_all,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127 (value col)

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const float rstd_d = rsqrtf(128.0f);
    const float nw_j = norm_weight[j];

    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll 8
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    __shared__ float s_red[32];
    __shared__ float g_sh[64];
    __shared__ float b_sh[64];

    const int n_chunks = (seq_len + 63) / 64;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base_t = ch * 64;
        const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;

        if (j < len) {
            const long long idx = (long long)(base_t + j) * num_v + h;
            g_sh[j] = gcum_seq[idx];
            b_sh[j] = beta_sig_seq[idx];
        }
        __syncthreads();

        const float* A_ch = A_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* P_ch = P_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* nq_ch = nq_all + ((long long)ch * num_v + h) * (64 * 128);
        const float* nk_ch = nk_all + ((long long)ch * num_v + h) * (64 * 128);

        float w_reg[64];
        float o_reg[64];

        // 1. Compute RHS u_t = beta_t * (v_t - exp(g_t) * (nk_t . S_0)) and solve (I + A) w = u.
        for (int t = 0; t < len; ++t) {
            const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
            const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);
            const float dec_t = expf(g_sh[t]);
            const float* nk_t = nk_ch + t * 128;
            float pred = 0.0f;
            #pragma unroll 8
            for (int i = 0; i < 128; ++i) {
                pred += nk_t[i] * s_reg[i];
            }
            float rhs = b_sh[t] * (vv - dec_t * pred);
            const float* A_row = A_ch + t * 64;
            for (int s = 0; s < t; ++s) {
                rhs -= A_row[s] * w_reg[s];
            }
            w_reg[t] = rhs;
        }

        // 2. Output a_t = exp(g_t) * (nq_t . S_0) + sum_{s<=t} P[t][s] * w[s].
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            const float* nq_t = nq_ch + t * 128;
            float a = 0.0f;
            #pragma unroll 8
            for (int i = 0; i < 128; ++i) {
                a += nq_t[i] * s_reg[i];
            }
            a *= dec_t;
            const float* P_row = P_ch + t * 64;
            for (int s = 0; s <= t; ++s) {
                a += P_row[s] * w_reg[s];
            }
            o_reg[t] = a * rstd_d;
        }

        // 3. Update state S_end = exp(g_last) * S_0 + sum_{t=0..len} exp(g_last - g_t) * nk_t * w_t.
        const float g_last = g_sh[len - 1];
        const float dec_end = expf(g_last);
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            s_reg[i] *= dec_end;
        }
        for (int t = 0; t < len; ++t) {
            const float wt = expf(g_last - g_sh[t]) * w_reg[t];
            const float* nk_t = nk_ch + t * 128;
            #pragma unroll 8
            for (int i = 0; i < 128; ++i) {
                s_reg[i] += nk_t[i] * wt;
            }
        }

        // 4. Per-head RMS norm + optional SiLU(z) gate + write out_seq.
        for (int t = 0; t < len; ++t) {
            const float a_scaled = o_reg[t];
            const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z) {
                g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
            }
            out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        }
    }

    #pragma unroll 8
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}

// RDNA4 (gfx1200/gfx1201) WMMA12 variant of `grim_gdn_chunk64_fwd`:
// Uses hardware `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` for the intra-chunk
// `P[64,64] @ W[64,128]` matmul (57.9 KiB static LDS < 64 KiB RDNA limit) while keeping
// recurrent state `s_reg[128]` in FP32 VGPRs for zero state drift.
#if defined(__gfx1200__) || defined(__gfx1201__)
extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk64_fwd_wmma12(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    const float* __restrict__ A_all,
    const float* __restrict__ P_all,
    const float* __restrict__ nq_all,
    const float* __restrict__ nk_all,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127 (value col)

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const float rstd_d = rsqrtf(128.0f);
    const float nw_j = norm_weight[j];

    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    __shared__ float s_red[32];
    __shared__ float g_sh[64];
    __shared__ float b_sh[64];
    // 8 KiB + 16 KiB + 32 KiB + 640 B = 57,984 B < 65,536 B RDNA 64 KiB limit.
    __shared__ _Float16 p16[64][64];
    __shared__ _Float16 w16[64][128];
    __shared__ float pw_sh[64][128];

    const int wave = j >> 5;
    const int lane = j & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4;

    const int n_chunks = (seq_len + 63) / 64;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base_t = ch * 64;
        const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;

        if (j < len) {
            const long long idx = (long long)(base_t + j) * num_v + h;
            g_sh[j] = gcum_seq[idx];
            b_sh[j] = beta_sig_seq[idx];
        } else if (j < 64) {
            g_sh[j] = 0.0f;
            b_sh[j] = 0.0f;
        }
        const float* A_ch = A_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* P_ch = P_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* nq_ch = nq_all + ((long long)ch * num_v + h) * (64 * 128);
        const float* nk_ch = nk_all + ((long long)ch * num_v + h) * (64 * 128);

        // Stage P_ch into FP16 LDS (128 threads x 32 iters = 4096 elems).
        for (int idx = j; idx < 64 * 64; idx += 128) {
            p16[idx >> 6][idx & 63] = (_Float16)P_ch[idx];
        }
        __syncthreads();

        float w_reg[64];
        // 1. Solve (I + A) w = beta * (v - exp(g) * (nk . S_0)) and store w into FP16 LDS.
        // w_reg is runtime-indexed below and therefore lives in scratch; it
        // cannot move to pw_sh because the final state update reads w AFTER the
        // WMMA step overwrites pw_sh (attempt A1, 2026-12-18: refuted).
        for (int t = 0; t < 64; ++t) {
            if (t < len) {
                const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
                const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);
                const float dec_t = expf(g_sh[t]);
                const float* nk_t = nk_ch + t * 128;
                float pred = 0.0f;
                #pragma unroll
                for (int i = 0; i < 128; ++i) {
                    pred += nk_t[i] * s_reg[i];
                }
                float rhs = b_sh[t] * (vv - dec_t * pred);
                const float* A_row = A_ch + t * 64;
                for (int s = 0; s < t; ++s) {
                    rhs -= A_row[s] * w_reg[s];
                }
                w_reg[t] = rhs;
                w16[t][j] = (_Float16)rhs;
            } else {
                w_reg[t] = 0.0f;
                w16[t][j] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        // 2. Hardware WMMA12 for P[64,64] @ W[64,128] -> pw_sh[64,128] (32 16x16 tiles).
        // 4 wave32s cover 32 tiles (8 tiles per wave).
        for (int tile = wave; tile < 32; tile += 4) {
            const int tb = tile >> 3;  // 0..3 (row block of P)
            const int cb = tile & 7;   // 0..7 (col block of W)
            gdn_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int p_row = tb * 16 + l_rc;
            const int w_col = cb * 16 + l_rc;
            // P is lower-triangular: only kb <= tb has non-zeros.
            for (int kb = 0; kb <= tb; ++kb) {
                const int k_base = kb * 16 + l_hi * 8;
                const gdn_h8 a_p = *reinterpret_cast<const gdn_h8*>(&p16[p_row][k_base]);
                gdn_h8 b_w;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    b_w[v] = w16[k_base + v][w_col];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_p, b_w, acc);
            }
            const int out_col = cb * 16 + l_rc;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int out_row = tb * 16 + l_hi * 8 + v;
                pw_sh[out_row][out_col] = acc[v];
            }
        }
        __syncthreads();

        // 3. Combine exp(g_t) * (nq_t . S_0) + pw_sh[t][j], RMS norm + optional SiLU(z).
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            const float* nq_t = nq_ch + t * 128;
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                a += nq_t[i] * s_reg[i];
            }
            const float a_scaled = (a * dec_t + pw_sh[t][j]) * rstd_d;
            const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z) {
                g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
            }
            out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        }

        // 4. Update FP32 state S_end in registers.
        const float g_last = g_sh[len - 1];
        const float dec_end = expf(g_last);
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            s_reg[i] *= dec_end;
        }
        for (int t = 0; t < len; ++t) {
            const float wt = expf(g_last - g_sh[t]) * w_reg[t];
            const float* nk_t = nk_ch + t * 128;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                s_reg[i] += nk_t[i] * wt;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}
#endif

// Register-resident variant of grim_kda_gated_delta_rule_scan_v2 for head_dim == 128.
// Loads each thread's 128-element state row s_row[0..128] into VGPRs once before the
// token loop and writes it back once after, eliminating 3 * 128 * 4 B/thread/token of
// global memory traffic while preserving bit-exact F32 arithmetic order.
extern "C" __global__ void grim_kda_gated_delta_rule_scan_v3_reg128(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ alpha_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, int head_dim, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;

    __shared__ float s_nk[128];
    __shared__ float s_nq[128];
    __shared__ float s_red[32];

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    float* s_row = S + ((long long)h * 128 + j) * 128;
    const float rstd_d = rsqrtf(128.0f);
    const float dt_b = dt_bias[h];
    const float a_h = ssm_a[h];
    const float nw_j = norm_weight[j];
    const int kh_off = (h % num_k) * 128;

    float s_reg[128];
    #pragma unroll 8
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    for (int t = 0; t < seq_len; ++t) {
        const float* conv_tok = conv_out_seq + (long long)t * conv_dim;
        const float qq = kda_silu_dev(conv_tok[kh_off + j]);
        const float kk = kda_silu_dev(conv_tok[key_dim + kh_off + j]);
        const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);

        const float alpha_t = alpha_seq[(long long)t * num_v + h];
        const float beta_t = beta_seq[(long long)t * num_v + h];
        const float gate = kda_softplus_dev(alpha_t + dt_b) * a_h;
        const float beta_val = 1.0f / (1.0f + expf(-beta_t));
        const float decay = expf(gate);

        const float kden = sqrtf(kda_block_sum(kk * kk, s_red) + eps);
        const float qden = sqrtf(kda_block_sum(qq * qq, s_red) + eps);

        s_nk[j] = (kden > 0.0f) ? (kk / kden) : kk;
        s_nq[j] = (qden > 0.0f) ? (qq / qden) : qq;
        __syncthreads();

        float pred = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            pred += s_nk[i] * (decay * s_reg[i]);
        }
        const float delta = beta_val * (vv - pred);

        float a = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            const float s2 = decay * s_reg[i] + s_nk[i] * delta;
            s_reg[i] = s2;
            a += s_nq[i] * s2;
        }
        const float a_scaled = a * rstd_d;

        const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
        const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
        float g = 1.0f;
        if (has_z && z_seq) {
            const float zv = z_seq[(long long)t * value_dim + h * 128 + j];
            g = zv / (1.0f + expf(-zv));
        }
        out_seq[(long long)t * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        __syncthreads();
    }

    #pragma unroll 8
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}

extern "C" __global__ void grim_kda_gated_delta_rule_scan(
    const float* conv_out_seq,  // [seq_len, conv_dim]
    const float* alpha_seq,     // [seq_len, num_v]
    const float* beta_seq,      // [seq_len, num_v]
    const float* dt_bias,       // [num_v]
    const float* ssm_a,         // [num_v]
    const float* norm_weight,   // [head_dim]
    const float* z_seq,         // [seq_len, num_v * head_dim] optional
    float* S,                   // [num_v, head_dim, head_dim] persistent recurrent state
    float* out_seq,             // [seq_len, num_v * head_dim] output branch
    int seq_len, int num_v, int num_k, int head_dim, float eps, int has_z
) {
    // One thread per (value_head h, state_row j)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_v * head_dim;
    if (idx >= total) return;
    int h = idx / head_dim;
    int j = idx - h * head_dim;

    int key_dim = num_k * head_dim;
    int value_dim = num_v * head_dim;
    int conv_dim = 2 * key_dim + value_dim;

    float* s_row = S + ((long long)h * head_dim + j) * head_dim;

    for (int t = 0; t < seq_len; ++t) {
        const float* conv_tok = conv_out_seq + (long long)t * conv_dim;
        const float* q_raw = conv_tok + (h % num_k) * head_dim;
        const float* k_raw = conv_tok + key_dim + (h % num_k) * head_dim;
        const float* v_raw = conv_tok + 2 * key_dim + h * head_dim;

        float alpha_t = alpha_seq[t * num_v + h];
        float beta_t = beta_seq[t * num_v + h];

        float gate = kda_softplus_dev(alpha_t + dt_bias[h]) * ssm_a[h];
        float beta_val = 1.0f / (1.0f + expf(-beta_t));
        float decay = expf(gate);

        // GDN L2 norm on k and q
        float kss = 0.0f, qss = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            float kk = kda_silu_dev(k_raw[i]);
            float qq = kda_silu_dev(q_raw[i]);
            kss += kk * kk;
            qss += qq * qq;
        }
        float kden = sqrtf(kss + eps);
        float qden = sqrtf(qss + eps);

        // pred = sum_k k * (decay * S)
        float pred = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            float kk = (kden > 0.0f) ? kda_silu_dev(k_raw[i]) / kden : kda_silu_dev(k_raw[i]);
            pred += kk * (decay * s_row[i]);
        }
        float delta = beta_val * (kda_silu_dev(v_raw[j]) - pred);

        // S_new = decay * S + k * delta
        float a = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            float kk = (kden > 0.0f) ? kda_silu_dev(k_raw[i]) / kden : kda_silu_dev(k_raw[i]);
            float qq = (qden > 0.0f) ? kda_silu_dev(q_raw[i]) / qden : kda_silu_dev(q_raw[i]);
            float s = decay * s_row[i] + kk * delta;
            s_row[i] = s;
            a += qq * s;
        }
        float a_scaled = a * rsqrtf((float)head_dim);

        // Temporary accumulator stored directly into output row before head norm
        out_seq[t * value_dim + h * head_dim + j] = a_scaled;
    }

    // Wait for all rows of all heads to complete per token before head-norm reduction
    __syncthreads();

    // Normalization & gating across each head
    if (j == 0) {
        for (int t = 0; t < seq_len; ++t) {
            float* head_out = out_seq + t * value_dim + h * head_dim;
            float ss = 0.0f;
            for (int i = 0; i < head_dim; ++i) {
                float a = head_out[i];
                ss += a * a;
            }
            float inv_rms = 1.0f / sqrtf(ss / head_dim + eps);

            const float* z_tok = z_seq ? (z_seq + t * value_dim + h * head_dim) : nullptr;
            for (int i = 0; i < head_dim; ++i) {
                float g = 1.0f;
                if (has_z && z_tok) {
                    float zv = z_tok[i];
                    g = zv / (1.0f + expf(-zv));
                }
                head_out[i] = head_out[i] * inv_rms * norm_weight[i] * g;
            }
        }
    }
}
extern "C" __global__ void grim_mla_q_kv_norm_split(
    const float* q_raw, const float* kv_raw, const float* q_norm_w, const float* kv_norm_w,
    float* q_nope, float* q_rope, float* kv_nope, float* kv_rope,
    int qk_nope_dim, int qk_rope_dim, int v_dim, float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < qk_nope_dim) {
        // RMSNorm on q_nope
        float ss = 0.0f;
        for (int j = 0; j < qk_nope_dim; ++j) {
            float val = q_raw[j];
            ss += val * val;
        }
        float rms = sqrtf(ss / (float)qk_nope_dim + eps);
        q_nope[idx] = q_raw[idx] * q_norm_w[idx] / rms;
    } else if (idx < qk_nope_dim + qk_rope_dim) {
        int rope_i = idx - qk_nope_dim;
        q_rope[rope_i] = q_raw[idx];
    }

    if (idx < qk_nope_dim) {
        float ss = 0.0f;
        for (int j = 0; j < qk_nope_dim; ++j) {
            float val = kv_raw[j];
            ss += val * val;
        }
        float rms = sqrtf(ss / (float)qk_nope_dim + eps);
        kv_nope[idx] = kv_raw[idx] * kv_norm_w[idx] / rms;
    } else if (idx < qk_nope_dim + qk_rope_dim) {
        int rope_i = idx - qk_nope_dim;
        kv_rope[rope_i] = kv_raw[idx];
    }
}

// Reverse-mode autodiff for RMSNorm (salamander.md Phase 3 & G3): dx[i] = (w[i] / rms) * g[i] - x[i] *
// (sum_j g[j] * w[j] * x[j]) / (hidden_dim * rms^3) dw[i] = sum_rows g[row, i] * (x[row, i] / rms)
extern "C" __global__ void __launch_bounds__(256)
grim_rmsnorm_backward(const float* __restrict__ x, const float* __restrict__ w,
                      const float* __restrict__ out_grad, float* __restrict__ dx,
                      int row_len, float eps, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    const float* g_row = out_grad + (size_t)warp_id * row_len;
    float* dx_row = dx + (size_t)warp_id * row_len;
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;

    float ss = 0.0f;
    float sum_g_w_x = 0.0f;
    for (int col = lane; col < row_len; col += 32) {
        float xv = x_row[col];
        float gv = g_row[col];
        float wv = w[col];
        ss += xv * xv;
        sum_g_w_x += gv * wv * xv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(shfl_mask, ss, off);
        sum_g_w_x += __shfl_xor_sync(shfl_mask, sum_g_w_x, off);
    }
    float rms = sqrtf(ss / (float)row_len + eps);
    float rms_inv = 1.0f / rms;
    float scale_sub = (sum_g_w_x / (float)row_len) * (rms_inv * rms_inv * rms_inv);

    for (int col = lane; col < row_len; col += 32) {
        dx_row[col] = (w[col] * rms_inv) * g_row[col] - x_row[col] * scale_sub;
    }
}

// Reverse-mode autodiff for Rotary Position Embedding (RoPE) (salamander.md Phase 3 & G3): Orthogonal rotation matrix backward is R(-theta).
// dx0 = g0 * cos + g1 * sin dx1 = -g0 * sin +.
extern "C" __global__ void __launch_bounds__(256)
grim_rope_backward(const float* __restrict__ out_grad, const float* __restrict__ cos_tab,
                   const float* __restrict__ sin_tab, float* __restrict__ dx,
                   int half_dim, int total_tokens) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int head_dim = half_dim * 2;
    int total_pairs = (total_tokens * head_dim) / 2;
    if (idx >= total_pairs) return;

    int t = idx / half_dim;
    int i = idx % half_dim;
    int offset = t * head_dim;

    float g0 = out_grad[offset + i];
    float g1 = out_grad[offset + half_dim + i];
    float c = cos_tab[i];
    float s = sin_tab[i];

    dx[offset + i] = g0 * c + g1 * s;
    dx[offset + half_dim + i] = -g0 * s + g1 * c;
}

// Reverse-mode autodiff for Softmax (salamander.md Phase 3 & G3):
// dx_i = s_i * (g_i - sum_j g_j * s_j)
extern "C" __global__ void __launch_bounds__(256)
grim_softmax_backward(const float* __restrict__ out_grad, const float* __restrict__ s_out,
                      float* __restrict__ dx, int row_len, int total) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* g_row = out_grad + (size_t)warp_id * row_len;
    const float* s_row = s_out + (size_t)warp_id * row_len;
    float* dx_row = dx + (size_t)warp_id * row_len;
    const unsigned long long shfl_mask = 0xffffffffffffffffULL;

    float sum_g_s = 0.0f;
    for (int col = lane; col < row_len; col += 32) {
        sum_g_s += g_row[col] * s_row[col];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g_s += __shfl_xor_sync(shfl_mask, sum_g_s, off);
    }
    for (int col = lane; col < row_len; col += 32) {
        dx_row[col] = s_row[col] * (g_row[col] - sum_g_s);
    }
}

// Reverse-mode autodiff for token-embedding lookup (salamander.md P3, the 4th fused backward kernel): dweight[token_ids[t], :] += out_grad[t, :].
// Two kernels: a plain zero-fill of the [vocab, hidden] gradient buffer, then a grid-strided atomic.
extern "C" __global__ void __launch_bounds__(256)
grim_zero_f32(float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = 0.0f;
}

extern "C" __global__ void __launch_bounds__(256)
grim_embedding_backward(const float* __restrict__ out_grad,
                        const unsigned int* __restrict__ token_ids,
                        float* __restrict__ dweight,
                        int num_tokens, int hidden_dim, int vocab_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * hidden_dim;
    if (idx >= total) return;
    int t = idx / hidden_dim;
    int d = idx - t * hidden_dim;
    unsigned int tok = token_ids[t];
    if (tok >= (unsigned int)vocab_size) return; // mirror CPU bounds check
    atomicAdd(&dweight[(size_t)tok * hidden_dim + d], out_grad[idx]);
}
// ─── Xing4.0 MHC graph-step kernels (seq = 1, decode-graph capture-safe) ───
// All gate vectors are read from DEVICE memory (written by grim_mhc_gates in
// the same captured stream), so no host round-trip and no frozen scalars.

// collapse = Σ_h pre[h] * streams[h*hidden + d]. pre is the [hc, seq] gate at
// token 0 → pre[h].
extern "C" __global__ void grim_hc_collapse_step(
    const float* __restrict__ streams, // [hc * hidden]
    const float* __restrict__ pre,     // [hc]
    float* __restrict__ out,           // [hidden]
    int hc, int hidden) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float acc = 0.0f;
    for (int h = 0; h < hc; ++h) acc += pre[h] * streams[h * hidden + d];
    out[d] = acc;
}

// Uniform stream mean for the model head: out[d] = (1/hc) Σ_h streams[h*hidden+d].
extern "C" __global__ void grim_hc_mean_step(
    const float* __restrict__ streams, // [hc * hidden]
    float* __restrict__ out,           // [hidden]
    int hc, int hidden) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float acc = 0.0f;
    for (int h = 0; h < hc; ++h) acc += streams[h * hidden + d];
    out[d] = acc / (float)hc;
}

// Write-back at seq=1: out[h*hidden+d] = post[h]*y[d] + Σ_i comb[h*hc+i]*streams[i*hidden+d].
// comb is the [hc*hc, seq] token-last gate at token 0, k = dst*hc + src — the
// same order the host write_back reads (comb_row reads h*hc + i).
extern "C" __global__ void grim_hc_write_back_step(
    const float* __restrict__ y,       // [hidden]
    const float* __restrict__ post,    // [hc]
    const float* __restrict__ comb,    // [hc*hc]
    const float* __restrict__ streams, // [hc*hidden]
    float* __restrict__ out,           // [hc*hidden]
    int hc, int hidden) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hc * hidden) return;
    const int h = idx / hidden;
    const int d = idx % hidden;
    float acc = post[h] * y[d];
    for (int i = 0; i < hc; ++i) acc += comb[h * hc + i] * streams[i * hidden + d];
    out[idx] = acc;
}

// Split q_full [nh * (nope + rope_d)] into the per-head q_nope [nh*nope] and
// q_pe [nh*rope_d] planes the rope and absorb kernels consume.
extern "C" __global__ void grim_xing_q_split(
    const float* __restrict__ q_full,
    float* __restrict__ q_nope,
    float* __restrict__ q_pe,
    int nh, int nope, int rope_d) {
    const int stride = nope + rope_d;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nh * stride) return;
    const int h = idx / stride;
    const int c = idx % stride;
    const float v = q_full[idx];
    if (c < nope) q_nope[h * nope + c] = v;
    else q_pe[h * rope_d + (c - nope)] = v;
}

// Pack the latent KV row: out[0..rank] = c_kv, out[rank..rank+rope_d] = k_pe.
extern "C" __global__ void grim_xing_pack_latent(
    const float* __restrict__ c_kv,   // [rank]
    const float* __restrict__ k_pe,   // [rope_d]
    float* __restrict__ out,          // [rank + rope_d]
    int rank, int rope_d) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rank + rope_d) return;
    out[idx] = (idx < rank) ? c_kv[idx] : k_pe[idx - rank];
}

// Per-head latent absorb: q_abs[h*rank + r] = Σ_d q_nope[h*nope + d] * w_uk[(h*rank + r)*nope + d].
// w_uk is the F32 device cache of the dequantized W_UK banks ([nh*rank, nope]).
extern "C" __global__ void grim_xing_q_absorb(
    const float* __restrict__ q_nope, // [nh * nope]
    const float* __restrict__ w_uk,   // [nh * rank, nope]
    float* __restrict__ q_abs,        // [nh * rank]
    int nh, int rank, int nope) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nh * rank) return;
    const int h = idx / rank;
    const int r = idx % rank;
    const float* w = w_uk + ((size_t)h * rank + r) * nope;
    const float* q = q_nope + (size_t)h * nope;
    float acc = 0.0f;
    for (int d = 0; d < nope; ++d) acc += q[d] * w[d];
    q_abs[idx] = acc;
}

#if defined(__gfx1200__) || defined(__gfx1201__)
typedef _Float16 gdn_half8 __attribute__((ext_vector_type(8)));
typedef float gdn_float8 __attribute__((ext_vector_type(8)));

// Phase 1B: Chunked GDN prefill scan (C=32 WY recurrence + RDNA4 WMMA).
// Keeps persistent state S[128][128] in F32 VGPRs across chunks (zero F32 drift),
// and executes S_0 @ W^T, S_0 @ Q_scaled^T, and S += delta_scaled @ K via WMMA.
extern "C" __global__ void grim_kda_gated_delta_rule_scan_v4_wy32(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ alpha_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, int head_dim, float eps, int has_z)
{
    constexpr int C = 32;
    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 (4 waves)
    const int wave = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const int kh_off = (h % num_k) * 128;
    const float rstd_d = rsqrtf(128.0f);
    const float dt_b = dt_bias[h];
    const float a_h = ssm_a[h];
    const float nw_tid = norm_weight[tid];

    // LDS: 60.4 KB total (<= 64 KB)
    __shared__ _Float16 s_S[128][128];     // 32 KB: F16 view of S_0 for WMMA
    __shared__ _Float16 s_K[C][128];       // 8 KB: normalized K[t][i]
    __shared__ _Float16 s_Q[C][128];       // 8 KB: Q_scaled[t][i] (reused as delta_scaled[j][t] / K_t)
    __shared__ _Float16 s_W[C][128];       // 8 KB: WY W[t][i] (reused as K_t[i][t] for state update)
    __shared__ float s_L[C][C];            // 4 KB: lower-tri WY L[t][s] and QK[t][s]
    __shared__ float s_G[C];               // cumulative log-decay
    __shared__ float s_beta[C];
    __shared__ float s_red[32];

    // Load persistent F32 state S[h][128][128] into VGPRs in WMMA C-fragment layout:
    // wave owns rows j in [wave*32 .. wave*32 + 31], split into 2 m_tiles of 16 rows x 8 n_tiles of 16 cols.
    gdn_float8 s_acc[2][8];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int row_base = wave * 32 + mt * 16 + lane_h * 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col = nt * 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_acc[mt][nt][r] = S[((long long)h * 128 + (row_base + r)) * 128 + col];
            }
        }
    }

    for (int t0 = 0; t0 < seq_len; t0 += C) {
        const int c_len = (t0 + C <= seq_len) ? C : (seq_len - t0);

        // 1. Load & normalize K, Q, V, beta, G for all c_len tokens in chunk.
        //    Also keep v_col[t] and raw k_col[t]/q_col[t] in registers for thread `tid`.
        float v_col[C];
        float k_col[C];
        float q_col[C];
        float g_acc = 0.0f;
        for (int t = 0; t < c_len; ++t) {
            const int gt = t0 + t;
            const float* conv_tok = conv_out_seq + (long long)gt * conv_dim;
            const float qq = kda_silu_dev(conv_tok[kh_off + tid]);
            const float kk = kda_silu_dev(conv_tok[key_dim + kh_off + tid]);
            const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + tid]);

            const float kden = sqrtf(kda_block_sum(kk * kk, s_red) + eps);
            const float qden = sqrtf(kda_block_sum(qq * qq, s_red) + eps);
            const float nk = (kden > 0.0f) ? (kk / kden) : kk;
            const float nq = (qden > 0.0f) ? (qq / qden) : qq;

            k_col[t] = nk;
            q_col[t] = nq;
            v_col[t] = vv;
            s_K[t][tid] = (_Float16)nk;

            if (tid == 0) {
                const float alpha_t = alpha_seq[(long long)gt * num_v + h];
                const float beta_t = beta_seq[(long long)gt * num_v + h];
                const float gate = kda_softplus_dev(alpha_t + dt_b) * a_h;
                g_acc += gate;
                s_G[t] = g_acc;
                s_beta[t] = 1.0f / (1.0f + expf(-beta_t));
            }
            __syncthreads();
        }
        // Zero-pad unused rows of s_K if partial tail chunk
        for (int t = c_len; t < C; ++t) {
            s_K[t][tid] = (_Float16)0.0f;
            if (tid == 0) { s_G[t] = g_acc; s_beta[t] = 0.0f; }
        }
        __syncthreads();

        // Write Q_scaled[t][tid] = exp(G[t]) * q_col[t] into s_Q
        for (int t = 0; t < c_len; ++t) {
            s_Q[t][tid] = (_Float16)(expf(s_G[t]) * q_col[t]);
        }
        for (int t = c_len; t < C; ++t) {
            s_Q[t][tid] = (_Float16)0.0f;
        }

        // 2. Compute strictly lower-triangular WY matrix L[t][s] = beta[t] * exp(G[t] - G[s]) * (k_t . k_s)
        //    using WMMA: K @ K^T (32x128 @ 128x32 -> 4 16x16 tiles, 1 tile per wave!).
        __syncthreads();
        {
            const int mt = wave >> 1; // 0 or 1
            const int nt = wave & 1;  // 0 or 1
            gdn_float8 kk_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                gdn_half8 va = *reinterpret_cast<const gdn_half8*>(&s_K[mt * 16 + lane_r][kt * 16 + lane_h * 8]);
                gdn_half8 vb = *reinterpret_cast<const gdn_half8*>(&s_K[nt * 16 + lane_r][kt * 16 + lane_h * 8]);
                kk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, kk_acc);
            }
            const int col = nt * 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = mt * 16 + lane_h * 8 + r;
                if (row < c_len && col < row) {
                    s_L[row][col] = s_beta[row] * expf(s_G[row] - s_G[col]) * kk_acc[r];
                } else {
                    s_L[row][col] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 3. Forward substitution for W[t][tid] and U[t][tid] in registers (ZERO barriers!)
        float u_col[C];
        for (int t = 0; t < c_len; ++t) {
            float wt = s_beta[t] * expf(s_G[t]) * k_col[t];
            float ut = s_beta[t] * v_col[t];
            for (int s = 0; s < t; ++s) {
                const float lts = s_L[t][s];
                wt -= lts * (float)s_W[s][tid];
                ut -= lts * u_col[s];
            }
            s_W[t][tid] = (_Float16)wt;
            u_col[t] = ut;
        }
        for (int t = c_len; t < C; ++t) {
            s_W[t][tid] = (_Float16)0.0f;
            u_col[t] = 0.0f;
        }

        // Write F32 s_acc -> F16 s_S[128][128] once per chunk
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int row_base = wave * 32 + mt * 16 + lane_h * 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col = nt * 16 + lane_r;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    s_S[row_base + r][col] = (_Float16)s_acc[mt][nt][r];
                }
            }
        }
        __syncthreads();

        // 4. Inter-chunk WMMA:
        //    SW = S_0 @ W^T ([128, 128] @ [128, 32] -> [128, 32])
        //    SQ = S_0 @ Q_scaled^T ([128, 128] @ [128, 32] -> [128, 32])
        gdn_float8 sw_acc[2][2];
        gdn_float8 sq_acc[2][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sw_acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                sq_acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            gdn_half8 vw0 = *reinterpret_cast<const gdn_half8*>(&s_W[lane_r][kt * 16 + lane_h * 8]);
            gdn_half8 vw1 = *reinterpret_cast<const gdn_half8*>(&s_W[16 + lane_r][kt * 16 + lane_h * 8]);
            gdn_half8 vq0 = *reinterpret_cast<const gdn_half8*>(&s_Q[lane_r][kt * 16 + lane_h * 8]);
            gdn_half8 vq1 = *reinterpret_cast<const gdn_half8*>(&s_Q[16 + lane_r][kt * 16 + lane_h * 8]);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                gdn_half8 vs = *reinterpret_cast<const gdn_half8*>(&s_S[wave * 32 + mt * 16 + lane_r][kt * 16 + lane_h * 8]);
                sw_acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vs, vw0, sw_acc[mt][0]);
                sw_acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vs, vw1, sw_acc[mt][1]);
                sq_acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vs, vq0, sq_acc[mt][0]);
                sq_acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vs, vq1, sq_acc[mt][1]);
            }
        }
        __syncthreads();

        // Store SW into s_W[t][j] and SQ into s_Q[t][j] so thread `tid` can read row `tid` across t=0..c_len-1
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int row_base = wave * 32 + mt * 16 + lane_h * 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int t_col = nt * 16 + lane_r;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    s_W[t_col][row_base + r] = (_Float16)sw_acc[mt][nt][r];
                    s_Q[t_col][row_base + r] = (_Float16)sq_acc[mt][nt][r];
                }
            }
        }
        // Compute causal QK^T into s_L[t][s] = exp(G[t] - G[s]) * (q_t . k_s) for s <= t.
        // First store unscaled q_col into s_S[t][tid] (rows 0..31 of s_S are free now!).
        for (int t = 0; t < c_len; ++t) {
            s_S[t][tid] = (_Float16)q_col[t];
        }
        for (int t = c_len; t < C; ++t) {
            s_S[t][tid] = (_Float16)0.0f;
        }
        __syncthreads();
        {
            const int mt = wave >> 1;
            const int nt = wave & 1;
            gdn_float8 qk_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                gdn_half8 va = *reinterpret_cast<const gdn_half8*>(&s_S[mt * 16 + lane_r][kt * 16 + lane_h * 8]);
                gdn_half8 vb = *reinterpret_cast<const gdn_half8*>(&s_K[nt * 16 + lane_r][kt * 16 + lane_h * 8]);
                qk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, qk_acc);
            }
            const int col = nt * 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = mt * 16 + lane_h * 8 + r;
                if (row < c_len && col <= row) {
                    s_L[row][col] = expf(s_G[row] - s_G[col]) * qk_acc[r];
                } else {
                    s_L[row][col] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 5. Compute delta[t][tid] = u_col[t] - SW[t][tid], O = SQ + delta @ QK^T, RMSNorm + SiLU(z) -> out_seq
        float delta_col[C];
        for (int t = 0; t < c_len; ++t) {
            delta_col[t] = u_col[t] - (float)s_W[t][tid];
        }
        for (int t = 0; t < c_len; ++t) {
            float o_val = (float)s_Q[t][tid];
            for (int s = 0; s <= t; ++s) {
                o_val += delta_col[s] * s_L[t][s];
            }
            const float a_scaled = o_val * rstd_d;
            const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z && z_seq) {
                const float zv = z_seq[(long long)(t0 + t) * value_dim + h * 128 + tid];
                g = zv / (1.0f + expf(-zv));
            }
            out_seq[(long long)(t0 + t) * value_dim + h * 128 + tid] = a_scaled * inv_rms * nw_tid * g;
            __syncthreads();
        }

        // 6. Update persistent F32 state S:
        //    S_new = exp(G[c_len - 1]) * S_0 + delta_scaled @ K
        //    Pack delta_scaled[j][t] into s_S[j][t] (cols 0..31) and K_t[i][t] into s_S[i][32+t] (cols 32..63)!
        const float g_last = s_G[c_len - 1];
        const float chunk_decay = expf(g_last);
        for (int t = 0; t < c_len; ++t) {
            s_S[tid][t] = (_Float16)(expf(g_last - s_G[t]) * delta_col[t]);
            s_S[tid][32 + t] = (_Float16)k_col[t];
        }
        for (int t = c_len; t < C; ++t) {
            s_S[tid][t] = (_Float16)0.0f;
            s_S[tid][32 + t] = (_Float16)0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    s_acc[mt][nt][r] *= chunk_decay;
                }
            }
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            gdn_half8 vd0 = *reinterpret_cast<const gdn_half8*>(&s_S[wave * 32 + lane_r][kt * 16 + lane_h * 8]);
            gdn_half8 vd1 = *reinterpret_cast<const gdn_half8*>(&s_S[wave * 32 + 16 + lane_r][kt * 16 + lane_h * 8]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                gdn_half8 vk = *reinterpret_cast<const gdn_half8*>(&s_S[nt * 16 + lane_r][32 + kt * 16 + lane_h * 8]);
                s_acc[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vd0, vk, s_acc[0][nt]);
                s_acc[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vd1, vk, s_acc[1][nt]);
            }
        }
        __syncthreads();
    }

    // Write back persistent F32 state S[h][128][128]
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int row_base = wave * 32 + mt * 16 + lane_h * 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col = nt * 16 + lane_r;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                S[((long long)h * 128 + (row_base + r)) * 128 + col] = s_acc[mt][nt][r];
            }
        }
    }
}
// WI-2c (PLAN-qwen35-decode-ttft): one-launch verify window.
//
// Runs the DECODE kernel's own two cores token-serial inside a single dispatch,
// so an M-token verify window is BIT-IDENTICAL to M sequential decode steps
// instead of merely close. The scan path differs from the step path by ~5e-7
// (last bit only), which is enough to flip a greedy argmax a few tokens into a
// generation -- the red MTP lossless gate.
//
// Bit-identity argument: grid = num_v and block = head_dim put exactly one value
// head in each block, so acc[h*head_dim + j] is written by that block and read by
// that block's thread 0 -- a block-local barrier is sufficient, and every thread
// runs byte-for-byte the same arithmetic in the same order as the two separate
// kernels did.
extern "C" __global__ void grim_kda_step_window(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ alpha_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ acc,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, int head_dim, float eps, int has_z,
    // Optional per-row commit-plane rows (null = not recorded).
    float* __restrict__ nk_win,
    float* __restrict__ v_win,
    float* __restrict__ decay_win,
    float* __restrict__ beta_win
)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int idx = h * head_dim + j;
    const int key_dim = num_k * head_dim;
    const int value_dim = num_v * head_dim;
    const int conv_dim = 2 * key_dim + value_dim;

    for (int t = 0; t < seq_len; ++t) {
        kda_delta_rule_batched_dev(
            conv_out_seq + (long long)t * conv_dim,
            alpha_seq + (long long)t * num_v,
            beta_seq + (long long)t * num_v,
            dt_bias, ssm_a, S, acc,
            idx, num_v, num_k, head_dim, eps,
            nullptr,
            nk_win ? nk_win + (long long)t * num_k * head_dim : nullptr,
            v_win ? v_win + (long long)t * num_v * head_dim : nullptr,
            decay_win ? decay_win + (long long)t * num_v : nullptr,
            beta_win ? beta_win + (long long)t * num_v : nullptr);
        __syncthreads();
        if (j == 0) {
            kda_head_norm_gate_dev(
                acc, norm_weight,
                has_z ? (z_seq + (long long)t * value_dim) : z_seq,
                out_seq + (long long)t * value_dim,
                h, num_v, head_dim, eps, has_z);
        }
        __syncthreads();
    }
}
// Raw-output variant of grim_kda_step_window for the Qwen4 MTP verify window:
// same token-serial loop (bit-identical to that many sequential decode steps by
// the same one-head-per-block argument), but it writes each row's RAW acc (the
// caller applies its own head norm + gate) and copies the row-0 S snapshot into
// S_out at t == 0 (the base row of a verify window is always committed). S is
// always updated in place - the core is called with S_out = null - so the live
// state never goes stale and S_out is a pure read-only snapshot.
extern "C" __global__ void grim_kda_step_window_raw(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ alpha_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ S,
    float* __restrict__ acc_seq,
    float* __restrict__ S_out,
    int seq_len, int num_v, int num_k, int head_dim, float eps)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int idx = h * head_dim + j;
    const int key_dim = num_k * head_dim;
    const int value_dim = num_v * head_dim;
    const int conv_dim = 2 * key_dim + value_dim;

    for (int t = 0; t < seq_len; ++t) {
        kda_delta_rule_batched_dev(
            conv_out_seq + (long long)t * conv_dim,
            alpha_seq + (long long)t * num_v,
            beta_seq + (long long)t * num_v,
            dt_bias, ssm_a, S, acc_seq + (long long)t * value_dim,
            idx, num_v, num_k, head_dim, eps,
            nullptr, nullptr, nullptr, nullptr, nullptr);
        __syncthreads();
        if (t == 0 && S_out) {
            // This thread owns S row idx (updated in place just above): a
            // straight copy is bit-identical to the live row.
            const long long row = (long long)idx * head_dim;
            for (int i = 0; i < head_dim; ++i) S_out[row + i] = S[row + i];
        }
    }
}
#endif
// Fused GDN window with a COLLECTIVE head norm+gate. Same delta-rule core and
// same norm+gate formula as grim_kda_step_window, but the norm reduction runs
// across the head's head_dim threads (one element per thread, one shared
// stage) instead of serially on thread 0 of each head. The reduction order
// therefore differs from grim_kda_head_norm_gate_dev's serial loop.
extern "C" __global__ void grim_kda_step_window_v2(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ alpha_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ acc,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, int head_dim, float eps, int has_z,
    float* __restrict__ nk_win,
    float* __restrict__ v_win,
    float* __restrict__ decay_win,
    float* __restrict__ beta_win
)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int idx = h * head_dim + j;
    const int key_dim = num_k * head_dim;
    const int value_dim = num_v * head_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const int nw = blockDim.x >> 5;
    __shared__ float s_ss[8];

    for (int t = 0; t < seq_len; ++t) {
        kda_delta_rule_batched_dev(
            conv_out_seq + (long long)t * conv_dim,
            alpha_seq + (long long)t * num_v,
            beta_seq + (long long)t * num_v,
            dt_bias, ssm_a, S, acc,
            idx, num_v, num_k, head_dim, eps,
            nullptr,
            nk_win ? nk_win + (long long)t * num_k * head_dim : nullptr,
            v_win ? v_win + (long long)t * num_v * head_dim : nullptr,
            decay_win ? decay_win + (long long)t * num_v : nullptr,
            beta_win ? beta_win + (long long)t * num_v : nullptr);
        __syncthreads();
        const float* acc_h = acc + (size_t)h * head_dim;
        float* out_h = out_seq + (long long)t * value_dim + (size_t)h * head_dim;
        const float a = acc_h[j];
        float ss = a * a;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
        if ((j & 31) == 0) s_ss[j >> 5] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < nw; ++w) tot += s_ss[w];
        const float inv_rms = 1.0f / sqrtf(tot / head_dim + eps);
        float g = 1.0f;
        if (has_z) {
            const float zv = z_seq[(long long)t * value_dim + (size_t)h * head_dim + j];
            g = zv / (1.0f + expf(-zv));
        }
        out_h[j] = a * inv_rms * norm_weight[j] * g;
        __syncthreads();
    }
}

"#;

/// CH=32 copies of the v5 chunked GDN prefill kernels, selected by
/// `GRIM_GDN_CH=32` on the RDNA4 WMMA12 path (see `gdn_chunk_len` in
/// `device::device_recurrent`).
///
/// The CH=64 kernels in [`OTHER_KERNEL_SOURCE`] are hand-written and stay
/// byte-identical; these are stamped from one template so the only
/// differences from their CH=64 siblings are the chunk length and every
/// dimension derived from it:
///
/// * chunk rows 64 -> 32: LDS array extents, loop bounds, `base_t` stride,
///   the cumsum block width;
/// * per-chunk strides `A/P 64*64 -> 32*32`, `nq/nk 64*128 -> 32*128`;
/// * WMMA tile grid `kkt` 4x4 -> 2x2, `fwd` 4x8 -> 2x8.
///
/// The arithmetic (SiLU/RMS norm, decayed Gram, WY solve, state update) is
/// copied verbatim from the CH=64 kernels - never re-derived.
pub fn gdn_chunk32_kernel_source() -> String {
    instantiate_gdn_chunk_template(32)
}

/// CH=16 copies of the same kernels, selected by `GRIM_GDN_CH=16` on the
/// RDNA4 WMMA12 path. The CH=16 stamp is a separate translation-unit-level
/// set of entry points (`grim_gdn_chunk16_*`, `gdn16_*` typedefs), so it can
/// be linked alongside the CH=32 and CH=64 kernels without shadowing either.
///
/// At `ch = 16` the Gram matrices are exactly one 16x16 WMMA tile
/// (`kkt` grid 1x1) and `P[16,16] @ W[16,128]` is `fwd` 1x8 tiles.
pub fn gdn_chunk16_kernel_source() -> String {
    instantiate_gdn_chunk_template(16)
}

/// Stamps the chunked-GDN template for `ch` tokens per chunk.
///
/// `ch` must be a power of two and a multiple of the 16-wide WMMA tile.
/// `ch = 32` and `ch = 16` are instantiated; CH=64 remains the hand-written
/// default in [`OTHER_KERNEL_SOURCE`].
fn instantiate_gdn_chunk_template(ch: usize) -> String {
    assert!(
        ch.is_power_of_two() && ch % 16 == 0,
        "chunk length must be a power of two and a multiple of 16, got {ch}"
    );
    let ch2 = ch * ch;
    let log2 = ch.trailing_zeros();
    let mask = ch - 1;
    // 16x16 WMMA tiles along one side of the CHxCH Gram matrices.
    let side = ch / 16;
    let kkt_tiles = side * side;
    let kkt_tb_shift = side.trailing_zeros();
    let kkt_sb_mask = side - 1;
    // P[CH,CH] @ W[CH,128]: side row blocks x 8 column blocks.
    let fwd_tiles = side * 8;
    // Prose for the header comment: 32 is half of 64, 16 a quarter of it.
    let chunk_frac = match ch {
        32 => "half",
        16 => "a quarter of",
        _ => "a fraction of",
    };
    // Static LDS of the fwd kernel: p16 + w16 + pw_sh + 384 B of g/b/s_red.
    let lds_bytes = ch2 * 2 + ch * 128 * 2 + ch * 128 * 4 + 384;
    let lds_bytes = {
        let digits = lds_bytes.to_string();
        let mut grouped = String::new();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i) % 3 == 0 {
                grouped.push(',');
            }
            grouped.push(c);
        }
        grouped
    };

    // C source with at-sign-delimited holes. Token substitution (not
    // `format!`) keeps the C braces readable; every hole must be filled
    // (unit-tested).
    const TEMPLATE: &str = r##"
// ============================================================================
// CH=@CHUNK@ copies of the v5 chunked GDN prefill kernels (GRIM_GDN_CH=@CHUNK@).
// Stamped from one template by `gdn_chunk@CHUNK@_kernel_source()`: same math as
// the CH=64 kernels, @CHUNK_FRAC@ the chunk. Only the RDNA4 WMMA12 variants exist;
// the dispatcher falls back to CH=64 when WMMA12 is not selected.
// ============================================================================

extern "C" __global__ void grim_gdn_chunk@TAG@_prep_cumsum(
    const float* __restrict__ alpha_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gcum_out,
    float* __restrict__ beta_out,
    int seq_len, int num_v)
{
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int lt = threadIdx.x; // 0..@CHUNK@-1
    const int t = ch * @CHUNK@ + lt;

    __shared__ float sh[@CHUNK@];
    float g = 0.0f;
    float b = 0.0f;
    if (t < seq_len) {
        const long long idx = (long long)t * num_v + h;
        g = kda_softplus_dev(alpha_seq[idx] + dt_bias[h]) * ssm_a[h];
        b = 1.0f / (1.0f + expf(-beta_seq[idx]));
        beta_out[idx] = b;
    }
    sh[lt] = g;
    __syncthreads();

    #pragma unroll
    for (int off = 1; off < @CHUNK@; off <<= 1) {
        const float add = (lt >= off) ? sh[lt - off] : 0.0f;
        __syncthreads();
        sh[lt] += add;
        __syncthreads();
    }
    if (t < seq_len) {
        gcum_out[(long long)t * num_v + h] = sh[lt];
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
typedef _Float16 gdn@TAG@_h8 __attribute__((ext_vector_type(8)));
typedef float    gdn@TAG@_f8 __attribute__((ext_vector_type(8)));

// CH=@CHUNK@ WMMA12 variant of `grim_gdn_chunk64_kkt_wmma12`: normalized Q/K in
// FP16 LDS ([@CHUNK@][128] each) and the @KKT_TILES@ 16x16 tiles covering the
// @CHUNK@x@CHUNK@ Gram matrices A and P on hardware WMMA12.
extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk@TAG@_kkt_wmma12(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    float* __restrict__ A_out,
    float* __restrict__ P_out,
    float* __restrict__ nq_out,
    float* __restrict__ nk_out,
    int seq_len, int num_v, int num_k, float eps)
{
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int j = threadIdx.x; // 0..127
    const int base_t = ch * @CHUNK@;
    const int len = (seq_len - base_t < @CHUNK@) ? (seq_len - base_t) : @CHUNK@;
    if (len <= 0) return;

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const int kh_off = (h % num_k) * 128;

    __shared__ float s_red[32];
    __shared__ _Float16 ks16[@CHUNK@][128];
    __shared__ _Float16 qs16[@CHUNK@][128];
    __shared__ float g_sh[@CHUNK@];
    __shared__ float b_sh[@CHUNK@];

    if (j < len) {
        const long long idx = (long long)(base_t + j) * num_v + h;
        g_sh[j] = gcum_seq[idx];
        b_sh[j] = beta_sig_seq[idx];
    } else if (j < @CHUNK@) {
        g_sh[j] = 0.0f;
        b_sh[j] = 0.0f;
    }
    __syncthreads();

    const long long ch_woff = ((long long)ch * num_v + h) * (@CHUNK@ * 128);
    for (int lt = 0; lt < @CHUNK@; ++lt) {
        if (lt < len) {
            const float* conv_tok = conv_out_seq + (long long)(base_t + lt) * conv_dim;
            const float qq = kda_silu_dev(conv_tok[kh_off + j]);
            const float kk = kda_silu_dev(conv_tok[key_dim + kh_off + j]);
            const float qden = sqrtf(kda_block_sum(qq * qq, s_red) + eps);
            const float kden = sqrtf(kda_block_sum(kk * kk, s_red) + eps);
            const float nq = (qden > 0.0f) ? (qq / qden) : qq;
            const float nk = (kden > 0.0f) ? (kk / kden) : kk;
            qs16[lt][j] = (_Float16)nq;
            ks16[lt][j] = (_Float16)nk;
            const long long woff = ch_woff + lt * 128 + j;
            nq_out[woff] = nq;
            nk_out[woff] = nk;
        } else {
            qs16[lt][j] = (_Float16)0.0f;
            ks16[lt][j] = (_Float16)0.0f;
        }
    }
    __syncthreads();

    float* A_ch = A_out + ((long long)ch * num_v + h) * (@CHUNK2@);
    float* P_ch = P_out + ((long long)ch * num_v + h) * (@CHUNK2@);

    // 4 wave32s iterate over all @KKT_TILES@ 16x16 tiles (tb, sb).
    const int wave = j >> 5;
    const int lane = j & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4; // 0 or 1

    for (int tile = wave; tile < @KKT_TILES@; tile += 4) {
        const int tb = tile >> @KKT_TB_SHIFT@;
        const int sb = tile & @KKT_SB_MASK@;
        if (sb > tb) {
            // Upper-triangular tile: zero out.
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int row = tb * 16 + l_hi * 8 + v;
                const int col = sb * 16 + l_rc;
                const int idx = row * @CHUNK@ + col;
                P_ch[idx] = 0.0f;
                A_ch[idx] = 0.0f;
            }
            continue;
        }

        gdn@TAG@_f8 acc_p = {0, 0, 0, 0, 0, 0, 0, 0};
        gdn@TAG@_f8 acc_a = {0, 0, 0, 0, 0, 0, 0, 0};
        const int row_in = tb * 16 + l_rc;
        const int col_in = sb * 16 + l_rc;

        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int k_off = kb * 16 + l_hi * 8;
            const gdn32_h8 a_q = *reinterpret_cast<const gdn32_h8*>(&qs16[row_in][k_off]);
            const gdn32_h8 a_k = *reinterpret_cast<const gdn32_h8*>(&ks16[row_in][k_off]);
            const gdn32_h8 b_k = *reinterpret_cast<const gdn32_h8*>(&ks16[col_in][k_off]);
            acc_p = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_q, b_k, acc_p);
            acc_a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k, b_k, acc_a);
        }

        const int col = sb * 16 + l_rc;
        const float g_col = g_sh[col];
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = tb * 16 + l_hi * 8 + v;
            const int idx = row * @CHUNK@ + col;
            if (row < len && col <= row) {
                const float dec = expf(g_sh[row] - g_col);
                P_ch[idx] = dec * acc_p[v];
                A_ch[idx] = (col < row) ? (b_sh[row] * dec * acc_a[v]) : 0.0f;
            } else {
                P_ch[idx] = 0.0f;
                A_ch[idx] = 0.0f;
            }
        }
    }
}

// CH=@CHUNK@ WMMA12 variant of `grim_gdn_chunk64_fwd_wmma12`: the intra-chunk
// P[@CHUNK@,@CHUNK@] * W[@CHUNK@,128] matmul on hardware WMMA12 while the
// recurrent state stays in FP32 VGPRs (zero state drift).
// Static LDS: p16 @CHUNK2@*2 B + w16 @CHUNK@*128*2 B + pw_sh @CHUNK@*128*4 B
// + 384 B (g/b/s_red) = @LDS_BYTES@ B < 64 KiB RDNA limit.
extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk@TAG@_fwd_wmma12(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    const float* __restrict__ A_all,
    const float* __restrict__ P_all,
    const float* __restrict__ nq_all,
    const float* __restrict__ nk_all,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127 (value col)

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const float rstd_d = rsqrtf(128.0f);
    const float nw_j = norm_weight[j];

    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    __shared__ float s_red[32];
    __shared__ float g_sh[@CHUNK@];
    __shared__ float b_sh[@CHUNK@];
    __shared__ _Float16 p16[@CHUNK@][@CHUNK@];
    __shared__ _Float16 w16[@CHUNK@][128];
    __shared__ float pw_sh[@CHUNK@][128];

    const int wave = j >> 5;
    const int lane = j & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4;

    const int n_chunks = (seq_len + @CHUNK_MINUS1@) / @CHUNK@;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base_t = ch * @CHUNK@;
        const int len = (seq_len - base_t < @CHUNK@) ? (seq_len - base_t) : @CHUNK@;

        if (j < len) {
            const long long idx = (long long)(base_t + j) * num_v + h;
            g_sh[j] = gcum_seq[idx];
            b_sh[j] = beta_sig_seq[idx];
        } else if (j < @CHUNK@) {
            g_sh[j] = 0.0f;
            b_sh[j] = 0.0f;
        }
        const float* A_ch = A_all + ((long long)ch * num_v + h) * (@CHUNK2@);
        const float* P_ch = P_all + ((long long)ch * num_v + h) * (@CHUNK2@);
        const float* nq_ch = nq_all + ((long long)ch * num_v + h) * (@CHUNK@ * 128);
        const float* nk_ch = nk_all + ((long long)ch * num_v + h) * (@CHUNK@ * 128);

        // Stage P_ch into FP16 LDS (128 threads x @CHUNK2@/128 iters).
        for (int idx = j; idx < @CHUNK2@; idx += 128) {
            p16[idx >> @CHUNK_LOG2@][idx & @CHUNK_MASK@] = (_Float16)P_ch[idx];
        }
        __syncthreads();

        float w_reg[@CHUNK@];
        // 1. Solve (I + A) w = beta * (v - exp(g) * (nk . S_0)) and store w into FP16 LDS.
        // w_reg is runtime-indexed and therefore lives in scratch; the final
        // state update reads it AFTER the WMMA step overwrites pw_sh.
        for (int t = 0; t < @CHUNK@; ++t) {
            if (t < len) {
                const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
                const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);
                const float dec_t = expf(g_sh[t]);
                const float* nk_t = nk_ch + t * 128;
                float pred = 0.0f;
                #pragma unroll
                for (int i = 0; i < 128; ++i) {
                    pred += nk_t[i] * s_reg[i];
                }
                float rhs = b_sh[t] * (vv - dec_t * pred);
                const float* A_row = A_ch + t * @CHUNK@;
                for (int s = 0; s < t; ++s) {
                    rhs -= A_row[s] * w_reg[s];
                }
                w_reg[t] = rhs;
                w16[t][j] = (_Float16)rhs;
            } else {
                w_reg[t] = 0.0f;
                w16[t][j] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        // 2. Hardware WMMA12 for P[@CHUNK@,@CHUNK@] * W[@CHUNK@,128] -> pw_sh[@CHUNK@,128].
        // 4 wave32s cover @FWD_TILES@ tiles (@FWD_TILES@/4 tiles per wave).
        for (int tile = wave; tile < @FWD_TILES@; tile += 4) {
            const int tb = tile >> 3;  // 0..@SIDE@-1 (row block of P)
            const int cb = tile & 7;   // 0..7 (col block of W)
            gdn@TAG@_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int p_row = tb * 16 + l_rc;
            const int w_col = cb * 16 + l_rc;
            // P is lower-triangular: only kb <= tb has non-zeros.
            for (int kb = 0; kb <= tb; ++kb) {
                const int k_base = kb * 16 + l_hi * 8;
                const gdn32_h8 a_p = *reinterpret_cast<const gdn32_h8*>(&p16[p_row][k_base]);
                gdn32_h8 b_w;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    b_w[v] = w16[k_base + v][w_col];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_p, b_w, acc);
            }
            const int out_col = cb * 16 + l_rc;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int out_row = tb * 16 + l_hi * 8 + v;
                pw_sh[out_row][out_col] = acc[v];
            }
        }
        __syncthreads();

        // 3. Combine exp(g_t) * (nq_t . S_0) + pw_sh[t][j], RMS norm + optional SiLU(z).
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            const float* nq_t = nq_ch + t * 128;
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                a += nq_t[i] * s_reg[i];
            }
            const float a_scaled = (a * dec_t + pw_sh[t][j]) * rstd_d;
            const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z) {
                g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
            }
            out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        }

        // 4. Update FP32 state S_end in registers.
        const float g_last = g_sh[len - 1];
        const float dec_end = expf(g_last);
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            s_reg[i] *= dec_end;
        }
        for (int t = 0; t < len; ++t) {
            const float wt = expf(g_last - g_sh[t]) * w_reg[t];
            const float* nk_t = nk_ch + t * 128;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                s_reg[i] += nk_t[i] * wt;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}
#endif
"##;

    TEMPLATE
        .replace("@CHUNK_MINUS1@", &(ch - 1).to_string())
        .replace("@CHUNK_LOG2@", &log2.to_string())
        .replace("@CHUNK_MASK@", &mask.to_string())
        .replace("@CHUNK2@", &ch2.to_string())
        .replace("@CHUNK_FRAC@", chunk_frac)
        .replace("@CHUNK@", &ch.to_string())
        .replace("@LDS_BYTES@", &lds_bytes)
        .replace("@TAG@", &ch.to_string())
        .replace("@KKT_TILES@", &kkt_tiles.to_string())
        .replace("@KKT_TB_SHIFT@", &kkt_tb_shift.to_string())
        .replace("@KKT_SB_MASK@", &kkt_sb_mask.to_string())
        .replace("@FWD_TILES@", &fwd_tiles.to_string())
        .replace("@SIDE@", &side.to_string())
}

/// TEMPORARY DIAGNOSTIC (GRIM_GDN_STRIP): stripped CH=64 fwd WMMA12 arms.
///
/// `GRIM_GDN_STRIP=solve|carry|global|pred|norm` selects one arm; each arm is
/// a verbatim copy of `grim_gdn_chunk64_fwd_wmma12` with exactly one part
/// removed, under its own entry point `grim_gdn_chunk64_fwd_wmma12_v<mode>`.
/// Outputs are wrong by construction - the arms exist only to attribute the
/// per-chunk time of the real kernel, which stays byte-identical.
pub fn gdn_chunk64_strip_kernel_source() -> String {
    let mode = gdn_strip_mode().expect("gdn_chunk64_strip_kernel_source requires GRIM_GDN_STRIP");
    instantiate_gdn_strip_template(mode)
}

/// The active `GRIM_GDN_STRIP` arm, if any. Latched once per process, like the
/// other GDN diagnostics knobs.
pub fn gdn_strip_mode() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("GRIM_GDN_STRIP") {
        Ok(v) => match v.trim() {
            "solve" => Some("solve"),
            "carry" => Some("carry"),
            "global" => Some("global"),
            "pred" => Some("pred"),
            "norm" => Some("norm"),
            _ => None,
        },
        Err(_) => None,
    })
}

/// Stamps one stripped arm. The template is a verbatim copy of
/// `grim_gdn_chunk64_fwd_wmma12` with at-sign holes; every hole is filled with
/// the reference text except the one part the selected arm removes.
fn instantiate_gdn_strip_template(mode: &str) -> String {
    let mut fix_lds = "";
    let mut fix_init = "";
    let mut p_stage = "p16[idx >> 6][idx & 63] = (_Float16)P_ch[idx];";
    let mut vv = "kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j])";
    let mut nk1 = "nk_ch + t * 128";
    let mut nk4 = "nk_ch + t * 128";
    let mut a1 = "A_ch + t * 64";
    let mut nq3 = "nq_ch + t * 128";
    let mut pred = r#"#pragma unroll
                for (int i = 0; i < 128; ++i) {
                    pred += nk_t[i] * s_reg[i];
                }"#;
    let mut solve = r#"for (int s = 0; s < t; ++s) {
                    rhs -= A_row[s] * w_reg[s];
                }"#;
    let mut norm = r#"const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);"#;
    let mut keep_carry = true;

    match mode {
        // V-solve: identity solve, w = rhs (no s-loop).
        "solve" => solve = "",
        // V-carry: no state carry/update between chunks, no decay of s_reg.
        "carry" => keep_carry = false,
        // V-global: nk/nq/A/P/conv reads come from a fixed LDS tile.
        "global" => {
            fix_lds = r#"    __shared__ float fix_nk[128];
    __shared__ float fix_nq[128];
    __shared__ float fix_conv[128];
    __shared__ float fix_a[64];
"#;
            fix_init = r#"    fix_nk[j] = 0.01f * (float)((j & 7) - 4);
    fix_nq[j] = 0.02f * (float)((j % 5) - 2);
    fix_conv[j] = 0.03f * (float)((j % 11) - 5);
    if (j < 64) {
        fix_a[j] = 0.005f * (float)((j & 3) - 2);
    }
    __syncthreads();
"#;
            p_stage = "p16[idx >> 6][idx & 63] = (_Float16)(0.001f * (float)(idx & 15));";
            vv = "kda_silu_dev(fix_conv[j])";
            nk1 = "fix_nk";
            nk4 = "fix_nk";
            a1 = "fix_a";
            nq3 = "fix_nq";
        }
        // V-pred: delete the pred = nk_t . S0 dot loop.
        "pred" => pred = "",
        // V-norm: delete the per-token RMS-norm block reduction.
        "norm" => norm = "const float inv_rms = 1.0f;",
        other => panic!("unknown GRIM_GDN_STRIP arm: {other}"),
    }

    let carry = if keep_carry {
        r#"        // 4. Update FP32 state S_end in registers.
        const float g_last = g_sh[len - 1];
        const float dec_end = expf(g_last);
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            s_reg[i] *= dec_end;
        }
        for (int t = 0; t < len; ++t) {
            const float wt = expf(g_last - g_sh[t]) * w_reg[t];
            const float* nk_t = @NK4@;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                s_reg[i] += nk_t[i] * wt;
            }
        }"#
        .replace("@NK4@", nk4)
    } else {
        String::new()
    };

    const TEMPLATE: &str = r##"
// ============================================================================
// TEMPORARY DIAGNOSTIC: GRIM_GDN_STRIP=@MODE@ stripped arm of
// grim_gdn_chunk64_fwd_wmma12. Wrong output is expected by construction --
// this kernel exists only to attribute the per-chunk time of the real one.
// The real kernel is byte-identical to its committed form.
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk64_fwd_wmma12_v@TAG@(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    const float* __restrict__ A_all,
    const float* __restrict__ P_all,
    const float* __restrict__ nq_all,
    const float* __restrict__ nk_all,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127 (value col)

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const float rstd_d = rsqrtf(128.0f);
    const float nw_j = norm_weight[j];

    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    __shared__ float s_red[32];
    __shared__ float g_sh[64];
    __shared__ float b_sh[64];
    __shared__ _Float16 p16[64][64];
    __shared__ _Float16 w16[64][128];
    __shared__ float pw_sh[64][128];
@FIXLDS@
    const int wave = j >> 5;
    const int lane = j & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4;
@FIXINIT@
    const int n_chunks = (seq_len + 63) / 64;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base_t = ch * 64;
        const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;

        if (j < len) {
            const long long idx = (long long)(base_t + j) * num_v + h;
            g_sh[j] = gcum_seq[idx];
            b_sh[j] = beta_sig_seq[idx];
        } else if (j < 64) {
            g_sh[j] = 0.0f;
            b_sh[j] = 0.0f;
        }
        const float* A_ch = A_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* P_ch = P_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* nq_ch = nq_all + ((long long)ch * num_v + h) * (64 * 128);
        const float* nk_ch = nk_all + ((long long)ch * num_v + h) * (64 * 128);

        // Stage P_ch into FP16 LDS (128 threads x 32 iters = 4096 elems).
        for (int idx = j; idx < 64 * 64; idx += 128) {
            @PSTAGE@
        }
        __syncthreads();

        float w_reg[64];
        // 1. Solve (I + A) w = beta * (v - exp(g) * (nk . S_0)) and store w into FP16 LDS.
        for (int t = 0; t < 64; ++t) {
            if (t < len) {
                const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
                const float vv = @VV1@;
                const float dec_t = expf(g_sh[t]);
                const float* nk_t = @NK1@;
                float pred = 0.0f;
                @PRED@
                float rhs = b_sh[t] * (vv - dec_t * pred);
                const float* A_row = @A1@;
                @SOLVE@
                w_reg[t] = rhs;
                w16[t][j] = (_Float16)rhs;
            } else {
                w_reg[t] = 0.0f;
                w16[t][j] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        // 2. Hardware WMMA12 for P[64,64] @ W[64,128] -> pw_sh[64,128] (32 16x16 tiles).
        // 4 wave32s cover 32 tiles (8 tiles per wave).
        for (int tile = wave; tile < 32; tile += 4) {
            const int tb = tile >> 3;  // 0..3 (row block of P)
            const int cb = tile & 7;   // 0..7 (col block of W)
            gdn_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int p_row = tb * 16 + l_rc;
            const int w_col = cb * 16 + l_rc;
            // P is lower-triangular: only kb <= tb has non-zeros.
            for (int kb = 0; kb <= tb; ++kb) {
                const int k_base = kb * 16 + l_hi * 8;
                const gdn_h8 a_p = *reinterpret_cast<const gdn_h8*>(&p16[p_row][k_base]);
                gdn_h8 b_w;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    b_w[v] = w16[k_base + v][w_col];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_p, b_w, acc);
            }
            const int out_col = cb * 16 + l_rc;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int out_row = tb * 16 + l_hi * 8 + v;
                pw_sh[out_row][out_col] = acc[v];
            }
        }
        __syncthreads();

        // 3. Combine exp(g_t) * (nq_t . S_0) + pw_sh[t][j], RMS norm + optional SiLU(z).
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            const float* nq_t = @NQ3@;
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                a += nq_t[i] * s_reg[i];
            }
            const float a_scaled = (a * dec_t + pw_sh[t][j]) * rstd_d;
            @NORM@
            float g = 1.0f;
            if (has_z) {
                g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
            }
            out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        }

@CARRY@
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}
#endif
"##;

    TEMPLATE
        .replace("@MODE@", mode)
        .replace("@TAG@", mode)
        .replace("@FIXLDS@", fix_lds)
        .replace("@FIXINIT@", fix_init)
        .replace("@PSTAGE@", p_stage)
        .replace("@VV1@", vv)
        .replace("@NK1@", nk1)
        .replace("@A1@", a1)
        .replace("@NQ3@", nq3)
        .replace("@PRED@", pred)
        .replace("@SOLVE@", solve)
        .replace("@NORM@", norm)
        .replace("@CARRY@", &carry)
}

/// The active `GRIM_GDN_SOLVE` arm, if any. Latched once per process, like
/// the other GDN diagnostics knobs.
pub fn gdn_solve_mode() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("GRIM_GDN_SOLVE") {
        Ok(v) => match v.trim() {
            "inv" => Some("inv"),
            _ => None,
        },
        Err(_) => None,
    })
}

/// `GRIM_GDN_SOLVE=inv` arm of the CH=64 WMMA12 GDN prefill: invert the
/// intra-chunk unit lower-triangular system instead of substituting through it.
///
/// Two entry points, appended to the aggregate TU only when the knob selects
/// the arm, so the default CH=64 path stays byte-identical:
///
/// * `grim_gdn_chunk64_inv_t` - computes `T = (I + A)^-1` from stage 2's `A`
///   matrix into `T_all[n_chunks, nv, 64, 64]` f32. One block per (chunk,
///   value head), 64 threads, thread `c` owns column `c` by forward
///   substitution (`T[t][c] = -sum_{s<t} A[t][s] T[s][c]`, `T[c][c] = 1`).
/// * `grim_gdn_chunk64_fwd_wmma12_inv` - a stamp of
///   `grim_gdn_chunk64_fwd_wmma12` whose serial solve
///   `w_t = u_t - sum_{s<t} A[t][s] w_s` becomes `w_t = sum_{s<=t} T[t][s] u_s`:
///   every `w_t` is independent, so there is no `w` dependency chain.
///
/// LDS budget is unchanged at 57,984 B: the packed strict lower triangle of
/// `T` (2016 f32 = 8,064 B, `T[t][t] = 1` implicit) overlaps `p16`'s 8 KiB,
/// which is only staged AFTER the W is formed, and the RHS `u` reuses
/// `pw_sh` until the WMMA overwrites it. `w_reg` remains as a write-once
/// scratch buffer for the state update (it must outlive the WMMA, which
/// overwrites every f32 LDS plane).
pub fn gdn_chunk64_inv_kernel_source() -> &'static str {
    GDN_CHUNK64_INV_SOURCE
}

const GDN_CHUNK64_INV_SOURCE: &str = r##"
// ============================================================================
// GRIM_GDN_SOLVE=inv: T = (I + A)^-1 precompute + the T-matvec fwd arm.
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
// Unit lower-triangular inverse of (I + A), one block per (chunk, value head).
// 64 threads, thread c owns column c: T[c][c] = 1 and, for t > c,
// T[t][c] = -sum_{s=c}^{t-1} A[t][s] * T[s][c]. Both A and the column under
// construction live in LDS: a column-wise walk over A in global memory is
// fully uncoalesced (each thread reads a different row prefix).
extern "C" __global__ void __launch_bounds__(64) grim_gdn_chunk64_inv_t(
    const float* __restrict__ A_all,
    float* __restrict__ T_all,
    int seq_len, int num_v)
{
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int c = threadIdx.x; // 0..63: column of T
    const int base_t = ch * 64;
    const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;
    if (len <= 0) return;

    __shared__ float a_sh[64][64]; // A, staged coalesced
    __shared__ float tc[64][64];   // tc[s][c] = T[s][c]

    const float* A_ch = A_all + ((long long)ch * num_v + h) * (64 * 64);
    for (int idx = c; idx < 64 * 64; idx += 64) {
        a_sh[idx >> 6][idx & 63] = A_ch[idx];
    }
    __syncthreads();

    tc[c][c] = 1.0f;
    for (int t = c + 1; t < len; ++t) {
        // Four accumulators: four independent FMA chains, so the LDS loads of
        // the next group issue while this group's chain retires.
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int s = c;
        for (; s + 4 <= t; s += 4) {
            a0 += a_sh[t][s] * tc[s][c];
            a1 += a_sh[t][s + 1] * tc[s + 1][c];
            a2 += a_sh[t][s + 2] * tc[s + 2][c];
            a3 += a_sh[t][s + 3] * tc[s + 3][c];
        }
        for (; s < t; ++s) {
            a0 += a_sh[t][s] * tc[s][c];
        }
        tc[t][c] = -((a0 + a1) + (a2 + a3));
    }

    float* T_ch = T_all + ((long long)ch * num_v + h) * (64 * 64);
    for (int t = 0; t < 64; ++t) {
        // Upper triangle and rows past len are zero.
        T_ch[t * 64 + c] = (t >= c && t < len) ? tc[t][c] : 0.0f;
    }
}

// T-matvec arm of grim_gdn_chunk64_fwd_wmma12 (identical apart from step 1):
// w_t = sum_{s<=t} T[t][s] u_s has no serial chain over t.
extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk64_fwd_wmma12_inv(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    const float* __restrict__ A_all,
    const float* __restrict__ T_all,
    const float* __restrict__ P_all,
    const float* __restrict__ nq_all,
    const float* __restrict__ nk_all,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127 (value col)

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const float rstd_d = rsqrtf(128.0f);
    const float nw_j = norm_weight[j];

    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    __shared__ float s_red[32];
    __shared__ float g_sh[64];
    __shared__ float b_sh[64];
    // 8 KiB (P, then packed T) + 16 KiB (W) + 32 KiB (u, then P@W) + 640 B
    // = 57,984 B, the same static LDS as the default arm.
    __shared__ union {
        _Float16 p16[64][64];
        float tT[2016]; // strict lower triangle of T, row-major packed
    } pu;
    __shared__ _Float16 w16[64][128];
    __shared__ float pw_sh[64][128];

    const int wave = j >> 5;
    const int lane = j & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4;

    const int n_chunks = (seq_len + 63) / 64;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base_t = ch * 64;
        const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;

        if (j < len) {
            const long long idx = (long long)(base_t + j) * num_v + h;
            g_sh[j] = gcum_seq[idx];
            b_sh[j] = beta_sig_seq[idx];
        } else if (j < 64) {
            g_sh[j] = 0.0f;
            b_sh[j] = 0.0f;
        }
        const float* P_ch = P_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* nq_ch = nq_all + ((long long)ch * num_v + h) * (64 * 128);
        const float* nk_ch = nk_all + ((long long)ch * num_v + h) * (64 * 128);
        const float* T_ch = T_all + ((long long)ch * num_v + h) * (64 * 64);

        // Stage the strict lower triangle of T into the space p16 will use
        // after the W is formed (one row per thread).
        if (j < 64) {
            const float* T_row = T_ch + j * 64;
            float* dst = pu.tT + ((j * (j - 1)) >> 1);
            for (int s = 0; s < j; ++s) {
                dst[s] = T_row[s];
            }
        }
        __syncthreads();

        // 1a. RHS u_t = beta_t * (v_t - exp(g_t) * (nk_t . S_0)) into pw_sh.
        float w_reg[64];
        for (int t = 0; t < 64; ++t) {
            if (t < len) {
                const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
                const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);
                const float dec_t = expf(g_sh[t]);
                const float* nk_t = nk_ch + t * 128;
                float pred = 0.0f;
                #pragma unroll
                for (int i = 0; i < 128; ++i) {
                    pred += nk_t[i] * s_reg[i];
                }
                pw_sh[t][j] = b_sh[t] * (vv - dec_t * pred);
            } else {
                pw_sh[t][j] = 0.0f;
            }
        }

        // 1b. w_t = sum_{s<=t} T[t][s] u_s. Each t is independent of the
        // others; four accumulators keep four FMA chains in flight.
        for (int t = 0; t < 64; ++t) {
            const float* T_row = pu.tT + ((t * (t - 1)) >> 1);
            float a0 = pw_sh[t][j];
            float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            int s = 0;
            for (; s + 4 <= t; s += 4) {
                a0 += T_row[s] * pw_sh[s][j];
                a1 += T_row[s + 1] * pw_sh[s + 1][j];
                a2 += T_row[s + 2] * pw_sh[s + 2][j];
                a3 += T_row[s + 3] * pw_sh[s + 3][j];
            }
            for (; s < t; ++s) {
                a0 += T_row[s] * pw_sh[s][j];
            }
            const float w = (a0 + a1) + (a2 + a3);
            w16[t][j] = (_Float16)w;
            w_reg[t] = w;
        }
        __syncthreads();

        // Stage P_ch into FP16 LDS (T is dead: p16's storage is reused).
        for (int idx = j; idx < 64 * 64; idx += 128) {
            pu.p16[idx >> 6][idx & 63] = (_Float16)P_ch[idx];
        }
        __syncthreads();

        // 2. Hardware WMMA12 for P[64,64] @ W[64,128] -> pw_sh[64,128].
        for (int tile = wave; tile < 32; tile += 4) {
            const int tb = tile >> 3;
            const int cb = tile & 7;
            gdn_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int p_row = tb * 16 + l_rc;
            const int w_col = cb * 16 + l_rc;
            for (int kb = 0; kb <= tb; ++kb) {
                const int k_base = kb * 16 + l_hi * 8;
                const gdn_h8 a_p = *reinterpret_cast<const gdn_h8*>(&pu.p16[p_row][k_base]);
                gdn_h8 b_w;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    b_w[v] = w16[k_base + v][w_col];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_p, b_w, acc);
            }
            const int out_col = cb * 16 + l_rc;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int out_row = tb * 16 + l_hi * 8 + v;
                pw_sh[out_row][out_col] = acc[v];
            }
        }
        __syncthreads();

        // 3. Combine exp(g_t) * (nq_t . S_0) + pw_sh[t][j], RMS norm + optional SiLU(z).
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            const float* nq_t = nq_ch + t * 128;
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                a += nq_t[i] * s_reg[i];
            }
            const float a_scaled = (a * dec_t + pw_sh[t][j]) * rstd_d;
            const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z) {
                g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
            }
            out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        }

        // 4. Update FP32 state S_end in registers.
        const float g_last = g_sh[len - 1];
        const float dec_end = expf(g_last);
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            s_reg[i] *= dec_end;
        }
        for (int t = 0; t < len; ++t) {
            const float wt = expf(g_last - g_sh[t]) * w_reg[t];
            const float* nk_t = nk_ch + t * 128;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                s_reg[i] += nk_t[i] * wt;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}
#endif
"##;

/// The active `GRIM_GDN_GLD` arm, if any. Latched once per process, like the
/// other GDN diagnostics knobs.
///
/// * `vec`      - the three uniform dots (pred, output, state update) read
///   `nk_t`/`nq_t` as `float4`, 4x fewer global-load instructions, same
///   values and same per-element summation order.
/// * `prefetch` - the same float4 loads, software-pipelined across tokens: a
///   double-buffered 4-token window of `nk`/`nq` is staged into LDS, window
///   w+1 while window w is consumed.
/// * `lds`      - single-buffered 8-token LDS window; the dot reads LDS
///   instead of global.
pub fn gdn_gld_mode() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("GRIM_GDN_GLD") {
        Ok(v) => match v.trim() {
            "vec" => Some("vec"),
            "prefetch" => Some("prefetch"),
            "lds" => Some("lds"),
            _ => None,
        },
        Err(_) => None,
    })
}

/// `GRIM_GDN_GLD=<mode>` arm of the CH=64 WMMA12 GDN prefill fwd kernel: a
/// stamp of `grim_gdn_chunk64_fwd_wmma12` whose three uniform-global dots
/// (`nk_t . S_0`, `nq_t . S_0`, `nk_t . w_t` state update) load through the
/// selected mechanism. The arithmetic (FMA order per element) is unchanged,
/// so every arm is expected to be bit-identical to the default kernel.
pub fn gdn_chunk64_gld_kernel_source() -> String {
    let mode = gdn_gld_mode().expect("gdn_chunk64_gld_kernel_source requires GRIM_GDN_GLD");
    instantiate_gdn_gld_template(mode)
}

/// Stamps one `GRIM_GDN_GLD` arm. The template is a verbatim copy of
/// `grim_gdn_chunk64_fwd_wmma12` with at-sign holes at the three dots.
fn instantiate_gdn_gld_template(mode: &str) -> String {
    let vec_dot = |arr: &str, acc: &str, ptr: &str| -> String {
        format!(
            r#"const float* {ptr} = {arr};
const float4* {ptr}4 = reinterpret_cast<const float4*>({ptr});
float {acc} = 0.0f;
#pragma unroll
for (int i4 = 0; i4 < 32; ++i4) {{
    const float4 x = {ptr}4[i4];
    {acc} += x.x * s_reg[i4 * 4 + 0];
    {acc} += x.y * s_reg[i4 * 4 + 1];
    {acc} += x.z * s_reg[i4 * 4 + 2];
    {acc} += x.w * s_reg[i4 * 4 + 3];
}}"#
        )
    };
    let vec_carry = r#"const float* nk_t = nk_ch + t * 128;
const float4* nk4 = reinterpret_cast<const float4*>(nk_t);
#pragma unroll
for (int i4 = 0; i4 < 32; ++i4) {
    const float4 x = nk4[i4];
    s_reg[i4 * 4 + 0] += x.x * wt;
    s_reg[i4 * 4 + 1] += x.y * wt;
    s_reg[i4 * 4 + 2] += x.z * wt;
    s_reg[i4 * 4 + 3] += x.w * wt;
}"#;
    // Single-buffered 8-token LDS window: `gld_src` is the row source, `idx`
    // the row index into s_gld inside the dot.
    let lds_stage = |src: &str| -> String {
        format!(
            r#"if ((t & 7) == 0) {{
    __syncthreads();
    const int tmax = (t + 8 < len) ? (t + 8) : len;
    for (int r = t; r < tmax; ++r) {{
        s_gld[r & 7][j] = {src}[r * 128 + j];
    }}
    __syncthreads();
}}"#
        )
    };
    let lds_dot = |acc: &str| -> String {
        format!(
            r#"float {acc} = 0.0f;
#pragma unroll
for (int i = 0; i < 128; ++i) {{
    {acc} += s_gld[t & 7][i] * s_reg[i];
}}"#
        )
    };
    let lds_carry = r#"#pragma unroll
for (int i = 0; i < 128; ++i) {
    s_reg[i] += s_gld[t & 7][i] * wt;
}"#;
    // Double-buffered 4-token window: window w lives in rows (w&1)*4..+4,
    // window w+1 is staged while w is consumed.
    let pf_stage = |src: &str| -> String {
        format!(
            r#"if ((t & 3) == 0) {{
    const int w = t >> 2;
    __syncthreads();
    if (w == 0) {{
        for (int r = 0; r < 4 && r < len; ++r) {{
            s_gld[r][j] = {src}[r * 128 + j];
        }}
        __syncthreads();
    }}
    const int ns = (w + 1) * 4;
    const int ne = (ns + 4 < len) ? (ns + 4) : len;
    for (int r = ns; r < ne; ++r) {{
        s_gld[((w + 1) & 1) * 4 + (r & 3)][j] = {src}[r * 128 + j];
    }}
}}"#
        )
    };
    let pf_dot = |acc: &str| -> String {
        format!(
            r#"float {acc} = 0.0f;
#pragma unroll
for (int i = 0; i < 128; ++i) {{
    {acc} += s_gld[(t >> 2 & 1) * 4 + (t & 3)][i] * s_reg[i];
}}"#
        )
    };
    let pf_carry = r#"#pragma unroll
for (int i = 0; i < 128; ++i) {
    s_reg[i] += s_gld[(t >> 2 & 1) * 4 + (t & 3)][i] * wt;
}"#;

    let (lds_decl, pred, out, carry) = match mode {
        "vec" => (
            "",
            vec_dot("nk_ch + t * 128", "pred", "nk_t"),
            vec_dot("nq_ch + t * 128", "a", "nq_t"),
            vec_carry.to_string(),
        ),
        "lds" => (
            "    __shared__ float s_gld[8][128];\n",
            format!("{}\n{}", lds_stage("nk_ch"), lds_dot("pred")),
            format!("{}\n{}", lds_stage("nq_ch"), lds_dot("a")),
            format!("{}\n{}", lds_stage("nk_ch"), lds_carry),
        ),
        "prefetch" => (
            "    __shared__ float s_gld[8][128];\n",
            format!("{}\n{}", pf_stage("nk_ch"), pf_dot("pred")),
            format!("{}\n{}", pf_stage("nq_ch"), pf_dot("a")),
            format!("{}\n{}", pf_stage("nk_ch"), pf_carry),
        ),
        other => panic!("unknown GRIM_GDN_GLD arm: {other}"),
    };

    const TEMPLATE: &str = r##"
// ============================================================================
// GRIM_GDN_GLD=@MODE@ arm of grim_gdn_chunk64_fwd_wmma12: the three
// uniform-global dots load through @MODE@. Same FMA order -> bit-identical.
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk64_fwd_wmma12_g@TAG@(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    const float* __restrict__ A_all,
    const float* __restrict__ P_all,
    const float* __restrict__ nq_all,
    const float* __restrict__ nk_all,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127 (value col)

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const float rstd_d = rsqrtf(128.0f);
    const float nw_j = norm_weight[j];

    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    __shared__ float s_red[32];
    __shared__ float g_sh[64];
    __shared__ float b_sh[64];
    __shared__ _Float16 p16[64][64];
    __shared__ _Float16 w16[64][128];
    __shared__ float pw_sh[64][128];
@GLDLDS@
    const int wave = j >> 5;
    const int lane = j & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4;

    const int n_chunks = (seq_len + 63) / 64;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base_t = ch * 64;
        const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;

        if (j < len) {
            const long long idx = (long long)(base_t + j) * num_v + h;
            g_sh[j] = gcum_seq[idx];
            b_sh[j] = beta_sig_seq[idx];
        } else if (j < 64) {
            g_sh[j] = 0.0f;
            b_sh[j] = 0.0f;
        }
        const float* A_ch = A_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* P_ch = P_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* nq_ch = nq_all + ((long long)ch * num_v + h) * (64 * 128);
        const float* nk_ch = nk_all + ((long long)ch * num_v + h) * (64 * 128);

        // Stage P_ch into FP16 LDS (128 threads x 32 iters = 4096 elems).
        for (int idx = j; idx < 64 * 64; idx += 128) {
            p16[idx >> 6][idx & 63] = (_Float16)P_ch[idx];
        }
        __syncthreads();

        float w_reg[64];
        // 1. Solve (I + A) w = beta * (v - exp(g) * (nk . S_0)) and store w into FP16 LDS.
        for (int t = 0; t < 64; ++t) {
            if (t < len) {
                const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
                const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);
                const float dec_t = expf(g_sh[t]);
                @PREDCODE@
                float rhs = b_sh[t] * (vv - dec_t * pred);
                const float* A_row = A_ch + t * 64;
                for (int s = 0; s < t; ++s) {
                    rhs -= A_row[s] * w_reg[s];
                }
                w_reg[t] = rhs;
                w16[t][j] = (_Float16)rhs;
            } else {
                w_reg[t] = 0.0f;
                w16[t][j] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        // 2. Hardware WMMA12 for P[64,64] @ W[64,128] -> pw_sh[64,128] (32 16x16 tiles).
        for (int tile = wave; tile < 32; tile += 4) {
            const int tb = tile >> 3;  // 0..3 (row block of P)
            const int cb = tile & 7;   // 0..7 (col block of W)
            gdn_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int p_row = tb * 16 + l_rc;
            const int w_col = cb * 16 + l_rc;
            // P is lower-triangular: only kb <= tb has non-zeros.
            for (int kb = 0; kb <= tb; ++kb) {
                const int k_base = kb * 16 + l_hi * 8;
                const gdn_h8 a_p = *reinterpret_cast<const gdn_h8*>(&p16[p_row][k_base]);
                gdn_h8 b_w;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    b_w[v] = w16[k_base + v][w_col];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_p, b_w, acc);
            }
            const int out_col = cb * 16 + l_rc;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int out_row = tb * 16 + l_hi * 8 + v;
                pw_sh[out_row][out_col] = acc[v];
            }
        }
        __syncthreads();

        // 3. Combine exp(g_t) * (nq_t . S_0) + pw_sh[t][j], RMS norm + optional SiLU(z).
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            @OUTCODE@
            const float a_scaled = (a * dec_t + pw_sh[t][j]) * rstd_d;
            const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z) {
                g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
            }
            out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        }

        // 4. Update FP32 state S_end in registers.
        const float g_last = g_sh[len - 1];
        const float dec_end = expf(g_last);
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            s_reg[i] *= dec_end;
        }
        for (int t = 0; t < len; ++t) {
            const float wt = expf(g_last - g_sh[t]) * w_reg[t];
            @CARRYCODE@
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}
#endif
"##;

    TEMPLATE
        .replace("@MODE@", mode)
        .replace("@TAG@", mode)
        .replace("@GLDLDS@", lds_decl)
        .replace("@PREDCODE@", &pred)
        .replace("@OUTCODE@", &out)
        .replace("@CARRYCODE@", &carry)
}

/// The active `GRIM_GDN_NORM` arm, if any. Latched once per process, like the
/// other GDN diagnostics knobs.
///
/// * `batch` - the CH=64 WMMA12 fwd kernel batches its per-token RMS norm
///   reductions: every token's `a_scaled` is computed first (in place in
///   `pw_sh`), one warp butterfly per token writes the four per-warp
///   partials to `p_sh[t][warp]`, one barrier, four warps reduce 16 tokens
///   each in `kda_block_sum`'s exact 16,8,4,2,1 order with the same zero
///   padding, one barrier, then the epilogue reads `ss_sh[t]`. Two barriers
///   per chunk instead of three per token (192 at len=64). Every IEEE
///   addition is unchanged, so the arm is expected to be bit-identical.
pub fn gdn_norm_mode() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("GRIM_GDN_NORM") {
        Ok(v) => match v.trim() {
            "batch" => Some("batch"),
            _ => None,
        },
        Err(_) => None,
    })
}

/// `GRIM_GDN_NORM=batch` arm(s) of the CH=64 WMMA12 GDN prefill fwd kernel.
///
/// Always stamps `grim_gdn_chunk64_fwd_wmma12_nbatch`. When `GRIM_GDN_SOLVE=inv`
/// is also selected it additionally stamps the combined T-matvec + batched-norm
/// arm `grim_gdn_chunk64_fwd_wmma12_inv_nbatch` (the solve arm's source is
/// restructured only in the output stage). Appended to the aggregate TU only
/// when the knob selects it, so the default CH=64 path stays byte-identical.
pub fn gdn_chunk64_norm_kernel_source() -> String {
    let mode = gdn_norm_mode().expect("gdn_chunk64_norm_kernel_source requires GRIM_GDN_NORM");
    let mut src = instantiate_gdn_norm_template(mode);
    if gdn_solve_mode() == Some("inv") {
        src.push_str(&instantiate_gdn_inv_norm_stamp());
    }
    src
}

/// LDS declarations added by the batched-norm output stage: the 64 x 4 warp
/// partials (1 KiB) and the 64 reduced sums (256 B).
const GDN_NORM3_DECL: &str = "    __shared__ float p_sh[64][4];
    __shared__ float ss_sh[64];";

/// The default CH=64 fwd output stage. `GDN_OUT3_BATCH` must reproduce every
/// arithmetic operation of it in the same order; the inv arm is restructured
/// by exact-text replacement, which asserts this text is present verbatim.
const GDN_OUT3_DEFAULT: &str = r#"        // 3. Combine exp(g_t) * (nq_t . S_0) + pw_sh[t][j], RMS norm + optional SiLU(z).
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            const float* nq_t = nq_ch + t * 128;
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                a += nq_t[i] * s_reg[i];
            }
            const float a_scaled = (a * dec_t + pw_sh[t][j]) * rstd_d;
            const float ss = kda_block_sum(a_scaled * a_scaled, s_red);
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z) {
                g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
            }
            out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        }"#;

/// Batched-norm replacement for `GDN_OUT3_DEFAULT`. Same per-token additions:
/// the first butterfly is `kda_block_sum`'s warp reduction verbatim, and the
/// second is the same 16,8,4,2,1 sequence over `p[t][lane]` zero-padded past
/// `nwarp`. The only difference is when the barriers happen (2 per chunk).
const GDN_OUT3_BATCH: &str = r#"        // 3. Combine exp(g_t) * (nq_t . S_0) + pw_sh[t][j] into pw_sh in
        // place, then batch every token's RMS norm behind two barriers.
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            const float* nq_t = nq_ch + t * 128;
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                a += nq_t[i] * s_reg[i];
            }
            pw_sh[t][j] = (a * dec_t + pw_sh[t][j]) * rstd_d;
        }
        // kda_block_sum's first butterfly, once per token: full-warp XOR
        // reduction of a_scaled^2; lane 0 keeps the warp partial.
        for (int t = 0; t < len; ++t) {
            float v = pw_sh[t][j] * pw_sh[t][j];
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor(v, off);
            if (lane == 0) p_sh[t][wave] = v;
        }
        __syncthreads();
        // Second butterfly: warp w reduces tokens w, w + 4, ...; lanes >=
        // nwarp contribute +0.0f, exactly as kda_block_sum zero-pads.
        const int nwarp = (blockDim.x + 31) >> 5;
        for (int t = wave; t < len; t += nwarp) {
            float w = (lane < nwarp) ? p_sh[t][lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1)
                w += __shfl_xor(w, off);
            if (lane == 0) ss_sh[t] = w;
        }
        __syncthreads();
        for (int t = 0; t < len; ++t) {
            const float a_scaled = pw_sh[t][j];
            const float inv_rms = 1.0f / sqrtf(ss_sh[t] * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z) {
                g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
            }
            out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] = a_scaled * inv_rms * nw_j * g;
        }"#;

/// Stamps one `GRIM_GDN_NORM` arm. The template is a verbatim copy of
/// `grim_gdn_chunk64_fwd_wmma12` with the output stage and LDS declarations as
/// at-sign holes.
fn instantiate_gdn_norm_template(mode: &str) -> String {
    const TEMPLATE: &str = r##"
// ============================================================================
// GRIM_GDN_NORM=@MODE@ arm of grim_gdn_chunk64_fwd_wmma12: the per-token RMS
// norm block reductions of a chunk are batched -- one warp butterfly per
// token, two barriers per chunk instead of kda_block_sum's three per token
// (192 at len=64). Every IEEE addition happens in kda_block_sum's order, so
// this arm is expected to be bit-identical to the default kernel.
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk64_fwd_wmma12_n@TAG@(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    const float* __restrict__ A_all,
    const float* __restrict__ P_all,
    const float* __restrict__ nq_all,
    const float* __restrict__ nk_all,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ S,
    float* __restrict__ out_seq,
    int seq_len, int num_v, int num_k, float eps, int has_z)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127 (value col)

    const int key_dim = num_k * 128;
    const int value_dim = num_v * 128;
    const int conv_dim = 2 * key_dim + value_dim;
    const float rstd_d = rsqrtf(128.0f);
    const float nw_j = norm_weight[j];

    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    __shared__ float s_red[32];
@NORM3DECL@
    __shared__ float g_sh[64];
    __shared__ float b_sh[64];
    // 8 KiB + 16 KiB + 32 KiB + 640 B + 1 KiB + 256 B = 59,264 B < 65,536 B
    // RDNA 64 KiB limit.
    __shared__ _Float16 p16[64][64];
    __shared__ _Float16 w16[64][128];
    __shared__ float pw_sh[64][128];

    const int wave = j >> 5;
    const int lane = j & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4;

    const int n_chunks = (seq_len + 63) / 64;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base_t = ch * 64;
        const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;

        if (j < len) {
            const long long idx = (long long)(base_t + j) * num_v + h;
            g_sh[j] = gcum_seq[idx];
            b_sh[j] = beta_sig_seq[idx];
        } else if (j < 64) {
            g_sh[j] = 0.0f;
            b_sh[j] = 0.0f;
        }
        const float* A_ch = A_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* P_ch = P_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* nq_ch = nq_all + ((long long)ch * num_v + h) * (64 * 128);
        const float* nk_ch = nk_all + ((long long)ch * num_v + h) * (64 * 128);

        // Stage P_ch into FP16 LDS (128 threads x 32 iters = 4096 elems).
        for (int idx = j; idx < 64 * 64; idx += 128) {
            p16[idx >> 6][idx & 63] = (_Float16)P_ch[idx];
        }
        __syncthreads();

        float w_reg[64];
        // 1. Solve (I + A) w = beta * (v - exp(g) * (nk . S_0)) and store w into FP16 LDS.
        // w_reg is runtime-indexed below and therefore lives in scratch; it
        // cannot move to pw_sh because the final state update reads w AFTER the
        // WMMA step overwrites pw_sh (attempt A1, 2026-12-18: refuted).
        for (int t = 0; t < 64; ++t) {
            if (t < len) {
                const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
                const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);
                const float dec_t = expf(g_sh[t]);
                const float* nk_t = nk_ch + t * 128;
                float pred = 0.0f;
                #pragma unroll
                for (int i = 0; i < 128; ++i) {
                    pred += nk_t[i] * s_reg[i];
                }
                float rhs = b_sh[t] * (vv - dec_t * pred);
                const float* A_row = A_ch + t * 64;
                for (int s = 0; s < t; ++s) {
                    rhs -= A_row[s] * w_reg[s];
                }
                w_reg[t] = rhs;
                w16[t][j] = (_Float16)rhs;
            } else {
                w_reg[t] = 0.0f;
                w16[t][j] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        // 2. Hardware WMMA12 for P[64,64] @ W[64,128] -> pw_sh[64,128] (32 16x16 tiles).
        // 4 wave32s cover 32 tiles (8 tiles per wave).
        for (int tile = wave; tile < 32; tile += 4) {
            const int tb = tile >> 3;  // 0..3 (row block of P)
            const int cb = tile & 7;   // 0..7 (col block of W)
            gdn_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int p_row = tb * 16 + l_rc;
            const int w_col = cb * 16 + l_rc;
            // P is lower-triangular: only kb <= tb has non-zeros.
            for (int kb = 0; kb <= tb; ++kb) {
                const int k_base = kb * 16 + l_hi * 8;
                const gdn_h8 a_p = *reinterpret_cast<const gdn_h8*>(&p16[p_row][k_base]);
                gdn_h8 b_w;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    b_w[v] = w16[k_base + v][w_col];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_p, b_w, acc);
            }
            const int out_col = cb * 16 + l_rc;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int out_row = tb * 16 + l_hi * 8 + v;
                pw_sh[out_row][out_col] = acc[v];
            }
        }
        __syncthreads();

@OUT3@

        // 4. Update FP32 state S_end in registers.
        const float g_last = g_sh[len - 1];
        const float dec_end = expf(g_last);
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            s_reg[i] *= dec_end;
        }
        for (int t = 0; t < len; ++t) {
            const float wt = expf(g_last - g_sh[t]) * w_reg[t];
            const float* nk_t = nk_ch + t * 128;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                s_reg[i] += nk_t[i] * wt;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}
#endif
"##;

    TEMPLATE
        .replace("@MODE@", mode)
        .replace("@TAG@", mode)
        .replace("@NORM3DECL@", GDN_NORM3_DECL)
        .replace("@OUT3@", GDN_OUT3_BATCH)
}

/// `GRIM_GDN_SOLVE=inv` + `GRIM_GDN_NORM=batch`: the T-matvec fwd arm with the
/// batched-norm output stage. Derived from the inv arm's fwd half by exact-text
/// replacement (asserted), so the solve arm itself stays untouched. The
/// `grim_gdn_chunk64_inv_t` precompute is stamped by the inv arm's own source,
/// which is appended whenever the solve knob is set - it is deliberately not
/// duplicated here.
fn instantiate_gdn_inv_norm_stamp() -> String {
    const FWD_MARK: &str = "// T-matvec arm of grim_gdn_chunk64_fwd_wmma12";
    let (_, fwd) = GDN_CHUNK64_INV_SOURCE
        .split_once(FWD_MARK)
        .expect("inv arm fwd marker");
    let fwd = format!("{FWD_MARK}{fwd}");
    assert!(
        !fwd.contains("grim_gdn_chunk64_inv_t("),
        "inv_t must not be restamped"
    );
    assert_eq!(
        fwd.matches(GDN_OUT3_DEFAULT).count(),
        1,
        "inv arm output stage drifted from GDN_OUT3_DEFAULT"
    );
    assert_eq!(
        fwd.matches("    __shared__ float s_red[32];").count(),
        1,
        "inv arm s_red declaration drifted"
    );
    assert_eq!(
        fwd.matches("grim_gdn_chunk64_fwd_wmma12_inv(").count(),
        1,
        "inv arm entry point drifted"
    );
    let stamp = fwd
        .replace(GDN_OUT3_DEFAULT, GDN_OUT3_BATCH)
        .replace(
            "    __shared__ float s_red[32];",
            &format!("    __shared__ float s_red[32];\n{GDN_NORM3_DECL}"),
        )
        .replace(
            "grim_gdn_chunk64_fwd_wmma12_inv(",
            "grim_gdn_chunk64_fwd_wmma12_inv_nbatch(",
        );
    // The fwd half keeps the inv TU's closing `#endif`; open the matching guard.
    format!(
        r#"
// ============================================================================
// GRIM_GDN_SOLVE=inv + GRIM_GDN_NORM=batch arm: the T-matvec fwd kernel with
// the batched-norm output stage. grim_gdn_chunk64_inv_t comes from the inv
// arm's own source, so only the fwd entry point is stamped here.
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
{stamp}"#
    )
}

/// The active `GRIM_GDN_COLSPLIT` arm, if any. Latched once per process, like
/// the other GDN diagnostics knobs.
///
/// * `2` - the CH=64 WMMA12 fwd kernel splits the 128 value columns of a head
///   across two 64-thread workgroups (grid `(nv, 2)`) and moves the per-token
///   RMS norm + gate to a separate epilogue kernel.
pub fn gdn_colsplit_mode() -> Option<u32> {
    static MODE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("GRIM_GDN_COLSPLIT") {
        Ok(v) => match v.trim() {
            "2" => Some(2),
            _ => None,
        },
        Err(_) => None,
    })
}

/// `GRIM_GDN_COLSPLIT=2` arm(s) of the CH=64 WMMA12 GDN prefill.
///
/// The 128 value columns of a head are independent except for the per-token
/// RMS norm, so the fwd kernel runs as two 64-thread workgroups per head -
/// grid `(nv, 2)`, block `y` owns columns `[64y, 64y+64)` and its own 64 state
/// rows - and the norm + gate move to an epilogue over `(chunk, head, token)`.
///
/// Two entry points, appended to the aggregate TU only when the knob selects
/// them, so the default CH=64 path stays byte-identical:
///
/// * `grim_gdn_chunk64_fwd_wmma12_cs2` - the split fwd kernel. Its step 1 is
///   the default serial substitution; when `GRIM_GDN_SOLVE=inv` is also
///   selected the stamped `grim_gdn_chunk64_fwd_wmma12_inv_cs2` uses the
///   T-matvec solve instead (the `grim_gdn_chunk64_inv_t` precompute comes
///   from the inv arm's own source). Each block writes every token's pre-norm
///   `a_scaled` and its partial sum of `a_scaled^2` to scratch.
/// * `grim_gdn_chunk64_norm_epi` - combines the two block partials (block 0
///   then block 1), applies `1/sqrt(ss * rstd_d^2 + eps)`, the norm weight and
///   the optional SiLU(z) gate, and writes `out_seq`.
pub fn gdn_chunk64_colsplit_kernel_source() -> String {
    let mode =
        gdn_colsplit_mode().expect("gdn_chunk64_colsplit_kernel_source requires GRIM_GDN_COLSPLIT");
    assert_eq!(mode, 2, "only GRIM_GDN_COLSPLIT=2 is stamped");
    let mut src = instantiate_gdn_colsplit_template(gdn_solve_mode() == Some("inv"));
    src.push_str(GDN_COLSPLIT_EPI);
    src
}

/// Epilogue of the `GRIM_GDN_COLSPLIT=2` arm: one 128-thread block per
/// `(chunk, value head, token)`, one thread per value column.
const GDN_COLSPLIT_EPI: &str = r##"
// ============================================================================
// GRIM_GDN_COLSPLIT=2 epilogue: one 128-thread block per (chunk, value head,
// token), one thread per value column. Combines the two per-block partial
// sums of a_scaled^2 -- block 0 (columns 0..63) then block 1 (64..127) --
// and applies the per-token RMS norm, the norm weight and the optional
// SiLU(z) gate. The split fwd kernel wrote a_scaled and the partials to
// scratch.
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
extern "C" __global__ void __launch_bounds__(128) grim_gdn_chunk64_norm_epi(
    const float* __restrict__ a_scr,
    const float* __restrict__ ss_scr,
    const float* __restrict__ norm_weight,
    const float* __restrict__ z_seq,
    float* __restrict__ out_seq,
    int seq_len, int num_v, float eps, int has_z)
{
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int j = threadIdx.x; // 0..127 (value col)
    const int base_t = ch * 64;
    if (base_t + t >= seq_len) return;

    const int value_dim = num_v * 128;
    const float rstd_d = rsqrtf(128.0f);
    const long long tok = ((long long)ch * num_v + h) * 64 + t;
    const float a_scaled = a_scr[tok * 128 + j];
    // Block 0 partial (columns 0..63) then block 1 partial (64..127). The
    // 128-thread 16,8,4,2,1 tree over the four warp partials ends as
    // (p0+p2)+(p1+p3); with only two block partials the closest order is
    // (p0+p1)+(p2+p3), which is what this add computes.
    const float ss = ss_scr[tok * 2 + 0] + ss_scr[tok * 2 + 1];
    const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
    float g = 1.0f;
    if (has_z) {
        g = kda_silu_dev(z_seq[(long long)(base_t + t) * value_dim + h * 128 + j]);
    }
    out_seq[(long long)(base_t + t) * value_dim + h * 128 + j] =
        a_scaled * inv_rms * norm_weight[j] * g;
}
#endif
"##;

/// Stamps the `GRIM_GDN_COLSPLIT=2` fwd arm. The template is a copy of
/// `grim_gdn_chunk64_fwd_wmma12` with 64 threads and 64 local value columns;
/// `use_inv` swaps step 1 for the `GRIM_GDN_SOLVE=inv` T-matvec solve.
fn instantiate_gdn_colsplit_template(use_inv: bool) -> String {
    let (tag, sigt, presolve, solve, postsolve, invdoc) = if use_inv {
        (
            "_inv_cs2",
            "    const float* __restrict__ T_all,\n",
            r#"        const float* T_ch = T_all + ((long long)ch * num_v + h) * (64 * 64);
        // Stage the strict lower triangle of T into the space p16 will use
        // after the W is formed (one row per thread).
        if (jl < 64) {
            const float* T_row = T_ch + jl * 64;
            float* dst = pu.tT + ((jl * (jl - 1)) >> 1);
            for (int s = 0; s < jl; ++s) {
                dst[s] = T_row[s];
            }
        }"#,
            r#"        // 1a. RHS u_t = beta_t * (v_t - exp(g_t) * (nk_t . S_0)) into pw_sh.
        for (int t = 0; t < 64; ++t) {
            if (t < len) {
                const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
                const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);
                const float dec_t = expf(g_sh[t]);
                const float* nk_t = nk_ch + t * 128;
                float pred = 0.0f;
                #pragma unroll
                for (int i = 0; i < 128; ++i) {
                    pred += nk_t[i] * s_reg[i];
                }
                pw_sh[t][jl] = b_sh[t] * (vv - dec_t * pred);
            } else {
                pw_sh[t][jl] = 0.0f;
            }
        }
        // 1b. w_t = sum_{s<=t} T[t][s] u_s. Each t is independent of the
        // others; four accumulators keep four FMA chains in flight.
        for (int t = 0; t < 64; ++t) {
            const float* T_row = pu.tT + ((t * (t - 1)) >> 1);
            float a0 = pw_sh[t][jl];
            float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            int s = 0;
            for (; s + 4 <= t; s += 4) {
                a0 += T_row[s] * pw_sh[s][jl];
                a1 += T_row[s + 1] * pw_sh[s + 1][jl];
                a2 += T_row[s + 2] * pw_sh[s + 2][jl];
                a3 += T_row[s + 3] * pw_sh[s + 3][jl];
            }
            for (; s < t; ++s) {
                a0 += T_row[s] * pw_sh[s][jl];
            }
            const float w = (a0 + a1) + (a2 + a3);
            w16[t][jl] = (_Float16)w;
            w_reg[t] = w;
        }"#,
            r#"        // Stage P_ch into FP16 LDS (T is dead: p16's storage is reused).
        for (int idx = jl; idx < 64 * 64; idx += 64) {
            pu.p16[idx >> 6][idx & 63] = (_Float16)P_ch[idx];
        }"#,
            "\n//\n// With GRIM_GDN_SOLVE=inv the T-matvec solve is used instead of the serial\n// substitution (grim_gdn_chunk64_fwd_wmma12_inv_cs2).",
        )
    } else {
        (
            "_cs2",
            "",
            r#"        // Stage P_ch into FP16 LDS (64 threads x 64 iters = 4096 elems).
        for (int idx = jl; idx < 64 * 64; idx += 64) {
            pu.p16[idx >> 6][idx & 63] = (_Float16)P_ch[idx];
        }"#,
            r#"        // 1. Solve (I + A) w = beta * (v - exp(g) * (nk . S_0)) for this half.
        const float* A_ch = A_all + ((long long)ch * num_v + h) * (64 * 64);
        for (int t = 0; t < 64; ++t) {
            if (t < len) {
                const float* conv_tok = conv_out_seq + (long long)(base_t + t) * conv_dim;
                const float vv = kda_silu_dev(conv_tok[2 * key_dim + h * 128 + j]);
                const float dec_t = expf(g_sh[t]);
                const float* nk_t = nk_ch + t * 128;
                float pred = 0.0f;
                #pragma unroll
                for (int i = 0; i < 128; ++i) {
                    pred += nk_t[i] * s_reg[i];
                }
                float rhs = b_sh[t] * (vv - dec_t * pred);
                const float* A_row = A_ch + t * 64;
                for (int s = 0; s < t; ++s) {
                    rhs -= A_row[s] * w_reg[s];
                }
                w_reg[t] = rhs;
                w16[t][jl] = (_Float16)rhs;
            } else {
                w_reg[t] = 0.0f;
                w16[t][jl] = (_Float16)0.0f;
            }
        }"#,
            "",
            "",
        )
    };

    const TEMPLATE: &str = r##"
// ============================================================================
// GRIM_GDN_COLSPLIT=2 arm of grim_gdn_chunk64_fwd_wmma12: the 128 value
// columns of a head are split across two 64-thread workgroups (grid
// (nv, 2)); block y owns columns [64y, 64y+64) and keeps its own 64 state
// rows, so the solve, the P@W WMMA and the state update stay column-
// independent. The per-token RMS norm is the only cross-column op and moves
// to grim_gdn_chunk64_norm_epi: this kernel writes a_scaled and the per-block
// partial sum of a_scaled^2 to scratch.@INVDOC@
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__)
extern "C" __global__ void __launch_bounds__(64) grim_gdn_chunk64_fwd_wmma12@TAG@(
    const float* __restrict__ conv_out_seq,
    const float* __restrict__ gcum_seq,
    const float* __restrict__ beta_sig_seq,
    const float* __restrict__ A_all,
@SIGT@    const float* __restrict__ P_all,
    const float* __restrict__ nq_all,
    const float* __restrict__ nk_all,
    float* __restrict__ S,
    float* __restrict__ a_scr,
    float* __restrict__ ss_scr,
    int seq_len, int num_v, int num_k)
{
    const int h = blockIdx.x;
    const int y = blockIdx.y;   // 0: columns [0,64), 1: [64,128)
    const int jl = threadIdx.x; // 0..63 (local value col)
    const int j = y * 64 + jl;  // 0..127 (global value col)

    const int key_dim = num_k * 128;
    const int conv_dim = 2 * key_dim + num_v * 128;
    const float rstd_d = rsqrtf(128.0f);

    float* s_row = S + ((long long)h * 128 + j) * 128;
    float s_reg[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_reg[i] = s_row[i];
    }

    __shared__ float g_sh[64];
    __shared__ float b_sh[64];
    __shared__ float p_ss[64][2];
    // 8 KiB (P, then the packed T of the inv arm) + 8 KiB (W half) + 16 KiB
    // (P@W half) + 1 KiB = 33 KiB, well under the 64 KiB RDNA limit.
    __shared__ union {
        _Float16 p16[64][64];
        float tT[2016]; // strict lower triangle of T, row-major packed
    } pu;
    __shared__ _Float16 w16[64][64];
    __shared__ float pw_sh[64][64];

    const int wave = jl >> 5;
    const int lane = jl & 31;
    const int l_rc = lane & 15;
    const int l_hi = lane >> 4;

    const int n_chunks = (seq_len + 63) / 64;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int base_t = ch * 64;
        const int len = (seq_len - base_t < 64) ? (seq_len - base_t) : 64;

        if (jl < len) {
            const long long idx = (long long)(base_t + jl) * num_v + h;
            g_sh[jl] = gcum_seq[idx];
            b_sh[jl] = beta_sig_seq[idx];
        } else {
            g_sh[jl] = 0.0f;
            b_sh[jl] = 0.0f;
        }
        const float* P_ch = P_all + ((long long)ch * num_v + h) * (64 * 64);
        const float* nq_ch = nq_all + ((long long)ch * num_v + h) * (64 * 128);
        const float* nk_ch = nk_all + ((long long)ch * num_v + h) * (64 * 128);
@PRESOLVE@
        __syncthreads();

        float w_reg[64];
@SOLVE@
        __syncthreads();
@POSTSOLVE@
        __syncthreads();

        // 2. Hardware WMMA12 for this half: P[64,64] @ W[64,64] -> pw_sh[64,64]
        // (16 16x16 tiles, 8 per wave32).
        for (int tile = wave; tile < 16; tile += 2) {
            const int tb = tile >> 2; // 0..3 (row block of P)
            const int cb = tile & 3;  // 0..3 (col block of the W half)
            gdn_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int p_row = tb * 16 + l_rc;
            const int w_col = cb * 16 + l_rc;
            // P is lower-triangular: only kb <= tb has non-zeros.
            for (int kb = 0; kb <= tb; ++kb) {
                const int k_base = kb * 16 + l_hi * 8;
                const gdn_h8 a_p = *reinterpret_cast<const gdn_h8*>(&pu.p16[p_row][k_base]);
                gdn_h8 b_w;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    b_w[v] = w16[k_base + v][w_col];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_p, b_w, acc);
            }
            const int out_col = cb * 16 + l_rc;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int out_row = tb * 16 + l_hi * 8 + v;
                pw_sh[out_row][out_col] = acc[v];
            }
        }
        __syncthreads();

        // 3. Combine exp(g_t) * (nq_t . S_0) + pw_sh[t][jl] into pw_sh, then
        // write each token's pre-norm a_scaled and this half's partial sum of
        // a_scaled^2 (kda_block_sum's warp butterfly) to scratch.
        for (int t = 0; t < len; ++t) {
            const float dec_t = expf(g_sh[t]);
            const float* nq_t = nq_ch + t * 128;
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                a += nq_t[i] * s_reg[i];
            }
            pw_sh[t][jl] = (a * dec_t + pw_sh[t][jl]) * rstd_d;
        }
        for (int t = 0; t < len; ++t) {
            a_scr[((long long)(ch * num_v + h) * 64 + t) * 128 + j] = pw_sh[t][jl];
            float v = pw_sh[t][jl] * pw_sh[t][jl];
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor(v, off);
            }
            if (lane == 0) {
                p_ss[t][wave] = v;
            }
        }
        __syncthreads();
        // The zero-padded 16,8,4,2,1 butterfly over two warp partials is
        // exactly p0 + p1, so this stores the block partial in the same
        // addition order the 128-thread reduction uses.
        if (jl < len) {
            ss_scr[((long long)(ch * num_v + h) * 64 + jl) * 2 + y] = p_ss[jl][0] + p_ss[jl][1];
        }

        // 4. Update FP32 state S_end in registers (per column - independent).
        const float g_last = g_sh[len - 1];
        const float dec_end = expf(g_last);
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            s_reg[i] *= dec_end;
        }
        for (int t = 0; t < len; ++t) {
            const float wt = expf(g_last - g_sh[t]) * w_reg[t];
            const float* nk_t = nk_ch + t * 128;
            #pragma unroll
            for (int i = 0; i < 128; ++i) {
                s_reg[i] += nk_t[i] * wt;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 128; ++i) {
        s_row[i] = s_reg[i];
    }
}
#endif
"##;

    TEMPLATE
        .replace("@INVDOC@", invdoc)
        .replace("@TAG@", tag)
        .replace("@SIGT@", sigt)
        .replace("@PRESOLVE@", presolve)
        .replace("@SOLVE@", solve)
        .replace("@POSTSOLVE@", postsolve)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GRIM_GDN_NORM=batch arm: the stamp defines exactly its own entry point,
    /// leaves no template hole, keeps the two butterflies in the helper's
    /// order, and the inv combination restructures the solve arm's output
    /// stage without redefining its entry point.
    #[test]
    fn gdn_norm_arm_source_is_complete() {
        let src = instantiate_gdn_norm_template("batch");
        assert!(src.contains("grim_gdn_chunk64_fwd_wmma12_nbatch"));
        assert!(!src.contains("void grim_gdn_chunk64_fwd_wmma12("));
        for hole in ["@MODE@", "@TAG@", "@NORM3DECL@", "@OUT3@"] {
            assert!(!src.contains(hole), "unsubstituted template hole {hole}");
        }
        assert!(src.contains("__shared__ float p_sh[64][4]"));
        assert!(src.contains("__shared__ float ss_sh[64]"));
        assert!(!src.contains("kda_block_sum(a_scaled"));
        assert_eq!(
            src.matches("for (int off = 16; off > 0; off >>= 1)")
                .count(),
            2,
            "one butterfly per reduction stage"
        );

        let inv = instantiate_gdn_inv_norm_stamp();
        assert!(inv.contains("grim_gdn_chunk64_fwd_wmma12_inv_nbatch("));
        assert!(!inv.contains("void grim_gdn_chunk64_fwd_wmma12_inv("));
        assert!(inv.contains("__shared__ float p_sh[64][4]"));
        assert!(inv.contains("__shared__ float ss_sh[64]"));
        assert!(!inv.contains("kda_block_sum(a_scaled"));
        assert!(
            !inv.contains("grim_gdn_chunk64_inv_t("),
            "inv_t is stamped by the inv arm, not duplicated here"
        );
        assert_eq!(
            inv.matches("#if defined(__gfx1200__) || defined(__gfx1201__)")
                .count(),
            inv.matches("#endif").count(),
            "the derived stamp must be a balanced arch guard"
        );
    }

    /// GRIM_GDN_COLSPLIT=2 arm: each fwd stamp defines exactly its own entry
    /// point, keeps the split inside its 64-column half, and the epilogue
    /// combines block 0's partial before block 1's.
    #[test]
    fn gdn_colsplit_arm_source_is_complete() {
        let serial = instantiate_gdn_colsplit_template(false);
        assert!(serial.contains("grim_gdn_chunk64_fwd_wmma12_cs2("));
        assert!(!serial.contains("grim_gdn_chunk64_fwd_wmma12_inv"));
        assert!(!serial.contains("pu.tT"));
        assert!(serial.contains("__launch_bounds__(64)"));
        assert!(serial.contains("for (int tile = wave; tile < 16; tile += 2)"));
        assert_eq!(
            serial.matches("__shfl_xor").count(),
            1,
            "one warp butterfly per token"
        );
        for hole in [
            "@INVDOC@",
            "@TAG@",
            "@SIGT@",
            "@PRESOLVE@",
            "@SOLVE@",
            "@POSTSOLVE@",
        ] {
            assert!(!serial.contains(hole), "unsubstituted template hole {hole}");
        }

        let inv = instantiate_gdn_colsplit_template(true);
        assert!(inv.contains("grim_gdn_chunk64_fwd_wmma12_inv_cs2("));
        assert!(!inv.contains("void grim_gdn_chunk64_fwd_wmma12_cs2("));
        assert!(inv.contains("pu.tT"));
        assert!(inv.contains("const float* __restrict__ T_all,"));

        assert!(GDN_COLSPLIT_EPI.contains("grim_gdn_chunk64_norm_epi("));
        assert!(GDN_COLSPLIT_EPI.contains("ss_scr[tok * 2 + 0] + ss_scr[tok * 2 + 1]"));
        assert_eq!(
            GDN_COLSPLIT_EPI
                .matches("#if defined(__gfx1200__) || defined(__gfx1201__)")
                .count(),
            GDN_COLSPLIT_EPI.matches("#endif").count(),
            "the epilogue must be a balanced arch guard"
        );
    }

    /// One CH stamp must define all three kernels, leave no `@TOKEN@` hole
    /// unfilled (a missed replacement would be a HIP compile error far from
    /// here) and define no entry point of another arm.
    fn assert_gdn_chunk_stamp(ch: u32, src: &str) {
        for stage in ["prep_cumsum", "kkt_wmma12", "fwd_wmma12"] {
            let name = format!("grim_gdn_chunk{ch}_{stage}");
            assert!(src.contains(&name), "missing {name} in CH={ch} source");
        }
        if let Some(pos) = src.find('@') {
            let start = src[..pos].rfind('\n').map(|i| i + 1).unwrap_or(0);
            let end = src[pos..].find('\n').map(|i| pos + i).unwrap_or(src.len());
            panic!(
                "unsubstituted template token in CH={ch} source: {:?}",
                &src[start..end]
            );
        }
        // Addressing derived from the chunk length: CHxCH Gram LDS, 128-wide
        // Q/K rows, kkt tile grid side*side, fwd grid side*8.
        let side = ch as usize / 16;
        for needle in [
            format!("p16[{ch}][{ch}]"),
            format!("ks16[{ch}][128]"),
            format!("tile < {};", side * side),
            format!("tile < {};", side * 8),
        ] {
            assert!(
                src.contains(&needle),
                "CH={ch} source missing addressing {needle:?}"
            );
        }
        // The stamps must never shadow another arm's entry points (comments
        // may still name the CH=64 kernel they were derived from).
        for other in [16, 32, 64] {
            if other == ch {
                continue;
            }
            assert!(
                !src.contains(&format!("void grim_gdn_chunk{other}_")),
                "CH={ch} source shadows a CH={other} entry point"
            );
        }
    }

    /// Both instantiated arms stamp cleanly; CH=64 is the hand-written
    /// default in `OTHER_KERNEL_SOURCE` and is not stamped.
    #[test]
    fn gdn_chunk_stamps_are_fully_substituted() {
        assert_gdn_chunk_stamp(32, &gdn_chunk32_kernel_source());
        assert_gdn_chunk_stamp(16, &gdn_chunk16_kernel_source());
    }

    /// GRIM_GDN_SOLVE=inv arm: both entry points are present and T/u overlap
    /// existing LDS planes instead of growing the 57,984 B static budget.
    #[test]
    fn gdn_inv_arm_source_is_complete() {
        let src = gdn_chunk64_inv_kernel_source();
        for name in ["grim_gdn_chunk64_inv_t", "grim_gdn_chunk64_fwd_wmma12_inv"] {
            assert!(src.contains(name), "inv arm missing {name}");
        }
        assert!(src.contains("float tT[2016]"), "T must be packed");
        assert!(
            src.contains("_Float16 p16[64][64]") && src.contains("float tT[2016]"),
            "T must share p16's storage"
        );
        assert!(
            !src.contains("__shared__ float tT"),
            "T must not be a separate LDS plane"
        );
    }

    /// GRIM_GDN_GLD arms: each stamp defines exactly its own entry point
    /// (never the default one), leaves no template hole, and uses the LDS
    /// plane only for the two staging arms - 57,984 B + 4,096 B = 62,080 B,
    /// still under the 64 KiB RDNA limit.
    #[test]
    fn gdn_gld_arm_sources_are_complete() {
        for mode in ["vec", "prefetch", "lds"] {
            let src = instantiate_gdn_gld_template(mode);
            let entry = format!("grim_gdn_chunk64_fwd_wmma12_g{mode}");
            assert!(src.contains(&entry), "GLD={mode} missing {entry}");
            assert!(
                !src.contains("void grim_gdn_chunk64_fwd_wmma12("),
                "GLD={mode} must not redefine the default entry point"
            );
            for hole in [
                "@MODE@",
                "@TAG@",
                "@GLDLDS@",
                "@PREDCODE@",
                "@OUTCODE@",
                "@CARRYCODE@",
            ] {
                assert!(
                    !src.contains(hole),
                    "GLD={mode} has an unsubstituted template hole {hole}"
                );
            }
            if mode == "vec" {
                assert!(
                    src.contains("reinterpret_cast<const float4*>"),
                    "vec arm must load float4"
                );
                assert!(!src.contains("s_gld"), "vec arm must not add an LDS plane");
            } else {
                assert!(
                    src.contains("__shared__ float s_gld[8][128]"),
                    "GLD={mode} must use the 4 KiB staging plane"
                );
                assert!(
                    src.contains("__syncthreads()"),
                    "GLD={mode} staging must synchronize"
                );
            }
            // Same FMA order: every arm accumulates element i in order.
            let ordered = match mode {
                "vec" => {
                    src.contains("pred += x.x * s_reg[i4 * 4 + 0]")
                        && src.contains("a += x.x * s_reg[i4 * 4 + 0]")
                        && src.contains("s_reg[i4 * 4 + 0] += x.x * wt;")
                }
                "lds" => {
                    src.contains("pred += s_gld[t & 7][i] * s_reg[i]")
                        && src.contains("a += s_gld[t & 7][i] * s_reg[i]")
                }
                _ => src.contains("pred += s_gld[(t >> 2 & 1) * 4 + (t & 3)][i] * s_reg[i]"),
            };
            assert!(ordered, "GLD={mode} lost the ordered accumulation");
        }
    }

    #[test]
    fn test_kda_mla_short_conv_kernel_presence() {
        assert!(OTHER_KERNEL_SOURCE.contains("grim_short_conv1d_causal_step"));
        assert!(OTHER_KERNEL_SOURCE.contains("grim_kda_gated_delta_rule_step"));
        assert!(OTHER_KERNEL_SOURCE.contains("grim_mla_q_kv_norm_split"));
    }

    /// P3 (4th fused backward kernel): the embedding scatter-add must be in
    /// the JIT module source together with its zero-fill prologue kernel.
    #[test]
    fn test_embedding_backward_kernel_presence() {
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_embedding_backward"),
            "grim_embedding_backward kernel missing from OTHER_KERNEL_SOURCE"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_zero_f32"),
            "grim_zero_f32 prologue kernel missing from OTHER_KERNEL_SOURCE"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("atomicAdd"),
            "embedding scatter-add must accumulate with atomicAdd"
        );
    }

    /// `grim_rope_yarn` must carry the full YaRN / partial-rotary contract in
    /// the kernel source so the JIT compiler can resolve all referenced symbols.
    #[test]
    fn test_rope_yarn_kernel_presence() {
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_rope_yarn"),
            "grim_rope_yarn kernel missing from OTHER_KERNEL_SOURCE"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("inv_freq"),
            "inv_freq param missing from grim_rope_yarn"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("mscale"),
            "mscale param missing from grim_rope_yarn"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("rotary_half"),
            "rotary_half param missing from grim_rope_yarn"
        );
    }

    /// `grim_scale_bias_epilogue` must be present in the HIP source so the JIT
    /// module can resolve it by entry name (same convention as broadcast_bias).
    #[test]
    fn test_scale_bias_epilogue_kernel_presence() {
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_scale_bias_epilogue"),
            "grim_scale_bias_epilogue kernel missing from OTHER_KERNEL_SOURCE"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("a_scale"),
            "a_scale param missing from grim_scale_bias_epilogue"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("b_scale"),
            "b_scale param missing from grim_scale_bias_epilogue"
        );
    }

    #[test]
    fn test_all_reduce_accum_f16_bf16_presence() {
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_all_reduce_accum_f16"),
            "grim_all_reduce_accum_f16 kernel missing from OTHER_KERNEL_SOURCE"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_all_reduce_accum_bf16"),
            "grim_all_reduce_accum_bf16 kernel missing from OTHER_KERNEL_SOURCE"
        );
    }

    // ── SPEED-ROC: FP16 activation quantization tests ──────────────────────────

    #[test]
    fn source_contains_fp16_quantize_kernel() {
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_quantize_fp16"),
            "FP16 quantization kernel must be JIT-discoverable"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_dequantize_fp16"),
            "FP16 dequantization kernel must be JIT-discoverable"
        );
    }

    #[test]
    fn fp16_kernel_converts_types() {
        assert!(
            OTHER_KERNEL_SOURCE.contains("(_Float16)src[i]"),
            "quantize kernel must cast float to _Float16"
        );
        assert!(
            OTHER_KERNEL_SOURCE.contains("(float)src[i]"),
            "dequantize kernel must cast _Float16 to float"
        );
    }

    /// SPEED-DOT-OPFUSE (Phase 4a): `grim_rmsnorm_rope` must be present in OTHER_KERNEL_SOURCE.
    #[test]
    fn test_rmsnorm_rope_kernel_presence() {
        assert!(
            OTHER_KERNEL_SOURCE.contains("grim_rmsnorm_rope"),
            "grim_rmsnorm_rope kernel missing from OTHER_KERNEL_SOURCE"
        );
    }

    #[test]
    fn test_reduction_kernels_presence() {
        assert!(OTHER_KERNEL_SOURCE.contains("grim_reduce_sum_stage1"));
        assert!(OTHER_KERNEL_SOURCE.contains("grim_reduce_sum_stage2"));
        assert!(OTHER_KERNEL_SOURCE.contains("grim_reduce_max_stage1"));
        assert!(OTHER_KERNEL_SOURCE.contains("grim_reduce_max_stage2"));
        assert!(OTHER_KERNEL_SOURCE.contains("grim_argmax_stage1"));
        assert!(OTHER_KERNEL_SOURCE.contains("grim_argmax_stage2"));
    }
}
