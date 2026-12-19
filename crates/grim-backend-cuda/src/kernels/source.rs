//! CUDA kernel source strings for Grim.

pub const KERNELS_SOURCE: &str = r#"
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// CM-1 elementwise helpers: each thread owns one float4 group when the
// pointers are 16-byte aligned, and the last thread sweeps the n % 4 tail as
// scalars. Correct whether the kernel is launched over n or ceil(n/4) threads.
__device__ __forceinline__ int grim_vec_base(int n, int* count) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int quads = n >> 2;
    if (t < quads) { *count = 4; return t << 2; }
    if (t == quads) { *count = n - (quads << 2); return quads << 2; }
    *count = 0;
    return n;
}

__device__ __forceinline__ bool grim_vec4_aligned2(const void* a, const void* b) {
    return (((uintptr_t)a | (uintptr_t)b) & 15u) == 0;
}

__device__ __forceinline__ bool grim_vec4_aligned3(const void* a, const void* b, const void* c) {
    return (((uintptr_t)a | (uintptr_t)b | (uintptr_t)c) & 15u) == 0;
}

extern "C" __global__ __launch_bounds__(256) void grim_add(float* a, float* b, float* c, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned3(a + i, b + i, c + i)) {
        const float4 va = __ldg((const float4*)(a + i));
        const float4 vb = __ldg((const float4*)(b + i));
        float4 vc;
        vc.x = va.x + vb.x;
        vc.y = va.y + vb.y;
        vc.z = va.z + vb.z;
        vc.w = va.w + vb.w;
        *((float4*)(c + i)) = vc;
    } else {
        for (int j = i; j < i + count; ++j) {
            c[j] = a[j] + b[j];
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void grim_mul(float* a, float* b, float* c, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned3(a + i, b + i, c + i)) {
        const float4 va = __ldg((const float4*)(a + i));
        const float4 vb = __ldg((const float4*)(b + i));
        float4 vc;
        vc.x = va.x * vb.x;
        vc.y = va.y * vb.y;
        vc.z = va.z * vb.z;
        vc.w = va.w * vb.w;
        *((float4*)(c + i)) = vc;
    } else {
        for (int j = i; j < i + count; ++j) {
            c[j] = a[j] * b[j];
        }
    }
}

// Shared per-element bodies so the float4 lanes and the scalar tail evaluate
// the identical expression (bit-for-bit the same activation math).

// g / (1 + exp(-g)) without the IEEE divide's slow-path branch: ex2.approx on
// the same scaled exponent the compiler emits, a reciprocal refined by one
// Newton step, and the three cases the divide's range check exists for
// selected instead of branched on. Ported from Basalt-Ada
// include/basalt/kernels/silu.cuh:19-34, where tests prove it bitwise equal to
// the plain expression over all 2^32 inputs.
__device__ __forceinline__ float grim_silu_quotient(float g) {
    float t = __fmul_rn(g, -1.4426950216293334961f);
    const bool low = t < -126.0f;
    t = low ? __fmul_rn(t, 0.5f) : t;
    float e;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
    e = low ? __fmul_rn(e, e) : e;
    const float d = __fadd_rn(e, 1.0f);
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(d));
    y = __fmaf_rn(y, __fmaf_rn(-d, y, 1.0f), y);
    const float q0 = __fmaf_rn(g, y, 0.0f);
    float q = __fmaf_rn(y, __fmaf_rn(-d, q0, g), q0);
    q = d == INFINITY ? __fmul_rn(g, 0.0f) : q;
    return (g == 0.0f || g == INFINITY) ? g : q;
}

__device__ __forceinline__ float grim_silu_mul1(float g, float u) {
    return grim_silu_quotient(g) * u;
}

extern "C" __global__ __launch_bounds__(256) void grim_silu_mul(float* gate, float* up, float* out, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned3(gate + i, up + i, out + i)) {
        const float4 g = __ldg((const float4*)(gate + i));
        const float4 u = __ldg((const float4*)(up + i));
        float4 o;
        o.x = grim_silu_mul1(g.x, u.x);
        o.y = grim_silu_mul1(g.y, u.y);
        o.z = grim_silu_mul1(g.z, u.z);
        o.w = grim_silu_mul1(g.w, u.w);
        *((float4*)(out + i)) = o;
    } else {
        for (int j = i; j < i + count; ++j) {
            out[j] = grim_silu_mul1(gate[j], up[j]);
        }
    }
}

__device__ __forceinline__ float grim_gelu_tanh_mul1(float x, float u) {
    // sqrt(2/pi) = 0.7978845608f
    float tanh_in = 0.7978845608f * (x + 0.044715f * x * x * x);
    float gelu = 0.5f * x * (1.0f + tanhf(tanh_in));
    return gelu * u;
}

extern "C" __global__ void grim_gelu_tanh_mul(const float* gate, const float* up, float* out, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned3(gate + i, up + i, out + i)) {
        const float4 g = __ldg((const float4*)(gate + i));
        const float4 u = __ldg((const float4*)(up + i));
        float4 o;
        o.x = grim_gelu_tanh_mul1(g.x, u.x);
        o.y = grim_gelu_tanh_mul1(g.y, u.y);
        o.z = grim_gelu_tanh_mul1(g.z, u.z);
        o.w = grim_gelu_tanh_mul1(g.w, u.w);
        *((float4*)(out + i)) = o;
    } else {
        for (int j = i; j < i + count; ++j) {
            out[j] = grim_gelu_tanh_mul1(gate[j], up[j]);
        }
    }
}

extern "C" __global__ void grim_tanh(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = tanhf(x[i]);
}

extern "C" __global__ void grim_silu_mul_backward(
    const float* gate,
    const float* up,
    const float* dw,
    float* df,
    float* de,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float s = 1.0f / (1.0f + expf(-g));
    float silu = g * s;
    float dsilu = s * (1.0f + g * (1.0f - s));
    df[i] = silu * dw[i];
    de[i] = up[i] * dsilu * dw[i];
}

extern "C" __global__ __launch_bounds__(256) void grim_rms_norm(float* x, float* w, float* out,
                                         int row_len, float eps, int total) {
    // One warp per row: each lane strides the row, then a warp shuffle
    // reduces the sum of squares. (Was one thread per element, each thread
    // rescanning its whole row - O(row_len^2) reads per row.)
    const int rows = total / row_len;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    float* out_row = out + (size_t)warp_id * row_len;

    float ss = 0.0f;
    for (int col = lane; col < row_len; col += 32) {
        float val = x_row[col];
        ss += val * val;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float rms = sqrtf(ss / (float)row_len + eps);
    for (int col = lane; col < row_len; col += 32) {
        out_row[col] = x_row[col] * w[col] / rms;
    }
}

// Fused Add + RMSNorm: y_out = x + residual; norm_out = rms_norm(y_out, w, eps).
// Mirrors the ROCm `grim_add_rms_norm` HIP kernel and the Metal `grim_add_rms_norm` MSL shader 1:1 - no.
extern "C" __global__ __launch_bounds__(256) void grim_add_rms_norm(const float* x, const float* residual,
                                             float* w, float* y_out, float* norm_out,
                                             int row_len, float eps, int total) {
    // One warp per row, as grim_rms_norm: strided reads plus a warp-shuffle
    // reduction instead of each thread rescanning the row.
    const int rows = total / row_len;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    const float* r_row = residual + (size_t)warp_id * row_len;
    float* y_row = y_out + (size_t)warp_id * row_len;
    float* n_row = norm_out + (size_t)warp_id * row_len;

    float ss = 0.0f;
    for (int col = lane; col < row_len; col += 32) {
        float y = x_row[col] + r_row[col];
        y_row[col] = y;
        ss += y * y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float rms = sqrtf(ss / (float)row_len + eps);
    for (int col = lane; col < row_len; col += 32) {
        n_row[col] = y_row[col] * w[col] / rms;
    }
}

// RMSNorm backward, one warp per row:
//   dx[i] = (w[i]/rms)*g[i] - x[i] * sum_j(g[j]*w[j]*x[j]) / (row_len * rms^3)
//   dw[i] = sum_rows g[row,i] * x[row,i] / rms_row   (atomic; dw is zero-filled first)
extern "C" __global__ void grim_rmsnorm_backward(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ out_grad,
    float* __restrict__ dx,
    float* __restrict__ dw,
    int row_len,
    float eps,
    int total
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * row_len;
    const float* g_row = out_grad + (size_t)warp_id * row_len;
    float* dx_row = dx + (size_t)warp_id * row_len;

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
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
        sum_g_w_x += __shfl_xor_sync(0xffffffffu, sum_g_w_x, off);
    }
    float rms = sqrtf(ss / (float)row_len + eps);
    float rms_inv = 1.0f / rms;
    float scale_sub = (sum_g_w_x / (float)row_len) * (rms_inv * rms_inv * rms_inv);

    for (int col = lane; col < row_len; col += 32) {
        float xv = x_row[col];
        float gv = g_row[col];
        float wv = w[col];
        dx_row[col] = (wv * rms_inv) * gv - xv * scale_sub;
        atomicAdd(&dw[col], gv * xv * rms_inv);
    }
}

extern "C" __global__ __launch_bounds__(256) void grim_softmax(float* x, float* out, int last_dim, int total) {
    // One warp per row: strided max and sum via warp shuffles, then a strided
    // write. (Was one thread per element, each thread rescanning its row.)
    const int rows = total / last_dim;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;
    const float* x_row = x + (size_t)warp_id * last_dim;
    float* out_row = out + (size_t)warp_id * last_dim;

    float max_val = -1e30f;
    for (int j = lane; j < last_dim; j += 32) {
        max_val = fmaxf(max_val, x_row[j]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_val = fmaxf(max_val, __shfl_xor_sync(0xffffffffu, max_val, off));
    }

    float sum = 0.0f;
    for (int j = lane; j < last_dim; j += 32) {
        sum += expf(x_row[j] - max_val);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }

    for (int j = lane; j < last_dim; j += 32) {
        out_row[j] = expf(x_row[j] - max_val) / sum;
    }
}

// Reverse-mode autodiff for Softmax, one warp per row:
// dx_i = s_i * (g_i - sum_j g_j * s_j)
extern "C" __global__ void grim_softmax_backward(
    const float* __restrict__ out_grad,
    const float* __restrict__ s_out,
    float* __restrict__ dx,
    int row_len,
    int total
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int rows = total / row_len;
    if (warp_id >= rows) return;
    const float* g_row = out_grad + (size_t)warp_id * row_len;
    const float* s_row = s_out + (size_t)warp_id * row_len;
    float* dx_row = dx + (size_t)warp_id * row_len;

    float sum_g_s = 0.0f;
    for (int col = lane; col < row_len; col += 32) {
        sum_g_s += g_row[col] * s_row[col];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g_s += __shfl_xor_sync(0xffffffffu, sum_g_s, off);
    }
    for (int col = lane; col < row_len; col += 32) {
        dx_row[col] = s_row[col] * (g_row[col] - sum_g_s);
    }
}

// Fused log-softmax VJP (cross-entropy / preference-training gradient):
// dL/dz = dL/dlogp * (onehot(target) - softmax(logits)); ignored rows are zero.
__device__ __forceinline__ float warp_reduce_max_vjp(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_vjp(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

extern "C" __global__ void grim_log_softmax_vjp_kernel(
    const float* logits,
    const unsigned int* targets,
    float* grad_out,
    float d_loss_d_logp,
    unsigned int ignore_index,
    int vocab_size,
    int seq_len
) {
    int row = blockIdx.x;
    if (row >= seq_len) return;

    unsigned int target = targets[row];
    if (target == ignore_index || target >= (unsigned int)vocab_size) {
        for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            grad_out[row * vocab_size + v] = 0.0f;
        }
        return;
    }

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const float* row_logits = &logits[row * vocab_size];

    // 1. Threadblock-level maximum reduction.
    float local_max = -3.402823466e+38f;
    for (int v = tid; v < vocab_size; v += bdim) {
        local_max = fmaxf(local_max, row_logits[v]);
    }
    __shared__ float s_max[64];
    float w_max = warp_reduce_max_vjp(local_max);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) s_max[wid] = w_max;
    __syncthreads();

    float row_max = (tid < (bdim / 32)) ? s_max[tid] : -3.402823466e+38f;
    row_max = warp_reduce_max_vjp(row_max);
    __shared__ float final_max;
    if (tid == 0) final_max = row_max;
    __syncthreads();
    row_max = final_max;

    // 2. Threadblock-level denominator sum reduction.
    float local_sum = 0.0f;
    for (int v = tid; v < vocab_size; v += bdim) {
        local_sum += expf(row_logits[v] - row_max);
    }
    float w_sum = warp_reduce_sum_vjp(local_sum);
    __shared__ float s_sum[64];
    if (lane == 0) s_sum[wid] = w_sum;
    __syncthreads();

    float row_sum = (tid < (bdim / 32)) ? s_sum[tid] : 0.0f;
    row_sum = warp_reduce_sum_vjp(row_sum);
    __shared__ float final_sum;
    if (tid == 0) final_sum = row_sum;
    __syncthreads();
    row_sum = final_sum;
    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    // 3. Write the analytical VJP gradient.
    float* row_grad = &grad_out[row * vocab_size];
    for (int v = tid; v < vocab_size; v += bdim) {
        float prob = expf(row_logits[v] - row_max) * inv_sum;
        float delta = (v == (int)target) ? 1.0f : 0.0f;
        row_grad[v] = d_loss_d_logp * (delta - prob);
    }
}

extern "C" __global__ void grim_embedding(const float* weight, const int* indices, float* out,
                                          int embedding_dim, int num_indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_indices * embedding_dim;
    if (idx >= total) return;

    int token_idx = idx / embedding_dim;
    int embed_offset = idx % embedding_dim;

    int word_idx = indices[token_idx];
    out[idx] = weight[word_idx * embedding_dim + embed_offset];
}

// Plain f32 zero-fill on the device stream (used before atomic accumulators).
extern "C" __global__ void grim_zero_f32(float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = 0.0f;
}

// Reverse-mode autodiff for token-embedding lookup:
// dweight[token_ids[t], :] += out_grad[t, :]  (dweight is zero-filled first).
extern "C" __global__ void grim_embedding_backward(
    const float* __restrict__ out_grad,
    const unsigned int* __restrict__ token_ids,
    float* __restrict__ dweight,
    int num_tokens,
    int hidden_dim,
    int vocab_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * hidden_dim;
    if (idx >= total) return;
    int t = idx / hidden_dim;
    int d = idx - t * hidden_dim;
    unsigned int tok = token_ids[t];
    if (tok >= (unsigned int)vocab_size) return;
    atomicAdd(&dweight[(size_t)tok * hidden_dim + d], out_grad[idx]);
}

// Tiled 2-D f32 transpose: [rows, cols] -> [cols, rows]. The 32x32 shared tile
// is padded by one column to dodge bank conflicts; ragged edges are guarded.
#define GRIM_TRANSPOSE_TILE 32
extern "C" __global__ void grim_transpose_2d(
    const float* __restrict__ in,
    float* __restrict__ out,
    int rows,
    int cols
) {
    __shared__ float tile[GRIM_TRANSPOSE_TILE][GRIM_TRANSPOSE_TILE + 1];

    int x = blockIdx.x * GRIM_TRANSPOSE_TILE + threadIdx.x; // col in the input
    int y = blockIdx.y * GRIM_TRANSPOSE_TILE + threadIdx.y; // row in the input
    if (x < cols) {
        for (int j = 0; j < GRIM_TRANSPOSE_TILE; j += blockDim.y) {
            if (y + j < rows) {
                tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * cols + x];
            }
        }
    }
    __syncthreads();

    x = blockIdx.y * GRIM_TRANSPOSE_TILE + threadIdx.x; // row in the output
    y = blockIdx.x * GRIM_TRANSPOSE_TILE + threadIdx.y; // col in the output
    if (x < rows) {
        for (int j = 0; j < GRIM_TRANSPOSE_TILE; j += blockDim.y) {
            if (y + j < cols) {
                out[(size_t)(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
            }
        }
    }
}

// In-place RMSNorm: one block per row. The block reduces the row's sum of
// squares through shared memory (256 threads = the launched block size), then
// scales the row back over itself, so no output buffer is allocated.
extern "C" __global__ void grim_rms_norm_inplace(
    float* __restrict__ x,
    const float* __restrict__ w,
    int row_len,
    float eps
) {
    __shared__ float ss_shared[256];
    const int row = blockIdx.x;
    float* x_row = x + (size_t)row * row_len;

    float ss = 0.0f;
    for (int j = threadIdx.x; j < row_len; j += blockDim.x) {
        float v = x_row[j];
        ss += v * v;
    }
    ss_shared[threadIdx.x] = ss;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            ss_shared[threadIdx.x] += ss_shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv_rms = rsqrtf(ss_shared[0] / (float)row_len + eps);
    for (int j = threadIdx.x; j < row_len; j += blockDim.x) {
        x_row[j] = x_row[j] * inv_rms * w[j];
    }
}

// Byte-gather of packed rows: out[i, :] = packed[indices[i], :] with a row of
// `row_bytes` raw bytes. `embedding_packed` uses it to compact the selected
// rows of a packed quantized table before the per-scheme dequant kernels
// decode them, so the gather stays format-agnostic.
extern "C" __global__ void grim_gather_rows_bytes(
    const unsigned char* __restrict__ packed,
    const int* __restrict__ indices,
    unsigned char* __restrict__ out,
    int row_bytes,
    int total_bytes
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_bytes) return;
    int row = i / row_bytes;
    int off = i - row * row_bytes;
    out[i] = packed[(size_t)indices[row] * row_bytes + off];
}

extern "C" __global__ void grim_qkv_attention(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    float* __restrict__ out_max,
    float* __restrict__ out_sum,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window,        // sliding-window size (0 = no window). Each query
                        // attends max(0, abs_i - window + 1) ..= abs_i.
                        // Pass 0 for full causal attention (no window).
    float softcap,      // logit softcapping cap (e.g. 50.0f for Gemma-2). Pass <=0.0f to disable.
    const float* __restrict__ alibi_slopes, // [num_heads] or NULL
    int has_alibi
) {
    const int i = blockIdx.x;             // query pos (0..seq_len)
    const int h = blockIdx.y;             // head idx
    if (i >= seq_len || h >= num_heads) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (i * num_heads + h) * head_dim;
    const int abs_i = cache_offset + i;

    const int tid = threadIdx.x;
    const int wave_size = 32; // warp size
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = 256 / wave_size;

    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][256];

    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = (window > 0 && abs_i >= window) ? abs_i - window + 1 : 0;
    const int range_len = hi - lo;        // may be 0 if lo >= hi (empty window)

    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const float* __restrict__ k_head = &k_tensor[kv_head * head_dim];
    const float* __restrict__ v_head = &v_tensor[kv_head * head_dim];

    for (int j = j_start; j < j_end; ++j) {
        // j is an offset into [0, range_len); the real KV index is j + lo.
        const int kj = j + lo;
        float score = 0.0f;
        #pragma unroll
        for (int dim = 0; dim < 256; ++dim) {
            if (dim < head_dim) {
                score += q[q_offset + dim] * k_head[kj * (num_kv_heads * head_dim) + dim];
            }
        }
        score *= inv_sqrt_d;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }
        if (has_alibi && alibi_slopes != 0) {
            score += alibi_slopes[h] * (float)(kj - abs_i);
        }

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);

        running_sum = running_sum * scale_old + scale_new;
        for (int chunk = 0; chunk < 8; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_head[kj * (num_kv_heads * head_dim) + d];
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    for (int chunk = 0; chunk < 8; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float m_final = s_max[0];
            float sum_final = s_sum[0];
            float acc_final = s_acc[0][d];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (w >= num_waves) break;
                const float mw = s_max[w];
                const float uw = s_sum[w];
                const float aw = s_acc[w][d];
                const float m_new = fmaxf(m_final, mw);
                const float scale_a = expf(m_final - m_new);
                const float scale_b = expf(mw - m_new);
                sum_final = sum_final * scale_a + uw * scale_b;
                acc_final = acc_final * scale_a + aw * scale_b;
                m_final = m_new;
            }
            const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
            out[q_offset + d] = acc_final * inv_sum;
        }
    }
}

// ── FP16 tensor-core dense attention (sm_80+) ─────────────────────────────
//
// One warp owns a 16-row query tile (the m16 of the MMA) and walks the KV
// range in shared-memory tiles of 32 tokens. QK^T and PV are
// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` with f16 operands and
// f32 accumulation; the online softmax stays f32. K/V are staged in shared
// memory as f16 with an ldmatrix-compatible layout (row stride padded by 8
// halfs: 4 banks of skew per row, so an 8-row ldmatrix phase hits all 32
// banks once). V is additionally staged as its f16 residual and P is split
// into hi + lo, so PV accumulates P*V to ~22 mantissa bits instead of 11.
//
// The scalar `grim_qkv_attention` above stays the fallback and the only path
// for softcap / ALiBi, head_dim not a multiple of 32, head_dim > 128, or a
// pre-sm_80 device (the host checks; this file only compiles the body for
// __CUDA_ARCH__ >= 800).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

#define GRIM_MMA_TILE 32                        // KV tokens staged per tile
#define GRIM_MMA_ROWS 16                        // query rows per warp (m16)
#define GRIM_MMA_WARPS 8
#define GRIM_MMA_ROWS_BLOCK (GRIM_MMA_ROWS * GRIM_MMA_WARPS)
#define GRIM_MMA_MAX_HD 128                     // widest head the MMA path takes
#define GRIM_MMA_MAX_NK (GRIM_MMA_MAX_HD / 16)   // k16 chunks of the QK dot
#define GRIM_MMA_MAX_NH (GRIM_MMA_MAX_HD / 8)    // n8 tiles of the output

// four 8x8 b16 matrices from shared memory (the A operand, or K as B)
__device__ __forceinline__ void grim_ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
}

// four 8x8 b16 matrices from shared memory, transposed (V as the B of PV)
__device__ __forceinline__ void grim_ldsm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
}

// c += a * b, m16n8k16, f16 operands accumulated in f32
__device__ __forceinline__ void grim_mma16816h(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// f32 as f16 saturated to the finite range: an Inf operand would turn a whole
// MMA tile's accumulator into NaN, a saturated one only skews its own term.
__device__ __forceinline__ __half grim_f32_to_h(float v) {
    return __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// two f32 as one packed f16 pair (low half = lo)
__device__ __forceinline__ uint32_t grim_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_mma(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window
) {
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int kv_stride = num_kv_heads * head_dim;
    const int hd_pad = head_dim + 8;   // ldmatrix bank-skew padding

    extern __shared__ __half grim_smem[];
    __half* s_k = grim_smem;                          // [GRIM_MMA_TILE][hd_pad]
    __half* s_v = grim_smem + GRIM_MMA_TILE * hd_pad; // [GRIM_MMA_TILE][hd_pad]
    __half* s_vlo = s_v + GRIM_MMA_TILE * hd_pad;     // V residual, same layout

    const int row_base = blockIdx.x * GRIM_MMA_ROWS_BLOCK + warp * GRIM_MMA_ROWS;
    const int nk = head_dim >> 4;
    const int nh = head_dim >> 3;

    const int r0 = lane >> 2;        // row pair this lane owns: r0 and r0 + 8
    const int c0 = (lane & 3) * 2;   // two adjacent KV columns / output dims

    if (head_dim > GRIM_MMA_MAX_HD || (head_dim & 31) != 0) {
        // The host gates this out; leave NaNs so a wrong launch is visible.
        if (warp == 0) {
            for (int c = 0; c < 8; ++c) {
                const int d = lane + c * 32;
                if (d < head_dim) {
                    const int row = blockIdx.x * GRIM_MMA_ROWS_BLOCK + r0;
                    if (row < seq_len) {
                        out[((long long)(row * num_heads + h)) * head_dim + d] = nanf("");
                    }
                }
            }
        }
        return;
    }

    // Q A-fragments, one per k16 chunk, loaded once per warp (rows clamped for
    // the tail block; their stores are masked below).
    uint32_t qa[GRIM_MMA_MAX_NK][4];
    {
        const int rq0 = (row_base + r0) < seq_len ? (row_base + r0) : (seq_len - 1);
        const int rq1 = (row_base + r0 + 8) < seq_len ? (row_base + r0 + 8) : (seq_len - 1);
        const float* q0 = q + (long long)(rq0 * num_heads + h) * head_dim;
        const float* q1 = q + (long long)(rq1 * num_heads + h) * head_dim;
        #pragma unroll
        for (int kc = 0; kc < GRIM_MMA_MAX_NK; ++kc) {
            if (kc < nk) {
                const int c = kc * 16 + c0;
                qa[kc][0] = grim_pack_h2(q0[c], q0[c + 1]);
                qa[kc][1] = grim_pack_h2(q1[c], q1[c + 1]);
                qa[kc][2] = grim_pack_h2(q0[c + 8], q0[c + 9]);
                qa[kc][3] = grim_pack_h2(q1[c + 8], q1[c + 9]);
            }
        }
    }

    const int row0 = row_base + r0;
    const int row1 = row0 + 8;
    const int abs0 = cache_offset + row0;
    const int abs1 = cache_offset + row1;
    const int lo0 = (window > 0 && abs0 >= window) ? (abs0 - window + 1) : 0;
    const int lo1 = (window > 0 && abs1 >= window) ? (abs1 - window + 1) : 0;

    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    float o[GRIM_MMA_MAX_NH][4];
    #pragma unroll
    for (int t = 0; t < GRIM_MMA_MAX_NH; ++t) {
        o[t][0] = 0.0f; o[t][1] = 0.0f; o[t][2] = 0.0f; o[t][3] = 0.0f;
    }

    // Every warp walks the same tile sequence (they share the staging
    // barriers), so the bound is the BLOCK's last row's causal limit - a
    // per-warp bound would diverge the barriers.
    const int last_row = blockIdx.x * GRIM_MMA_ROWS_BLOCK + GRIM_MMA_ROWS_BLOCK - 1;
    const int last_abs = cache_offset + ((last_row < seq_len) ? last_row : (seq_len - 1));
    const int block_hi = (last_abs + 1 < kv_seq_len) ? (last_abs + 1) : kv_seq_len;
    const bool active = row_base < seq_len;

    for (int t0 = 0; t0 < block_hi; t0 += GRIM_MMA_TILE) {
        const int elems = GRIM_MMA_TILE * head_dim;
        for (int e = tid; e < elems; e += (int)blockDim.x) {
            const int t = e / head_dim;
            const int d = e - t * head_dim;
            const int j = t0 + t;
            float kx = 0.0f, vx = 0.0f;
            if (j < kv_seq_len) {
                kx = k_tensor[(long long)j * kv_stride + kv_head * head_dim + d];
                vx = v_tensor[(long long)j * kv_stride + kv_head * head_dim + d];
            }
            s_k[t * hd_pad + d] = grim_f32_to_h(kx);
            const __half vh = grim_f32_to_h(vx);
            s_v[t * hd_pad + d] = vh;
            s_vlo[t * hd_pad + d] = grim_f32_to_h(vx - __half2float(vh));
        }
        __syncthreads();


        if (active) {
            #pragma unroll
            for (int gp = 0; gp < GRIM_MMA_TILE / 16; ++gp) {
                float ca[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float cb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kc = 0; kc < GRIM_MMA_MAX_NK; kc += 2) {
                    if (kc < nk) {
                        // K [n][k] row-major read NON-transposed: an x4 covers
                        // four k8 blocks of one n8 tile, i.e. two k16 MMAs.
                        uint32_t ra[4], rb[4];
                        const int col_k = kc * 16 + (lane >> 3) * 8;
                        grim_ldsm4(ra, &s_k[((gp * 2) * 8 + (lane & 7)) * hd_pad + col_k]);
                        grim_ldsm4(rb, &s_k[((gp * 2 + 1) * 8 + (lane & 7)) * hd_pad + col_k]);
                        grim_mma16816h(ca, qa[kc], ra[0], ra[1]);
                        grim_mma16816h(cb, qa[kc], rb[0], rb[1]);
                        if (kc + 1 < nk) {
                            grim_mma16816h(ca, qa[kc + 1], ra[2], ra[3]);
                            grim_mma16816h(cb, qa[kc + 1], rb[2], rb[3]);
                        }
                    }
                }

                // Causal + window mask, per row, on both n8 halves.
                const int ja = t0 + gp * 16 + c0;
                const int jb = ja + 8;
                ca[0] *= inv_sqrt_d;
                ca[1] *= inv_sqrt_d;
                ca[2] *= inv_sqrt_d;
                ca[3] *= inv_sqrt_d;
                cb[0] *= inv_sqrt_d;
                cb[1] *= inv_sqrt_d;
                cb[2] *= inv_sqrt_d;
                cb[3] *= inv_sqrt_d;
                ca[0] = (ja <= abs0 && ja >= lo0 && ja < kv_seq_len) ? ca[0] : -INFINITY;
                ca[1] = (ja + 1 <= abs0 && ja + 1 >= lo0 && ja + 1 < kv_seq_len) ? ca[1] : -INFINITY;
                ca[2] = (ja <= abs1 && ja >= lo1 && ja < kv_seq_len) ? ca[2] : -INFINITY;
                ca[3] = (ja + 1 <= abs1 && ja + 1 >= lo1 && ja + 1 < kv_seq_len) ? ca[3] : -INFINITY;
                cb[0] = (jb <= abs0 && jb >= lo0 && jb < kv_seq_len) ? cb[0] : -INFINITY;
                cb[1] = (jb + 1 <= abs0 && jb + 1 >= lo0 && jb + 1 < kv_seq_len) ? cb[1] : -INFINITY;
                cb[2] = (jb <= abs1 && jb >= lo1 && jb < kv_seq_len) ? cb[2] : -INFINITY;
                cb[3] = (jb + 1 <= abs1 && jb + 1 >= lo1 && jb + 1 < kv_seq_len) ? cb[3] : -INFINITY;

                // Pair max (both n8 halves), reduced over the 4 lanes of the row.
                float t0max = fmaxf(fmaxf(ca[0], ca[1]), fmaxf(cb[0], cb[1]));
                float t1max = fmaxf(fmaxf(ca[2], ca[3]), fmaxf(cb[2], cb[3]));
                t0max = fmaxf(t0max, __shfl_xor_sync(0xffffffffu, t0max, 1));
                t0max = fmaxf(t0max, __shfl_xor_sync(0xffffffffu, t0max, 2));
                t1max = fmaxf(t1max, __shfl_xor_sync(0xffffffffu, t1max, 1));
                t1max = fmaxf(t1max, __shfl_xor_sync(0xffffffffu, t1max, 2));

                const float mn0 = fmaxf(m0, t0max);
                const float a0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - mn0);
                m0 = mn0;
                const float mn1 = fmaxf(m1, t1max);
                const float a1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - mn1);
                m1 = mn1;

                float pa[4], pb[4];
                pa[0] = (ca[0] == -INFINITY) ? 0.0f : expf(ca[0] - m0);
                pa[1] = (ca[1] == -INFINITY) ? 0.0f : expf(ca[1] - m0);
                pa[2] = (ca[2] == -INFINITY) ? 0.0f : expf(ca[2] - m1);
                pa[3] = (ca[3] == -INFINITY) ? 0.0f : expf(ca[3] - m1);
                pb[0] = (cb[0] == -INFINITY) ? 0.0f : expf(cb[0] - m0);
                pb[1] = (cb[1] == -INFINITY) ? 0.0f : expf(cb[1] - m0);
                pb[2] = (cb[2] == -INFINITY) ? 0.0f : expf(cb[2] - m1);
                pb[3] = (cb[3] == -INFINITY) ? 0.0f : expf(cb[3] - m1);

                float s0 = pa[0] + pa[1] + pb[0] + pb[1];
                float s1 = pa[2] + pa[3] + pb[2] + pb[3];
                s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
                l0 = l0 * a0 + s0;
                l1 = l1 * a1 + s1;

                #pragma unroll
                for (int t = 0; t < GRIM_MMA_MAX_NH; ++t) {
                    if (t < nh) {
                        o[t][0] *= a0;
                        o[t][1] *= a0;
                        o[t][2] *= a1;
                        o[t][3] *= a1;
                    }
                }

                // P (m16 x k16) as the A operand of PV, split into an f16
                // high part and an f16 residual: p = hi + lo recovers ~22
                // mantissa bits, so the PV product is not P's rounding.
                uint32_t af_hi[4], af_lo[4];
                {
                    const __half2 h01 = __floats2half2_rn(pa[0], pa[1]);
                    const __half2 h23 = __floats2half2_rn(pa[2], pa[3]);
                    const __half2 h45 = __floats2half2_rn(pb[0], pb[1]);
                    const __half2 h67 = __floats2half2_rn(pb[2], pb[3]);
                    const float2 f01 = __half22float2(h01);
                    const float2 f23 = __half22float2(h23);
                    const float2 f45 = __half22float2(h45);
                    const float2 f67 = __half22float2(h67);
                    const __half2 r01 = __floats2half2_rn(pa[0] - f01.x, pa[1] - f01.y);
                    const __half2 r23 = __floats2half2_rn(pa[2] - f23.x, pa[3] - f23.y);
                    const __half2 r45 = __floats2half2_rn(pb[0] - f45.x, pb[1] - f45.y);
                    const __half2 r67 = __floats2half2_rn(pb[2] - f67.x, pb[3] - f67.y);
                    af_hi[0] = *reinterpret_cast<const uint32_t*>(&h01);
                    af_hi[1] = *reinterpret_cast<const uint32_t*>(&h23);
                    af_hi[2] = *reinterpret_cast<const uint32_t*>(&h45);
                    af_hi[3] = *reinterpret_cast<const uint32_t*>(&h67);
                    af_lo[0] = *reinterpret_cast<const uint32_t*>(&r01);
                    af_lo[1] = *reinterpret_cast<const uint32_t*>(&r23);
                    af_lo[2] = *reinterpret_cast<const uint32_t*>(&r45);
                    af_lo[3] = *reinterpret_cast<const uint32_t*>(&r67);
                }

                #pragma unroll
                for (int dp = 0; dp < GRIM_MMA_MAX_NH; dp += 2) {
                    if (dp < nh) {
                        uint32_t rv[4], rvl[4];
                        const int row_v = gp * 16 + (lane & 7) + ((lane & 8) ? 8 : 0);
                        const int col_v = dp * 8 + ((lane & 16) ? 8 : 0);
                        grim_ldsm4t(rv, &s_v[row_v * hd_pad + col_v]);
                        grim_ldsm4t(rvl, &s_vlo[row_v * hd_pad + col_v]);
                        grim_mma16816h(o[dp], af_hi, rv[0], rv[1]);
                        grim_mma16816h(o[dp + 1], af_hi, rv[2], rv[3]);
                        grim_mma16816h(o[dp], af_hi, rvl[0], rvl[1]);
                        grim_mma16816h(o[dp + 1], af_hi, rvl[2], rvl[3]);
                        grim_mma16816h(o[dp], af_lo, rv[0], rv[1]);
                        grim_mma16816h(o[dp + 1], af_lo, rv[2], rv[3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int t = 0; t < GRIM_MMA_MAX_NH; ++t) {
        if (t < nh) {
            const int col = t * 8 + c0;
            if (row0 < seq_len) {
                out[(long long)(row0 * num_heads + h) * head_dim + col] = o[t][0] * inv0;
                out[(long long)(row0 * num_heads + h) * head_dim + col + 1] = o[t][1] * inv0;
            }
            if (row1 < seq_len) {
                out[(long long)(row1 * num_heads + h) * head_dim + col] = o[t][2] * inv1;
                out[(long long)(row1 * num_heads + h) * head_dim + col + 1] = o[t][3] * inv1;
            }
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

extern "C" __global__ void grim_mul_scalar(const float* x, float scalar, float* out, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned2(x + i, out + i)) {
        const float4 vx = __ldg((const float4*)(x + i));
        float4 vo;
        vo.x = vx.x * scalar;
        vo.y = vx.y * scalar;
        vo.z = vx.z * scalar;
        vo.w = vx.w * scalar;
        *((float4*)(out + i)) = vo;
    } else {
        for (int j = i; j < i + count; ++j) {
            out[j] = x[j] * scalar;
        }
    }
}

extern "C" __global__ void grim_add_scalar(const float* x, float scalar, float* out, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned2(x + i, out + i)) {
        const float4 vx = __ldg((const float4*)(x + i));
        float4 vo;
        vo.x = vx.x + scalar;
        vo.y = vx.y + scalar;
        vo.z = vx.z + scalar;
        vo.w = vx.w + scalar;
        *((float4*)(out + i)) = vo;
    } else {
        for (int j = i; j < i + count; ++j) {
            out[j] = x[j] + scalar;
        }
    }
}

// Fused LoRA accumulation epilogue:
// out[b, o] = base[b, o] + scale * sum_r h[b, r] * b_w[o, r]
// where h = x @ A^T is the already-projected low-rank activation.
extern "C" __global__ void grim_lora_accumulate(
    const float* __restrict__ h,
    const float* __restrict__ b_w,
    const float* __restrict__ base,
    float* __restrict__ out,
    int rank,
    int out_features,
    float scale,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int row = idx / out_features;
    int o = idx - row * out_features;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc += h[row * rank + r] * b_w[o * rank + r];
    }
    out[idx] = base[idx] + scale * acc;
}

// Per-row vector scale: out[r, c] = scale[r] * x[r, c] (row-major).
// The device-resident primitive for per-token gating.
extern "C" __global__ void grim_row_scale(const float* x, const float* scale, float* out,
                                          int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols;
    out[i] = x[i] * scale[r];
}

// ── Fusion epilogue kernels ──────────────────────────────────────────────────

// Replicates a [out_dim] bias row into a [batch, out_dim] tensor.
extern "C" __global__ void grim_broadcast_bias(const float* bias, float* out,
                                               int batch, int out_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * out_dim;
    if (idx >= total) return;
    int col = idx % out_dim;
    out[idx] = bias[col];
}

// In-place [batch, out_dim] GEMM epilogue:
// out[i, j] = out[i, j] * a_scale[i] * b_scale[j] + bias[j].
// Any of a_scale / b_scale / bias may be NULL to skip that term.
extern "C" __global__ void grim_scale_bias_epilogue(
    float* out, const float* a_scale, const float* b_scale,
    const float* bias, int batch, int out_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * out_dim;
    if (idx >= total) return;
    int i = idx / out_dim;   // token
    int j = idx - i * out_dim;  // output channel
    float s = 1.0f;
    if (a_scale) s *= a_scale[i];
    if (b_scale) s *= b_scale[j];
    float v = out[idx] * s;
    if (bias) v += bias[j];
    out[idx] = v;
}

extern "C" __global__ void grim_sqrt(const float* x, float* out, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned2(x + i, out + i)) {
        const float4 vx = __ldg((const float4*)(x + i));
        float4 vo;
        vo.x = sqrtf(vx.x);
        vo.y = sqrtf(vx.y);
        vo.z = sqrtf(vx.z);
        vo.w = sqrtf(vx.w);
        *((float4*)(out + i)) = vo;
    } else {
        for (int j = i; j < i + count; ++j) {
            out[j] = sqrtf(x[j]);
        }
    }
}

extern "C" __global__ void grim_recip(const float* x, float* out, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned2(x + i, out + i)) {
        const float4 vx = __ldg((const float4*)(x + i));
        float4 vo;
        vo.x = 1.0f / vx.x;
        vo.y = 1.0f / vx.y;
        vo.z = 1.0f / vx.z;
        vo.w = 1.0f / vx.w;
        *((float4*)(out + i)) = vo;
    } else {
        for (int j = i; j < i + count; ++j) {
            out[j] = 1.0f / x[j];
        }
    }
}

extern "C" __global__ void grim_sub(const float* a, const float* b, float* out, int n) {
    int count;
    const int i = grim_vec_base(n, &count);
    if (count == 4 && grim_vec4_aligned3(a + i, b + i, out + i)) {
        const float4 va = __ldg((const float4*)(a + i));
        const float4 vb = __ldg((const float4*)(b + i));
        float4 vo;
        vo.x = va.x - vb.x;
        vo.y = va.y - vb.y;
        vo.z = va.z - vb.z;
        vo.w = va.w - vb.w;
        *((float4*)(out + i)) = vo;
    } else {
        for (int j = i; j < i + count; ++j) {
            out[j] = a[j] - b[j];
        }
    }
}

extern "C" __global__ void grim_reduce_sum(const float* x, float* out, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
        sum += x[row * cols + c];
    }
    out[row] = sum;
}

extern "C" __global__ void grim_reduce_max(const float* x, float* out, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float max_val = -1e30f;
    for (int c = 0; c < cols; ++c) {
        max_val = fmaxf(max_val, x[row * cols + c]);
    }
    out[row] = max_val;
}

extern "C" __global__ void grim_argmax(const float* x, int* out, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float max_val = -1e30f;
    int max_idx = 0;
    for (int c = 0; c < cols; ++c) {
        float val = x[row * cols + c];
        if (val > max_val) {
            max_val = val;
            max_idx = c;
        }
    }
    out[row] = max_idx;
}

extern "C" __global__ void grim_rope(const float* x, const int* pos, float* out, int num_tokens, int num_heads, int head_dim, float base, int interleaved) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    int total = num_tokens * num_heads * half_dim;
    if (idx >= total) return;

    int pair_idx = idx % half_dim;
    int head_idx = (idx / half_dim) % num_heads;
    int token_idx = idx / (half_dim * num_heads);

    int p = pos[token_idx];
    float freq = 1.0f / powf(base, (float)(2 * pair_idx) / (float)head_dim);
    float val = (float)p * freq;
    float cos_v = cosf(val);
    float sin_v = sinf(val);

    int base_offset = (token_idx * num_heads + head_idx) * head_dim;
    int i0 = interleaved ? base_offset + 2 * pair_idx : base_offset + pair_idx;
    int i1 = interleaved ? base_offset + 2 * pair_idx + 1 : base_offset + half_dim + pair_idx;

    float v0 = x[i0];
    float v1 = x[i1];

    out[i0] = v0 * cos_v - v1 * sin_v;
    out[i1] = v0 * sin_v + v1 * cos_v;
}

// Reverse-mode autodiff for RoPE (half-split pairing): the rotation is
// orthogonal, so its backward is R(-theta):
//   dx0 = g0 * cos + g1 * sin
//   dx1 = -g0 * sin + g1 * cos
extern "C" __global__ void grim_rope_backward(
    const float* __restrict__ out_grad,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ dx,
    int half_dim,
    int total_tokens
) {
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

// Partial-rotary + YaRN kernel. Mirrors the ROCm `grim_rope_yarn` so
// the two devices produce bit-identical results for the same input.
extern "C" __global__ void grim_rope_yarn(
    const float* __restrict__ x,
    const unsigned int* __restrict__ positions,
    const float* __restrict__ inv_freq,
    float* __restrict__ out,
    int b, int s, int d, int rotary_half, float mscale, int interleaved
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Pass 1: rotate the [0, rotary_half) pairs (interleaved layout: (2i, 2i+1)).
    int total = b * s * rotary_half;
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
        int a_idx = interleaved ? base_idx + 2 * i : base_idx + i;
        int b_idx = interleaved ? base_idx + 2 * i + 1 : base_idx + rotary_half + i;
        float x1 = x[a_idx];
        float x2 = x[b_idx];
        out[a_idx] = x1 * cos_val - x2 * sin_val;
        out[b_idx] = x1 * sin_val + x2 * cos_val;
    }

    // Pass 2: copy the non-rotary dims [2*rotary_half, d) verbatim.
    // The same thread pool is reused; threads with idx in [0, b*s*(d-2*rotary_half)) handle the copy.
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

// Fused Re-RoPE (Position Retargeting): un-rotates K from `old_positions` and
// re-rotates it to `new_positions` in a single pass. Ported from the ROCm
// `grim_rerope`; identical pairing convention (GPT-J interleaved when
// `interleaved` != 0, NeoX half-split otherwise).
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



// ---- Q8_0 warp-dot helpers ---------------------------------------------------
// Warp-cooperative Q8_0 quantization of one 32-element A block: every lane
// holds one element, the block absmax is reduced across the warp, and the 8
// dp4a operands (four int8 codes each) are broadcast back to every lane.
// Returns the block scale; `packed[0..8]` receives the codes in element order.
// The arithmetic (amax/127 scale, rintf, [-128,127] clamp) is exactly the
// per-element expression the scalar kernel used, so the codes are identical.
__device__ __forceinline__ float grim_q8_quant_warp_block(float a, int packed[8]) {
    float amax = fabsf(a);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float scale = (amax == 0.0f) ? 1.0f : (amax / 127.0f);
    float qf = rintf(a / scale);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -128.0f) qf = -128.0f;
    int q = (int)qf & 0xFF;
    // Byte-doubling tree: lane l with l % 4 == 0 ends up holding codes l..l+3.
    int pair = q | (__shfl_down_sync(0xFFFFFFFFu, q, 1) << 8);
    int quad = pair | (__shfl_down_sync(0xFFFFFFFFu, pair, 2) << 16);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        packed[j] = __shfl_sync(0xFFFFFFFFu, quad, j * 4);
    }
    return scale;
}

// Four signed int8 multiply-adds: DP4A on sm_61+, a scalar loop otherwise.
__device__ __forceinline__ int grim_q8_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int sum = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int ai = (int)(signed char)((a >> (8 * i)) & 0xFF);
        int bi = (int)(signed char)((b >> (8 * i)) & 0xFF);
        sum += ai * bi;
    }
    return sum;
#endif
}

// Quantizes four f32 values with a Q8_0 block scale and packs them as int8.
__device__ __forceinline__ int grim_q8_pack4(float4 v, float scale) {
    float q0 = rintf(v.x / scale);
    float q1 = rintf(v.y / scale);
    float q2 = rintf(v.z / scale);
    float q3 = rintf(v.w / scale);
    q0 = fminf(fmaxf(q0, -128.0f), 127.0f);
    q1 = fminf(fmaxf(q1, -128.0f), 127.0f);
    q2 = fminf(fmaxf(q2, -128.0f), 127.0f);
    q3 = fminf(fmaxf(q3, -128.0f), 127.0f);
    return ((int)q0 & 0xFF) | (((int)q1 & 0xFF) << 8) |
           (((int)q2 & 0xFF) << 16) | (((int)q3 & 0xFF) << 24);
}

// Loads 4 int8 codes as one dp4a operand: a 4-byte load when aligned.
__device__ __forceinline__ int grim_q8_load4(const unsigned char* p) {
    if ((((uintptr_t)p) & 3u) == 0) return __ldg((const int*)p);
    return (int)p[0] | ((int)p[1] << 8) | ((int)p[2] << 16) | ((int)p[3] << 24);
}

// mma.m16n8k32 s8: D[16x8] = A[16x32] @ B[32x8] (A row-major, B col-major),
// C operand zero. sm_80+ uses the tensor-core instruction; below it every lane
// rebuilds its four C elements from the fragments with DP4A.
__device__ __forceinline__ void grim_q8_mma_m16n8k32(int d[4], int a0, int a1, int a2, int a3,
                                                     int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    const int t = threadIdx.x & 3;
    const int bc0 = __shfl_sync(0xFFFFFFFFu, b0, 8 * t);
    const int bc1 = __shfl_sync(0xFFFFFFFFu, b1, 8 * t);
    const int bd0 = __shfl_sync(0xFFFFFFFFu, b0, 8 * t + 4);
    const int bd1 = __shfl_sync(0xFFFFFFFFu, b1, 8 * t + 4);
    d[0] = grim_q8_dp4a(a0, bc0, grim_q8_dp4a(a2, bc1, 0));
    d[1] = grim_q8_dp4a(a0, bd0, grim_q8_dp4a(a2, bd1, 0));
    d[2] = grim_q8_dp4a(a1, bc0, grim_q8_dp4a(a3, bc1, 0));
    d[3] = grim_q8_dp4a(a1, bd0, grim_q8_dp4a(a3, bd1, 0));
#endif
}

// Loads 32 int8 codes as 8 dp4a operands: 16-byte vector loads when the base
// is 16-byte aligned, 4-byte loads when word-aligned, byte loads otherwise.
__device__ __forceinline__ void grim_q8_load_codes(const unsigned char* p, int packed[8]) {
    if ((((uintptr_t)p) & 15u) == 0) {
        const uint4* v = (const uint4*)p;
        uint4 lo = __ldg(v);
        uint4 hi = __ldg(v + 1);
        packed[0] = (int)lo.x; packed[1] = (int)lo.y; packed[2] = (int)lo.z; packed[3] = (int)lo.w;
        packed[4] = (int)hi.x; packed[5] = (int)hi.y; packed[6] = (int)hi.z; packed[7] = (int)hi.w;
    } else if ((((uintptr_t)p) & 3u) == 0) {
        const int* w = (const int*)p;
        #pragma unroll
        for (int j = 0; j < 8; ++j) packed[j] = __ldg(w + j);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            packed[j] = (int)(unsigned char)p[4 * j] |
                        ((int)(unsigned char)p[4 * j + 1] << 8) |
                        ((int)(unsigned char)p[4 * j + 2] << 16) |
                        ((int)(unsigned char)p[4 * j + 3] << 24);
        }
    }
}

extern "C" __global__ void grim_quantized_matmul_q8_0(const float* a, const unsigned char* b, const float* b_scales, float* out, int m, int n, int k, int b_data_offset) {
    // Warp-cooperative dot: one warp spans 4 output columns of one row, 8 lanes
    // per column, each lane holding 4 consecutive elements of the 32-block.
    // A is f32 (not quantized here), so the block dot is 4 FMA per lane plus an
    // 8-lane XOR sum; the block scale is applied once per lane group.
    // Assumes blockDim.x is a multiple of 32 (the launcher uses 32 x 8) so a
    // warp never spans rows; n == 0 is rejected by the host before launch.
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m) return;
    int lane = threadIdx.x & 31;
    int sub = lane & 7;
    int col = blockIdx.x * (blockDim.x >> 3) + (lane >> 3);

    int blocks_per_row = k / 32;
    // b_data_offset=2 → real Q8_0 packed layout (34 bytes/block with f16 header)
    // b_data_offset=0 → simplified layout (32 bytes/block raw i8 codes)
    int block_stride = 32 + b_data_offset;

    // Lanes past n clamp to the last column; the store is predicated.
    int col_eff = col < n ? col : n - 1;
    const float* a_ptr = a + row * k + 4 * sub;
    const unsigned char* b_ptr = b + col_eff * blocks_per_row * block_stride + b_data_offset + 4 * sub;
    const float* s_ptr = b_scales + col_eff * blocks_per_row;

    float sum = 0.0f;
    for (int b_idx = 0; b_idx < blocks_per_row; ++b_idx) {
        const float4 av = __ldg((const float4*)(a_ptr + b_idx * 32));
        const unsigned char* bp = b_ptr + b_idx * block_stride;
        int w;
        if ((((uintptr_t)bp) & 3u) == 0) {
            w = __ldg((const int*)bp);
        } else {
            w = (int)bp[0] | ((int)bp[1] << 8) | ((int)bp[2] << 16) | ((int)bp[3] << 24);
        }
        float partial = av.x * (float)(signed char)(w & 0xFF)
                      + av.y * (float)(signed char)((w >> 8) & 0xFF)
                      + av.z * (float)(signed char)((w >> 16) & 0xFF)
                      + av.w * (float)(signed char)((w >> 24) & 0xFF);
        // Sum the 8 lanes that share this column.
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            partial += __shfl_xor_sync(0xFFFFFFFFu, partial, off);
        }
        sum += partial * __ldg(s_ptr + b_idx);
    }

    if (col < n && sub == 0) out[row * n + col] = sum;
}

// Standalone dequantization kernels (one thread per 256-weight super-block, except where noted).
// These are bit-accurate ports of the CPU reference in `crates/grim-quant/src/lib.rs` - NOT the ROCm `iq_dequant.rs`.

__device__ inline float grim_f16_to_f32(unsigned short h) {
    unsigned int sign = (h >> 15) & 1u;
    unsigned int exp  = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x3FFu;
    if (exp == 0u) {
        // Subnormal or zero: value = ± mant * 2^-24 (bit-accurate vs grim_quant::f16_to_f32, lib.rs:1372).
        // __int_as_float(0x33800000) = 2^-24 exactly; multiplying by the integer mantissa keeps the rounding identical to the.
        float value = (float)mant * __int_as_float(0x33800000u);
        return sign ? -value : value;
    } else if (exp == 31u) {
        // NaN/Inf: rebuild the f32 bit pattern (matches CPU f32::from_bits).
        unsigned int bits = (sign << 31) | 0x7F800000u | (mant << 13);
        return __int_as_float(bits);
    }
    unsigned int bits = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    return __int_as_float(bits);
}

__device__ inline float grim_fp8_e4m3_to_f32(unsigned char val) {
    int sign = (val >> 7) & 1;
    int exp  = (val >> 3) & 0x0F;
    int mant = val & 0x07;
    if (exp == 0xF) {
        if (mant == 7) return __int_as_float(0x7FC00000u); // NaN
        float v = 448.0f;
        return sign ? -v : v;
    }
    float result;
    if (exp != 0) {
        result = (1.0f + (float)mant / 8.0f) * powf(2.0f, (float)exp - 7.0f);
    } else {
        result = (float)mant / 512.0f;
    }
    return sign ? -result : result;
}

__device__ inline float grim_mxfp4_to_f32(unsigned char code, unsigned char shared_exp) {
    int sign = (code >> 3) & 1;
    int exp  = (code >> 1) & 3;
    int mant = code & 1;
    float base_val;
    if (exp == 0) {
        base_val = (float)mant * 0.5f;
    } else {
        base_val = (1.0f + (float)mant * 0.5f) * powf(2.0f, (float)exp - 1.0f);
    }
    float signed_val = sign ? -base_val : base_val;
    float scale = powf(2.0f, (float)shared_exp - 127.0f);
    return signed_val * scale;
}

// K-quant 6-bit scale/min unpacker (grim_quant::get_scale_min_k4, lib.rs:674).
__device__ inline void grim_get_scale_min_k4(int j, const unsigned char* scales,
                                             float* sc, float* m) {
    unsigned char s, mm;
    if (j < 4) {
        s  = scales[j]     & 63;
        mm = scales[j + 4] & 63;
    } else {
        s  = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        mm = (scales[j + 4] >> 4)    | ((scales[j]     >> 6) << 4);
    }
    *sc = (float)s;
    *m  = (float)mm;
}

// IQ4_NL / IQ4_XS shared 16-entry absolute-magnitude codebook
// (grim_quant::IQ4_NL_CODEBOOK, lib.rs:227).
__device__ const float GRIM_IQ4_NL_CODEBOOK[16] = {
    0.0f,        0.11314126f, 0.24373604f, 0.39743365f,
    0.56574355f, 0.72294140f, 0.89705455f, 1.07576285f,
    1.29459881f, 1.52851904f, 1.82685633f, 2.27001130f,
    3.23719119f, 5.50829601f, 10.4162559f, 34.5695092f
};

// The SIGNED IQ4_NL codebook (llama.cpp `kvalues_iq4nl`), verbatim. IQ4_NL
// indexes this directly -- the sign is in the entry, so it needs no sign
// plane and no abs(). `GRIM_IQ4_NL_CODEBOOK` above is the absolute-value
// form the IQ4_XS paths use. The two largest entries were 87/107 here before.
__device__ const float GRIM_KVALUES_IQ4NL[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
      1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

extern "C" __global__ void grim_fused_quant_gemm_q4_k(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_packed,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    int blocks_per_row = K / 256;
    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = B_packed + (col * blocks_per_row + b) * 144;
        const unsigned short* h_ptr = (const unsigned short*)blk;
        float d    = grim_f16_to_f32(h_ptr[0]);
        float dmin = grim_f16_to_f32(h_ptr[1]);
        const unsigned char* scales = blk + 4;
        const unsigned char* qs     = blk + 16;

        const float* a_ptr = A + row * K + b * 256;

        int qs_idx = 0, is = 0;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float sc1, m1, sc2, m2;
            grim_get_scale_min_k4(is + 0, scales, &sc1, &m1);
            grim_get_scale_min_k4(is + 1, scales, &sc2, &m2);

            float d_sc1 = d * sc1, d_m1 = dmin * m1;
            float d_sc2 = d * sc2, d_m2 = dmin * m2;

            int a_off = n * 64;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float q1 = (float)(qs[qs_idx + l] & 0x0F);
                float q2 = (float)(qs[qs_idx + l] >> 4);

                sum += a_ptr[a_off + l     ] * (d_sc1 * q1 - d_m1);
                sum += a_ptr[a_off + l + 32] * (d_sc2 * q2 - d_m2);
            }
            qs_idx += 32;
            is     += 2;
        }
    }

    C[row * N + col] = sum;
}

extern "C" __global__ void grim_fused_quant_gemm_q5_k(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_packed,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    int blocks_per_row = K / 256;
    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = B_packed + (col * blocks_per_row + b) * 176;
        const unsigned short* h_ptr = (const unsigned short*)blk;
        float d    = grim_f16_to_f32(h_ptr[0]);
        float dmin = grim_f16_to_f32(h_ptr[1]);
        const unsigned char* scales = blk + 4;
        const unsigned char* qh     = blk + 16;
        const unsigned char* qs     = blk + 48;

        const float* a_ptr = A + row * K + b * 256;

        // ggml layout: four 64-weight groups; low nibbles of qs[n*32 + l]
        // (high bit qh[l] & u1, scale 2n) then high nibbles (bit u2, scale 2n+1).
        int qs_idx = 0, is = 0;
        unsigned char u1 = 1, u2 = 2;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float sc1, m1, sc2, m2;
            grim_get_scale_min_k4(is + 0, scales, &sc1, &m1);
            grim_get_scale_min_k4(is + 1, scales, &sc2, &m2);

            float d_sc1 = d * sc1, d_m1 = dmin * m1;
            float d_sc2 = d * sc2, d_m2 = dmin * m2;

            int a_off = n * 64;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float q1 = (float)((qs[qs_idx + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0));
                float q2 = (float)((qs[qs_idx + l] >> 4)   + ((qh[l] & u2) ? 16 : 0));

                sum += a_ptr[a_off + l     ] * (d_sc1 * q1 - d_m1);
                sum += a_ptr[a_off + l + 32] * (d_sc2 * q2 - d_m2);
            }
            qs_idx += 32;
            is     += 2;
            u1    <<= 2;
            u2    <<= 2;
        }
    }

    C[row * N + col] = sum;
}

extern "C" __global__ void grim_fused_quant_gemm_q6_k(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_packed,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    int blocks_per_row = K / 256;
    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = B_packed + (col * blocks_per_row + b) * 210;
        // ggml block_q6_K layout: ql (128B) + qh (64B) + scales (16B) + d (f16, LAST @208).
        const unsigned char* ql     = blk;             // 128 bytes @0
        const unsigned char* qh     = blk + 128;       // 64 bytes  @128
        const unsigned char* scales = blk + 192;       // 16 bytes  @192 (i8)
        float d = grim_f16_to_f32(*((const unsigned short*)(blk + 208)));

        const float* a_ptr = A + row * K + b * 256;

        int sc_idx = 0, ql_idx = 0, qh_idx = 0;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            int a_off = n * 128;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                float q1 = (float)((ql[ql_idx + l      ] & 0x0F) | ((qh[qh_idx + l] & 0x03) << 4)) - 32.0f;
                float q2 = (float)((ql[ql_idx + l + 32 ] & 0x0F) | ((qh[qh_idx + l] & 0x0C) << 2)) - 32.0f;
                float q3 = (float)((ql[ql_idx + l      ] >> 4)   | ((qh[qh_idx + l] & 0x30) >> 0)) - 32.0f;
                float q4 = (float)((ql[ql_idx + l + 32 ] >> 4)   | ((qh[qh_idx + l] & 0xC0) >> 2)) - 32.0f;
                float sc1 = (float)((signed char)scales[sc_idx + is + 0]);
                float sc2 = (float)((signed char)scales[sc_idx + is + 2]);
                float sc3 = (float)((signed char)scales[sc_idx + is + 4]);
                float sc4 = (float)((signed char)scales[sc_idx + is + 6]);

                sum += a_ptr[a_off + l      ] * (d * sc1 * q1);
                sum += a_ptr[a_off + l + 32 ] * (d * sc2 * q2);
                sum += a_ptr[a_off + l + 64 ] * (d * sc3 * q3);
                sum += a_ptr[a_off + l + 96 ] * (d * sc4 * q4);
            }
            ql_idx += 64;
            qh_idx += 32;
            sc_idx += 8;
        }
    }

    C[row * N + col] = sum;
}

extern "C" __global__ void grim_fused_quant_gemm_iq4nl(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_packed,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    int blocks_per_row = K / 256;
    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = B_packed + (col * blocks_per_row + b) * 170;
        float d = grim_f16_to_f32(*((const unsigned short*)blk));
        const unsigned char* q8 = blk + 2;
        const unsigned char* q4 = blk + 34;
        const unsigned char* scales = blk + 162;

        const float* a_ptr = A + row * K + b * 256;

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            unsigned char sc = scales[ib];
            float scale_val = d * (float)(sc & 0x7F);
            int a_off = ib * 32;
            const unsigned char* q4_sub = q4 + ib * 16;
            const unsigned char* q8_sub = q8 + ib * 4;

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                unsigned char byte_v = q4_sub[i];
                int nib_lo = byte_v & 0x0F;
                int nib_hi = byte_v >> 4;

                int sign_lo = (q8_sub[i / 4] >> ((i % 4) * 2)) & 1;
                int sign_hi = (q8_sub[i / 4] >> ((i % 4) * 2 + 1)) & 1;

                float val_lo = GRIM_IQ4_NL_CODEBOOK[nib_lo];
                float val_hi = GRIM_IQ4_NL_CODEBOOK[nib_hi];
                if (sign_lo) val_lo = -val_lo;
                if (sign_hi) val_hi = -val_hi;

                sum += a_ptr[a_off + i] * (scale_val * val_lo);
                sum += a_ptr[a_off + i + 16] * (scale_val * val_hi);
            }
        }
    }

    C[row * N + col] = sum;
}

extern "C" __global__ void grim_fused_quant_gemm_iq4xs(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_packed,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    int blocks_per_row = K / 256;
    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = B_packed + (col * blocks_per_row + b) * 178;
        float d = grim_f16_to_f32(*((const unsigned short*)blk));
        const unsigned char* q8 = blk + 2;
        const unsigned char* q4 = blk + 34;
        const unsigned char* scales = blk + 162;

        const float* a_ptr = A + row * K + b * 256;

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            unsigned char sc = scales[ib];
            float scale_val = d * (float)(sc & 0x7F);
            int a_off = ib * 32;
            const unsigned char* q4_sub = q4 + ib * 16;
            const unsigned char* q8_sub = q8 + ib * 4;

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                unsigned char byte_v = q4_sub[i];
                int nib_lo = byte_v & 0x0F;
                int nib_hi = byte_v >> 4;

                int sign_lo = (q8_sub[i / 4] >> ((i % 4) * 2)) & 1;
                int sign_hi = (q8_sub[i / 4] >> ((i % 4) * 2 + 1)) & 1;

                float val_lo = GRIM_IQ4_NL_CODEBOOK[nib_lo];
                float val_hi = GRIM_IQ4_NL_CODEBOOK[nib_hi];
                if (sign_lo) val_lo = -val_lo;
                if (sign_hi) val_hi = -val_hi;

                sum += a_ptr[a_off + i] * (scale_val * val_lo);
                sum += a_ptr[a_off + i + 16] * (scale_val * val_hi);
            }
        }
    }

    C[row * N + col] = sum;
}

extern "C" __global__ void grim_fused_quant_gemm_nutcracker(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_packed,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    int blocks_per_row = K / 16;
    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = B_packed + (col * blocks_per_row + b) * 10;
        const unsigned short* s_ptr = (const unsigned short*)blk;
        float scale = grim_f16_to_f32(s_ptr[0]);
        const unsigned char* codes = blk + 2;

        const float* a_ptr = A + row * K + b * 16;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned char c_byte = codes[i];
            unsigned char code_lo = c_byte & 0x0F;
            unsigned char code_hi = c_byte >> 4;

            float w_lo = grim_mxfp4_to_f32(code_lo, 127) * scale;
            float w_hi = grim_mxfp4_to_f32(code_hi, 127) * scale;

            sum += a_ptr[i * 2] * w_lo;
            sum += a_ptr[i * 2 + 1] * w_hi;
        }
    }

    C[row * N + col] = sum;
}

extern "C" __global__ void grim_fused_quant_gemm_mxfp4(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_packed,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    int blocks_per_row = K / 32;
    float sum = 0.0f;

    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = B_packed + (col * blocks_per_row + b) * 17;
        unsigned char shared_exp = blk[0];
        const unsigned char* codes = blk + 1;
        const float* a_ptr = A + row * K + b * 32;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            unsigned char c_byte = codes[i];
            unsigned char code_lo = c_byte & 0x0F;
            unsigned char code_hi = c_byte >> 4;

            float w_lo = grim_mxfp4_to_f32(code_lo, shared_exp);
            float w_hi = grim_mxfp4_to_f32(code_hi, shared_exp);

            sum += a_ptr[i * 2] * w_lo;
            sum += a_ptr[i * 2 + 1] * w_hi;
        }
    }

    C[row * N + col] = sum;
}

// ---- Q5_K (176 B / 256 weights) — bit-accurate vs grim_quant::dequant_q5k ----
extern "C" __global__ void grim_dequant_q5k(const unsigned char* __restrict__ packed,
                                             float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 176;
    const unsigned short* h_ptr = (const unsigned short*)blk;
    float d    = grim_f16_to_f32(h_ptr[0]);
    float dmin = grim_f16_to_f32(h_ptr[1]);
    const unsigned char* scales = blk + 4;
    const unsigned char* qh = blk + 16;
    const unsigned char* qs = blk + 48;
    float* o = out + b * 256;

    // Mirrors ggml dequantize_row_q5_K: four 64-weight groups, each reading
    // 32 qs bytes (low nibbles then high nibbles) with u1/u2 shifting <<2.
    int qs_idx = 0, is = 0;
    unsigned char u1 = 1, u2 = 2;
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        float sc1, m1, sc2, m2;
        grim_get_scale_min_k4(is + 0, scales, &sc1, &m1);
        grim_get_scale_min_k4(is + 1, scales, &sc2, &m2);
        float d1 = d * sc1, min1 = dmin * m1;
        float d2 = d * sc2, min2 = dmin * m2;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            float q1 = (float)((qs[qs_idx + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0));
            float q2 = (float)((qs[qs_idx + l] >> 4) + ((qh[l] & u2) ? 16 : 0));
            o[l]      = d1 * q1 - min1;
            o[l + 32] = d2 * q2 - min2;
        }
        o      += 64;
        qs_idx += 32;
        is     += 2;
        u1    <<= 2;
        u2    <<= 2;
    }
}

// ---- Q6_K (210 B / 256 weights) — bit-accurate vs grim_quant::dequant_q6k ----
extern "C" __global__ void grim_dequant_q6k(const unsigned char* __restrict__ packed,
                                             float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 210;
    // ggml block_q6_K layout: ql (128B) + qh (64B) + scales (16B) + d (f16, LAST @208).
    const unsigned char* ql     = blk;             // 128 bytes @0
    const unsigned char* qh     = blk + 128;       // 64 bytes  @128
    const unsigned char* scales = blk + 192;       // 16 bytes  @192 (i8)
    float d = grim_f16_to_f32(*((const unsigned short*)(blk + 208)));
    float* o = out + b * 256;

    int sc_idx = 0, ql_idx = 0, qh_idx = 0;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            float q1 = (float)((ql[ql_idx + l      ] & 0x0F) | ((qh[qh_idx + l] & 0x03) << 4)) - 32.0f;
            float q2 = (float)((ql[ql_idx + l + 32 ] & 0x0F) | ((qh[qh_idx + l] & 0x0C) << 2)) - 32.0f;
            float q3 = (float)((ql[ql_idx + l      ] >> 4)   | ((qh[qh_idx + l] & 0x30) >> 0)) - 32.0f;
            float q4 = (float)((ql[ql_idx + l + 32 ] >> 4)   | ((qh[qh_idx + l] & 0xC0) >> 2)) - 32.0f;
            float sc1 = (float)((signed char)scales[sc_idx + is + 0]);
            float sc2 = (float)((signed char)scales[sc_idx + is + 2]);
            float sc3 = (float)((signed char)scales[sc_idx + is + 4]);
            float sc4 = (float)((signed char)scales[sc_idx + is + 6]);
            o[l      ] = d * sc1 * q1;
            o[l + 32 ] = d * sc2 * q2;
            o[l + 64 ] = d * sc3 * q3;
            o[l + 96 ] = d * sc4 * q4;
        }
        o      += 128;
        ql_idx += 64;
        qh_idx += 32;
        sc_idx += 8;
    }
}

// ---- IQ4_NL (18 B / 32 weights) — bit-accurate vs grim_quant::dequant_iq4nl ----
// llama.cpp `block_iq4_nl`: ggml_half d@0, then qs[QK4_NL/2] = 16 bytes. The
// sign is carried by the codebook entry, so there is no sign plane and no
// per-group scale; the previous kernel read both from a 170-byte layout this
// format does not have.
extern "C" __global__ void grim_dequant_iq4nl(const unsigned char* __restrict__ packed,
                                               float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 18;
    float d = grim_f16_to_f32(*((const unsigned short*)blk));
    float* o = out + b * 32;

    // Reference order: element j takes the low nibble of qs[j] and element
    // j+16 the high nibble (dequantize_row_iq4_nl).
    for (int j = 0; j < 16; ++j) {
        unsigned char qb = blk[2 + j];
        o[j]      = d * GRIM_KVALUES_IQ4NL[qb & 0x0F];
        o[j + 16] = d * GRIM_KVALUES_IQ4NL[(qb >> 4) & 0x0F];
    }
}

// ---- IQ shared lookup tables (verbatim from grim_quant::iq_tables) ----
// Grids are 8 magnitudes packed little-endian per u64/u32 entry; sign bytes
// index KSIGNS_IQ2XS and KMASK_IQ2XS selects the per-element sign bit.
// grim_quant::iq_tables::IQ2S_GRID (1024 entries), verbatim.
__device__ const unsigned long long GRIM_IQ2S_GRID[1024] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x08080808192b192b,
    0x08080808192b2b19, 0x080808082b080808, 0x080808082b08082b, 0x080808082b081919,
    0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b2b0808,
    0x080808082b2b1919, 0x080808082b2b2b2b, 0x0808081908080819, 0x0808081908081908,
    0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b,
    0x0808081908191919, 0x0808081908192b08, 0x08080819082b0819, 0x08080819082b1908,
    0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08,
    0x0808081919190819, 0x0808081919191908, 0x080808191919192b, 0x0808081919192b19,
    0x08080819192b0808, 0x08080819192b1919, 0x08080819192b2b08, 0x080808192b080819,
    0x080808192b081908, 0x080808192b190808, 0x080808192b19082b, 0x080808192b191919,
    0x080808192b2b0819, 0x080808192b2b1908, 0x0808082b08080808, 0x0808082b0808082b,
    0x0808082b08081919, 0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908,
    0x0808082b082b0808, 0x0808082b082b2b2b, 0x0808082b19080819, 0x0808082b19081908,
    0x0808082b1908192b, 0x0808082b19082b19, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b081919, 0x0808082b2b082b2b, 0x0808082b2b191908,
    0x0808082b2b2b082b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b,
    0x0808190808082b19, 0x0808190808190808, 0x080819080819082b, 0x0808190808191919,
    0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x08081908082b192b,
    0x08081908082b2b19, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919,
    0x0808190819082b08, 0x0808190819082b2b, 0x0808190819190819, 0x0808190819191908,
    0x080819081919192b, 0x0808190819192b19, 0x08081908192b0808, 0x08081908192b082b,
    0x08081908192b1919, 0x080819082b080819, 0x080819082b081908, 0x080819082b08192b,
    0x080819082b082b19, 0x080819082b190808, 0x080819082b191919, 0x080819082b192b08,
    0x080819082b2b0819, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b,
    0x0808191908081919, 0x0808191908082b08, 0x0808191908082b2b, 0x0808191908190819,
    0x0808191908191908, 0x080819190819192b, 0x0808191908192b19, 0x08081919082b0808,
    0x08081919082b1919, 0x08081919082b2b08, 0x0808191919080819, 0x0808191919081908,
    0x080819191908192b, 0x0808191919082b19, 0x0808191919190808, 0x080819191919082b,
    0x0808191919191919, 0x0808191919192b08, 0x08081919192b0819, 0x08081919192b1908,
    0x080819192b080808, 0x080819192b08082b, 0x080819192b081919, 0x080819192b082b08,
    0x080819192b190819, 0x080819192b191908, 0x080819192b2b0808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b0808192b, 0x0808192b08082b19, 0x0808192b08190808,
    0x0808192b08191919, 0x0808192b19080808, 0x0808192b19081919, 0x0808192b19082b08,
    0x0808192b19190819, 0x0808192b19191908, 0x0808192b192b0808, 0x0808192b2b080819,
    0x0808192b2b081908, 0x0808192b2b190808, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808190819, 0x08082b0808191908,
    0x08082b080819192b, 0x08082b0808192b19, 0x08082b08082b0808, 0x08082b08082b1919,
    0x08082b08082b2b2b, 0x08082b0819080819, 0x08082b0819081908, 0x08082b081908192b,
    0x08082b0819082b19, 0x08082b0819190808, 0x08082b081919082b, 0x08082b0819191919,
    0x08082b0819192b08, 0x08082b08192b0819, 0x08082b08192b1908, 0x08082b082b080808,
    0x08082b082b081919, 0x08082b082b191908, 0x08082b082b2b2b2b, 0x08082b1908080819,
    0x08082b1908081908, 0x08082b1908190808, 0x08082b190819082b, 0x08082b1908191919,
    0x08082b1908192b08, 0x08082b19082b0819, 0x08082b1919080808, 0x08082b1919081919,
    0x08082b1919082b08, 0x08082b1919190819, 0x08082b1919191908, 0x08082b19192b0808,
    0x08082b192b080819, 0x08082b192b190808, 0x08082b2b08080808, 0x08082b2b08190819,
    0x08082b2b08191908, 0x08082b2b082b082b, 0x08082b2b082b2b08, 0x08082b2b082b2b2b,
    0x08082b2b19190808, 0x08082b2b2b192b19, 0x0819080808080819, 0x0819080808081908,
    0x081908080808192b, 0x0819080808082b19, 0x0819080808190808, 0x081908080819082b,
    0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908,
    0x08190808082b192b, 0x0819080819080808, 0x081908081908082b, 0x0819080819081919,
    0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192b,
    0x0819080819192b19, 0x08190808192b0808, 0x08190808192b082b, 0x08190808192b1919,
    0x08190808192b2b08, 0x081908082b080819, 0x081908082b081908, 0x081908082b08192b,
    0x081908082b190808, 0x081908082b191919, 0x081908082b192b08, 0x081908082b2b0819,
    0x081908082b2b1908, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919,
    0x0819081908082b08, 0x0819081908082b2b, 0x0819081908190819, 0x0819081908191908,
    0x081908190819192b, 0x0819081908192b19, 0x08190819082b0808, 0x08190819082b082b,
    0x08190819082b1919, 0x08190819082b2b08, 0x0819081919080819, 0x0819081919081908,
    0x081908191908192b, 0x0819081919082b19, 0x0819081919190808, 0x081908191919082b,
    0x0819081919191919, 0x0819081919192b08, 0x08190819192b0819, 0x08190819192b1908,
    0x081908192b080808, 0x081908192b08082b, 0x081908192b081919, 0x081908192b082b08,
    0x081908192b190819, 0x081908192b191908, 0x0819082b08080819, 0x0819082b08081908,
    0x0819082b08082b19, 0x0819082b08190808, 0x0819082b08191919, 0x0819082b082b0819,
    0x0819082b082b1908, 0x0819082b19080808, 0x0819082b19081919, 0x0819082b19190819,
    0x0819082b19191908, 0x0819082b2b080819, 0x0819082b2b081908, 0x0819082b2b190808,
    0x0819190808080808, 0x081919080808082b, 0x0819190808081919, 0x0819190808082b08,
    0x0819190808190819, 0x0819190808191908, 0x081919080819192b, 0x0819190808192b19,
    0x08191908082b0808, 0x08191908082b1919, 0x08191908082b2b08, 0x0819190819080819,
    0x0819190819081908, 0x081919081908192b, 0x0819190819082b19, 0x0819190819190808,
    0x081919081919082b, 0x0819190819191919, 0x0819190819192b08, 0x08191908192b0819,
    0x08191908192b1908, 0x081919082b080808, 0x081919082b08082b, 0x081919082b081919,
    0x081919082b082b08, 0x081919082b190819, 0x081919082b191908, 0x081919082b2b0808,
    0x0819191908080819, 0x0819191908081908, 0x081919190808192b, 0x0819191908082b19,
    0x0819191908190808, 0x081919190819082b, 0x0819191908191919, 0x0819191908192b08,
    0x08191919082b0819, 0x08191919082b1908, 0x0819191919080808, 0x081919191908082b,
    0x0819191919081919, 0x0819191919082b08, 0x0819191919190819, 0x0819191919191908,
    0x08191919192b0808, 0x081919192b080819, 0x081919192b081908, 0x081919192b190808,
    0x0819192b08080808, 0x0819192b08081919, 0x0819192b08082b08, 0x0819192b08190819,
    0x0819192b08191908, 0x0819192b082b0808, 0x0819192b19080819, 0x0819192b19081908,
    0x0819192b19190808, 0x0819192b2b080808, 0x0819192b2b2b2b2b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b080808192b, 0x08192b0808082b19, 0x08192b0808190808,
    0x08192b0808191919, 0x08192b0808192b08, 0x08192b08082b0819, 0x08192b0819080808,
    0x08192b081908082b, 0x08192b0819081919, 0x08192b0819082b08, 0x08192b0819190819,
    0x08192b0819191908, 0x08192b08192b0808, 0x08192b082b080819, 0x08192b082b081908,
    0x08192b1908080808, 0x08192b190808082b, 0x08192b1908081919, 0x08192b1908082b08,
    0x08192b1908190819, 0x08192b1908191908, 0x08192b19082b0808, 0x08192b1919080819,
    0x08192b1919081908, 0x08192b1919190808, 0x08192b19192b2b19, 0x08192b192b2b082b,
    0x08192b2b08081908, 0x08192b2b08190808, 0x08192b2b19080808, 0x08192b2b1919192b,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808081919, 0x082b080808082b08,
    0x082b080808190819, 0x082b080808191908, 0x082b08080819192b, 0x082b080808192b19,
    0x082b0808082b0808, 0x082b0808082b1919, 0x082b0808082b2b2b, 0x082b080819080819,
    0x082b080819081908, 0x082b080819190808, 0x082b08081919082b, 0x082b080819191919,
    0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b082b2b, 0x082b08082b191908,
    0x082b08082b2b2b2b, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808,
    0x082b08190819082b, 0x082b081908191919, 0x082b0819082b0819, 0x082b081919080808,
    0x082b08191908082b, 0x082b081919081919, 0x082b081919190819, 0x082b081919191908,
    0x082b0819192b0808, 0x082b08192b080819, 0x082b08192b081908, 0x082b08192b190808,
    0x082b082b08080808, 0x082b082b08082b2b, 0x082b082b082b082b, 0x082b082b082b2b08,
    0x082b082b082b2b2b, 0x082b082b19081908, 0x082b082b19190808, 0x082b082b2b082b08,
    0x082b082b2b082b2b, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908,
    0x082b19080808192b, 0x082b190808082b19, 0x082b190808190808, 0x082b190808191919,
    0x082b190808192b08, 0x082b1908082b0819, 0x082b1908082b1908, 0x082b190819080808,
    0x082b19081908082b, 0x082b190819081919, 0x082b190819082b08, 0x082b190819190819,
    0x082b190819191908, 0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908,
    0x082b19082b190808, 0x082b191908080808, 0x082b191908081919, 0x082b191908082b08,
    0x082b191908190819, 0x082b191908191908, 0x082b1919082b0808, 0x082b191919080819,
    0x082b191919081908, 0x082b191919190808, 0x082b1919192b192b, 0x082b19192b080808,
    0x082b192b08080819, 0x082b192b08081908, 0x082b192b08190808, 0x082b192b19080808,
    0x082b192b19192b19, 0x082b2b0808080808, 0x082b2b0808081919, 0x082b2b0808190819,
    0x082b2b0808191908, 0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808,
    0x082b2b082b082b2b, 0x082b2b082b2b2b2b, 0x082b2b1908080819, 0x082b2b1908081908,
    0x082b2b1908190808, 0x082b2b192b191919, 0x082b2b2b08082b2b, 0x082b2b2b082b082b,
    0x082b2b2b192b1908, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819,
    0x1908080808081908, 0x190808080808192b, 0x1908080808082b19, 0x1908080808190808,
    0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x1908080808192b2b,
    0x19080808082b0819, 0x19080808082b1908, 0x19080808082b192b, 0x1908080819080808,
    0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b,
    0x1908080819190819, 0x1908080819191908, 0x190808081919192b, 0x1908080819192b19,
    0x19080808192b0808, 0x19080808192b082b, 0x19080808192b1919, 0x190808082b080819,
    0x190808082b081908, 0x190808082b190808, 0x190808082b191919, 0x190808082b192b08,
    0x190808082b2b0819, 0x190808082b2b1908, 0x1908081908080808, 0x190808190808082b,
    0x1908081908081919, 0x1908081908082b08, 0x1908081908190819, 0x1908081908191908,
    0x190808190819192b, 0x1908081908192b19, 0x19080819082b0808, 0x19080819082b082b,
    0x19080819082b1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192b,
    0x1908081919082b19, 0x1908081919190808, 0x190808191919082b, 0x1908081919191919,
    0x1908081919192b08, 0x19080819192b0819, 0x19080819192b1908, 0x190808192b080808,
    0x190808192b08082b, 0x190808192b081919, 0x190808192b082b08, 0x190808192b190819,
    0x190808192b191908, 0x190808192b2b0808, 0x1908082b08080819, 0x1908082b08081908,
    0x1908082b08190808, 0x1908082b0819082b, 0x1908082b08191919, 0x1908082b08192b08,
    0x1908082b082b1908, 0x1908082b19080808, 0x1908082b19081919, 0x1908082b19082b08,
    0x1908082b19190819, 0x1908082b19191908, 0x1908082b192b0808, 0x1908082b2b080819,
    0x1908082b2b081908, 0x1908190808080808, 0x190819080808082b, 0x1908190808081919,
    0x1908190808082b08, 0x1908190808082b2b, 0x1908190808190819, 0x1908190808191908,
    0x190819080819192b, 0x1908190808192b19, 0x19081908082b0808, 0x19081908082b082b,
    0x19081908082b1919, 0x19081908082b2b08, 0x1908190819080819, 0x1908190819081908,
    0x190819081908192b, 0x1908190819082b19, 0x1908190819190808, 0x190819081919082b,
    0x1908190819191919, 0x1908190819192b08, 0x19081908192b0819, 0x19081908192b1908,
    0x190819082b080808, 0x190819082b08082b, 0x190819082b081919, 0x190819082b082b08,
    0x190819082b190819, 0x190819082b191908, 0x190819082b2b0808, 0x1908191908080819,
    0x1908191908081908, 0x190819190808192b, 0x1908191908082b19, 0x1908191908190808,
    0x190819190819082b, 0x1908191908191919, 0x1908191908192b08, 0x19081919082b0819,
    0x19081919082b1908, 0x1908191919080808, 0x190819191908082b, 0x1908191919081919,
    0x1908191919082b08, 0x1908191919190819, 0x1908191919191908, 0x19081919192b0808,
    0x19081919192b2b2b, 0x190819192b080819, 0x190819192b081908, 0x190819192b190808,
    0x1908192b08080808, 0x1908192b0808082b, 0x1908192b08081919, 0x1908192b08082b08,
    0x1908192b08190819, 0x1908192b08191908, 0x1908192b082b0808, 0x1908192b19080819,
    0x1908192b19081908, 0x1908192b19190808, 0x1908192b2b080808, 0x1908192b2b2b1919,
    0x19082b0808080819, 0x19082b0808081908, 0x19082b0808082b19, 0x19082b0808190808,
    0x19082b080819082b, 0x19082b0808191919, 0x19082b0808192b08, 0x19082b08082b0819,
    0x19082b08082b1908, 0x19082b0819080808, 0x19082b081908082b, 0x19082b0819081919,
    0x19082b0819082b08, 0x19082b0819190819, 0x19082b0819191908, 0x19082b08192b0808,
    0x19082b082b081908, 0x19082b082b190808, 0x19082b1908080808, 0x19082b190808082b,
    0x19082b1908081919, 0x19082b1908082b08, 0x19082b1908190819, 0x19082b1908191908,
    0x19082b19082b0808, 0x19082b1919080819, 0x19082b1919081908, 0x19082b1919190808,
    0x19082b192b080808, 0x19082b192b19192b, 0x19082b2b08080819, 0x19082b2b08081908,
    0x19082b2b08190808, 0x19082b2b19080808, 0x1919080808080808, 0x191908080808082b,
    0x1919080808081919, 0x1919080808082b08, 0x1919080808190819, 0x1919080808191908,
    0x191908080819192b, 0x1919080808192b19, 0x19190808082b0808, 0x19190808082b082b,
    0x19190808082b1919, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908,
    0x191908081908192b, 0x1919080819082b19, 0x1919080819190808, 0x191908081919082b,
    0x1919080819191919, 0x1919080819192b08, 0x19190808192b0819, 0x19190808192b1908,
    0x191908082b080808, 0x191908082b08082b, 0x191908082b081919, 0x191908082b082b08,
    0x191908082b190819, 0x191908082b191908, 0x1919081908080819, 0x1919081908081908,
    0x191908190808192b, 0x1919081908082b19, 0x1919081908190808, 0x191908190819082b,
    0x1919081908191919, 0x1919081908192b08, 0x19190819082b0819, 0x19190819082b1908,
    0x1919081919080808, 0x191908191908082b, 0x1919081919081919, 0x1919081919082b08,
    0x1919081919190819, 0x1919081919191908, 0x19190819192b0808, 0x191908192b080819,
    0x191908192b081908, 0x191908192b190808, 0x1919082b08080808, 0x1919082b08081919,
    0x1919082b08082b08, 0x1919082b08190819, 0x1919082b08191908, 0x1919082b082b0808,
    0x1919082b19080819, 0x1919082b19081908, 0x1919082b19190808, 0x1919082b192b2b19,
    0x1919082b2b080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192b,
    0x1919190808082b19, 0x1919190808190808, 0x191919080819082b, 0x1919190808191919,
    0x1919190808192b08, 0x19191908082b0819, 0x19191908082b1908, 0x1919190819080808,
    0x191919081908082b, 0x1919190819081919, 0x1919190819082b08, 0x1919190819190819,
    0x1919190819191908, 0x19191908192b0808, 0x191919082b080819, 0x191919082b081908,
    0x191919082b190808, 0x1919191908080808, 0x191919190808082b, 0x1919191908081919,
    0x1919191908082b08, 0x1919191908190819, 0x1919191908191908, 0x19191919082b0808,
    0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192b080808,
    0x1919192b08080819, 0x1919192b08081908, 0x1919192b08190808, 0x1919192b082b192b,
    0x1919192b19080808, 0x19192b0808080808, 0x19192b080808082b, 0x19192b0808081919,
    0x19192b0808082b08, 0x19192b0808190819, 0x19192b0808191908, 0x19192b08082b0808,
    0x19192b0819080819, 0x19192b0819081908, 0x19192b0819190808, 0x19192b0819192b2b,
    0x19192b082b080808, 0x19192b1908080819, 0x19192b1908081908, 0x19192b1908190808,
    0x19192b1919080808, 0x19192b2b08080808, 0x19192b2b08192b19, 0x19192b2b2b081919,
    0x19192b2b2b2b2b08, 0x192b080808080819, 0x192b080808081908, 0x192b08080808192b,
    0x192b080808190808, 0x192b08080819082b, 0x192b080808191919, 0x192b080808192b08,
    0x192b0808082b0819, 0x192b0808082b1908, 0x192b080819080808, 0x192b080819081919,
    0x192b080819082b08, 0x192b080819190819, 0x192b080819191908, 0x192b0808192b0808,
    0x192b08082b081908, 0x192b08082b190808, 0x192b081908080808, 0x192b08190808082b,
    0x192b081908081919, 0x192b081908082b08, 0x192b081908190819, 0x192b081908191908,
    0x192b0819082b0808, 0x192b081919080819, 0x192b081919081908, 0x192b081919190808,
    0x192b08192b080808, 0x192b08192b192b19, 0x192b082b08081908, 0x192b082b08190808,
    0x192b082b19080808, 0x192b082b1919192b, 0x192b082b2b2b0819, 0x192b190808080808,
    0x192b190808081919, 0x192b190808082b08, 0x192b190808190819, 0x192b190808191908,
    0x192b1908082b0808, 0x192b190819080819, 0x192b190819081908, 0x192b190819190808,
    0x192b19082b080808, 0x192b191908080819, 0x192b191908081908, 0x192b191908190808,
    0x192b191919080808, 0x192b191919082b2b, 0x192b1919192b2b08, 0x192b19192b19082b,
    0x192b192b08080808, 0x192b192b2b191908, 0x192b2b0808080819, 0x192b2b0808081908,
    0x192b2b0808190808, 0x192b2b08192b1919, 0x192b2b082b192b08, 0x192b2b1908080808,
    0x192b2b19082b2b2b, 0x192b2b2b1908082b, 0x192b2b2b2b2b0819, 0x2b08080808080808,
    0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
    0x2b08080808191908, 0x2b08080808192b19, 0x2b080808082b0808, 0x2b080808082b1919,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808081919082b,
    0x2b08080819191919, 0x2b08080819192b08, 0x2b080808192b0819, 0x2b0808082b080808,
    0x2b0808082b081919, 0x2b0808082b190819, 0x2b0808082b191908, 0x2b08081908080819,
    0x2b08081908081908, 0x2b08081908082b19, 0x2b08081908190808, 0x2b0808190819082b,
    0x2b08081908191919, 0x2b08081908192b08, 0x2b080819082b0819, 0x2b080819082b1908,
    0x2b08081919080808, 0x2b0808191908082b, 0x2b08081919081919, 0x2b08081919082b08,
    0x2b08081919190819, 0x2b08081919191908, 0x2b0808192b080819, 0x2b0808192b081908,
    0x2b0808192b190808, 0x2b0808192b2b2b19, 0x2b08082b08080808, 0x2b08082b08081919,
    0x2b08082b08082b2b, 0x2b08082b08190819, 0x2b08082b08191908, 0x2b08082b19080819,
    0x2b08082b19081908, 0x2b08082b19190808, 0x2b08190808080819, 0x2b08190808081908,
    0x2b0819080808192b, 0x2b08190808082b19, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190808192b08, 0x2b081908082b0819, 0x2b08190819080808,
    0x2b0819081908082b, 0x2b08190819081919, 0x2b08190819082b08, 0x2b08190819190819,
    0x2b08190819191908, 0x2b081908192b0808, 0x2b0819082b080819, 0x2b0819082b081908,
    0x2b0819082b190808, 0x2b08191908080808, 0x2b0819190808082b, 0x2b08191908081919,
    0x2b08191908082b08, 0x2b08191908190819, 0x2b08191908191908, 0x2b081919082b0808,
    0x2b08191919080819, 0x2b08191919081908, 0x2b08191919190808, 0x2b0819192b080808,
    0x2b0819192b082b2b, 0x2b08192b08080819, 0x2b08192b08081908, 0x2b08192b08190808,
    0x2b08192b082b2b19, 0x2b08192b19080808, 0x2b082b0808080808, 0x2b082b0808081919,
    0x2b082b0808190819, 0x2b082b0808191908, 0x2b082b0819080819, 0x2b082b0819081908,
    0x2b082b0819190808, 0x2b082b082b2b082b, 0x2b082b1908080819, 0x2b082b1908081908,
    0x2b082b1919080808, 0x2b082b19192b1919, 0x2b082b2b082b082b, 0x2b082b2b19192b08,
    0x2b082b2b19192b2b, 0x2b082b2b2b08082b, 0x2b082b2b2b2b082b, 0x2b19080808080819,
    0x2b19080808081908, 0x2b19080808082b19, 0x2b19080808190808, 0x2b1908080819082b,
    0x2b19080808191919, 0x2b19080808192b08, 0x2b190808082b1908, 0x2b19080819080808,
    0x2b1908081908082b, 0x2b19080819081919, 0x2b19080819082b08, 0x2b19080819190819,
    0x2b19080819191908, 0x2b190808192b0808, 0x2b1908082b080819, 0x2b1908082b081908,
    0x2b1908082b190808, 0x2b19081908080808, 0x2b19081908081919, 0x2b19081908190819,
    0x2b19081908191908, 0x2b19081919080819, 0x2b19081919081908, 0x2b19081919190808,
    0x2b19081919192b2b, 0x2b19082b08080819, 0x2b19082b08081908, 0x2b19082b08190808,
    0x2b19082b19080808, 0x2b19082b2b2b192b, 0x2b19190808080808, 0x2b1919080808082b,
    0x2b19190808081919, 0x2b19190808082b08, 0x2b19190808190819, 0x2b19190808191908,
    0x2b191908082b0808, 0x2b19190819080819, 0x2b19190819081908, 0x2b19190819190808,
    0x2b1919082b080808, 0x2b1919082b19192b, 0x2b19191908080819, 0x2b19191908081908,
    0x2b19191908190808, 0x2b19191919080808, 0x2b1919192b192b08, 0x2b1919192b2b0819,
    0x2b19192b08080808, 0x2b19192b1908192b, 0x2b19192b192b1908, 0x2b192b0808080819,
    0x2b192b0808081908, 0x2b192b0808190808, 0x2b192b08082b192b, 0x2b192b0819080808,
    0x2b192b082b2b2b19, 0x2b192b1908080808, 0x2b192b1919082b19, 0x2b192b191919082b,
    0x2b192b2b2b190808, 0x2b2b080808080808, 0x2b2b080808081919, 0x2b2b080808082b2b,
    0x2b2b080808191908, 0x2b2b0808082b082b, 0x2b2b0808082b2b2b, 0x2b2b080819080819,
    0x2b2b080819081908, 0x2b2b080819190808, 0x2b2b08082b2b082b, 0x2b2b08082b2b2b2b,
    0x2b2b081919080808, 0x2b2b0819192b1919, 0x2b2b082b0808082b, 0x2b2b082b08082b2b,
    0x2b2b082b082b082b, 0x2b2b082b082b2b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b08082b,
    0x2b2b082b2b082b08, 0x2b2b082b2b082b2b, 0x2b2b082b2b2b2b08, 0x2b2b190808080819,
    0x2b2b190808081908, 0x2b2b190808190808, 0x2b2b190819080808, 0x2b2b19082b082b19,
    0x2b2b19082b2b1908, 0x2b2b191908080808, 0x2b2b191908192b19, 0x2b2b192b19190819,
    0x2b2b2b0808082b2b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b082b, 0x2b2b2b1919191908,
    0x2b2b2b192b08192b, 0x2b2b2b2b08082b08, 0x2b2b2b2b08082b2b, 0x2b2b2b2b082b0808,
    0x2b2b2b2b082b082b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b2b082b08, 0x2b2b2b2b2b2b2b2b,
};

// grim_quant::iq_tables::IQ2XXS_GRID (256 entries), verbatim.
__device__ const unsigned long long GRIM_IQ2XXS_GRID[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

// grim_quant::iq_tables::IQ2XS_GRID (512 entries), verbatim.
__device__ const unsigned long long GRIM_IQ2XS_GRID[512] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
};

// grim_quant::iq_tables::IQ3XXS_GRID (256 entries), verbatim.
__device__ const unsigned int GRIM_IQ3XXS_GRID[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

// grim_quant::iq_tables::IQ3S_GRID (512 entries), verbatim.
__device__ const unsigned int GRIM_IQ3S_GRID[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

// grim_quant::iq_tables::KSIGNS_IQ2XS (128 entries), verbatim.
__device__ const unsigned char GRIM_KSIGNS_IQ2XS[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

// grim_quant::iq_tables::KMASK_IQ2XS (8 entries), verbatim.
__device__ const unsigned char GRIM_KMASK_IQ2XS[8] = {
    1, 2, 4, 8, 16, 32, 64, 128,
};

// ---- IQ4_XS (136 B / 256 weights) — bit-accurate vs grim_quant::dequant_iq4xs ----
// Layout (llama.cpp `block_iq4_xs`): d:f16@0, scales_h:u16@2, scales_l:4B@4,
// qs:128B@8. Sub-block `ib`'s 6-bit scale is scales_l[ib/2]'s nibble OR'd with
// scales_h bits (2*ib) << 4, and its 16 qs bytes feed weights 0..15 from the
// low nibbles and 16..31 from the high nibbles (grim_quant::dequant_iq4xs).
extern "C" __global__ void grim_dequant_iq4xs(const unsigned char* __restrict__ packed,
                                               float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 136;
    float d = grim_f16_to_f32(*((const unsigned short*)blk));
    unsigned int scales_h = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
    const unsigned char* scales_l = blk + 4;
    const unsigned char* qs = blk + 8;
    float* o = out + b * 256;

    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        int ls = (int)((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
               | (int)(((scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const unsigned char* qs_sub = qs + ib * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o[ib * 32 + j]      = dl * GRIM_KVALUES_IQ4NL[qs_sub[j] & 0x0F];
            o[ib * 32 + 16 + j] = dl * GRIM_KVALUES_IQ4NL[qs_sub[j] >> 4];
        }
    }
}

// ---- IQ3_XXS (98 B / 256 weights) — bit-accurate vs grim_quant::dequant_iq3xxs ----
// Layout (llama.cpp `block_iq3_xxs`): d:f16@0, qs:64B@2 (two grid indices per
// 8 weights), scales_and_signs:32B@66. Per 32-weight group the trailing 4
// bytes are a u32: top nibble = sub-scale, seven-bit fields index the shared
// sign table; grid entries are emitted as little-endian u32 bytes.
extern "C" __global__ void grim_dequant_iq3xxs(const unsigned char* __restrict__ packed,
                                                float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 98;
    float d = grim_f16_to_f32(*((const unsigned short*)blk));
    const unsigned char* qs = blk + 2;
    const unsigned char* scales_and_signs = blk + 66;
    float* o = out + b * 256;

    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const unsigned char* aux = scales_and_signs + 4 * ib32;
        unsigned int aux32 = (unsigned int)aux[0] | ((unsigned int)aux[1] << 8)
                           | ((unsigned int)aux[2] << 16) | ((unsigned int)aux[3] << 24);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            unsigned char signs = GRIM_KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
            unsigned int grid1 = GRIM_IQ3XXS_GRID[qs[ib32 * 8 + 2 * l]];
            unsigned int grid2 = GRIM_IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1]];
            int base = ib32 * 32 + l * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s1 = (signs & GRIM_KMASK_IQ2XS[j])     ? -1.0f : 1.0f;
                float s2 = (signs & GRIM_KMASK_IQ2XS[j + 4]) ? -1.0f : 1.0f;
                o[base + j]     = db * (float)((grid1 >> (8 * j)) & 0xFF) * s1;
                o[base + 4 + j] = db * (float)((grid2 >> (8 * j)) & 0xFF) * s2;
            }
        }
    }
}

// ---- IQ3_S (110 B / 256 weights) — bit-accurate vs grim_quant::dequant_iq3s ----
// Layout (llama.cpp `block_iq3_s`): d:f16@0, qs:64B@2, qh:8B@66,
// signs:32B@74, scales:4B@106. One scale byte covers two 32-weight groups
// (low nibble first, high nibble second) and qh supplies bit 8 of each grid
// index (grim_quant::dequant_iq3s_block).
extern "C" __global__ void grim_dequant_iq3s(const unsigned char* __restrict__ packed,
                                             float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 110;
    float d = grim_f16_to_f32(*((const unsigned short*)blk));
    const unsigned char* qs     = blk + 2;
    const unsigned char* qh     = blk + 66;
    const unsigned char* signs  = blk + 74;
    const unsigned char* scales = blk + 106;
    float* o = out + b * 256;

    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        unsigned char sc_byte = scales[ib32 / 2];
        float db1 = d * (1.0f + 2.0f * (float)(sc_byte & 0x0F));
        float db2 = d * (1.0f + 2.0f * (float)(sc_byte >> 4));

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int group = ib32 + half;
            float db = half ? db2 : db1;
            int qhv = (int)qh[group];
            const unsigned char* qs_sub = qs + group * 8;
            const unsigned char* sg = signs + group * 4;
            int obase = group * 32;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                int idx1 = (int)qs_sub[2 * l]     | ((qhv << (8 - 2 * l)) & 256);
                int idx2 = (int)qs_sub[2 * l + 1] | ((qhv << (7 - 2 * l)) & 256);
                unsigned int grid1 = GRIM_IQ3S_GRID[idx1];
                unsigned int grid2 = GRIM_IQ3S_GRID[idx2];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s1 = (sg[l] & GRIM_KMASK_IQ2XS[j])     ? -1.0f : 1.0f;
                    float s2 = (sg[l] & GRIM_KMASK_IQ2XS[j + 4]) ? -1.0f : 1.0f;
                    o[obase + l * 8 + j]     = db * (float)((grid1 >> (8 * j)) & 0xFF) * s1;
                    o[obase + l * 8 + 4 + j] = db * (float)((grid2 >> (8 * j)) & 0xFF) * s2;
                }
            }
        }
    }
}

// ---- IQ2_XXS (66 B / 256 weights) — bit-accurate vs grim_quant::dequant_iq2xxs ----
// Layout (llama.cpp `block_iq2_xxs`): d:f16@0, qs:64B@2. Per 32-weight group,
// 4 grid-index bytes then a u32: top nibble = sub-scale, seven-bit fields
// index the shared sign table; each grid value is 8 bytes of magnitudes.
extern "C" __global__ void grim_dequant_iq2xxs(const unsigned char* __restrict__ packed,
                                                float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 66;
    float d = grim_f16_to_f32(*((const unsigned short*)blk));
    const unsigned char* qs = blk + 2;
    float* o = out + b * 256;

    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const unsigned char* aux8 = qs + 8 * ib32;
        unsigned int aux32 = (unsigned int)aux8[4] | ((unsigned int)aux8[5] << 8)
                           | ((unsigned int)aux8[6] << 16) | ((unsigned int)aux8[7] << 24);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            unsigned long long grid_val = GRIM_IQ2XXS_GRID[aux8[l]];
            unsigned char signs = GRIM_KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
            int base = ib32 * 32 + l * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float g = (float)((grid_val >> (8 * j)) & 0xFF);
                float s = (signs & GRIM_KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
                o[base + j] = db * g * s;
            }
        }
    }
}

// ---- IQ2_XS (74 B / 256 weights) — bit-accurate vs grim_quant::dequant_iq2xs ----
// Layout (llama.cpp `block_iq2_xs`): d:f16@0, qs:64B@2 (32 LE u16 words),
// scales:8B@66. Each u16 word is a 9-bit grid index plus a 7-bit sign-table
// index; the group scale byte covers two 16-weight halves (low nibble first).
extern "C" __global__ void grim_dequant_iq2xs(const unsigned char* __restrict__ packed,
                                               float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 74;
    float d = grim_f16_to_f32(*((const unsigned short*)blk));
    const unsigned char* qs     = blk + 2;
    const unsigned char* scales = blk + 66;
    float* o = out + b * 256;

    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        unsigned char sc_byte = scales[ib32];
        float db[2];
        db[0] = d * (0.5f + (float)(sc_byte & 0x0F)) * 0.25f;
        db[1] = d * (0.5f + (float)(sc_byte >> 4)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int q_offset = (ib32 * 4 + l) * 2;
            unsigned short q_val = (unsigned short)qs[q_offset]
                                 | ((unsigned short)qs[q_offset + 1] << 8);
            unsigned long long grid_val = GRIM_IQ2XS_GRID[q_val & 511];
            unsigned char signs = GRIM_KSIGNS_IQ2XS[q_val >> 9];
            int base = ib32 * 32 + l * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float g = (float)((grid_val >> (8 * j)) & 0xFF);
                float s = (signs & GRIM_KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
                o[base + j] = db[l / 2] * g * s;
            }
        }
    }
}

// ---- IQ2_S (82 B / 256 weights) — bit-accurate vs grim_quant::dequant_iq2s ----
// Layout (llama.cpp `block_iq2_s`): d:f16@0, qs:64B@2, qh:8B@66,
// scales:8B@74. Sign bytes are a VIEW into qs at qs+QK_K/8 (4 per 32-weight
// group) and qh supplies the top 2 bits of each grid index; the scale byte
// covers two 16-weight halves (low nibble first).
extern "C" __global__ void grim_dequant_iq2s(const unsigned char* __restrict__ packed,
                                              float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = packed + b * 82;
    float d = grim_f16_to_f32(*((const unsigned short*)blk));
    const unsigned char* qs     = blk + 2;
    const unsigned char* qh     = blk + 66;
    const unsigned char* scales = blk + 74;
    float* o = out + b * 256;

    #pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        unsigned char sc_byte = scales[ib32];
        float db[2];
        db[0] = d * (0.5f + (float)(sc_byte & 0x0F)) * 0.25f;
        db[1] = d * (0.5f + (float)(sc_byte >> 4)) * 0.25f;
        const unsigned char* sg = qs + 32 + ib32 * 4;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int idx = (int)qs[ib32 * 4 + l]
                    | (((int)qh[ib32] << (8 - 2 * l)) & 0x300);
            unsigned long long grid_val = GRIM_IQ2S_GRID[idx];
            int base = ib32 * 32 + l * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float g = (float)((grid_val >> (8 * j)) & 0xFF);
                float s = (sg[l] & GRIM_KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
                o[base + j] = db[l / 2] * g * s;
            }
        }
    }
}

// ---- FP8 E4M3 (1 byte/weight + 4-byte f32 global scale header) --------------- Signature: grim_dequant_fp8(packed, out, n_weights).
// One thread per weight.
extern "C" __global__ void grim_dequant_fp8(const unsigned char* __restrict__ packed,
                                             float* __restrict__ out, int n_weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_weights) return;
    // 4-byte LE f32 global scale header (matches grim_quant::dequant_fp8).
    float scale = __int_as_float(
        (unsigned int)packed[0] | ((unsigned int)packed[1] << 8) |
        ((unsigned int)packed[2] << 16) | ((unsigned int)packed[3] << 24));
    out[i] = grim_fp8_e4m3_to_f32(packed[4 + i]) * scale;
}

// ---- MXFP4 (length-prefixed codes + E8M0 shared exponents) ----------------- Signature: grim_dequant_mxfp4(codes, exps, out, n_values).
// codes: E2M1 packed nibbles, 2 per byte (low nibble = even i).
extern "C" __global__ void grim_dequant_mxfp4(const unsigned char* __restrict__ codes,
                                               const unsigned char* __restrict__ exps,
                                               float* __restrict__ out, int n_values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_values) return;
    int group_idx = i / 32;
    unsigned char shared_exp = exps[group_idx];
    unsigned char code_byte = codes[i / 2];
    unsigned char code = (i % 2 == 0) ? (code_byte & 0x0F) : ((code_byte >> 4) & 0x0F);
    out[i] = grim_mxfp4_to_f32(code, shared_exp);
}

// ---- MXFP8 (length-prefixed codes + E8M0 shared exponents) -----------------
extern "C" __global__ void grim_dequant_mxfp8(const unsigned char* __restrict__ codes,
                                               const unsigned char* __restrict__ exps,
                                               float* __restrict__ out, int n_values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_values) return;
    int group_idx = i / 32;
    unsigned char shared_exp = exps[group_idx];
    unsigned char code = codes[i];
    float base_val = grim_fp8_e4m3_to_f32(code);
    float scale = powf(2.0f, (float)shared_exp - 127.0f);
    out[i] = base_val * scale;
}

// ---- Q4_K (144 B / 256 weights) ----------------------------------------------
extern "C" __global__ void grim_dequant_q4k(const unsigned char* __restrict__ packed,
                                             float* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;

    const unsigned char* blk = packed + b * 144;
    const unsigned short* h_ptr = (const unsigned short*)blk;
    float d = grim_f16_to_f32(h_ptr[0]);
    float dmin = grim_f16_to_f32(h_ptr[1]);

    const unsigned char* scales = blk + 4;
    const unsigned char* qs = blk + 16;
    float* o = out + b * 256;

    int is = 0;
    int qs_idx = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sc1, m1, sc2, m2;
        grim_get_scale_min_k4(is + 0, scales, &sc1, &m1);
        grim_get_scale_min_k4(is + 1, scales, &sc2, &m2);
        float d_sc1 = d * sc1;
        float d_m1 = dmin * m1;
        float d_sc2 = d * sc2;
        float d_m2 = dmin * m2;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            float q1 = (float)(qs[qs_idx + l] & 0x0F);
            float q2 = (float)(qs[qs_idx + l] >> 4);
            o[l]      = d_sc1 * q1 - d_m1;
            o[l + 32] = d_sc2 * q2 - d_m2;
        }
        o += 64;
        is += 2;
        qs_idx += 32;
    }
}

// ---- Q8_0 (34 B / 32 weights) ------------------------------------------------
extern "C" __global__ void grim_dequant_q8_0(const unsigned char* __restrict__ packed,
                                              float* __restrict__ out, int n_blocks) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n_blocks * 32) return;

    int block_idx = id / 32;
    int in_block = id % 32;
    const unsigned char* block_ptr = packed + block_idx * 34;
    const unsigned short* h_ptr = (const unsigned short*)block_ptr;
    float d = grim_f16_to_f32(h_ptr[0]);
    signed char q = (signed char)block_ptr[2 + in_block];
    out[id] = d * (float)q;
}

// Device-side quantization kernels - bit-accurate ports of the CPU reference `grim_quant::quant_*` (lib.rs).
// These enable per-step activation/gradient quantization without a D2H/H2D round-trip.

// f32 → f16 conversion (mirrors grim_quant::f32_to_f16, lib.rs:2531).
// Truncating rounding (no round-to-nearest), matching the CPU reference exactly.
__device__ inline unsigned short grim_f32_to_f16(float v) {
    unsigned int bits = __float_as_int(v);
    unsigned int sign = (bits >> 31) & 1u;
    int exp = (int)((bits >> 23) & 0xFFu);
    unsigned int mant = bits & 0x7FFFFFu;
    if (exp == 0) return (unsigned short)(sign << 15);
    if (exp >= 0x8D) return (unsigned short)((sign << 15) | 0x7C00u); // overflow → inf
    if (exp <= 0x70) return (unsigned short)(sign << 15);              // underflow → 0
    int new_exp = exp - 127 + 15;
    if (new_exp <= 0) return (unsigned short)(sign << 15);
    return (unsigned short)((sign << 15) | ((unsigned int)new_exp << 10) | (mant >> 13));
}

// f32 → FP8 E4M3 conversion, round-to-nearest-even.
//
// Mirrors `grim_quant::f32_to_fp8_e4m3`. Kept in sync deliberately: this used to
// be a byte-for-byte copy of a *truncating* host implementation, and the two
// drifting apart is exactly the divergence WS-C C5 exists to close. A truncating
// encoder is not a smaller error, it is a systematic bias toward zero on every
// value, so a dot product over truncated weights is quietly wrong in a
// consistent direction.
//
// The ROCm converter this also mirrors is `dot_gemv.rs::grim_f32_to_fp8_e4m3`.
// `quant_standalone.rs` still rounds half-up and is the remaining divergence.
__device__ inline unsigned char grim_f32_to_fp8_e4m3(float v) {
    if (isnan(v)) return 0x7F; // the NaN slot in E4M3
    unsigned char sign = signbit(v) ? 0x80u : 0u;
    float a = fabsf(v);

    // E4M3 has no infinities: exp=15,mant=7 (0x7F) is NaN, so the largest finite
    // value is exp=15,mant=6 (0x7E) = 1.75*2^8 = 448. The threshold must be
    // 448, not 480 -- see the ROCm converter for why [464.01,480) is the band
    // that used to become NaN.
    if (isinf(a) || a >= 448.0f) return (unsigned char)(sign | 0x7Eu);
    if (a == 0.0f) return sign;

    unsigned int bits = __float_as_uint(a);
    int raw_exp = (int)((bits >> 23) & 0xFFu);
    if (raw_exp == 0) return sign; // f32 subnormal: below E4M3's range
    unsigned int m = bits & 0x007FFFFFu;
    int e4m3_exp = raw_exp - 127 + 7; // unbiased, then rebiased to 7

    if (e4m3_exp >= 1) {
        // Normal: round 23-bit fraction to 3 bits, RNE.
        unsigned int q = m >> 20;
        unsigned int r = m & 0x000FFFFFu;
        unsigned int half = 0x00080000u;
        if (r > half || (r == half && (q & 1u))) q++;
        if (q == 8u) {
            q = 0; // carry into the exponent, never wrap the mantissa
            e4m3_exp += 1;
            if (e4m3_exp > 15) return (unsigned char)(sign | 0x7Eu);
        }
        return (unsigned char)(sign | ((unsigned)e4m3_exp << 3) | q);
    }

    // Subnormal: value = (mant/8) * 2^-6, so value*512 is a 3-bit integer.
    int sh = 21 - e4m3_exp;
    if (sh >= 32) return sign; // below half the min subnormal
    unsigned int full = 0x00800000u | m;
    unsigned int sq = full >> sh;
    unsigned int sr = full & ((1u << sh) - 1u);
    unsigned int shalf = 1u << (sh - 1);
    if (sr > shalf || (sr == shalf && (sq & 1u))) sq++;
    if (sq == 0) return sign;
    // sq may reach 8, which is exactly the min normal (code 8 = 2^-6).
    return (unsigned char)(sign | (unsigned char)sq);
}

// ---- Standalone Q8_0 quantization (34 B / 32 weights) ------------------------ Mirrors grim_quant::quant_q80 (lib.rs:1397).
// One CUDA block (32 threads) per Q8_0 block.
extern "C" __global__ void grim_quant_q8_0(const float* __restrict__ x,
                                            unsigned char* __restrict__ out, int n_blocks) {
    int blk = blockIdx.x;
    int lane = threadIdx.x; // 0..31
    if (blk >= n_blocks) return;

    const float* bx = x + blk * 32;
    unsigned char* bout = out + blk * 34;

    // Each thread loads its value (zero-pad if the tensor tail is short).
    float val = (blk * 32 + lane) < n_blocks * 32 ? bx[lane] : 0.0f;
    float abs_val = fabsf(val);

    // Warp-level reduction for amax (32 threads = one warp).
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, abs_val, offset);
        if (other > abs_val) abs_val = other;
    }
    float amax = abs_val; // broadcast to all lanes

    float scale = (amax == 0.0f) ? 1.0f : (amax / 127.0f);
    unsigned short scale_f16 = grim_f32_to_f16(scale);

    if (lane == 0) {
        bout[0] = (unsigned char)(scale_f16 & 0xFFu);
        bout[1] = (unsigned char)((scale_f16 >> 8) & 0xFFu);
    }

    // Encode: q = round(val / scale), clamped to [-128, 127].
    float q_f = (scale == 0.0f) ? 0.0f : (val / scale);
    q_f = rintf(q_f);
    if (q_f > 127.0f) q_f = 127.0f;
    if (q_f < -128.0f) q_f = -128.0f;
    bout[2 + lane] = (unsigned char)(signed char)q_f;
}

// ---- Fused SwiGLU + Q8_0 block quantization (34 B / 32 weights) --------------
// One warp per Q8_0 block: computes silu(gate)*up with the exact expression
// grim_silu_mul uses, warp-reduces the block absmax, then emits
// [f16 scale][32 int8 codes] - byte-identical to grim_silu_mul followed by
// grim_quant_q8_0, without materializing the intermediate f32 activation.
extern "C" __global__ void grim_silu_mul_quant_q8_0(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    unsigned char* __restrict__ out,
    int n_blocks)
{
    int blk = blockIdx.x;
    int lane = threadIdx.x; // 0..31
    if (blk >= n_blocks) return;

    int i = blk * 32 + lane;
    float g = gate[i];
    float s = 1.0f / (1.0f + expf(-g));
    float val = g * s * up[i];
    float abs_val = fabsf(val);

    // Warp-level reduction for amax (32 threads = one warp).
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, abs_val, offset);
        if (other > abs_val) abs_val = other;
    }
    float amax = abs_val; // broadcast to all lanes

    float scale = (amax == 0.0f) ? 1.0f : (amax / 127.0f);
    unsigned short scale_f16 = grim_f32_to_f16(scale);
    unsigned char* bout = out + blk * 34;
    if (lane == 0) {
        bout[0] = (unsigned char)(scale_f16 & 0xFFu);
        bout[1] = (unsigned char)((scale_f16 >> 8) & 0xFFu);
    }

    float q_f = (scale == 0.0f) ? 0.0f : (val / scale);
    q_f = rintf(q_f);
    if (q_f > 127.0f) q_f = 127.0f;
    if (q_f < -128.0f) q_f = -128.0f;
    bout[2 + lane] = (unsigned char)(signed char)q_f;
}

// ---- Standalone FP8 E4M3 quantization (4-byte f32 scale + 1 byte/weight) ----- Mirrors grim_quant::quant_fp8 (lib.rs:1647).
// One thread per weight.
extern "C" __global__ void grim_quant_fp8(const float* __restrict__ x,
                                          unsigned char* __restrict__ out, int n_weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_weights) return;

    // Thread 0 of block 0 writes the 4-byte f32 scale header (1.0f).
    if (i == 0) {
        unsigned int scale_bits = __float_as_int(1.0f);
        out[0] = (unsigned char)(scale_bits & 0xFFu);
        out[1] = (unsigned char)((scale_bits >> 8) & 0xFFu);
        out[2] = (unsigned char)((scale_bits >> 16) & 0xFFu);
        out[3] = (unsigned char)((scale_bits >> 24) & 0xFFu);
    }

    out[4 + i] = grim_f32_to_fp8_e4m3(x[i]);
}

// ---- Fused quantize + GEMM: Q8_0 activations --------------------------------- Computes C = A_quant @ B where A is quantized to Q8_0 on-the-fly per 32-element K-block.
// Each thread computes one output element C[row, col].

extern "C" __global__ void grim_fused_quant_gemm_q8_0(const float* __restrict__ A,
                                                       const float* __restrict__ B,
                                                       float* __restrict__ C,
                                                       int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    int blocks_per_row = K / 32;

    for (int b_idx = 0; b_idx < blocks_per_row; ++b_idx) {
        // Inline Q8_0 quantization of A[row, b_idx*32 .. b_idx*32+31].
        const float* a_block = A + row * K + b_idx * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(a_block[i]);
            if (a > amax) amax = a;
        }
        float scale = (amax == 0.0f) ? 1.0f : (amax / 127.0f);

        // Dot product: quantize-dequantize A, multiply by B.
        const float* b_block = B + (b_idx * 32) * N + col;
        for (int i = 0; i < 32; ++i) {
            float q_f = (scale == 0.0f) ? 0.0f : rintf(a_block[i] / scale);
            if (q_f > 127.0f) q_f = 127.0f;
            if (q_f < -128.0f) q_f = -128.0f;
            float a_deq = q_f * scale;
            sum += a_deq * b_block[i * N];
        }
    }

    C[row * N + col] = sum;
}

// ---- Fused quantize + GEMM: Q8_0 activations (packed, int8 tensor cores) ------
// Warp tile: mma.m16n8k32 forms C[16x8] = A[16x32] @ B[32x8]. The A operand is
// 16 packed weight columns (a column's 34-byte Q8_0 blocks are contiguous) and
// the B operand is 8 token rows, so one warp tile is 16 output features x 8
// tokens. A 256-thread block covers 128 columns x 8 tokens; the grid is
// (ceil(N/128), ceil(M/8)). M=8 fills the B operand exactly, and the k-major
// packed weights are what put them in the 16-row A operand.
// A is quantized Q8_1-style per 32-block in registers (int8 codes + f32 scale):
// the int dot is exact in s32 and the f32 scale is applied per block after the
// MMA - the same numerics family as the DP4A path.
// Token rows each warp processes per weight load: the weight fragment is
// loaded once per k-block and reused across RG mma tiles, cutting weight
// traffic by this factor (the kernel is weight-streaming bound). The count is
// a runtime choice dispatched to one of the unrolled instantiations below so
// the accumulators stay in registers.
template <int RG>
__device__ __forceinline__ void grim_q8_gemm_body(const float* __restrict__ A,
                                                  const unsigned char* __restrict__ B_packed,
                                                  float* __restrict__ C,
                                                  int M, int N, int K,
                                                  int col0, int row0, int g, int t) {
    const int blocks_per_row = K / 32;
    // This lane's two weight columns in the mma A operand.
    const unsigned char* w0 = B_packed + min(col0 + g, N - 1) * blocks_per_row * 34;
    const unsigned char* w1 = B_packed + min(col0 + g + 8, N - 1) * blocks_per_row * 34;

    float acc[RG][4];
    #pragma unroll
    for (int rg = 0; rg < RG; ++rg)
        for (int q = 0; q < 4; ++q) acc[rg][q] = 0.0f;

    for (int b_idx = 0; b_idx < blocks_per_row; ++b_idx) {
        const int wb = b_idx * 34;
        const int ma0 = grim_q8_load4(w0 + wb + 2 + 4 * t);
        const int ma1 = grim_q8_load4(w1 + wb + 2 + 4 * t);
        const int ma2 = grim_q8_load4(w0 + wb + 2 + 16 + 4 * t);
        const int ma3 = grim_q8_load4(w1 + wb + 2 + 16 + 4 * t);
        const float dw0 = grim_f16_to_f32(((const unsigned short*)(w0 + wb))[0]);
        const float dw1 = grim_f16_to_f32(((const unsigned short*)(w1 + wb))[0]);

        #pragma unroll
        for (int rg = 0; rg < RG; ++rg) {
            const float* a_row = A + min(row0 + rg * 8 + g, M - 1) * K;
            // Activation block for this lane's token: k = 4t..4t+3 and 16+4t..+3.
            const int a_off = b_idx * 32 + 4 * t;
            const float4 av0 = __ldg((const float4*)(a_row + a_off));
            const float4 av1 = __ldg((const float4*)(a_row + a_off + 16));

            float amax = fabsf(av0.x);
            amax = fmaxf(amax, fabsf(av0.y));
            amax = fmaxf(amax, fabsf(av0.z));
            amax = fmaxf(amax, fabsf(av0.w));
            amax = fmaxf(amax, fabsf(av1.x));
            amax = fmaxf(amax, fabsf(av1.y));
            amax = fmaxf(amax, fabsf(av1.z));
            amax = fmaxf(amax, fabsf(av1.w));
            // A token's 32-element block lives in four lanes: reduce there.
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const float a_scale = (amax == 0.0f) ? 1.0f : (amax / 127.0f);

            const int b0 = grim_q8_pack4(av0, a_scale);
            const int b1 = grim_q8_pack4(av1, a_scale);
            // C columns are tokens 2t and 2t+1: broadcast their block scales.
            const float s0 = __shfl_sync(0xFFFFFFFFu, a_scale, 8 * t);
            const float s1 = __shfl_sync(0xFFFFFFFFu, a_scale, 8 * t + 4);

            int d[4];
            grim_q8_mma_m16n8k32(d, ma0, ma1, ma2, ma3, b0, b1);
            acc[rg][0] += (float)d[0] * (dw0 * s0);
            acc[rg][1] += (float)d[1] * (dw0 * s1);
            acc[rg][2] += (float)d[2] * (dw1 * s0);
            acc[rg][3] += (float)d[3] * (dw1 * s1);
        }
    }

    #pragma unroll
    for (int rg = 0; rg < RG; ++rg) {
        const int tok0 = row0 + rg * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        const int c0 = col0 + g;
        const int c1 = c0 + 8;
        if (tok0 < M && c0 < N) C[tok0 * N + c0] = acc[rg][0];
        if (tok1 < M && c0 < N) C[tok1 * N + c0] = acc[rg][1];
        if (tok0 < M && c1 < N) C[tok0 * N + c1] = acc[rg][2];
        if (tok1 < M && c1 < N) C[tok1 * N + c1] = acc[rg][3];
    }
}

extern "C" __global__ void grim_fused_quant_gemm_q8_0_packed(const float* __restrict__ A,
                                                              const unsigned char* __restrict__ B_packed,
                                                              float* __restrict__ C,
                                                              int M, int N, int K,
                                                              int row_groups) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;   // mma row group; also the activation (token) column
    const int t = lane & 3;    // mma k group
    const int warp = threadIdx.x >> 5;
    const int col0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 16;
    const int row0 = blockIdx.y * (8 * row_groups);
    if (col0 >= N || row0 >= M) return;

    if (row_groups <= 1) {
        grim_q8_gemm_body<1>(A, B_packed, C, M, N, K, col0, row0, g, t);
    } else if (row_groups == 2) {
        grim_q8_gemm_body<2>(A, B_packed, C, M, N, K, col0, row0, g, t);
    } else {
        grim_q8_gemm_body<4>(A, B_packed, C, M, N, K, col0, row0, g, t);
    }
}

// ---- Fused quantize + GEMM: FP8 E4M3 activations ----------------------------- Computes C = A_quant @ B where A is quantized to FP8 E4M3 on-the-fly per-element (round-trip through fp8_e4m3).
// Each thread computes one output.
extern "C" __global__ void grim_fused_quant_gemm_fp8(const float* __restrict__ A,
                                                      const float* __restrict__ B,
                                                      float* __restrict__ C,
                                                      int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        unsigned char fp8_code = grim_f32_to_fp8_e4m3(A[row * K + k]);
        float a_deq = grim_fp8_e4m3_to_f32(fp8_code);
        sum += a_deq * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// ---- Speculative Rejection Sampling (GPU-resident) ----------------------
extern "C" __global__ void grim_speculative_rejection_sample(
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

    if (b >= batch_size) return;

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
                accepted_tokens[b * (num_draft_tokens + 1) + accepted_count] = draft_tok;
                accepted_count++;
            } else {
                rejected = true;
                float sum_res = 0.0f;
                for (int v = 0; v < vocab_size; ++v) {
                    float pv = target_probs[(b * (num_draft_tokens + 1) + k) * vocab_size + v];
                    float qv = draft_probs[(b * num_draft_tokens + k) * vocab_size + v];
                    float diff = fmaxf(0.0f, pv - qv);
                    sum_res += diff;
                }

                if (sum_res > 1e-8f) {
                    float target_val = uniform_rands[b * (num_draft_tokens + 1) + k] * sum_res;
                    float cum_sum = 0.0f;
                    int chosen = 0;
                    for (int v = 0; v < vocab_size; ++v) {
                        float pv = target_probs[(b * (num_draft_tokens + 1) + k) * vocab_size + v];
                        float qv = draft_probs[(b * num_draft_tokens + k) * vocab_size + v];
                        float diff = fmaxf(0.0f, pv - qv);
                        cum_sum += diff;
                        if (cum_sum >= target_val) {
                            chosen = v;
                            break;
                        }
                    }
                    accepted_tokens[b * (num_draft_tokens + 1) + accepted_count] = chosen;
                    accepted_count++;
                }
                break;
            }
        }

        if (!rejected) {
            float r_last = uniform_rands[b * (num_draft_tokens + 1) + num_draft_tokens];
            float cum = 0.0f;
            int last_token = 0;
            for (int v = 0; v < vocab_size; ++v) {
                cum += target_probs[(b * (num_draft_tokens + 1) + num_draft_tokens) * vocab_size + v];
                if (cum >= r_last) {
                    last_token = v;
                    break;
                }
            }
            accepted_tokens[b * (num_draft_tokens + 1) + accepted_count] = last_token;
            accepted_count++;
        }

        accepted_lens[b] = accepted_count;
    }
}

extern "C" __global__ void grim_short_conv1d_causal_step(
    const float* x, const float* weight, const float* bias,
    float* conv_state, float* out, int batch, int channels, int kernel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (idx >= total) return;
    int b = idx / channels;
    int c = idx % channels;

    float val = x[idx];
    int state_offset = (b * channels + c) * (kernel_size - 1);
    float sum = val * weight[c * kernel_size + (kernel_size - 1)];
    for (int k = 0; k < kernel_size - 1; ++k) {
        sum += conv_state[state_offset + k] * weight[c * kernel_size + k];
    }
    if (bias != 0) {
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
// This kernel previously used sigmoid(a_gate), omitted decay from the key dot,
// and folded beta inside as `v - beta*(k.S)`. It also indexed beta and a_gate
// per-row, while they are per-call scalars (the CPU reference reads data()[0]),
// so every row past 0 read past the end of a one-element buffer and ran the
// recurrence on garbage. Fixed alongside the identical ROCm defect in 23f809f5;
// see tests/kda_delta_rule_parity.rs.
extern "C" __global__ void grim_kda_gated_delta_rule_step(
    const float* q, const float* k, const float* v, const float* beta,
    const float* a_gate, float* S_state, float* out,
    int d_k, int d_v
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= d_v) return;

    // beta and a_gate are per-call scalars, not per-row.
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

extern "C" __global__ void grim_mla_q_kv_norm_split(
    const float* q_raw, const float* kv_raw, const float* q_norm_w, const float* kv_norm_w,
    float* q_nope, float* q_rope, float* kv_nope, float* kv_rope,
    int qk_nope_dim, int qk_rope_dim, int v_dim, float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < qk_nope_dim) {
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

// Paged Attention & Tree Attention for CUDA

struct BlockTableEntry {
    unsigned int block_id;
    unsigned int page_size;
};

// Fold the per-warp online-softmax partials for element `d`, leaving the state
// UNNORMALIZED in (out_m, out_sum, out_acc) for the split partial buffer.
// Same recurrence and same operation order as `grim_merge_wave_partials`, so
// the split-1 path reproduces the single-block result bit-for-bit.
__device__ __forceinline__ void grim_paged_merge_wave_partials(
    const float* __restrict__ s_max,
    const float* __restrict__ s_sum,
    const float (*__restrict__ s_acc)[260],
    int d,
    int num_waves,
    float* out_m,
    float* out_sum,
    float* out_acc)
{
    float m_final = s_max[0];
    float sum_final = s_sum[0];
    float acc_final = s_acc[0][d];
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float aw = s_acc[w][d];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        acc_final = acc_final * scale_a + aw * scale_b;
        m_final = m_new;
    }
    *out_m = m_final;
    *out_sum = sum_final;
    *out_acc = acc_final;
}

// Split-K paged decode attention.
//
// The KV range of a decode row is partitioned into `splits` CONTIGUOUS
// ASCENDING chunks; block (batch, head, split) folds its chunk with the same
// online-softmax recurrence the single-block kernel used for the whole range
// and publishes an UNNORMALIZED partial to
//
//   partial[((split * batch + batch_idx) * num_heads + h) * (head_dim + 2)]
//
// with max at +0, sum at +1, and acc at +2 .. +2+head_dim.
// `grim_qkv_attention_paged_merge` then folds the partials in ascending split
// order with the same recurrence and normalizes. The split ranges and the
// merge order are fixed by the launch geometry - never by scheduling - so a
// row's output bits are a pure function of its inputs and `splits`.
//
// splits == 1 reproduces the pre-split single-block arithmetic bit-for-bit:
// the partial is the block's wave-merged state and the merge only multiplies
// by expf(0) == 1 before the single normalization.
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_paged(
    const float* __restrict__ q,
    const BlockTableEntry* __restrict__ block_tables,
    const float* __restrict__ k_pages,
    const float* __restrict__ v_pages,
    float* __restrict__ out,
    float* __restrict__ partial,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_blocks,
    int page_size,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    int splits
) {
    const int batch_idx = blockIdx.x;
    const int h = blockIdx.y;
    const int split = blockIdx.z;
    
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    
    const int q_offset = (batch_idx * num_heads + h) * head_dim;
    const int abs_i = cache_offset;

    const int tid = threadIdx.x;
    const int wave_size = 32;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    const int p_stride = head_dim + 2;
    float* p_row = partial
        + (((long long)split * gridDim.x + batch_idx) * num_heads + h) * p_stride;

    if (head_dim > 256) {
        // Unreachable through the launcher (it rejects head_dim > 256); leave
        // the partial NaN so the merge still surfaces the failure.
        if (wave_id == 0) {
            if (lane_id == 0) {
                p_row[0] = nanf("");
                p_row[1] = nanf("");
            }
            for (int chunk = 0; chunk < 8; ++chunk) {
                int d = lane_id + chunk * wave_size;
                if (d < head_dim) {
                    p_row[2 + d] = nanf("");
                }
            }
        }
        return;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int lo = window_lo;
    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int range_len = hi > lo ? hi - lo : 0;

    // This split's contiguous slice of [0, range_len): splits of `chunk`
    // rows, the last one possibly shorter (empty when splits > range_len).
    const int chunk = (range_len + splits - 1) / splits;
    const int slice_lo = (split * chunk < range_len) ? split * chunk : range_len;
    const int slice_hi = (slice_lo + chunk < range_len) ? slice_lo + chunk : range_len;
    const int slice_len = slice_hi - slice_lo;

    // The waves partition the slice exactly as the single-block kernel
    // partitioned the whole range.
    const int base = slice_len / num_waves;
    const int rem  = slice_len % num_waves;
    const int j_start = slice_lo + wave_id * base + (wave_id < rem ? wave_id : rem);
    const int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const BlockTableEntry* my_table = block_tables + batch_idx * max_blocks;

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        const int b = j / page_size;
        const int t = j % page_size;
        const BlockTableEntry entry = my_table[b];
        const int physical_token_idx = entry.block_id * page_size + t;
        const int kv_offset = (physical_token_idx * num_kv_heads + kv_head) * head_dim;
        
        float score = 0.0f;
        #pragma unroll
        for (int dim = 0; dim < 256; ++dim) {
            if (dim < head_dim) {
                score += q[q_offset + dim] * k_pages[kv_offset + dim];
            }
        }
        score *= inv_sqrt_d;
        
        float w = expf(score - running_max);
        if (score > running_max) {
            const float scale = expf(running_max - score);
            running_sum = running_sum * scale;
            for (int chunk_i = 0; chunk_i < 8; ++chunk_i) {
                out_acc[chunk_i] = out_acc[chunk_i] * scale;
            }
            running_max = score;
            w = 1.0f;
        }
        for (int chunk_i = 0; chunk_i < 8; ++chunk_i) {
            int d = lane_id + chunk_i * wave_size;
            if (d < head_dim) {
                out_acc[chunk_i] += w * v_pages[kv_offset + d];
            }
        }
        running_sum += w;
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk_i = 0; chunk_i < 8; ++chunk_i) {
        int d = lane_id + chunk_i * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk_i];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    // Fold the waves into this split's partial (unnormalized); the scalars are
    // d-independent, so lane 0's copy of the fold is the block's.
    float m_final = 0.0f;
    float sum_final = 0.0f;
    for (int chunk_i = 0; chunk_i < 8; ++chunk_i) {
        int d = lane_id + chunk_i * wave_size;
        if (d >= head_dim) continue;
        float acc_final = 0.0f;
        grim_paged_merge_wave_partials(
            s_max, s_sum, s_acc, d, num_waves, &m_final, &sum_final, &acc_final);
        p_row[2 + d] = acc_final;
    }
    if (lane_id == 0) {
        p_row[0] = m_final;
        p_row[1] = sum_final;
    }
}

// Merge the split partials for one (batch, head) in ascending split order and
// normalize. Grid (batch, num_heads), 256 threads, one output element per
// thread (head_dim <= 256). One partial per split is folded with the same
// recurrence the in-block wave merge uses, so the merge is a fixed-order fold:
// the result never depends on which split block finished first.
extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_paged_merge(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int num_heads,
    int head_dim,
    int batch,
    int splits
) {
    const int batch_idx = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int p_stride = head_dim + 2;
    const long long head_base = ((long long)batch_idx * num_heads + h) * p_stride;
    const long long split_stride = (long long)batch * num_heads * p_stride;

    float m_final = partial[head_base];
    float sum_final = partial[head_base + 1];
    float acc_final = partial[head_base + 2 + d];
    for (int s = 1; s < splits; ++s) {
        const float* p = partial + (long long)s * split_stride + head_base;
        const float mw = p[0];
        const float uw = p[1];
        const float aw = p[2 + d];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        acc_final = acc_final * scale_a + aw * scale_b;
        m_final = m_new;
    }
    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
    out[(long long)(batch_idx * num_heads + h) * head_dim + d] = acc_final * inv_sum;
}

__device__ bool cuda_is_ancestor(int j, int i, const unsigned int* tree_parents) {
    if (j == i) return true;
    int curr = i;
    while (curr > 0) {
        curr = (int)tree_parents[curr];
        if (curr == j) return true;
    }
    return false;
}

extern "C" __global__ __launch_bounds__(256)
void grim_tree_attention(
    const float* __restrict__ q,
    const float* __restrict__ k_tensor,
    const float* __restrict__ v_tensor,
    const unsigned int* __restrict__ tree_parents,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int gamma,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int batch_idx = blockIdx.z;
    
    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    
    const int q_offset = ((batch_idx * (1 + gamma) + i) * num_heads + h) * head_dim;
    
    const int tid = threadIdx.x;
    const int wave_size = 32;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = blockDim.x / wave_size;

    if (head_dim > 256) {
        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out[q_offset + d] = nanf("");
            }
        }
        return;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][260];

    const int range_len = kv_seq_len;
    const int base = range_len / num_waves;
    const int rem  = range_len % num_waves;
    int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    int j_end   = j_start + base + (wave_id < rem ? 1 : 0);

    float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    for (int j = j_start; j < j_end; ++j) {
        if (j >= kv_seq_len) break;
        if (j >= cache_offset) {
            int tree_idx = j - cache_offset;
            if (!cuda_is_ancestor(tree_idx, i, tree_parents)) {
                continue;
            }
        }

        const int kv_offset = ((batch_idx * kv_seq_len + j) * num_kv_heads + kv_head) * head_dim;
        float score = 0.0f;
        #pragma unroll
        for (int dim = 0; dim < 256; ++dim) {
            if (dim < head_dim) {
                score += q[q_offset + dim] * k_tensor[kv_offset + dim];
            }
        }
        score *= inv_sqrt_d;

        float w = expf(score - running_max);
        if (score > running_max) {
            const float scale = expf(running_max - score);
            running_sum = running_sum * scale;
            for (int chunk = 0; chunk < 4; ++chunk) {
                out_acc[chunk] = out_acc[chunk] * scale;
            }
            running_max = score;
            w = 1.0f;
        }
        for (int chunk = 0; chunk < 4; ++chunk) {
            int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out_acc[chunk] += w * v_tensor[kv_offset + d];
            }
        }
        running_sum += w;
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 4; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            s_acc[wave_id][d] = out_acc[chunk];
        } else if (d < 256) {
            s_acc[wave_id][d] = 0.0f;
        }
    }
    __syncthreads();

    if (wave_id != 0) return;

    for (int chunk = 0; chunk < 4; ++chunk) {
        int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            float m_final = s_max[0];
            float sum_final = s_sum[0];
            float acc_final = s_acc[0][d];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (w >= num_waves) break;
                const float mw = s_max[w];
                const float uw = s_sum[w];
                const float aw = s_acc[w][d];
                const float m_new = fmaxf(m_final, mw);
                const float scale_a = expf(m_final - m_new);
                const float scale_b = expf(mw - m_new);
                sum_final = sum_final * scale_a + uw * scale_b;
                acc_final = acc_final * scale_a + aw * scale_b;
                m_final = m_new;
            }
            const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
            out[q_offset + d] = acc_final * inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// NVFP4 Fused GEMM / GEMV
// ---------------------------------------------------------------------------
// Sub-block is 16 elements: 1 byte E8M0 scale + 8 bytes E2M1 packed codes
// Total 9 bytes per 16 elements.
__device__ __forceinline__ float dequant_nutcracker_val(
    const unsigned char* __restrict__ col_bytes,
    int k_idx
) {
    // Nutcracker: 9 bytes per 16 elements. Scale byte is [exp:6 | sel:2]; the
    // low 2 bits are a special-value selector and the zero code is repurposed.
    const float lut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    int sb_idx = k_idx / 16;
    int in_sb = k_idx % 16;
    const unsigned char* blk = col_bytes + sb_idx * 9;

    unsigned char scale_byte = blk[0];
    int sel = scale_byte & 0x3;
    float scale = exp2f((float)(int)(scale_byte >> 2) - 31.0f);

    unsigned char code_byte = blk[1 + (in_sb / 2)];
    unsigned char code = (in_sb % 2 == 0) ? (code_byte & 0x0F) : ((code_byte >> 4) & 0x0F);

    if ((code & 0x7) == 0) {
        float mag = (sel & 0x1) ? 2.5f : 5.0f;
        return ((sel & 0x2) ? -mag : mag) * scale;
    }
    return lut[code] * scale;
}

__device__ __forceinline__ float nvfp4_e4m3_scale_dev(unsigned char b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0x0F;
    int mant = b & 0x07;
    float v;
    if (exp == 0xF) {
        v = (mant == 7) ? 0.0f / 0.0f : 448.0f;
    } else if (exp != 0) {
        v = (1.0f + (float)mant / 8.0f) * exp2f((float)exp - 7.0f);
    } else {
        v = (float)mant / 512.0f;
    }
    return sign ? -v : v;
}

__device__ __forceinline__ float dequant_nvfp4_val(
    const unsigned char* __restrict__ col_bytes,
    int k_idx
) {
    // NVFP4: same 9-bytes-per-16 layout, but the scale byte is E4M3 and the
    // zero code decodes to a real zero.
    const float lut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    int sb_idx = k_idx / 16;
    int in_sb = k_idx % 16;
    const unsigned char* blk = col_bytes + sb_idx * 9;

    float scale = nvfp4_e4m3_scale_dev(blk[0]);

    unsigned char code_byte = blk[1 + (in_sb / 2)];
    unsigned char code = (in_sb % 2 == 0) ? (code_byte & 0x0F) : ((code_byte >> 4) & 0x0F);

    return lut[code] * scale;
}

extern "C" __global__ void grim_nvfp4_gemm(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_bytes,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    int blocks_per_col = K / 16;
    int col_stride_bytes = blocks_per_col * 9;
    const unsigned char* col_bytes = B_bytes + col * col_stride_bytes;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float b_val = dequant_nvfp4_val(col_bytes, k);
        acc += A[row * K + k] * b_val;
    }

    C[row * N + col] = acc;
}

extern "C" __global__ void grim_nvfp4_gemv(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_bytes,
    float* __restrict__ C,
    int N, int K
) {
    int col = blockIdx.x;
    if (col >= N) return;

    int lane = threadIdx.x;
    int blocks_per_col = K / 16;
    int col_stride_bytes = blocks_per_col * 9;
    const unsigned char* col_bytes = B_bytes + col * col_stride_bytes;

    float sum = 0.0f;
    for (int k = lane; k < K; k += blockDim.x) {
        float b_val = dequant_nvfp4_val(col_bytes, k);
        sum += A[k] * b_val;
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }

    if (lane == 0) {
        C[col] = sum;
    }
}
extern "C" __global__ void grim_nutcracker_gemm(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_bytes,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    int blocks_per_col = K / 16;
    int col_stride_bytes = blocks_per_col * 9;
    const unsigned char* col_bytes = B_bytes + col * col_stride_bytes;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float b_val = dequant_nutcracker_val(col_bytes, k);
        acc += A[row * K + k] * b_val;
    }

    C[row * N + col] = acc;
}

extern "C" __global__ void grim_nutcracker_gemv(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_bytes,
    float* __restrict__ C,
    int N, int K
) {
    int col = blockIdx.x;
    if (col >= N) return;

    int lane = threadIdx.x;
    int blocks_per_col = K / 16;
    int col_stride_bytes = blocks_per_col * 9;
    const unsigned char* col_bytes = B_bytes + col * col_stride_bytes;

    float sum = 0.0f;
    for (int k = lane; k < K; k += blockDim.x) {
        float b_val = dequant_nutcracker_val(col_bytes, k);
        sum += A[k] * b_val;
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }

    if (lane == 0) {
        C[col] = sum;
    }
}

// ---------------------------------------------------------------------------
// CompressedTensors W8A8 FP8 & INT8 Fused GEMM
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp8_e4m3_to_f32_src(unsigned char byte) {
    bool sign = (byte & 0x80) != 0;
    int exp = (byte >> 3) & 0x0F;
    int mant = byte & 0x07;

    if (exp == 15 && mant == 7) {
        return 0.0f;
    }
    float val;
    if (exp == 0) {
        val = (float)mant / 512.0f;
    } else {
        val = (1.0f + (float)mant / 8.0f) * exp2f((float)(exp - 7));
    }
    return sign ? -val : val;
}

extern "C" __global__ void grim_w8a8_fp8_dequant_gemm(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_bytes,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    unsigned long long scale_len = *((const unsigned long long*)B_bytes);
    const float* scales = (const float*)(B_bytes + 8);
    const unsigned char* codes = B_bytes + 8 + scale_len;

    float scale = (scale_len >= (unsigned long long)(N * 4)) ? scales[col] : scales[0];

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        unsigned char code = codes[col * K + k];
        float w_val = fp8_e4m3_to_f32_src(code) * scale;
        acc += A[row * K + k] * w_val;
    }

    C[row * N + col] = acc;
}

extern "C" __global__ void grim_w8a8_int8_dequant_gemm(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B_bytes,
    float* __restrict__ C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    unsigned long long scale_len = *((const unsigned long long*)B_bytes);
    const float* scales = (const float*)(B_bytes + 8);
    const signed char* codes = (const signed char*)(B_bytes + 8 + scale_len);

    float scale = (scale_len >= (unsigned long long)(N * 4)) ? scales[col] : scales[0];

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        signed char code = codes[col * K + k];
        float w_val = (float)code * scale;
        acc += A[row * K + k] * w_val;
    }

    C[row * N + col] = acc;
}

// ── On-device fused optimizer step kernels ───────────────────────────────────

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

// ---------------------------------------------------------------------------
// Recurrent state updates: KDA (gated delta rule), Mamba selective scan, RWKV.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float grim_silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float grim_softplus_f(float x) {
    // exp(x) overflows well before ln_1p does; the tails are exact to f32.
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// Block-wide sum of one value per thread. `s_red` holds one float per warp.
// Requires blockDim.x to be a multiple of 32 and every thread to call it.
__device__ __forceinline__ float grim_block_sum(float val, float* s_red) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    float total = (tid < nwarps) ? s_red[tid] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        if (lane == 0) s_red[0] = total;
    }
    __syncthreads();
    const float res = s_red[0];
    __syncthreads();
    return res;
}

// One (value head, state row) of the gated delta rule state update:
// decay the row, apply the delta correction, accumulate q·S_new and return
// the raw head output (before the 1/sqrt(head_dim) scale).
__device__ __forceinline__ float grim_kda_row_update(
    float* s_row, const float* nk, const float* nq,
    float decay, float delta, int head_dim
) {
    float a = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        const float s = decay * s_row[i] + nk[i] * delta;
        s_row[i] = s;
        a += nq[i] * s;
    }
    return a;
}

// Head output tail: RMS over the head, the ssm_norm weight, then silu(z).
__device__ __forceinline__ void grim_kda_head_norm_gate_dev(
    const float* acc, const float* norm_weight, const float* z,
    float* out, int h, int head_dim, float eps, int has_z
) {
    const float* acc_h = acc + (long long)h * head_dim;
    float* out_h = out + (long long)h * head_dim;
    const float* z_h = has_z ? z + (long long)h * head_dim : z;
    float ss = 0.0f;
    for (int i = 0; i < head_dim; ++i) ss += acc_h[i] * acc_h[i];
    const float inv_rms = 1.0f / sqrtf(ss / (float)head_dim + eps);
    for (int i = 0; i < head_dim; ++i) {
        float g = 1.0f;
        if (has_z) {
            const float zv = z_h[i];
            g = zv / (1.0f + expf(-zv));
        }
        out_h[i] = acc_h[i] * inv_rms * norm_weight[i] * g;
    }
}

// Batched Gated DeltaNet (KDA) decode step over every value head of one
// token. One thread per (value head, state row); the state is updated in
// place and the raw per-row accumulator is written for the head-norm pass.
// Stream layout is [q | k | v] per llama.cpp qwen35.cpp.
extern "C" __global__ void grim_kda_gated_delta_rule_batched(
    const float* conv_out, const float* alpha, const float* beta,
    const float* dt_bias, const float* ssm_a,
    float* S, float* acc, int num_v, int num_k, int head_dim, float eps
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_v * head_dim) return;
    const int h = idx / head_dim;
    const int j = idx - h * head_dim;
    const int key_dim = num_k * head_dim;
    const float* q_raw = conv_out + (h % num_k) * head_dim;
    const float* k_raw = conv_out + key_dim + (h % num_k) * head_dim;
    const float* v_raw = conv_out + 2 * key_dim + h * head_dim;

    const float gate = grim_softplus_f(alpha[h] + dt_bias[h]) * ssm_a[h];
    const float beta_val = 1.0f / (1.0f + expf(-beta[h]));
    const float decay = expf(gate);

    float kss = 0.0f, qss = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        const float kk = grim_silu_f(k_raw[i]);
        const float qq = grim_silu_f(q_raw[i]);
        kss += kk * kk;
        qss += qq * qq;
    }
    const float kden = sqrtf(kss + eps);
    const float qden = sqrtf(qss + eps);

    float* s_row = S + ((long long)h * head_dim + j) * head_dim;
    float pred = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        const float kk = (kden > 0.0f) ? grim_silu_f(k_raw[i]) / kden : grim_silu_f(k_raw[i]);
        pred += kk * (decay * s_row[i]);
    }
    const float delta = beta_val * (grim_silu_f(v_raw[j]) - pred);

    float a = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        const float kk = (kden > 0.0f) ? grim_silu_f(k_raw[i]) / kden : grim_silu_f(k_raw[i]);
        const float qq = (qden > 0.0f) ? grim_silu_f(q_raw[i]) / qden : grim_silu_f(q_raw[i]);
        const float s = decay * s_row[i] + kk * delta;
        s_row[i] = s;
        a += qq * s;
    }
    acc[idx] = a * rsqrtf((float)head_dim);
}

extern "C" __global__ void grim_kda_head_norm_gate(
    const float* acc, const float* norm_weight, const float* z,
    float* out, int num_v, int head_dim, float eps, int has_z
) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= num_v) return;
    grim_kda_head_norm_gate_dev(acc, norm_weight, z, out, h, head_dim, eps, has_z);
}

// KDA prefill scan: one block per value head, one thread per state row.
// Token-serial in the block; every token runs the same delta-rule row update
// as the decode kernel, so the result equals seq_len decode steps on the
// same state. `blockDim.x` must be head_dim rounded up to a multiple of 32
// and at most 1024.
extern "C" __global__ void grim_kda_gated_delta_rule_scan(
    const float* conv_out_seq, const float* alpha_seq, const float* beta_seq,
    const float* dt_bias, const float* ssm_a, const float* norm_weight,
    const float* z_seq, float* S, float* out_seq,
    int seq_len, int num_v, int num_k, int head_dim, float eps, int has_z
) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const bool active = j < head_dim;

    __shared__ float s_nk[1024];
    __shared__ float s_nq[1024];
    __shared__ float s_vv[1024];
    __shared__ float s_red[32];

    const int key_dim = num_k * head_dim;
    const int value_dim = num_v * head_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    float* s_row = active ? S + ((long long)h * head_dim + j) * head_dim : S;
    const float rstd_d = rsqrtf((float)head_dim);

    for (int t = 0; t < seq_len; ++t) {
        const float* conv_tok = conv_out_seq + (long long)t * conv_dim;
        const float* q_raw = conv_tok + (h % num_k) * head_dim;
        const float* k_raw = conv_tok + key_dim + (h % num_k) * head_dim;
        const float* v_raw = conv_tok + 2 * key_dim + h * head_dim;

        const float kk = active ? grim_silu_f(k_raw[j]) : 0.0f;
        const float qq = active ? grim_silu_f(q_raw[j]) : 0.0f;
        const float vv = active ? grim_silu_f(v_raw[j]) : 0.0f;

        const float alpha_t = alpha_seq[t * num_v + h];
        const float beta_t = beta_seq[t * num_v + h];
        const float gate = grim_softplus_f(alpha_t + dt_bias[h]) * ssm_a[h];
        const float beta_val = 1.0f / (1.0f + expf(-beta_t));
        const float decay = expf(gate);

        const float kden = sqrtf(grim_block_sum(kk * kk, s_red) + eps);
        const float qden = sqrtf(grim_block_sum(qq * qq, s_red) + eps);

        if (active) {
            s_nk[j] = (kden > 0.0f) ? kk / kden : kk;
            s_nq[j] = (qden > 0.0f) ? qq / qden : qq;
            s_vv[j] = vv;
        }
        __syncthreads();

        float a_scaled = 0.0f;
        if (active) {
            float pred = 0.0f;
            for (int i = 0; i < head_dim; ++i) pred += s_nk[i] * (decay * s_row[i]);
            const float delta = beta_val * (s_vv[j] - pred);
            a_scaled = grim_kda_row_update(s_row, s_nk, s_nq, decay, delta, head_dim) * rstd_d;
        }

        // RMS over the head's rows: sum of squares of the row outputs.
        const float ss = grim_block_sum(a_scaled * a_scaled, s_red);
        if (active) {
            const float inv_rms = 1.0f / sqrtf(ss * rstd_d * rstd_d + eps);
            float g = 1.0f;
            if (has_z && z_seq) {
                const float zv = z_seq[(long long)t * value_dim + h * head_dim + j];
                g = zv / (1.0f + expf(-zv));
            }
            out_seq[(long long)t * value_dim + h * head_dim + j] =
                a_scaled * inv_rms * norm_weight[j] * g;
        }
        // s_nk/s_nq/s_vv are rewritten next token.
        __syncthreads();
    }
}

// Single-step Mamba selective scan, one thread per (batch, d_inner) row.
// The state row lives in dynamic shared memory while it is scanned: a
// thread-private row indexed at runtime would otherwise spill to local
// memory. `a` is used as given (the caller precomputes A = exp(a_log + 1)),
// and the trait's `d` is both the dt bias and the D bypass, matching the
// ROCm launcher.
extern "C" __global__ void grim_selective_scan(
    const float* a_log, const float* b_tensor, const float* c_tensor,
    const float* d_tensor, const float* dt_tensor,
    float* h_in_out, const float* x_tensor, float* y_data,
    int batch, int d_inner, int d_state
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * d_inner) return;
    const int bi = idx / d_inner;
    const int n = idx - bi * d_inner;

    extern __shared__ float lds_h[];
    float* my_h = lds_h + threadIdx.x * d_state;

    float* h_row = h_in_out + (long long)idx * d_state;
    for (int s = 0; s < d_state; ++s) my_h[s] = h_row[s];

    const float* a_row = a_log + (long long)n * d_state;
    const float* b_row = b_tensor + (long long)n * d_state;
    const float c_n = c_tensor[n];
    const float x_n = x_tensor[idx];
    const float dt_n = dt_tensor[n];
    float y = 0.0f;
    for (int s = 0; s < d_state; ++s) {
        const float h_new = a_row[s] * my_h[s] + dt_n * x_n * b_row[s];
        my_h[s] = h_new;
        y += c_n * h_new;
    }
    y += d_tensor[n] * x_n;

    for (int s = 0; s < d_state; ++s) h_row[s] = my_h[s];
    y_data[idx] = y;
}

// Headed single-step scan (Falcon-H1 / Mamba-2 decode): per-head decay and
// dt, a shared B/C state vector, and a per-head bypass. State is
// [d_inner, d_state] and is updated in place.
extern "C" __global__ void grim_selective_scan_headed(
    const float* x_tensor, const float* dt_tensor, const float* a_tensor,
    const float* b_tensor, const float* c_tensor, const float* d_tensor,
    float* h_in_out, float* y_data,
    int n_heads, int d_state, int head_dim_ssm
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int d_inner = n_heads * head_dim_ssm;
    if (n >= d_inner) return;
    const int h = n / head_dim_ssm;
    const float dt_h = dt_tensor[h];
    const float decay = expf(dt_h * a_tensor[h]);

    extern __shared__ float lds_hh[];
    float* my_h = lds_hh + threadIdx.x * d_state;
    float* h_row = h_in_out + (long long)n * d_state;
    for (int s = 0; s < d_state; ++s) my_h[s] = h_row[s];

    const float x_n = x_tensor[n];
    float y = 0.0f;
    for (int s = 0; s < d_state; ++s) {
        const float h_new = decay * my_h[s] + b_tensor[s] * x_n * dt_h;
        my_h[s] = h_new;
        y += c_tensor[s] * h_new;
    }
    y += d_tensor[h] * x_n * dt_h;

    for (int s = 0; s < d_state; ++s) h_row[s] = my_h[s];
    y_data[n] = y;
}

// Single-step backward pass for the selective scan. The trait carries no C
// or dt, so the adjoint is that of y[n] = D[n]*x[n] + x[n]*sum_s(b[n,s])
// + sum_s(a[n,s]*h_prev[n,s]); it matches the CPU and ROCm kernels.
extern "C" __global__ void grim_selective_scan_backward(
    const float* a_log, const float* b_tensor, const float* d_tensor,
    const float* d_y, const float* x_tensor,
    float* d_x, float* d_h_prev,
    int batch_index, int d_inner, int d_state
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= d_inner) return;
    const float* a_row = a_log + (long long)n * d_state;
    const float* b_row = b_tensor + (long long)n * d_state;
    const int row = batch_index * d_inner + n;
    const float d_val = d_tensor[n];
    const float dy_n = d_y[row];

    float d_x_val = d_val * dy_n;
    float* d_h_prev_row = d_h_prev + (long long)row * d_state;
    for (int s = 0; s < d_state; ++s) {
        d_h_prev_row[s] = a_row[s] * dy_n;
        d_x_val += b_row[s] * dy_n;
    }
    d_x[row] = d_x_val;
}

// RWKV time-mix: per (batch, channel) thread, recurrence over time.
// state_t = w[d] * state_{t-1} + k * v;  out_t = state_t * sigmoid(g).
// The *_len arguments preserve the fallback's behaviour for short buffers.
extern "C" __global__ void grim_rwkv_time_mix(
    const float* x, const float* w, const float* k, const float* v, const float* g,
    float* out, int batch, int dim, int seq_len,
    int w_len, int k_len, int v_len, int g_len
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * dim) return;
    const int b = idx / dim;
    const int d = idx - b * dim;
    const float w_val = (w_len > d) ? w[d] : 0.9f;
    float state = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        const int off = (b * seq_len + t) * dim + d;
        const float k_t = (k_len > off) ? k[off] : x[off];
        const float v_t = (v_len > off) ? v[off] : x[off];
        const float g_t = (g_len > off) ? g[off] : 1.0f;
        state = w_val * state + k_t * v_t;
        out[off] = state * (1.0f / (1.0f + expf(-g_t)));
    }
}

// RWKV channel-mix: out = sigmoid(r) * relu(k)^2 * v, with the fallback's
// behaviour for short buffers (k -> x, r -> 1, v -> x).
extern "C" __global__ void grim_rwkv_channel_mix(
    const float* x, const float* k, const float* r, const float* v,
    float* out, int n, int k_len, int r_len, int v_len
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x_val = x[i];
    const float k_val = (k_len > i) ? k[i] : x_val;
    const float r_val = (r_len > i) ? r[i] : 1.0f;
    const float v_val = (v_len > i) ? v[i] : x_val;
    const float sig_r = 1.0f / (1.0f + expf(-r_val));
    const float relu_k = fmaxf(k_val, 0.0f);
    out[i] = sig_r * relu_k * relu_k * v_val;
}

// Standard delta rule decode (DeltaNet / SolarOpen2). One thread per
// (head, value row i): S is [num_heads, d_v, d_k] row-major and updated in
// place; out is [num_heads, d_v].
extern "C" __global__ void grim_delta_rule_decode(
    const float* q, const float* k, const float* v,
    float* S_state, float* out,
    int d_k, int d_v, int num_heads, float beta
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_heads * d_v) return;
    const int head = idx / d_v;
    const int i = idx - head * d_v;
    const int state_base = head * d_k * d_v;
    const int qk_base = head * d_k;
    float* s_row = S_state + state_base + i * d_k;

    float sk = 0.0f;
    for (int j = 0; j < d_k; ++j) sk += s_row[j] * k[qk_base + j];
    const float delta_v = beta * (v[head * d_v + i] - sk);
    for (int j = 0; j < d_k; ++j) s_row[j] += delta_v * k[qk_base + j];

    float acc = 0.0f;
    for (int j = 0; j < d_k; ++j) acc += q[qk_base + j] * s_row[j];
    out[head * d_v + i] = acc;
}

// RWKV-4 WKV recurrence, one thread per channel; (aa, bb, pp) updated in place.
extern "C" __global__ void grim_rwkv_wkv_recurrence(
    const float* k, const float* v, const float* r,
    const float* time_first, const float* time_decay,
    float* aa, float* bb, float* pp, float* out, int dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float ww = time_first[i] + k[i];
    const float p = fmaxf(pp[i], k[i]);
    const float e1 = expf(pp[i] - p);
    const float e2 = expf(ww - p);
    const float num = e1 * aa[i] + e2 * v[i];
    const float den = e1 * bb[i] + e2;
    const float sig_r = 1.0f / (1.0f + expf(-r[i]));
    out[i] = sig_r * ((den != 0.0f) ? num / den : 0.0f);
    aa[i] = num;
    bb[i] = den;
    pp[i] = p + time_decay[i];
}

// RWKV-4 channel-mix with token shift, one thread per channel.
// ffn_xx holds the previous token and is updated in place.
extern "C" __global__ void grim_rwkv_channel_mix_full(
    const float* x, const float* mix_k, const float* mix_r,
    float* ffn_xx, float* out, int dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float k_mix = mix_k[i] * x[i] + (1.0f - mix_k[i]) * ffn_xx[i];
    const float r_mix = mix_r[i] * x[i] + (1.0f - mix_r[i]) * ffn_xx[i];
    const float sig_r = 1.0f / (1.0f + expf(-r_mix));
    out[i] = sig_r * fmaxf(k_mix, 0.0f);
    ffn_xx[i] = x[i];
}

// ── Quantized-KV attention variants ────────────────────────────────────────
//
// Each variant keeps the f32 `grim_qkv_attention` skeleton - one block per
// (query, head), online softmax over the causal/window KV range, per-warp
// partials merged through LDS - and swaps the KV read for a dequantizing
// one. Packed dense arenas hold [kv_seq_len, num_kv_heads, head_dim]
// ELEMENTS row-major with f32 scales per (row, kv_head); the packed width
// applies its byte stride inside the read. out is [seq_len, heads*head_dim].

// One packed KV code element -> f32. `bits` is the code width: 8 = biased u8
// (q + 128 over [-127, 127]), 4 = two signed nibbles per byte biased +7,
// 2 = four signed 2-bit codes per byte biased +1. `d` indexes ELEMENTS.
__device__ __forceinline__ float grim_kv_dequant_packed(
    const unsigned char* __restrict__ base,
    long long row_bytes,
    int d,
    int bits,
    float sc)
{
    if (bits == 8) {
        return (((float)((int)base[row_bytes + d]) - 128.0f) / 127.0f) * sc;
    }
    if (bits == 2) {
        const int code = ((int)base[row_bytes + (d >> 2)] >> ((d & 3) * 2)) & 0x03;
        return ((float)(code - 1)) * sc;
    }
    const int packed = (int)base[row_bytes + (d >> 1)];
    const int code = (d & 1) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
    return ((float)(code - 7) / 7.0f) * sc;
}

// Merge the per-warp online-softmax partials for output element `d` and
// return the normalized value. Warp 0 only, after __syncthreads.
__device__ __forceinline__ float grim_merge_wave_partials(
    const float* __restrict__ s_max,
    const float* __restrict__ s_sum,
    const float (*__restrict__ s_acc)[256],
    int d,
    int num_waves)
{
    float m_final = s_max[0];
    float sum_final = s_sum[0];
    float acc_final = s_acc[0][d];
    for (int w = 1; w < 8; ++w) {
        if (w >= num_waves) break;
        const float mw = s_max[w];
        const float uw = s_sum[w];
        const float aw = s_acc[w][d];
        const float m_new = fmaxf(m_final, mw);
        const float scale_a = expf(m_final - m_new);
        const float scale_b = expf(mw - m_new);
        sum_final = sum_final * scale_a + uw * scale_b;
        acc_final = acc_final * scale_a + aw * scale_b;
        m_final = m_new;
    }
    const float inv_sum = (sum_final > 0.0f) ? (1.0f / sum_final) : 0.0f;
    return acc_final * inv_sum;
}

// Shared body of the packed-width readers (i8 / i4 / i2v4).
__device__ void grim_kv_packed_attention_body(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_codes,
    const float* __restrict__ k_scales,
    const unsigned char* __restrict__ v_codes,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    int k_bits,
    int v_bits,
    float* s_max,
    float* s_sum,
    float (*s_acc)[256])
{
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (i * num_heads + h) * head_dim;
    const int abs_i = cache_offset + i;

    const int tid = threadIdx.x;
    const int wave_size = 32;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = (int)(blockDim.x / wave_size);

    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            const int d = lane_id + chunk * wave_size;
            if (d < head_dim) out[q_offset + d] = nanf("");
        }
        return;
    }

    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;
    const int range_len = hi - lo;
    const int base = range_len / num_waves;
    const int rem = range_len % num_waves;
    const int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    const int j_end = j_start + base + (wave_id < rem ? 1 : 0);

    const int k_elems_per_byte = 8 / k_bits;
    const int v_elems_per_byte = 8 / v_bits;
    const int k_stride_bytes = (num_kv_heads * head_dim) / k_elems_per_byte;
    const int v_stride_bytes = (num_kv_heads * head_dim) / v_elems_per_byte;
    const unsigned char* __restrict__ k_base =
        k_codes + (kv_head * head_dim) / k_elems_per_byte;
    const unsigned char* __restrict__ v_base =
        v_codes + (kv_head * head_dim) / v_elems_per_byte;

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        const long long k_row = (long long)j * k_stride_bytes;
        const float k_sc = k_scales[(long long)j * num_kv_heads + kv_head];
        float score = 0.0f;
        for (int dim = 0; dim < 256; ++dim) {
            if (dim < head_dim) {
                score += q[q_offset + dim]
                    * grim_kv_dequant_packed(k_base, k_row, dim, k_bits, k_sc);
            }
        }
        score *= inv_sqrt_d;

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);
        running_sum = running_sum * scale_old + scale_new;

        const long long v_row = (long long)j * v_stride_bytes;
        const float v_sc = v_scales[(long long)j * num_kv_heads + kv_head];
        for (int chunk = 0; chunk < 8; ++chunk) {
            const int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                const float v_dq = grim_kv_dequant_packed(v_base, v_row, d, v_bits, v_sc);
                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_dq;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int d = lane_id + chunk * wave_size;
        if (d < head_dim) s_acc[wave_id][d] = out_acc[chunk];
        else if (d < 256) s_acc[wave_id][d] = 0.0f;
    }
    __syncthreads();

    if (wave_id != 0) return;
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            out[q_offset + d] = grim_merge_wave_partials(s_max, s_sum, s_acc, d, num_waves);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_i8kv(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_codes,
    const float* __restrict__ k_scales,
    const unsigned char* __restrict__ v_codes,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo)
{
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][256];
    grim_kv_packed_attention_body(
        q, k_codes, k_scales, v_codes, v_scales, out,
        num_heads, num_kv_heads, head_dim, seq_len, kv_seq_len, cache_offset,
        inv_sqrt_d, window_lo, 8, 8, s_max, s_sum, s_acc);
}

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_i4kv(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_codes,
    const float* __restrict__ k_scales,
    const unsigned char* __restrict__ v_codes,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo)
{
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][256];
    grim_kv_packed_attention_body(
        q, k_codes, k_scales, v_codes, v_scales, out,
        num_heads, num_kv_heads, head_dim, seq_len, kv_seq_len, cache_offset,
        inv_sqrt_d, window_lo, 4, 4, s_max, s_sum, s_acc);
}

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_i2v4(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_codes,
    const float* __restrict__ k_scales,
    const unsigned char* __restrict__ v_codes,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo)
{
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][256];
    grim_kv_packed_attention_body(
        q, k_codes, k_scales, v_codes, v_scales, out,
        num_heads, num_kv_heads, head_dim, seq_len, kv_seq_len, cache_offset,
        inv_sqrt_d, window_lo, 2, 4, s_max, s_sum, s_acc);
}

// WhiteCrow element: interleaved 67-byte group-128 blocks (64 B u4 codes,
// 2 B LE bf16 scale, 1 B u8 zero). `head` is this kv_head's first block.
__device__ __forceinline__ float grim_kv_dequant_whitecrow(
    const unsigned char* __restrict__ head,
    long long row_bytes,
    int d)
{
    const unsigned char* blk = head + row_bytes + (long long)(d >> 7) * 67;
    const unsigned int sc_u32 =
        (((unsigned int)blk[64] | ((unsigned int)blk[65] << 8)) << 16);
    const int in_grp = d & 127;
    const int b = (int)blk[in_grp >> 1];
    const int nib = (in_grp & 1) ? ((b >> 4) & 0x0F) : (b & 0x0F);
    return __uint_as_float(sc_u32) * ((float)(nib - (int)blk[66]));
}

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_whitecrow(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_arena,
    const unsigned char* __restrict__ v_arena,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo)
{
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= seq_len || h >= num_heads) return;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (i * num_heads + h) * head_dim;
    const int abs_i = cache_offset + i;

    const int tid = threadIdx.x;
    const int wave_size = 32;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = (int)(blockDim.x / wave_size);

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][256];

    if (head_dim > 256 || head_dim % 128 != 0) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            const int d = lane_id + chunk * wave_size;
            if (d < head_dim) out[q_offset + d] = nanf("");
        }
        return;
    }

    const int hi = (abs_i < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int lo = window_lo;
    const int range_len = hi - lo;
    const int base = range_len / num_waves;
    const int rem = range_len % num_waves;
    const int j_start = wave_id * base + (wave_id < rem ? wave_id : rem);
    const int j_end = j_start + base + (wave_id < rem ? 1 : 0);

    const int blocks_per_head = head_dim >> 7;
    const long long kv_stride_bytes = (long long)num_kv_heads * blocks_per_head * 67;
    const long long head_bytes = (long long)kv_head * blocks_per_head * 67;
    const unsigned char* __restrict__ k_head = k_arena + head_bytes;
    const unsigned char* __restrict__ v_head = v_arena + head_bytes;

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    for (int j = lo + j_start; j < lo + j_end; ++j) {
        const long long row_base = (long long)j * kv_stride_bytes;
        float score = 0.0f;
        for (int dim = 0; dim < 256; ++dim) {
            if (dim < head_dim) {
                score += q[q_offset + dim] * grim_kv_dequant_whitecrow(k_head, row_base, dim);
            }
        }
        score *= inv_sqrt_d;

        const float old_max = running_max;
        running_max = fmaxf(running_max, score);
        const float scale_old = expf(old_max - running_max);
        const float scale_new = expf(score - running_max);
        running_sum = running_sum * scale_old + scale_new;

        for (int chunk = 0; chunk < 8; ++chunk) {
            const int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                const float v_dq = grim_kv_dequant_whitecrow(v_head, row_base, d);
                out_acc[chunk] = out_acc[chunk] * scale_old + scale_new * v_dq;
            }
        }
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int d = lane_id + chunk * wave_size;
        if (d < head_dim) s_acc[wave_id][d] = out_acc[chunk];
        else if (d < 256) s_acc[wave_id][d] = 0.0f;
    }
    __syncthreads();

    if (wave_id != 0) return;
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            out[q_offset + d] = grim_merge_wave_partials(s_max, s_sum, s_acc, d, num_waves);
        }
    }
}

// ── Paged attention over a quantized KV cache ─────────────────────────────
//
// Same page walk as `grim_qkv_attention_paged`, but every page element is
// decoded by `grim_dequant_kv_element`, so a packed page is dequantized on
// the read instead of reinterpreted as f32. `elem_offset` indexes ELEMENTS
// of the packed arena; each format applies its own byte stride.

__device__ __forceinline__ float grim_e2m1_val(int nibble) {
    const int exp = (nibble >> 1) & 0x03;
    const int mant = nibble & 1;
    return (exp == 0)
        ? ((float)mant * 0.5f)
        : ((1.0f + (float)mant * 0.5f) * ldexpf(1.0f, exp - 1));
}

__device__ __forceinline__ float grim_e4m3_scale_dev(unsigned char b) {
    const int sign = (b >> 7) & 1;
    const int e = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    float val;
    if (e == 0) val = (float)mant / 512.0f;
    else if (e == 15) val = (mant == 7) ? nanf("") : 448.0f;
    else val = (1.0f + (float)mant / 8.0f) * ldexpf(1.0f, e - 7);
    return sign ? -val : val;
}

// CM-12: loads four packed int8 codes as one dp4a operand, zero-filling
// past `remaining` elements so a lane's tail never reads past the row.
// A 4-byte load is used only when it is both complete and word-aligned.
__device__ __forceinline__ int grim_kv_load4(const unsigned char* __restrict__ p, int remaining) {
    if (remaining >= 4 && (((uintptr_t)p) & 3u) == 0) return __ldg((const int*)p);
    int w = 0;
    for (int e = 0; e < 4 && e < remaining; ++e) w |= (int)p[e] << (8 * e);
    return w;
}

__device__ __forceinline__ float grim_dequant_kv_element(
    const unsigned char* __restrict__ data,
    long long idx,
    int quant_format,
    float scale)
{
    if (quant_format == 0) {  // Int8 (signed)
        return ((float)((signed char)data[idx])) * scale;
    } else if (quant_format == 1) {  // Int4 (packed signed nibbles)
        const unsigned char b = data[idx >> 1];
        int nib = (idx & 1) ? ((int)(b >> 4)) : ((int)(b & 0x0F));
        if (nib >= 8) nib -= 16;
        return ((float)nib) * scale;
    } else if (quant_format == 2) {  // FP8 E4M3
        const unsigned char b = data[idx];
        const int sign = (b >> 7) & 1;
        const int e = (b >> 3) & 0x0F;
        const int mant = b & 0x07;
        float val;
        if (e == 0) val = (float)mant / 512.0f;
        else if (e == 15 && mant == 7) val = 0.0f;
        else val = (1.0f + (float)mant / 8.0f) * ldexpf(1.0f, e - 7);
        return (sign ? -val : val) * scale;
    } else if (quant_format == 3) {  // FP8 E5M2
        const unsigned char b = data[idx];
        const int sign = (b >> 7) & 1;
        const int e = (b >> 2) & 0x1F;
        const int mant = b & 0x03;
        float val;
        if (e == 0) val = (float)mant / 4.0f * (1.0f / 16384.0f);
        else if (e == 31) val = 0.0f;
        else val = (1.0f + (float)mant / 4.0f) * ldexpf(1.0f, e - 15);
        return (sign ? -val : val) * scale;
    } else if (quant_format == 4) {  // FP4 E2M1
        const unsigned char b = data[idx >> 1];
        const int nib = (idx & 1) ? ((int)(b >> 4)) : ((int)(b & 0x0F));
        const float val = grim_e2m1_val(nib);
        return ((nib >> 3) & 1) ? -val * scale : val * scale;
    } else if (quant_format == 5) {  // MXFP4 (E2M1 + E8M0 scale per 32)
        const int grp = (int)(idx / 32);
        const int in_grp = (int)(idx % 32);
        const unsigned char* g = data + (long long)grp * 17;
        const float blk_scale = exp2f((float)(int)g[0] - 127.0f);
        const unsigned char cb = g[1 + (in_grp >> 1)];
        const int nib = (in_grp & 1) ? ((int)(cb >> 4)) : ((int)(cb & 0x0F));
        const float val = grim_e2m1_val(nib);
        return ((nib >> 3) & 1 ? -val : val) * blk_scale * scale;
    } else if (quant_format == 6) {  // MXFP8 (E4M3 + E8M0 scale per 32)
        const int grp = (int)(idx / 32);
        const int in_grp = (int)(idx % 32);
        const unsigned char* g = data + (long long)grp * 33;
        const float blk_scale = exp2f((float)(int)g[0] - 127.0f);
        const unsigned char b = g[1 + in_grp];
        const int sign = (b >> 7) & 1;
        const int e = (b >> 3) & 0x0F;
        const int mant = b & 0x07;
        const float val = (e == 0)
            ? ((float)mant / 512.0f)
            : ((1.0f + (float)mant / 8.0f) * ldexpf(1.0f, e - 7));
        return (sign ? -val : val) * blk_scale * scale;
    } else if (quant_format == 7) {  // NVFP4 (E2M1 + inline E4M3 scale per 16)
        const long long sub = idx >> 4;
        const int in_sub = (int)(idx & 15);
        const unsigned char* blk = data + sub * 9;
        const float blk_scale = grim_e4m3_scale_dev(blk[0]);
        const unsigned char code_byte = blk[1 + (in_sub >> 1)];
        const int nib = (in_sub & 1) ? ((int)(code_byte >> 4)) : ((int)(code_byte & 0x0F));
        const float val = grim_e2m1_val(nib);
        return ((nib >> 3) & 1 ? -val : val) * blk_scale;
    } else if (quant_format == 8) {  // Nutcracker (E2M1 + inline per-16 block scale)
        const long long sub = idx >> 4;
        const int in_sub = (int)(idx & 15);
        const unsigned char* blk = data + sub * 9;
        const int sel = blk[0] & 0x3;
        const float blk_scale = ldexpf(1.0f, (int)(blk[0] >> 2) - 31);
        const unsigned char code_byte = blk[1 + (in_sub >> 1)];
        const int nibble = (in_sub & 1) ? ((int)(code_byte >> 4)) : ((int)(code_byte & 0x0F));
        if ((nibble & 0x7) == 0) {
            const float mag = (sel & 0x1) ? 2.5f : 5.0f;
            return ((sel & 0x2) ? -mag : mag) * blk_scale;
        }
        const float val = grim_e2m1_val(nibble);
        return ((nibble >> 3) & 1 ? -val : val) * blk_scale;
    } else if (quant_format == 9) {  // WhiteCrow (u4 group-128 OSTQuant)
        const long long grp = idx / 128;
        const int in_grp = (int)(idx % 128);
        const unsigned char* g = data + grp * 67;
        const unsigned int sc_u32 =
            (((unsigned int)g[64] | ((unsigned int)g[65] << 8)) << 16);
        const int nib = (in_grp & 1) ? ((int)(g[in_grp >> 1] >> 4)) : ((int)(g[in_grp >> 1] & 0x0F));
        return __uint_as_float(sc_u32) * ((float)(nib - (int)g[66]));
    }
    return 0.0f;
}

extern "C" __global__ __launch_bounds__(256)
void grim_qkv_attention_paged_quant(
    const float* __restrict__ q,
    const BlockTableEntry* __restrict__ block_tables,
    const unsigned char* __restrict__ k_pages,
    const unsigned char* __restrict__ v_pages,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_blocks,
    int page_size,
    int kv_seq_len,
    int cache_offset,
    float inv_sqrt_d,
    int window_lo,
    int quant_format,
    float k_scale,
    float v_scale)
{
    const int batch_idx = blockIdx.x;
    const int h = blockIdx.y;

    const int q_per_kv = num_heads / num_kv_heads;
    const int kv_head = h / q_per_kv;
    const int q_offset = (batch_idx * num_heads + h) * head_dim;
    const int abs_i = cache_offset;

    const int tid = threadIdx.x;
    const int wave_size = 32;
    const int wave_id = tid / wave_size;
    const int lane_id = tid % wave_size;
    const int num_waves = (int)(blockDim.x / wave_size);

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][256];

    if (head_dim > 256) {
        for (int chunk = 0; chunk < 8; ++chunk) {
            const int d = lane_id + chunk * wave_size;
            if (d < head_dim) out[q_offset + d] = nanf("");
        }
        return;
    }

    const int range_lo = window_lo > 0 ? window_lo : 0;
    const int range_hi = (abs_i + 1 < kv_seq_len) ? (abs_i + 1) : kv_seq_len;
    const int range_len = range_hi > range_lo ? range_hi - range_lo : 0;

    const int base = range_len / num_waves;
    const int rem = range_len % num_waves;
    const int j_start = range_lo + wave_id * base + (wave_id < rem ? wave_id : rem);
    const int j_end = j_start + base + (wave_id < rem ? 1 : 0);

    // ── CM-12: packed-code K dot ─────────────────────────────────────────
    // The Int8 arm dots the packed int8 K codes directly with __dp4a instead
    // of dequantizing every element. Q is split once per (batch, head) into
    // two int8 planes per 32-block (q ≈ s*(hi + lo/128), 4 dims per lane), so
    // the block scale is applied once to the integer dot. The dot stays in
    // the codes' own domain: under GRIM_KV_HADAMARD the codes are H-rotated
    // and the caller rotates Q and the output back, so nothing here may
    // unrotate.
    const int n_chunks = (head_dim + 127) / 128;  // 32 lanes x 4 dims
    int q_hi[2] = {0, 0}, q_lo[2] = {0, 0};
    float q_scale[2] = {1.0f, 1.0f};
    if (quant_format == 0) {
        for (int c = 0; c < n_chunks; ++c) {
            const int d = c * 128 + lane_id * 4;
            float qv[4];
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                qv[e] = (d + e < head_dim) ? q[q_offset + d + e] : 0.0f;
                amax = fmaxf(amax, fabsf(qv[e]));
            }
            // Eight lanes span one 32-block, whose scale is their amax.
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            const float s = (amax == 0.0f) ? 1.0f : (amax / 127.0f);
            int hi = 0, lo = 0;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float h = rintf(qv[e] / s);
                h = fminf(fmaxf(h, -127.0f), 127.0f);
                float l = rintf((qv[e] - h * s) * (128.0f / s));
                l = fminf(fmaxf(l, -127.0f), 127.0f);
                hi |= ((int)h & 0xFF) << (8 * e);
                lo |= ((int)l & 0xFF) << (8 * e);
            }
            q_hi[c] = hi;
            q_lo[c] = lo;
            q_scale[c] = s;
        }
    }

    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    const long long page_stride = (long long)page_size * num_kv_heads * head_dim;
    const BlockTableEntry* my_table = block_tables + batch_idx * max_blocks;

    for (int j = j_start; j < j_end; ++j) {
        const int page_idx = j / page_size;
        const int page_offset = j % page_size;
        if (page_idx >= max_blocks) continue;

        const long long elem_offset =
            (long long)my_table[page_idx].block_id * page_stride
            + (long long)(page_offset * num_kv_heads + kv_head) * head_dim;

        float score = 0.0f;
        if (quant_format == 0) {
            // Two-plane int8 dot against the packed codes, one warp sum.
            float partial = 0.0f;
            for (int c = 0; c < n_chunks; ++c) {
                const int d = c * 128 + lane_id * 4;
                const int codes = grim_kv_load4(k_pages + elem_offset + d, head_dim - d);
                const int hi = grim_q8_dp4a(codes, q_hi[c], 0);
                const int lo = grim_q8_dp4a(codes, q_lo[c], 0);
                partial += q_scale[c] * ((float)hi + (float)lo * (1.0f / 128.0f));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xFFFFFFFFu, partial, off);
            }
            score = partial * k_scale;
        } else {
            for (int dim = 0; dim < 256; ++dim) {
                if (dim < head_dim) {
                    score += q[q_offset + dim]
                        * grim_dequant_kv_element(k_pages, elem_offset + dim, quant_format, k_scale);
                }
            }
        }
        score *= inv_sqrt_d;

        float w = expf(score - running_max);
        if (score > running_max) {
            const float scale = expf(running_max - score);
            running_sum = running_sum * scale;
            for (int chunk = 0; chunk < 8; ++chunk) {
                out_acc[chunk] = out_acc[chunk] * scale;
            }
            running_max = score;
            w = 1.0f;
        }

        for (int chunk = 0; chunk < 8; ++chunk) {
            const int d = lane_id + chunk * wave_size;
            if (d < head_dim) {
                out_acc[chunk] += w
                    * grim_dequant_kv_element(v_pages, elem_offset + d, quant_format, v_scale);
            }
        }
        running_sum += w;
    }

    if (lane_id == 0) {
        s_max[wave_id] = running_max;
        s_sum[wave_id] = running_sum;
    }
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int d = lane_id + chunk * wave_size;
        if (d < head_dim) s_acc[wave_id][d] = out_acc[chunk];
        else if (d < 256) s_acc[wave_id][d] = 0.0f;
    }
    __syncthreads();

    if (wave_id != 0) return;
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int d = lane_id + chunk * wave_size;
        if (d < head_dim) {
            out[q_offset + d] = grim_merge_wave_partials(s_max, s_sum, s_acc, d, num_waves);
        }
    }
}
"#;
