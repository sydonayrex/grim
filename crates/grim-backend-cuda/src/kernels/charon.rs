//! Charon — P-DAFD fused MoE dispatch kernel family for CUDA.

/// CUDA C++ source for the Charon fused MoE kernels.
pub const CHARON_SOURCE: &str = r#"
#include <cuda_fp16.h>
#include <math.h>

// One 256-thread block per routed (token, expert) pair: the block cooperatively
// reduces the gate/up dot products and stages the SwiGLU activations in dynamic
// shared memory before the down-projection sweep.
constexpr int GRIM_MOE_BLOCK = 256;
constexpr int GRIM_MOE_WARPS = GRIM_MOE_BLOCK / 32;

// Full-warp sum; every lane ends with the warp total (all 256 threads of the
// block always reach the reduction, so the full mask is safe).
__device__ __forceinline__ float grim_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

extern "C" {

__global__ __launch_bounds__(GRIM_MOE_BLOCK)
void grim_moe_fused_dispatch(
    const float* __restrict__ activations,     // [batch, hidden]
    const float* __restrict__ expert_gate_w,   // [num_experts, inter*hidden]
    const float* __restrict__ expert_up_w,     // [num_experts, inter*hidden]
    const float* __restrict__ expert_down_w,   // [num_experts, hidden*inter]
    const unsigned int* __restrict__ router_tokens,  // [num_pairs]
    const unsigned int* __restrict__ router_experts, // [num_pairs]
    const float* __restrict__ router_weights,        // [num_pairs]
    float* __restrict__ out,                     // [batch, hidden]
    int hidden, int inter, int num_pairs, int batch, int num_experts,
    float routed_scaling_factor)
{
    const int pair = blockIdx.x;
    if (pair >= num_pairs) return;

    unsigned int tok = router_tokens[pair];
    unsigned int exp = router_experts[pair];
    // Router ids are device data: validate before using them as indices into
    // the activation rows or the expert weights.
    if (tok >= (unsigned int)batch || exp >= (unsigned int)num_experts) return;
    float w = router_weights[pair];

    const float* a = activations + (unsigned long long)tok * hidden;
    const float* gw = expert_gate_w + (unsigned long long)exp * inter * hidden;
    const float* uw = expert_up_w   + (unsigned long long)exp * inter * hidden;
    const float* dw = expert_down_w + (unsigned long long)exp * hidden * inter;

    extern __shared__ float s_act[];            // [inter] SwiGLU activations
    __shared__ float s_gate[GRIM_MOE_WARPS];    // per-warp gate partials
    __shared__ float s_up[GRIM_MOE_WARPS];      // per-warp up partials

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // gate/up: every thread strides `hidden`, then warp + block reduce. The
    // SwiGLU activation is computed once per (block, j) by thread 0.
    for (int j = 0; j < inter; ++j) {
        float g = 0.0f;
        float u = 0.0f;
        const float* gj = gw + j * hidden;
        const float* uj = uw + j * hidden;
        for (int i = tid; i < hidden; i += blockDim.x) {
            float ai = a[i];
            g += gj[i] * ai;
            u += uj[i] * ai;
        }
        g = grim_warp_sum(g);
        u = grim_warp_sum(u);
        if (lane == 0) {
            s_gate[warp] = g;
            s_up[warp] = u;
        }
        __syncthreads();
        if (tid == 0) {
            float tg = 0.0f;
            float tu = 0.0f;
            #pragma unroll
            for (int k = 0; k < GRIM_MOE_WARPS; ++k) {
                tg += s_gate[k];
                tu += s_up[k];
            }
            s_act[j] = (tg / (1.0f + expf(-tg))) * tu;
        }
        __syncthreads();
    }

    // down: each thread owns hidden/blockDim output columns and performs one
    // atomicAdd per column (instead of one per (i, column)).
    const float scale = routed_scaling_factor * w;
    for (int h = tid; h < hidden; h += blockDim.x) {
        const float* dh = dw + (unsigned long long)h * inter;
        float acc = 0.0f;
        for (int i = 0; i < inter; ++i) {
            acc += dh[i] * s_act[i];
        }
        atomicAdd(out + (unsigned long long)tok * hidden + h, scale * acc);
    }
}

__global__ void grim_moe_fused_grouped(
    const float* __restrict__ activations,     // [batch, hidden]
    const float* __restrict__ expert_gate_w,   // [num_experts, inter*hidden]
    const float* __restrict__ expert_up_w,     // [num_experts, inter*hidden]
    const float* __restrict__ expert_down_w,   // [num_experts, hidden*inter]
    const unsigned int* __restrict__ sorted_token_ids,  // [num_tokens_post_padded]
    const unsigned int* __restrict__ sorted_expert_ids, // [num_tokens_post_padded]
    const float* __restrict__ sorted_weights,           // [num_tokens_post_padded]
    float* __restrict__ out,                            // [batch, hidden]
    int hidden, int inter, int num_tokens_post_padded, int batch,
    float routed_scaling_factor)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned long long)num_tokens_post_padded) return;

    unsigned int tok = sorted_token_ids[idx];
    if (tok >= (unsigned int)batch) return; // padding slot

    unsigned int exp = sorted_expert_ids[idx];
    float w = sorted_weights[idx];

    const float* a = activations + (unsigned long long)tok * hidden;
    const float* gw = expert_gate_w + (unsigned long long)exp * inter * hidden;
    const float* uw = expert_up_w   + (unsigned long long)exp * inter * hidden;
    const float* dw = expert_down_w + (unsigned long long)exp * hidden * inter;

    for (int j = 0; j < inter; ++j) {
        float g = 0.0f;
        float u = 0.0f;
        for (int i = 0; i < hidden; ++i) {
            g += gw[j * hidden + i] * a[i];
            u += uw[j * hidden + i] * a[i];
        }
        float silu_g = g / (1.0f + expf(-g));
        float act = silu_g * u;
        float scale = routed_scaling_factor * w * act;

        for (int h = 0; h < hidden; ++h) {
            unsigned long long out_idx = (unsigned long long)tok * hidden + h;
            atomicAdd(out + out_idx, dw[h * inter + j] * scale);
        }
    }
}

}
"#;
