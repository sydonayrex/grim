//! Fail-loud finite-guarded `Q8_1` activation quantizers (`grim_quantize_q8_1_checked`
//! and `grim_quantize_q8_1_f16_checked`).
//!
//! Sanitizes non-finite (`NaN`/`Inf`) inputs across `val`, the lane-0 `amax` loop,
//! and the lane-0 `fsum` loop, AND sets a sticky device flag (`atomicOr(nonfinite_flag, 1u)`)
//! so upstream faults fail loudly instead of silently producing zeroed blocks.

pub const Q8_1_CHECKED_SOURCE: &str = r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define GRIM_Q8_1_BLOCK_SIZE 32
#define GRIM_Q8_1_BYTES 36

__device__ __forceinline__ float grim_q81_sanitize_flag(
    float x,
    unsigned int* __restrict__ nonfinite_flag)
{
    if (!__builtin_isfinite(x)) {
        if (nonfinite_flag != nullptr) {
            atomicOr(nonfinite_flag, 1u);
        }
        return 0.0f;
    }
    return x;
}

__launch_bounds__(32)
extern "C" __global__ void grim_quantize_q8_1_checked(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    int K,
    int n_rows,
    unsigned int* __restrict__ nonfinite_flag)
{
    const int global_blk = blockIdx.x;
    const int n_q_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int row = global_blk / n_q_blocks;
    const int blk = global_blk % n_q_blocks;
    if (row >= n_rows) return;

    const int tid = threadIdx.x;
    const float* row_src = src + (long long)row * K + blk * GRIM_Q8_1_BLOCK_SIZE;
    unsigned char* row_dst = dst + (long long)row * n_q_blocks * GRIM_Q8_1_BYTES
                                 + blk * GRIM_Q8_1_BYTES;

    const float val = (tid < GRIM_Q8_1_BLOCK_SIZE)
        ? grim_q81_sanitize_flag(row_src[tid], nonfinite_flag)
        : 0.0f;

    float amax = __builtin_fabsf(val);
    if (tid == 0) {
        for (int i = 1; i < GRIM_Q8_1_BLOCK_SIZE; i++) {
            const float sv = grim_q81_sanitize_flag(row_src[i], nonfinite_flag);
            const float v = __builtin_fabsf(sv);
            if (v > amax) amax = v;
        }
    }
    amax = __shfl(amax, 0, 32);

    const float d = (amax > 1e-9f) ? (amax / 127.0f) : 0.0f;
    float q_flt = (d > 0.0f) ? __builtin_roundf(val / d) : 0.0f;
    if (q_flt > 127.0f) q_flt = 127.0f;
    if (q_flt < -127.0f) q_flt = -127.0f;
    signed char qi = (signed char)q_flt;

    float fsum = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < GRIM_Q8_1_BLOCK_SIZE; i++) {
            const float sv = grim_q81_sanitize_flag(row_src[i], nonfinite_flag);
            float qi_f = (d > 0.0f) ? __builtin_roundf(sv / d) : 0.0f;
            if (qi_f > 127.0f) qi_f = 127.0f;
            if (qi_f < -127.0f) qi_f = -127.0f;
            fsum += qi_f;
        }
    }
    fsum = __shfl(fsum, 0, 32);

    if (tid == 0) {
        const float d_finite = (d > 65504.0f) ? 65504.0f : d;
        const float s_val = fsum * d;
        const float s_finite = (s_val > 65504.0f) ? 65504.0f : ((s_val < -65504.0f) ? -65504.0f : s_val);
        __half hd = __float2half(d_finite);
        __half hs = __float2half(s_finite);
        *((__half*)(row_dst + 0)) = hd;
        *((__half*)(row_dst + 2)) = hs;
    }
    if (tid < GRIM_Q8_1_BLOCK_SIZE) {
        ((signed char*)(row_dst + 4))[tid] = qi;
    }
}

__launch_bounds__(32)
extern "C" __global__ void grim_quantize_q8_1_f16_checked(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    int K,
    int n_rows,
    __half* __restrict__ dst_f16,
    unsigned int* __restrict__ nonfinite_flag)
{
    const int global_blk = blockIdx.x;
    const int n_q_blocks = K / GRIM_Q8_1_BLOCK_SIZE;
    const int row = global_blk / n_q_blocks;
    const int blk = global_blk % n_q_blocks;
    if (row >= n_rows) return;

    const int tid = threadIdx.x;
    const float* row_src = src + (long long)row * K + blk * GRIM_Q8_1_BLOCK_SIZE;
    unsigned char* row_dst = dst + (long long)row * n_q_blocks * GRIM_Q8_1_BYTES
                                 + blk * GRIM_Q8_1_BYTES;

    const float val = (tid < GRIM_Q8_1_BLOCK_SIZE)
        ? grim_q81_sanitize_flag(row_src[tid], nonfinite_flag)
        : 0.0f;

    float amax = __builtin_fabsf(val);
    if (tid == 0) {
        for (int i = 1; i < GRIM_Q8_1_BLOCK_SIZE; i++) {
            const float sv = grim_q81_sanitize_flag(row_src[i], nonfinite_flag);
            const float v = __builtin_fabsf(sv);
            if (v > amax) amax = v;
        }
    }
    amax = __shfl(amax, 0, 32);

    const float d = (amax > 1e-9f) ? (amax / 127.0f) : 0.0f;
    float q_flt = (d > 0.0f) ? __builtin_roundf(val / d) : 0.0f;
    if (q_flt > 127.0f) q_flt = 127.0f;
    if (q_flt < -127.0f) q_flt = -127.0f;
    signed char qi = (signed char)q_flt;

    float fsum = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < GRIM_Q8_1_BLOCK_SIZE; i++) {
            const float sv = grim_q81_sanitize_flag(row_src[i], nonfinite_flag);
            float qi_f = (d > 0.0f) ? __builtin_roundf(sv / d) : 0.0f;
            if (qi_f > 127.0f) qi_f = 127.0f;
            if (qi_f < -127.0f) qi_f = -127.0f;
            fsum += qi_f;
        }
    }
    fsum = __shfl(fsum, 0, 32);

    if (tid == 0) {
        const float d_finite = (d > 65504.0f) ? 65504.0f : d;
        const float s_val = fsum * d;
        const float s_finite = (s_val > 65504.0f) ? 65504.0f : ((s_val < -65504.0f) ? -65504.0f : s_val);
        __half hd = __float2half(d_finite);
        __half hs = __float2half(s_finite);
        *((__half*)(row_dst + 0)) = hd;
        *((__half*)(row_dst + 2)) = hs;
    }
    if (tid < GRIM_Q8_1_BLOCK_SIZE) {
        ((signed char*)(row_dst + 4))[tid] = qi;
        if (dst_f16 != nullptr) {
            dst_f16[(long long)row * K + blk * GRIM_Q8_1_BLOCK_SIZE + tid] = __float2half(val);
        }
    }
}
"#;
