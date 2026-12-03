//! KVQ-1 & KVQ-2: Native ROCm HIP kernels for Hadamard + Lloyd-Max `KV4` / `KV5` / `KV6`
//! pack, unpack, and graph-capture-safe decode attention (`head_dim D in {64, 128, 256}`).
//!
//! Mathematical invariants:
//! - Both K and V rows are stored Hadamard-rotated (`H k`, `H v`).
//! - Decode attention pre-rotates `q` once via `FWHT-D` (`<H q, H k> = <q, k>`),
//!   accumulates rotated `V` in online softmax (`sum p_t (H v_t) = H(sum p_t v_t)`),
//!   and applies ONE final inverse `FWHT-D` to normalized output `O` before storing.
//! - Reads `kv_seq_len` from device pointer `total_dev` (HIP graph capture safe!).

pub const KERNEL_SOURCE: &str = r#"
__device__ __constant__ signed char KVQ_LV4[8]  = { 6, 18, 30, 43, 58, 74, 95, 126 };
__device__ __constant__ signed char KVQ_LV5[16] = { 3, 8, 13, 18, 23, 28, 34, 40, 46, 53, 60, 68, 77, 88, 102, 124 };
__device__ __constant__ signed char KVQ_LV6[32] = {
    1, 3, 6, 8, 10, 12, 15, 17, 19, 22, 24, 27, 29, 32, 34, 37,
    40, 43, 46, 49, 52, 55, 59, 63, 67, 72, 77, 83, 89, 97, 108, 125
};

__device__ __forceinline__ float kvq_unit_per_sigma(int bits) {
    return bits == 4 ? 46.0f : (bits == 5 ? 37.81f : 33.68f);
}

__device__ __forceinline__ signed char kvq_level(int bits, int idx) {
    return bits == 4 ? KVQ_LV4[idx] : (bits == 5 ? KVQ_LV5[idx] : KVQ_LV6[idx]);
}

__device__ __forceinline__ int kvq_block_bytes(int head_dim, int bits) {
    return 4 + (head_dim * bits) / 8;
}

__device__ __forceinline__ void fwht_lds(float* smem, int head_dim, int tid) {
    for (int h = 1; h < head_dim; h <<= 1) {
        __syncthreads();
        if (tid < head_dim) {
            int partner = tid ^ h;
            float u = smem[tid];
            float v = smem[partner];
            float out = ((tid & h) == 0) ? (u + v) : (v - u);
            __syncthreads();
            smem[tid] = out;
        } else {
            __syncthreads();
        }
    }
    __syncthreads();
    if (tid < head_dim) {
        smem[tid] *= rsqrtf((float)head_dim);
    }
    __syncthreads();
}

__device__ __forceinline__ float unpack_code_val(const unsigned char* qs, int qs_len, int i, int bits, float d) {
    int nl = 1 << (bits - 1);
    unsigned int mask = (1u << bits) - 1u;
    int bit = i * bits;
    int byte_idx = bit >> 3;
    int sh = bit & 7;
    unsigned int lo = (unsigned int)qs[byte_idx];
    unsigned int hi = (byte_idx + 1 < qs_len) ? ((unsigned int)qs[byte_idx + 1] << 8) : 0u;
    unsigned int code = ((lo | hi) >> sh) & mask;
    int neg = (code & (unsigned int)nl) != 0u;
    int idx = (int)(code & (unsigned int)(nl - 1));
    float val = d * (float)kvq_level(bits, idx);
    return neg ? -val : val;
}

// Grid: (num_rows), Block: (head_dim) where head_dim in {64, 128, 256}.
extern "C" __global__ void grim_kvq_lloyd_pack_f32(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    int num_rows,
    int head_dim,
    int bits
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= num_rows || tid >= head_dim) return;

    __shared__ float smem[256];
    __shared__ float red[256];
    __shared__ unsigned int codes[256];

    smem[tid] = src[(size_t)row * head_dim + tid];
    fwht_lds(smem, head_dim, tid);

    float x = smem[tid];
    red[tid] = x * x;
    __syncthreads();
    for (int s = head_dim >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float rms = sqrtf(red[0] / (float)head_dim);
    float is = (rms > 0.0f) ? (kvq_unit_per_sigma(bits) / rms) : 0.0f;

    int nl = 1 << (bits - 1);
    float a = fabsf(x) * is;
    int idx = 0;
    for (int t = 0; t + 1 < nl; ++t) {
        float mid = 0.5f * ((float)kvq_level(bits, t) + (float)kvq_level(bits, t + 1));
        if (a > mid) idx += 1;
    }
    float l = (float)kvq_level(bits, idx);
    codes[tid] = (unsigned int)idx | (x < 0.0f ? (unsigned int)nl : 0u);

    __shared__ float red_xc[256];
    __shared__ float red_cc[256];
    red_xc[tid] = fabsf(x) * l;
    red_cc[tid] = l * l;
    __syncthreads();
    for (int s = head_dim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            red_xc[tid] += red_xc[tid + s];
            red_cc[tid] += red_cc[tid + s];
        }
        __syncthreads();
    }
    float d = (red_cc[0] > 0.0f) ? (red_xc[0] / red_cc[0]) : 0.0f;

    int bs = kvq_block_bytes(head_dim, bits);
    unsigned char* out = dst + (size_t)row * bs;
    if (tid == 0) {
        union { float f; unsigned char b[4]; } u;
        u.f = d;
        out[0] = u.b[0]; out[1] = u.b[1]; out[2] = u.b[2]; out[3] = u.b[3];
        int qs_len = bs - 4;
        for (int b = 0; b < qs_len; ++b) out[4 + b] = 0;
        for (int i = 0; i < head_dim; ++i) {
            int bit = i * bits;
            int byte_idx = bit >> 3;
            int sh = bit & 7;
            unsigned int v = codes[i] << sh;
            out[4 + byte_idx] |= (unsigned char)(v & 0xFFu);
            if ((v >> 8) != 0u) {
                out[4 + byte_idx + 1] |= (unsigned char)((v >> 8) & 0xFFu);
            }
        }
    }
}

// Grid: (num_rows), Block: (head_dim)
extern "C" __global__ void grim_kvq_lloyd_unpack_f32(
    const unsigned char* __restrict__ src,
    float* __restrict__ dst,
    int num_rows,
    int head_dim,
    int bits
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= num_rows || tid >= head_dim) return;

    __shared__ float smem[256];
    int bs = kvq_block_bytes(head_dim, bits);
    const unsigned char* blk = src + (size_t)row * bs;
    union { float f; unsigned char b[4]; } u;
    u.b[0] = blk[0]; u.b[1] = blk[1]; u.b[2] = blk[2]; u.b[3] = blk[3];
    smem[tid] = unpack_code_val(blk + 4, bs - 4, tid, bits, u.f);
    fwht_lds(smem, head_dim, tid);
    dst[(size_t)row * head_dim + tid] = smem[tid];
}

// Graph-capture-safe single-pass GQA decode attention over packed KV4/KV5/KV6 arenas.
// Reads `kv_seq_len` from device pointer `total_dev` (never baked host scalar).
// Grid: (num_heads), Block: (head_dim) where head_dim in {64, 128, 256}.
extern "C" __global__ void grim_kvq_lloyd_flash_decode(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_packed,
    const unsigned char* __restrict__ v_packed,
    float* __restrict__ out,
    const int* __restrict__ total_dev,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int bits,
    float inv_sqrt_d
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= num_heads || tid >= head_dim) return;

    int kv_seq_len = *total_dev;
    if (kv_seq_len <= 0) {
        out[(size_t)h * head_dim + tid] = 0.0f;
        return;
    }

    int group = num_heads / num_kv_heads;
    int kv_h = h / group;
    int bs = kvq_block_bytes(head_dim, bits);
    int qs_len = bs - 4;

    __shared__ float q_rot[256];
    __shared__ float red[256];
    __shared__ float o_rot[256];

    // Pre-rotate Q once via FWHT-D (<H q, H k> == <q, k>).
    q_rot[tid] = q[(size_t)h * head_dim + tid];
    fwht_lds(q_rot, head_dim, tid);
    float q_val = q_rot[tid];

    float m_acc = -3.402823466e+38f;
    float l_acc = 0.0f;
    float o_val = 0.0f;

    for (int t = 0; t < kv_seq_len; ++t) {
        size_t row_idx = (size_t)t * (size_t)num_kv_heads + (size_t)kv_h;
        const unsigned char* k_blk = k_packed + row_idx * (size_t)bs;
        const unsigned char* v_blk = v_packed + row_idx * (size_t)bs;

        union { float f; unsigned char b[4]; } uk, uv;
        uk.b[0] = k_blk[0]; uk.b[1] = k_blk[1]; uk.b[2] = k_blk[2]; uk.b[3] = k_blk[3];
        uv.b[0] = v_blk[0]; uv.b[1] = v_blk[1]; uv.b[2] = v_blk[2]; uv.b[3] = v_blk[3];

        float k_val = unpack_code_val(k_blk + 4, qs_len, tid, bits, uk.f);
        float v_val = unpack_code_val(v_blk + 4, qs_len, tid, bits, uv.f);

        red[tid] = q_val * k_val;
        __syncthreads();
        for (int s = head_dim >> 1; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        float score = red[0] * inv_sqrt_d;

        float m_new = fmaxf(m_acc, score);
        float corr = (l_acc > 0.0f) ? expf(m_acc - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_acc = l_acc * corr + p;
        o_val = o_val * corr + p * v_val;
        m_acc = m_new;
    }

    o_rot[tid] = (l_acc > 0.0f) ? (o_val / l_acc) : 0.0f;
    // Apply ONE final inverse FWHT-D to rotate accumulated V output back to original basis!
    fwht_lds(o_rot, head_dim, tid);
    out[(size_t)h * head_dim + tid] = o_rot[tid];
}
"#;
